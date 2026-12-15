//
//  FireworksGPU.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import Foundation
import Metal

/// The GPU setup that every `FireworksView` shares: the device, the compiled shaders and the pipeline states.
///
/// Compiling the shaders takes a good part of a second the first time (Metal keeps the result after that), and that must not hold up the main thread. So it is done once for the whole process, on a background queue, and every view starts its animation when it is done.
final class FireworksGPU {
	/// The format of the drawable that the shaders composite into.
	static let drawablePixelFormat = MTLPixelFormat.bgra8Unorm
	/// The format of the HDR textures.
	static let hdr = MTLPixelFormat.rgba16Float
	/// The bloom and the smoke run in groups of this many threads.
	static let threadsPerGroup = MTLSize(width: 16, height: 8, depth: 1)

	/// Starts making the shared setup in the background, when that has not been started. It costs nothing when it has.
	static func prepare() {
		load { _ in }
	}

	/// Calls `completion` on the main thread with the shared setup as soon as it is made, which is right away when it already is. It is `nil` when the device has no Metal, or when the shaders do not compile.
	static func load(_ completion: @escaping (FireworksGPU?) -> Void) {
		lock.lock()
		switch state {
			case .finished(let gpu):
				lock.unlock()
				if Thread.isMainThread == true {
					completion(gpu)
				} else {
					DispatchQueue.main.async { completion(gpu) }
				}

			case .loading:
				waiters.append(completion)
				lock.unlock()

			case .idle:
				state = .loading
				waiters.append(completion)
				lock.unlock()

				DispatchQueue.global(qos: .userInitiated).async {
					let gpu = FireworksGPU()
					DispatchQueue.main.async { finish(with: gpu) }
				}
		}
	}

	let device: MTLDevice

	// The pipeline states are made once, because making them is part of what is slow.
	let particlePipeline: MTLRenderPipelineState
	let fadePipeline: MTLRenderPipelineState
	let compositePipeline: MTLRenderPipelineState
	let bloomDownPipeline: MTLComputePipelineState
	let bloomUpPipeline: MTLComputePipelineState
	let smokePipeline: MTLComputePipelineState
	let particleUpdatePipeline: MTLComputePipelineState
	let particleSpawnPipeline: MTLComputePipelineState
	let particleFinishPipeline: MTLComputePipelineState

	// MARK: - Privates

	private enum State {
		case idle
		case loading
		case finished(FireworksGPU?)
	}

	private static let lock = NSLock()
	private static var state = State.idle
	private static var waiters = [(FireworksGPU?) -> Void]()

	private static func finish(with gpu: FireworksGPU?) {
		lock.lock()
		state = .finished(gpu)
		let callbacks = waiters
		waiters = []
		lock.unlock()

		for callback in callbacks {
			callback(gpu)
		}
	}

	/// This is the slow part. It fails when the device has no Metal, when the shaders do not compile, or when the device cannot run them.
	private init?() {
		guard
			let device = MTLCreateSystemDefaultDevice(),
			let library = try? device.makeLibrary(source: FireworksShaders.source, options: nil)
		else {
			return nil
		}

		func makeRenderPipeline(_ vertex: String, _ fragment: String, format: MTLPixelFormat, blend: ((MTLRenderPipelineColorAttachmentDescriptor) -> Void)? = nil) -> MTLRenderPipelineState? {
			let descriptor = MTLRenderPipelineDescriptor()
			descriptor.vertexFunction = library.makeFunction(name: vertex)
			descriptor.fragmentFunction = library.makeFunction(name: fragment)
			descriptor.colorAttachments[0].pixelFormat = format
			if let blend {
				descriptor.colorAttachments[0].isBlendingEnabled = true
				blend(descriptor.colorAttachments[0])
			}
			return try? device.makeRenderPipelineState(descriptor: descriptor)
		}

		func makeComputePipeline(_ name: String) -> MTLComputePipelineState? {
			guard let function = library.makeFunction(name: name) else { return nil }
			return try? device.makeComputePipelineState(function: function)
		}

		let additiveBlend: (MTLRenderPipelineColorAttachmentDescriptor) -> Void = {
			$0.sourceRGBBlendFactor = .one
			$0.destinationRGBBlendFactor = .one
			$0.sourceAlphaBlendFactor = .one
			$0.destinationAlphaBlendFactor = .one
		}
		// The result is the destination multiplied by the source alpha.
		let multiplyDestinationBlend: (MTLRenderPipelineColorAttachmentDescriptor) -> Void = {
			$0.sourceRGBBlendFactor = .zero
			$0.destinationRGBBlendFactor = .sourceAlpha
			$0.sourceAlphaBlendFactor = .zero
			$0.destinationAlphaBlendFactor = .sourceAlpha
		}

		guard
			let particle = makeRenderPipeline("particleVertex", "particleFragment", format: Self.hdr, blend: additiveBlend),
			let fade = makeRenderPipeline("fullscreenVertex", "fadeFragment", format: Self.hdr, blend: multiplyDestinationBlend),
			let composite = makeRenderPipeline("fullscreenVertex", "compositeFragment", format: Self.drawablePixelFormat),
			let down = makeComputePipeline("bloomDown"),
			let up = makeComputePipeline("bloomUp"),
			let smoke = makeComputePipeline("smokeDensity"),
			let update = makeComputePipeline("updateParticles"),
			let spawn = makeComputePipeline("spawnParticles"),
			let finish = makeComputePipeline("finishParticles"),
			// The bloom and the smoke run in groups of this many threads.
			[down, up, smoke].allSatisfy({ $0.maxTotalThreadsPerThreadgroup >= Self.threadsPerGroup.width * Self.threadsPerGroup.height })
		else {
			return nil
		}

		self.device = device
		particlePipeline = particle
		fadePipeline = fade
		compositePipeline = composite
		bloomDownPipeline = down
		bloomUpPipeline = up
		smokePipeline = smoke
		particleUpdatePipeline = update
		particleSpawnPipeline = spawn
		particleFinishPipeline = finish
	}
}
