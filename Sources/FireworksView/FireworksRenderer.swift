//
//  FireworksRenderer.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import MetalKit
import simd
import UIKit

/// Draws the fireworks of a `FireworksSimulation` into an `MTKView`, with trails, bloom and tone mapping.
final class FireworksRenderer: NSObject, MTKViewDelegate {
	/// Fails when the device has no Metal, or when the shaders do not compile.
	init?(view: MTKView) {
		guard
			let device = view.device,
			let queue = device.makeCommandQueue(),
			let library = try? device.makeLibrary(source: FireworksShaders.source, options: nil)
		else {
			return nil
		}

		precondition(MemoryLayout<FireworksSimulation.ParticleInstance>.stride == 48)
		precondition(MemoryLayout<CompositeUniforms>.stride == 48)

		let hdr = MTLPixelFormat.rgba16Float

		func makePipeline(_ vertex: String, _ fragment: String, format: MTLPixelFormat, blend: ((MTLRenderPipelineColorAttachmentDescriptor) -> Void)? = nil) -> MTLRenderPipelineState? {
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
			let particle = makePipeline("particleVertex", "particleFragment", format: hdr, blend: additiveBlend),
			let fade = makePipeline("fullscreenVertex", "fadeFragment", format: hdr, blend: multiplyDestinationBlend),
			let down = makePipeline("fullscreenVertex", "downFragment", format: hdr),
			let up = makePipeline("fullscreenVertex", "upFragment", format: hdr, blend: additiveBlend),
			let composite = makePipeline("fullscreenVertex", "compositeFragment", format: view.colorPixelFormat)
		else {
			return nil
		}

		var buffers = [MTLBuffer]()
		for _ in 0..<Self.framesInFlight {
			guard let buffer = device.makeBuffer(length: Self.instanceCapacity * MemoryLayout<FireworksSimulation.ParticleInstance>.stride, options: .storageModeShared) else {
				return nil
			}
			buffers.append(buffer)
		}

		self.device = device
		self.queue = queue
		particlePipeline = particle
		fadePipeline = fade
		downPipeline = down
		upPipeline = up
		compositePipeline = composite
		instanceBuffers = buffers

		super.init()

		view.device = device
		view.colorPixelFormat = .bgra8Unorm
		view.framebufferOnly = true
		view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
		view.delegate = self
		mtkView(view, drawableSizeWillChange: view.drawableSize)
	}

	/// Launches a shell that bursts near a point, in the coordinates of the view.
	func launchShell(at point: CGPoint, in view: UIView) {
		let side = Float(min(view.bounds.width, view.bounds.height))
		guard side > 0 else { return }

		simulation.launchShell(towardsX: Float(point.x) / side, y: Float(view.bounds.height - point.y) / side)
	}

	// MARK: MTKViewDelegate

	func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
		guard
			size.width > 1,
			size.height > 1
		else {
			return
		}

		drawableSize = size
		let minimumSide = Float(min(size.width, size.height))
		viewUnits = SIMD2(Float(size.width) / minimumSide, Float(size.height) / minimumSide)
		simulation.configure(viewUnits: viewUnits)

		// The HDR buffers have a limited size on very large screens, because the bloom hides any softness.
		let scale = min(1.0, 2560.0 / max(size.width, size.height))
		let width = Int(size.width * scale)
		let height = Int(size.height * scale)
		sceneTexture = makeTexture(width: width, height: height)
		bloomTextures = (1...4).compactMap { makeTexture(width: width >> $0, height: height >> $0) }
		needsClear = true
	}

	func draw(in view: MTKView) {
		guard
			let sceneTexture,
			bloomTextures.count == 4,
			let drawable = view.currentDrawable,
			let finalPass = view.currentRenderPassDescriptor
		else {
			return
		}

		let now = CACurrentMediaTime()
		var dt = lastTime == 0 ? 1.0 / 60.0 : Float(now - lastTime)
		lastTime = now
		dt = min(max(dt, 1.0 / 240.0), 1.0 / 20.0)
		elapsed += dt

		simulation.update(dt: dt)

		inFlight.wait()
		guard let commandBuffer = queue.makeCommandBuffer() else {
			inFlight.signal()
			return
		}
		commandBuffer.addCompletedHandler { [inFlight] _ in inFlight.signal() }

		let buffer = instanceBuffers[frameIndex]
		frameIndex = (frameIndex + 1) % Self.framesInFlight
		let instanceCount = simulation.writeInstances(into: buffer.contents().bindMemory(to: FireworksSimulation.ParticleInstance.self, capacity: Self.instanceCapacity), capacity: Self.instanceCapacity)

		// 1. Fade the last frame, and add the particles of this frame.
		let scenePass = MTLRenderPassDescriptor()
		scenePass.colorAttachments[0].texture = sceneTexture
		scenePass.colorAttachments[0].loadAction = needsClear == true ? .clear : .load
		scenePass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
		scenePass.colorAttachments[0].storeAction = .store
		needsClear = false

		if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: scenePass) {
			var persistence = pow(0.5, dt / trailHalfLife)
			encoder.setRenderPipelineState(fadePipeline)
			encoder.setFragmentBytes(&persistence, length: MemoryLayout<Float>.size, index: 0)
			encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

			if instanceCount > 0 {
				var sceneUniforms = SceneUniforms(viewUnits: viewUnits)
				encoder.setRenderPipelineState(particlePipeline)
				encoder.setVertexBuffer(buffer, offset: 0, index: 0)
				encoder.setVertexBytes(&sceneUniforms, length: MemoryLayout<SceneUniforms>.stride, index: 1)
				encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: instanceCount)
			}
			encoder.endEncoding()
		}

		// 2. Bloom: blur down step by step.
		for index in 0..<bloomTextures.count {
			let source = index == 0 ? sceneTexture : bloomTextures[index - 1]
			let pass = MTLRenderPassDescriptor()
			pass.colorAttachments[0].texture = bloomTextures[index]
			pass.colorAttachments[0].loadAction = .dontCare
			pass.colorAttachments[0].storeAction = .store
			guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { continue }
			var texel = SIMD2<Float>(1.0 / Float(source.width), 1.0 / Float(source.height))
			encoder.setRenderPipelineState(downPipeline)
			encoder.setFragmentTexture(source, index: 0)
			encoder.setFragmentBytes(&texel, length: MemoryLayout<SIMD2<Float>>.size, index: 0)
			encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
			encoder.endEncoding()
		}
		// Then blur back up, and add every level to the level above it.
		for index in stride(from: bloomTextures.count - 1, to: 0, by: -1) {
			let source = bloomTextures[index]
			let pass = MTLRenderPassDescriptor()
			pass.colorAttachments[0].texture = bloomTextures[index - 1]
			pass.colorAttachments[0].loadAction = .load
			pass.colorAttachments[0].storeAction = .store
			guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else { continue }
			var texel = SIMD2<Float>(1.0 / Float(source.width), 1.0 / Float(source.height))
			var weight = bloomLevelWeights[index]
			encoder.setRenderPipelineState(upPipeline)
			encoder.setFragmentTexture(source, index: 0)
			encoder.setFragmentBytes(&texel, length: MemoryLayout<SIMD2<Float>>.size, index: 0)
			encoder.setFragmentBytes(&weight, length: MemoryLayout<Float>.size, index: 1)
			encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
			encoder.endEncoding()
		}

		// 3. Composite the sky, the smoke, the fireworks and the tone mapping.
		let flashCount = simulation.writeFlashes(positions: &flashPositions, colors: &flashColors)
		var compositeUniforms = CompositeUniforms(
			viewUnits: viewUnits,
			viewPixels: SIMD2(Float(drawableSize.width), Float(drawableSize.height)),
			time: elapsed,
			bloomStrength: 0.42,
			smoke: simulation.smoke,
			exposure: 1.15,
			flashCount: Float(flashCount),
			wind: SIMD2(0.006, 0.0015)
		)

		if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: finalPass) {
			encoder.setRenderPipelineState(compositePipeline)
			encoder.setFragmentBytes(&compositeUniforms, length: MemoryLayout<CompositeUniforms>.stride, index: 0)
			encoder.setFragmentBytes(flashPositions, length: MemoryLayout<SIMD4<Float>>.stride * flashPositions.count, index: 1)
			encoder.setFragmentBytes(flashColors, length: MemoryLayout<SIMD4<Float>>.stride * flashColors.count, index: 2)
			encoder.setFragmentTexture(sceneTexture, index: 0)
			// The fully accumulated bloom.
			encoder.setFragmentTexture(bloomTextures[0], index: 1)
			// A wide and soft light for the smoke.
			encoder.setFragmentTexture(bloomTextures[2], index: 2)
			encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
			encoder.endEncoding()
		}

		commandBuffer.present(drawable)
		commandBuffer.commit()
	}

	// MARK: - Privates

	/// Matches `CompositeUniforms` in `FireworksShaders`.
	private struct CompositeUniforms {
		var viewUnits: SIMD2<Float>
		var viewPixels: SIMD2<Float>
		var time: Float
		var pad0: Float = 0
		var bloomStrength: Float
		var smoke: Float
		var exposure: Float
		var flashCount: Float
		var wind: SIMD2<Float>
	}

	/// Matches `SceneUniforms` in `FireworksShaders`.
	private struct SceneUniforms {
		var viewUnits: SIMD2<Float>
		var pad = SIMD2<Float>.zero
	}

	private static let framesInFlight = 3
	private static let instanceCapacity = FireworksSimulation.maxParticles + 64

	private let device: MTLDevice
	private let queue: MTLCommandQueue
	private let particlePipeline: MTLRenderPipelineState
	private let fadePipeline: MTLRenderPipelineState
	private let downPipeline: MTLRenderPipelineState
	private let upPipeline: MTLRenderPipelineState
	private let compositePipeline: MTLRenderPipelineState
	private let instanceBuffers: [MTLBuffer]
	private let inFlight = DispatchSemaphore(value: FireworksRenderer.framesInFlight)
	private let simulation = FireworksSimulation()

	/// The seconds that a streak needs to fade to half.
	private let trailHalfLife: Float = 0.085
	private let bloomLevelWeights: [Float] = [0.85, 0.95, 1.0, 1.0]

	// The scene texture stays between frames and is faded instead of cleared, so moving sparks leave trails. All textures are HDR (half float).
	private var sceneTexture: MTLTexture?
	private var bloomTextures = [MTLTexture]()
	private var needsClear = true
	private var frameIndex = 0
	private var viewUnits = SIMD2<Float>(1, 2)
	private var drawableSize = CGSize.zero
	private var lastTime: CFTimeInterval = 0
	private var elapsed: Float = 0
	private var flashPositions = [SIMD4<Float>](repeating: .zero, count: FireworksSimulation.maxFlashes)
	private var flashColors = [SIMD4<Float>](repeating: .zero, count: FireworksSimulation.maxFlashes)

	private func makeTexture(width: Int, height: Int) -> MTLTexture? {
		let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: max(width, 1), height: max(height, 1), mipmapped: false)
		descriptor.usage = [.renderTarget, .shaderRead]
		descriptor.storageMode = .private
		return device.makeTexture(descriptor: descriptor)
	}
}
