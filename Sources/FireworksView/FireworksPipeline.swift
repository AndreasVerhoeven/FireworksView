//
//  FireworksPipeline.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import Metal
import simd

/// Everything that the GPU does to make a frame: it moves and draws the particles, blurs them into a bloom, makes the smoke, and composites the sky, the smoke and the fireworks with tone mapping. It does not depend on UIKit.
final class FireworksPipeline {
	/// Fails when the device cannot make the buffers.
	init?(gpu: FireworksGPU, framesInFlight: Int) {
		precondition(MemoryLayout<CompositeUniforms>.stride == 40)
		precondition(MemoryLayout<SmokeUniforms>.stride == 32)

		guard let particles = FireworksParticleSystem(gpu: gpu, framesInFlight: framesInFlight) else {
			return nil
		}

		device = gpu.device
		particlePipeline = gpu.particlePipeline
		fadePipeline = gpu.fadePipeline
		compositePipeline = gpu.compositePipeline
		bloomDownPipeline = gpu.bloomDownPipeline
		bloomUpPipeline = gpu.bloomUpPipeline
		smokePipeline = gpu.smokePipeline
		self.particles = particles
	}

	/// The size of the view in world units, where 1 unit is the shorter side of the view.
	private(set) var viewUnits = SIMD2<Float>(1, 2)

	/// Whether `resize` made the textures, which every frame needs.
	var isReady: Bool {
		return scenePassClear != nil
	}

	/// Makes the textures for a drawable of this size. The scene and bloom are HDR (half float) and the scene stays between frames, so it is faded instead of cleared, which leaves trails behind moving sparks.
	func resize(drawableSize: CGSize) {
		let minimumSide = Float(min(drawableSize.width, drawableSize.height))
		viewUnits = SIMD2(Float(drawableSize.width) / minimumSide, Float(drawableSize.height) / minimumSide)
		viewPixels = SIMD2(Float(drawableSize.width), Float(drawableSize.height))

		// The HDR buffers have a limited size on very large screens, because the bloom hides any softness.
		let scale = min(1.0, 2560.0 / max(drawableSize.width, drawableSize.height))
		let width = Int(drawableSize.width * scale)
		let height = Int(drawableSize.height * scale)
		let blurred: MTLTextureUsage = [.shaderRead, .shaderWrite]

		sceneTexture = makeTexture(width: width, height: height, format: Self.hdr, usage: [.renderTarget, .shaderRead])
		downTextures = (1...4).compactMap { makeTexture(width: width >> $0, height: height >> $0, format: Self.hdr, usage: blurred) }
		// The levels of the way back up, in the order that they are made: 1/8, 1/4 and 1/2.
		upTextures = (1...3).reversed().compactMap { makeTexture(width: width >> $0, height: height >> $0, format: Self.hdr, usage: blurred) }
		// The shape of the smoke is made for every pixel of the drawable.
		smokeTexture = makeTexture(width: Int(drawableSize.width), height: Int(drawableSize.height), format: .r16Float, usage: blurred)
		makePasses()
		needsClear = true
		smokeIsStale = true
	}

	/// Encodes all the work of one frame. `finalPass` is asked for last, because a view should hold its drawable for as short as possible. When it returns `nil`, the frame is made but not shown.
	func encodeFrame(into commandBuffer: MTLCommandBuffer, simulation: FireworksSimulation, dt: Float, elapsed: Float, finalPass: () -> MTLRenderPassDescriptor?) {
		guard
			let sceneTexture,
			let smokeTexture,
			let scenePassClear,
			let scenePassLoad,
			downTextures.count == 4,
			upTextures.count == 3
		else {
			return
		}

		// 1. Move the particles. The GPU does all of them.
		particles.encodeUpdate(into: commandBuffer, simulation: simulation, dt: dt)

		// 2. Fade the last frame, and add the particles of this frame.
		if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: needsClear == true ? scenePassClear : scenePassLoad) {
			var persistence = pow(0.5, dt / Self.trailHalfLife)
			encoder.setRenderPipelineState(fadePipeline)
			encoder.setFragmentBytes(&persistence, length: MemoryLayout<Float>.size, index: 0)
			encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)

			var sceneUniforms = SceneUniforms(viewUnits: viewUnits)
			encoder.setRenderPipelineState(particlePipeline)
			encoder.setVertexBytes(&sceneUniforms, length: MemoryLayout<SceneUniforms>.stride, index: 1)
			particles.encodeDraw(into: encoder)
			encoder.endEncoding()
		}
		needsClear = false

		// 3. Bloom: blur down step by step, then blur back up and add every level to the level above it. The smoke is made here too, because both are compute work.
		if let encoder = commandBuffer.makeComputeCommandEncoder(dispatchType: .serial) {
			encoder.setComputePipelineState(bloomDownPipeline)
			for pass in downPasses {
				encode(pass, with: encoder)
			}

			encoder.setComputePipelineState(bloomUpPipeline)
			for var pass in upPasses {
				encoder.setBytes(&pass.weight, length: MemoryLayout<Float>.size, index: 0)
				encode(pass, with: encoder)
			}

			if simulation.smoke > 0 {
				if smokeIsStale == true || framesUntilSmoke <= 0 {
					var uniforms = SmokeUniforms(viewUnits: viewUnits, wind: Self.wind, time: elapsed)
					encoder.setComputePipelineState(smokePipeline)
					encoder.setBytes(&uniforms, length: MemoryLayout<SmokeUniforms>.stride, index: 0)
					encoder.setTexture(smokeTexture, index: 0)
					encoder.dispatchThreadgroups(smokeGroups, threadsPerThreadgroup: Self.threadsPerGroup)
					smokeIsStale = false
					framesUntilSmoke = Self.smokeInterval
				}
				framesUntilSmoke -= 1
			} else {
				// Nothing shows the smoke now, so it is not made. It is made again when smoke comes back.
				smokeIsStale = true
			}
			encoder.endEncoding()
		}

		// 4. Composite the sky, the smoke, the fireworks and the tone mapping.
		if
			let finalPass = finalPass(),
			let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: finalPass)
		{
			let flashCount = simulation.writeFlashes(positions: &flashPositions, colors: &flashColors)
			var compositeUniforms = CompositeUniforms(
				viewUnits: viewUnits,
				viewPixels: viewPixels,
				time: elapsed,
				bloomStrength: 0.42,
				smoke: simulation.smoke,
				exposure: 1.15,
				flashCount: Float(flashCount)
			)

			encoder.setRenderPipelineState(compositePipeline)
			encoder.setFragmentBytes(&compositeUniforms, length: MemoryLayout<CompositeUniforms>.stride, index: 0)
			encoder.setFragmentBytes(flashPositions, length: MemoryLayout<SIMD4<Float>>.stride * flashPositions.count, index: 1)
			encoder.setFragmentBytes(flashColors, length: MemoryLayout<SIMD4<Float>>.stride * flashColors.count, index: 2)
			encoder.setFragmentTexture(sceneTexture, index: 0)
			// The fully accumulated bloom.
			encoder.setFragmentTexture(upTextures[2], index: 1)
			// A wide and soft light for the smoke.
			encoder.setFragmentTexture(upTextures[0], index: 2)
			encoder.setFragmentTexture(smokeTexture, index: 3)
			encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
			encoder.endEncoding()
		}
	}

	// MARK: - Privates

	/// Matches `CompositeUniforms` in `FireworksShaders`.
	private struct CompositeUniforms {
		var viewUnits: SIMD2<Float>
		var viewPixels: SIMD2<Float>
		var time: Float
		var bloomStrength: Float
		var smoke: Float
		var exposure: Float
		var flashCount: Float
		var pad0: Float = 0
	}

	/// Matches `SceneUniforms` in `FireworksShaders`.
	private struct SceneUniforms {
		var viewUnits: SIMD2<Float>
		var pad = SIMD2<Float>.zero
	}

	/// Matches `SmokeUniforms` in `FireworksShaders`.
	private struct SmokeUniforms {
		var viewUnits: SIMD2<Float>
		var wind: SIMD2<Float>
		var time: Float
		var pad0: Float = 0
		var pad1: Float = 0
		var pad2: Float = 0
	}

	/// A step of the bloom: a kernel that reads some textures and writes one.
	private struct ComputePass {
		let inputs: [MTLTexture]
		let output: MTLTexture
		var weight: Float
		let groups: MTLSize
	}

	private static let hdr = FireworksGPU.hdr
	private static let threadsPerGroup = FireworksGPU.threadsPerGroup

	/// The seconds that a streak needs to fade to half.
	private static let trailHalfLife: Float = 0.085
	private static let bloomLevelWeights: [Float] = [0.85, 0.95, 1.0, 1.0]

	/// The drift of the smoke, in noise cells per second.
	private static let wind = SIMD2<Float>(0.006, 0.0015)
	/// The smoke is made again after this many frames. In that time it drifts by less than a thousandth of a noise cell per frame, so it cannot be seen.
	private static let smokeInterval = 4

	private let device: MTLDevice
	private let particlePipeline: MTLRenderPipelineState
	private let fadePipeline: MTLRenderPipelineState
	private let compositePipeline: MTLRenderPipelineState
	private let bloomDownPipeline: MTLComputePipelineState
	private let bloomUpPipeline: MTLComputePipelineState
	private let smokePipeline: MTLComputePipelineState
	private let particles: FireworksParticleSystem

	private var sceneTexture: MTLTexture?
	private var downTextures = [MTLTexture]()
	private var upTextures = [MTLTexture]()
	private var smokeTexture: MTLTexture?
	private var viewPixels = SIMD2<Float>(1, 2)
	private var needsClear = true

	// The passes only change when the size of the view does, so they are made once and then reused.
	private var scenePassClear: MTLRenderPassDescriptor?
	private var scenePassLoad: MTLRenderPassDescriptor?
	private var downPasses = [ComputePass]()
	private var upPasses = [ComputePass]()
	private var smokeGroups = MTLSize(width: 1, height: 1, depth: 1)

	private var smokeIsStale = true
	private var framesUntilSmoke = 0
	private var flashPositions = [SIMD4<Float>](repeating: .zero, count: FireworksSimulation.maxFlashes)
	private var flashColors = [SIMD4<Float>](repeating: .zero, count: FireworksSimulation.maxFlashes)

	private func encode(_ pass: ComputePass, with encoder: MTLComputeCommandEncoder) {
		for (index, texture) in pass.inputs.enumerated() {
			encoder.setTexture(texture, index: index)
		}
		encoder.setTexture(pass.output, index: pass.inputs.count)
		encoder.dispatchThreadgroups(pass.groups, threadsPerThreadgroup: Self.threadsPerGroup)
	}

	private static func groups(for texture: MTLTexture) -> MTLSize {
		return MTLSize(width: (texture.width + threadsPerGroup.width - 1) / threadsPerGroup.width, height: (texture.height + threadsPerGroup.height - 1) / threadsPerGroup.height, depth: 1)
	}

	private func makePasses() {
		guard
			let sceneTexture,
			let smokeTexture,
			downTextures.count == 4,
			upTextures.count == 3
		else {
			scenePassClear = nil
			scenePassLoad = nil
			downPasses = []
			upPasses = []
			return
		}

		func makeScenePass(loadAction: MTLLoadAction) -> MTLRenderPassDescriptor {
			let pass = MTLRenderPassDescriptor()
			pass.colorAttachments[0].texture = sceneTexture
			pass.colorAttachments[0].loadAction = loadAction
			pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
			pass.colorAttachments[0].storeAction = .store
			return pass
		}
		scenePassClear = makeScenePass(loadAction: .clear)
		scenePassLoad = makeScenePass(loadAction: .load)

		// Down: the scene into the first level, and every level into the next one.
		downPasses = downTextures.indices.map { index in
			let source = index == 0 ? sceneTexture : downTextures[index - 1]
			return ComputePass(inputs: [source], output: downTextures[index], weight: 1, groups: Self.groups(for: downTextures[index]))
		}

		// Up: from the smallest level, blur it up and add it to the level above. Every step adds to the level that was made on the way down, and makes a new texture, so that no texture is read and written at the same time.
		// upTextures[0] is level 2 (1/8), upTextures[1] is level 1 (1/4), and upTextures[2] is level 0 (1/2), the fully accumulated bloom.
		upPasses = (0..<3).map { step in
			let level = 2 - step
			let source = step == 0 ? downTextures[3] : upTextures[step - 1]
			return ComputePass(inputs: [source, downTextures[level]], output: upTextures[step], weight: Self.bloomLevelWeights[level + 1], groups: Self.groups(for: upTextures[step]))
		}

		smokeGroups = Self.groups(for: smokeTexture)
	}

	private func makeTexture(width: Int, height: Int, format: MTLPixelFormat, usage: MTLTextureUsage) -> MTLTexture? {
		let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: max(width, 1), height: max(height, 1), mipmapped: false)
		descriptor.usage = usage
		descriptor.storageMode = .private
		return device.makeTexture(descriptor: descriptor)
	}
}
