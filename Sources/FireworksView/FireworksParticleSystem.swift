//
//  FireworksParticleSystem.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import Metal
import simd

/// Keeps the particles of the fireworks on the GPU, so the CPU does no work for each particle.
///
/// The particles live in two lists. In every frame a compute pass moves the particles of the last list into the other one, it adds the particles that the CPU spawned, and it makes the instance that draws each particle. The number of particles never comes back to the CPU: the draw and the next frame's compute pass are indirect, and take their size from the GPU.
final class FireworksParticleSystem {
	/// Fails when there are no frames in flight, or when the device cannot make the buffers.
	init?(gpu: FireworksGPU, framesInFlight: Int) {
		precondition(MemoryLayout<FireworksSimulation.Particle>.stride == 112)
		precondition(MemoryLayout<FireworksSimulation.ParticleInstance>.stride == 48)
		precondition(MemoryLayout<Uniforms>.stride == 48)

		guard framesInFlight > 0 else { return nil }

		let device = gpu.device
		let update = gpu.particleUpdatePipeline
		let spawn = gpu.particleSpawnPipeline
		let finish = gpu.particleFinishPipeline

		let particleLength = Self.capacity * MemoryLayout<FireworksSimulation.Particle>.stride
		let instanceLength = Self.capacity * MemoryLayout<FireworksSimulation.ParticleInstance>.stride
		let writeOnly: MTLResourceOptions = [.storageModeShared, .cpuCacheModeWriteCombined]

		guard
			let firstList = device.makeBuffer(length: particleLength, options: .storageModePrivate),
			let secondList = device.makeBuffer(length: particleLength, options: .storageModePrivate),
			let instances = device.makeBuffer(length: instanceLength, options: .storageModePrivate),
			let counts = device.makeBuffer(length: 2 * MemoryLayout<UInt32>.stride, options: .storageModeShared),
			let drawArguments = device.makeBuffer(length: 4 * MemoryLayout<UInt32>.stride, options: .storageModeShared),
			let dispatchArguments = device.makeBuffer(length: 4 * MemoryLayout<UInt32>.stride, options: .storageModeShared)
		else {
			return nil
		}

		var spawns = [MTLBuffer]()
		var shells = [MTLBuffer]()
		for _ in 0..<framesInFlight {
			guard
				let spawnBuffer = device.makeBuffer(length: Self.spawnCapacity * MemoryLayout<FireworksSimulation.Particle>.stride, options: writeOnly),
				let shellBuffer = device.makeBuffer(length: Self.shellCapacity * MemoryLayout<FireworksSimulation.ParticleInstance>.stride, options: writeOnly)
			else {
				return nil
			}
			spawns.append(spawnBuffer)
			shells.append(shellBuffer)
		}

		// The GPU only reads these before it ever writes them, so they must start empty.
		for buffer in [counts, drawArguments, dispatchArguments] {
			memset(buffer.contents(), 0, buffer.length)
		}

		let width = max(1, min(128, update.maxTotalThreadsPerThreadgroup) / update.threadExecutionWidth * update.threadExecutionWidth)

		updatePipeline = update
		spawnPipeline = spawn
		finishPipeline = finish
		updateThreadgroupSize = min(width, update.maxTotalThreadsPerThreadgroup)
		spawnThreadgroupSize = max(1, min(64, spawn.maxTotalThreadsPerThreadgroup))
		lists = [firstList, secondList]
		instanceBuffer = instances
		countsBuffer = counts
		drawArgumentsBuffer = drawArguments
		dispatchArgumentsBuffer = dispatchArguments
		spawnBuffers = spawns
		shellBuffers = shells
	}

	/// Moves the particles by one frame on the GPU. This takes the particles that the simulation spawned, and the shells that it has in the air.
	func encodeUpdate(into commandBuffer: MTLCommandBuffer, simulation: FireworksSimulation, dt: Float) {
		slot = (slot + 1) % spawnBuffers.count

		let spawnCount = simulation.writeSpawns(into: spawnBuffers[slot].contents().bindMemory(to: FireworksSimulation.Particle.self, capacity: Self.spawnCapacity), capacity: Self.spawnCapacity)
		shellCount = simulation.writeShellInstances(into: shellBuffers[slot].contents().bindMemory(to: FireworksSimulation.ParticleInstance.self, capacity: Self.shellCapacity), capacity: Self.shellCapacity)

		encodeUpdate(into: commandBuffer, dt: dt, environment: simulation.particleEnvironment, seed: simulation.makeSeed(), spawnCount: spawnCount)
	}

	/// Draws the shells and the particles, with the particle pipeline that the encoder already has.
	func encodeDraw(into encoder: MTLRenderCommandEncoder) {
		if shellCount > 0 {
			encoder.setVertexBuffer(shellBuffers[slot], offset: 0, index: 0)
			encoder.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: shellCount)
		}

		// The compute pass wrote what to draw, and how much of it.
		encoder.useResource(drawArgumentsBuffer, usage: .read, stages: .vertex)
		encoder.setVertexBuffer(instanceBuffer, offset: 0, index: 0)
		encoder.drawPrimitives(type: .triangleStrip, indirectBuffer: drawArgumentsBuffer, indirectBufferOffset: 0)
	}

	// MARK: - Privates

	private static let capacity = FireworksSimulation.maxParticles
	private static let spawnCapacity = FireworksSimulation.maxSpawnsPerFrame
	private static let shellCapacity = 64

	/// Matches `SimulationUniforms` in `FireworksShaders`.
	private struct Uniforms {
		var dt: Float
		var gravity: Float
		var burstScale: Float
		var floorY: Float
		var minimumX: Float
		var maximumX: Float
		var seed: UInt32
		var capacity: UInt32
		var readIndex: UInt32
		var writeIndex: UInt32
		var spawnCount: UInt32
		var threadgroupSize: UInt32
	}

	/// Moves the particles and adds the first `spawnCount` particles of the spawn buffer of the current slot.
	private func encodeUpdate(into commandBuffer: MTLCommandBuffer, dt: Float, environment: FireworksSimulation.ParticleEnvironment, seed: UInt32, spawnCount: Int) {
		guard let encoder = commandBuffer.makeComputeCommandEncoder(dispatchType: .serial) else { return }

		var uniforms = Uniforms(
			dt: dt,
			gravity: environment.gravity,
			burstScale: environment.burstScale,
			floorY: environment.floorY,
			minimumX: environment.minimumX,
			maximumX: environment.maximumX,
			seed: seed,
			capacity: UInt32(Self.capacity),
			readIndex: UInt32(readIndex),
			writeIndex: UInt32(1 - readIndex),
			spawnCount: UInt32(spawnCount),
			threadgroupSize: UInt32(updateThreadgroupSize)
		)

		encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 0)
		encoder.setBuffer(lists[readIndex], offset: 0, index: 1)
		encoder.setBuffer(lists[1 - readIndex], offset: 0, index: 2)
		encoder.setBuffer(instanceBuffer, offset: 0, index: 3)
		encoder.setBuffer(countsBuffer, offset: 0, index: 4)
		encoder.setBuffer(drawArgumentsBuffer, offset: 0, index: 5)
		encoder.setBuffer(dispatchArgumentsBuffer, offset: 0, index: 6)

		// 1. Move the particles of the last frame. The GPU decides how many threads this needs.
		encoder.setComputePipelineState(updatePipeline)
		encoder.dispatchThreadgroups(indirectBuffer: dispatchArgumentsBuffer, indirectBufferOffset: 0, threadsPerThreadgroup: MTLSize(width: updateThreadgroupSize, height: 1, depth: 1))

		// 2. Add the new particles.
		if spawnCount > 0 {
			encoder.setComputePipelineState(spawnPipeline)
			encoder.setBuffer(spawnBuffers[slot], offset: 0, index: 1)
			let groups = (spawnCount + spawnThreadgroupSize - 1) / spawnThreadgroupSize
			encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: spawnThreadgroupSize, height: 1, depth: 1))
		}

		// 3. Close the list, and prepare the draw and the next update.
		encoder.setComputePipelineState(finishPipeline)
		encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
		encoder.endEncoding()

		readIndex = 1 - readIndex
	}

	/// The two lists of particles: one that the next update reads from, and one that it writes to. They swap every frame.
	private let lists: [MTLBuffer]
	/// What to draw for every particle of the list that was written last, in the same order.
	private let instanceBuffer: MTLBuffer
	/// The number of particles in each of the two lists.
	private let countsBuffer: MTLBuffer
	private let drawArgumentsBuffer: MTLBuffer
	private let dispatchArgumentsBuffer: MTLBuffer
	private let spawnBuffers: [MTLBuffer]
	private let shellBuffers: [MTLBuffer]

	/// The index of the list that the next update reads from.
	private var readIndex = 0

	/// The spawn buffer and the shell buffer that this frame writes. They rotate, because the GPU may still read the ones of the last frames.
	private var slot = 0

	private let updatePipeline: MTLComputePipelineState
	private let spawnPipeline: MTLComputePipelineState
	private let finishPipeline: MTLComputePipelineState
	private let updateThreadgroupSize: Int
	private let spawnThreadgroupSize: Int
	private var shellCount = 0
}
