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

/// Draws the fireworks of a `FireworksSimulation` into an `MTKView`. It keeps the time and the show, and hands the frames to a `FireworksPipeline`, where the GPU does the work.
final class FireworksRenderer: NSObject, MTKViewDelegate {
	/// Fails when the device cannot make a command queue or the buffers.
	init?(view: MTKView, gpu: FireworksGPU, colors: [SIMD3<Float>], allTypesEquallyLikely: Bool) {
		guard
			let queue = gpu.device.makeCommandQueue(),
			let pipeline = FireworksPipeline(gpu: gpu, framesInFlight: Self.framesInFlight)
		else {
			return nil
		}

		self.queue = queue
		self.pipeline = pipeline
		self.simulation = FireworksSimulation(colors: colors, allTypesEquallyLikely: allTypesEquallyLikely)

		super.init()

		view.device = gpu.device
		view.colorPixelFormat = FireworksGPU.drawablePixelFormat
		view.framebufferOnly = true
		view.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
		view.delegate = self
		mtkView(view, drawableSizeWillChange: view.drawableSize)
	}

	/// Launches a shell that bursts near a point, in the coordinates of the view. Returns whether the shell was launched.
	@discardableResult
	func launchShell(at point: CGPoint, in view: UIView) -> Bool {
		let side = Float(min(view.bounds.width, view.bounds.height))
		guard side > 0 else { return false }

		return simulation.launchShell(towardsX: Float(point.x) / side, y: Float(view.bounds.height - point.y) / side)
	}

	// MARK: MTKViewDelegate

	func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
		guard
			size.width > 1,
			size.height > 1
		else {
			return
		}

		pipeline.resize(drawableSize: size)
		simulation.configure(viewUnits: pipeline.viewUnits)
	}

	func draw(in view: MTKView) {
		guard pipeline.isReady else { return }

		inFlight.wait()
		guard let commandBuffer = queue.makeCommandBuffer() else {
			inFlight.signal()
			return
		}
		commandBuffer.addCompletedHandler { [inFlight] _ in inFlight.signal() }

		let now = CACurrentMediaTime()
		var dt = lastTime == 0 ? 1.0 / 60.0 : Float(now - lastTime)
		lastTime = now
		dt = min(max(dt, 1.0 / 240.0), 1.0 / 20.0)
		elapsed += dt

		// The CPU only runs the director, the shells and the flashes. The GPU does everything else.
		simulation.update(dt: dt)

		var drawable: CAMetalDrawable?
		pipeline.encodeFrame(into: commandBuffer, simulation: simulation, dt: dt, elapsed: elapsed) {
			drawable = view.currentDrawable
			return drawable == nil ? nil : view.currentRenderPassDescriptor
		}

		if let drawable {
			commandBuffer.present(drawable)
		}
		commandBuffer.commit()
	}

	// MARK: - Privates

	private static let framesInFlight = 3

	private let queue: MTLCommandQueue
	private let pipeline: FireworksPipeline
	private let inFlight = DispatchSemaphore(value: FireworksRenderer.framesInFlight)
	private let simulation: FireworksSimulation

	private var lastTime: CFTimeInterval = 0
	private var elapsed: Float = 0
}
