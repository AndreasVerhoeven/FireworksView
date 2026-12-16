//
//  FireworksSimulation.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import Foundation
import simd

/// Plays an endless fireworks show: it launches a shell every now and then, moves the shells, and makes the particles of their bursts.
///
/// Only the shells, the flashes and the birth of the particles are simulated here. The particles themselves live on the GPU (see `FireworksParticleSystem`), which moves them every frame, and which spawns the sparks that they shed, the stars that they split into and the pops that they die with.
final class FireworksSimulation {
	/// Matches `ParticleInstance` in `FireworksShaders`.
	struct ParticleInstance {
		var p0: SIMD2<Float>
		var p1: SIMD2<Float>
		var color: SIMD4<Float>
		var radius: Float
		var halo: Float
		var pad = SIMD2<Float>.zero
	}

	static let maxParticles = 48_000
	static let maxFlashes = 12
	/// The most particles that the CPU can spawn in one frame. A burst has at most a few hundred.
	static let maxSpawnsPerFrame = 4096

	/// The amount of smoke in the air, from 0 to 1.
	private(set) var smoke: Float = 0

	/// What the GPU needs to know about the world to move the particles.
	var particleEnvironment: ParticleEnvironment {
		return ParticleEnvironment(
			gravity: starGravity * burstScale,
			burstScale: burstScale,
			floorY: horizon - 0.02,
			minimumX: -0.7,
			maximumX: viewUnits.x + 0.7
		)
	}

	/// - Parameter viewUnits: The size of the view, where 1 unit is the shorter side of the view.
	func configure(viewUnits: SIMD2<Float>) {
		self.viewUnits = viewUnits
		let radius = min(Self.referenceBurstRadius, 0.30 * (viewUnits.y - horizon))
		burstScale = radius / Self.referenceBurstRadius
	}

	func update(dt: Float) {
		updateDirector(dt: dt)
		updateShells(dt: dt)
		updateFlashes(dt: dt)
		smoke = max(0, smoke - dt * 0.010)
	}

	/// A random number to seed the random numbers of the GPU for a frame.
	func makeSeed() -> UInt32 {
		return rng.uint32()
	}

	/// Launches a shell of a random type that bursts near a point, in world units. The point moves into the area where bursts look good. Returns whether the shell was launched, which it is not while many shells are in the air.
	@discardableResult
	func launchShell(towardsX x: Float, y: Float) -> Bool {
		guard shells.count < Self.maximumShellsForTaps else { return false }

		let radius = Self.referenceBurstRadius * burstScale
		let targetX = min(max(x, 0.05 * viewUnits.x), 0.95 * viewUnits.x)
		let targetY = min(max(y, horizon + 0.25 * (viewUnits.y - horizon)), viewUnits.y - radius * 0.5)
		let type = BurstType.random(using: &rng, allEquallyLikely: allTypesEquallyLikely)
		launch(targetX: targetX, targetY: targetY, type: type, colors: colors(for: type))
		return true
	}

	/// Fills `out` with one instance for every shell in the air, and returns the number of instances. The particles are drawn by the GPU.
	func writeShellInstances(into out: UnsafeMutablePointer<ParticleInstance>, capacity: Int) -> Int {
		let count = min(shells.count, capacity)
		for index in 0..<count {
			let shell = shells[index]
			out[index] = ParticleInstance(p0: shell.prev, p1: shell.pos, color: SIMD4(SIMD3<Float>(1.0, 0.82, 0.55) * 3.6, 1), radius: 0.0042, halo: 0.8)
		}
		return count
	}

	/// Moves the particles that were born since the last call into `out`, and returns how many. The GPU takes them from there.
	func writeSpawns(into out: UnsafeMutablePointer<Particle>, capacity: Int) -> Int {
		let count = min(pending.count, capacity)
		if count > 0 {
			pending.withUnsafeBufferPointer { out.update(from: $0.baseAddress!, count: count) }
		}
		pending.removeAll(keepingCapacity: true)
		return count
	}

	/// Fills the arrays with the flashes that light the sky, and returns the number of flashes.
	func writeFlashes(positions: inout [SIMD4<Float>], colors: inout [SIMD4<Float>]) -> Int {
		let count = min(flashes.count, Self.maxFlashes)
		for index in 0..<count {
			let flash = flashes[index]
			positions[index] = SIMD4(flash.pos.x, flash.pos.y, flash.radius, 0)
			colors[index] = SIMD4(flash.color, 0)
		}
		return count
	}

	/// - Parameter colors: The colors of the stars, in linear HDR values, in the order of a rainbow. Most shells show all of them from left to right, and now and then a shell is white or gold. The show uses the colors of `Pyro` when there are none.
	/// - Parameter allTypesEquallyLikely: Whether every type of shell is as likely as every other one. Otherwise the round types come more often than the special ones.
	init(colors: [SIMD3<Float>] = [], allTypesEquallyLikely: Bool = false) {
		customColors = colors
		self.allTypesEquallyLikely = allTypesEquallyLikely
		pending.reserveCapacity(1024)
	}

	// MARK: - Privates

	private static let referenceBurstRadius: Float = 0.40

	/// The seconds between two shells of the show. A burst stays for about two to four seconds, so this keeps two or three bursts in the sky, and never an empty sky.
	private static let minimumLaunchInterval: Float = 1.5
	private static let maximumLaunchInterval: Float = 2.5
	/// The show waits with its next shell while this many shells are in the air.
	private static let maximumShellsForShow = 2
	/// A tap waits while this many shells are in the air.
	private static let maximumShellsForTaps = 6
	/// With custom colors, the chance that a shell is white or gold, and not a rainbow.
	private static let whiteOrGoldShellChance: Float = 0.12

	/// The colors that were given to the show, in linear HDR values. The show uses the colors of `Pyro` when there are none.
	private let customColors: [SIMD3<Float>]
	private let allTypesEquallyLikely: Bool

	/// The particles that were born since the last frame. The GPU takes them in `writeSpawns`.
	private var pending = [Particle]()
	private var shells = [Shell]()
	private var flashes = [Flash]()
	private var viewUnits = SIMD2<Float>(1, 2)
	private var rng = FastRNG()
	private var clock: Float = 0
	private var nextLaunchTime: Float = 0.4
	private var lastLaunchXFraction: Float = 0.5

	/// Makes the bursts smaller on a view that is not tall.
	private var burstScale: Float = 1

	private var hasCustomColors: Bool {
		return customColors.isEmpty == false
	}

	/// The height that the shells start from, and that the sparks die below.
	private let horizon: Float = -0.03
	private let starGravity: Float = 0.22
	private let shellGravity: Float = 0.85

	private func updateFlashes(dt: Float) {
		for index in flashes.indices {
			flashes[index].color *= exp(-flashes[index].decay * dt)
		}
		flashes.removeAll { max($0.color.x, $0.color.y, $0.color.z) < 0.004 }
	}

	private func updateShells(dt: Float) {
		var index = 0
		while index < shells.count {
			var shell = shells[index]
			shell.vel.y -= shellGravity * dt
			shell.prev = shell.pos
			shell.pos += shell.vel * dt

			// A shower of sparks trails the rising shell.
			shell.tailAccumulator += dt * 130
			while shell.tailAccumulator >= 1 {
				shell.tailAccumulator -= 1
				let position = shell.prev + (shell.pos - shell.prev) * rng.float()
				let velocity = -shell.vel * 0.05 + rng.unitDisc() * 0.07
				addParticle(Particle(
					kind: .spark,
					pos: position,
					vel: velocity,
					color: SIMD3(1.0, 0.52, 0.16) * 1.7,
					life: rng.range(0.28, 0.62),
					drag: 1.4,
					size: 0.0019,
					gravity: 0.8,
					twinkle: 0.6,
					rate: rng.range(60, 120),
					phase: rng.range(0, 6.28)
				))
			}

			if shell.vel.y <= shell.burstVy {
				burst(at: shell.pos, type: shell.type, colors: shell.colors, inherit: shell.vel * 0.15)
				shells.remove(at: index)
				continue
			}
			shells[index] = shell
			index += 1
		}
	}

	@inline(__always)
	private func addParticle(_ particle: Particle) {
		if pending.count < Self.maxSpawnsPerFrame { pending.append(particle) }
	}

	private func addFlash(at position: SIMD2<Float>, color: SIMD3<Float>, radius: Float, decay: Float) {
		if flashes.count >= Self.maxFlashes { flashes.removeFirst() }
		flashes.append(Flash(pos: position, color: color, radius: radius, decay: decay))
	}

	private func launch(targetX: Float, targetY: Float, type: BurstType, colors: ShellColors) {
		let startX = min(max(targetX + rng.range(-0.10, 0.10), 0.03), viewUnits.x - 0.03)
		let startY = horizon + 0.004
		let height = max(0.25, targetY - startY)
		// The shell bursts when its upward speed falls to 12% of the launch speed.
		let launchSpeed = sqrt(2 * shellGravity * height / (1 - 0.12 * 0.12))
		let burstSpeed = 0.12 * launchSpeed
		let flightTime = (launchSpeed - burstSpeed) / shellGravity

		let position = SIMD2<Float>(startX, startY)
		shells.append(Shell(pos: position, prev: position, vel: SIMD2((targetX - startX) / flightTime, launchSpeed), burstVy: burstSpeed, type: type, colors: colors))

		// The lift charge makes a puff of sparks and a warm flash at the mortar.
		addFlash(at: position, color: SIMD3(1.0, 0.55, 0.2) * 0.35, radius: 0.5, decay: 5)
		addParticle(.flash(at: position, color: SIMD3(1.0, 0.7, 0.4) * 3, life: 0.14, size: 0.03))
		for _ in 0..<16 {
			let angle = rng.range(-0.55, 0.55)
			let speed = rng.range(0.15, 0.55)
			addParticle(Particle(
				kind: .spark,
				pos: position,
				vel: SIMD2(sin(angle) * speed, cos(angle) * speed * 0.8),
				color: SIMD3(1.0, 0.55, 0.18) * 2.0,
				life: rng.range(0.25, 0.6),
				drag: 2.0,
				size: 0.0024,
				twinkle: 0.5,
				rate: 80,
				phase: rng.range(0, 6.28)
			))
		}
		smoke = min(1, smoke + 0.015)
	}

	private func colors(for type: BurstType) -> ShellColors {
		switch type {
			case .willow:
				if hasCustomColors == false && rng.chance(0.35) == true { return ShellColors(a: Pyro.gold, b: Pyro.gold) }
				if hasCustomColors == false && rng.chance(0.4) == true { return ShellColors(a: Pyro.silver, b: Pyro.white) }
				return randomColors()

			case .palm:
				return (hasCustomColors == false && rng.chance(0.3) == true) ? ShellColors(a: Pyro.gold, b: Pyro.orange) : randomColors()

			case .glitter:
				if hasCustomColors == false && rng.chance(0.5) == true { return ShellColors(a: Pyro.silver, b: Pyro.white) }
				if hasCustomColors == false && rng.chance(0.4) == true { return ShellColors(a: Pyro.gold, b: Pyro.yellow) }
				return randomColors()

			case .crackle:
				if hasCustomColors == false && rng.chance(0.4) == true { return ShellColors(a: Pyro.white, b: Pyro.silver) }
				if hasCustomColors == false && rng.chance(0.33) == true { return ShellColors(a: Pyro.gold, b: Pyro.white) }
				return randomColors()

			case .peony,
					.chrysanthemum,
					.ring,
					.crossette,
					.doubleShell:
				return randomColors()
		}
	}

	/// A pair from the curated pairs of the classic colors. With custom colors it is a shell with all of them, like a rainbow, and now and then a white or gold shell.
	private func randomColors() -> ShellColors {
		guard customColors.isEmpty == false else {
			let pair = Pyro.pairs[Int(rng.float() * Float(Pyro.pairs.count)) % Pyro.pairs.count]
			return ShellColors(a: pair.0, b: pair.1)
		}

		guard rng.chance(Self.whiteOrGoldShellChance) == true else {
			return ShellColors(a: SIMD3(repeating: 1), b: SIMD3(repeating: 1), stripes: customColors)
		}

		switch Int(rng.float() * 3) {
			case 0:
				return ShellColors(a: Pyro.gold, b: Pyro.gold)

			case 1:
				return ShellColors(a: Pyro.white, b: Pyro.silver)

			default:
				return ShellColors(a: Pyro.gold, b: Pyro.white)
		}
	}

	private func burst(at center: SIMD2<Float>, type: BurstType, colors: ShellColors, inherit: SIMD2<Float>) {
		let scale = burstScale
		let starSize = 0.0031 * (0.75 + 0.25 * scale)
		smoke = min(1, smoke + 0.06)

		addFlash(at: center, color: colors.a * 0.30, radius: 0.9 * (0.5 + 0.5 * scale), decay: 2.6)
		addParticle(.flash(at: center, color: (colors.a * 0.5 + SIMD3(repeating: 1.0)) * 1.5, life: 0.26, size: 0.05 * scale))

		func star(
			_ velocity: SIMD2<Float>,
			color: SIMD3<Float>,
			life: Float,
			drag: Float,
			size: Float? = nil,
			gravity: Float = 1,
			flags: ParticleFlags = [],
			shed: Float = 0,
			shedLife: Float = 0.6,
			twinkle: Float = 0.2,
			rate: Float? = nil,
			splitAt: Float = -1,
			splitColor: SIMD3<Float> = .zero
		) {
			var starColor = color
			if colors.stripes.isEmpty == false {
				// The stripes lie as wide as the shell reaches, so a star ends up in the stripe above it.
				let position = min(max(velocity.x / (0.88 * scale) * 0.5 + 0.5, 0), 1)
				let stripe = min(Int(position * Float(colors.stripes.count)), colors.stripes.count - 1)
				starColor = colors.stripes[stripe] * max(color.x, color.y, color.z)
			}

			addParticle(Particle(
				kind: .star,
				pos: center,
				vel: velocity + inherit,
				color: starColor,
				life: life,
				drag: drag,
				size: size ?? starSize,
				gravity: gravity,
				flags: flags,
				shed: shed,
				shedLife: shedLife,
				twinkle: twinkle,
				rate: rate ?? rng.range(25, 70),
				phase: rng.range(0, 6.28),
				splitAt: splitAt,
				splitColor: (splitAt >= 0 && colors.stripes.isEmpty == false ? starColor : splitColor)
			))
		}

		// A spherical shell seen head-on: the stars share a speed, so their 2-D projection bunches up toward the rim. That gives real peonies their round edge.
		func sphereShell(
			count: Int,
			speed: Float,
			color: SIMD3<Float>,
			life: Float,
			drag: Float,
			shed: Float = 0,
			shedLife: Float = 0.6,
			flags: ParticleFlags = [],
			twinkle: Float = 0.2,
			size: Float? = nil,
			gravity: Float = 1
		) {
			for _ in 0..<count {
				let direction = rng.sphere()
				let starSpeed = speed * (1 + 0.035 * rng.gauss())
				let depth = 0.7 + 0.3 * direction.z
				star(
					SIMD2(direction.x, direction.y) * starSpeed,
					color: color * depth,
					life: life * rng.range(0.88, 1.12),
					drag: drag,
					size: size,
					gravity: gravity,
					flags: flags,
					shed: shed,
					shedLife: shedLife,
					twinkle: twinkle
				)
			}
		}

		switch type {
			case .peony:
				sphereShell(count: Int(rng.range(180, 240)), speed: 0.88 * scale, color: colors.a, life: 2.1, drag: 2.2)
				if colors.b != colors.a {
					sphereShell(count: Int(rng.range(60, 90)), speed: 0.46 * scale, color: colors.b, life: 1.8, drag: 2.2)
				}

			case .doubleShell:
				sphereShell(count: Int(rng.range(150, 200)), speed: 0.90 * scale, color: colors.a, life: 2.2, drag: 2.2)
				sphereShell(count: Int(rng.range(90, 120)), speed: 0.50 * scale, color: colors.b, life: 1.9, drag: 2.2)

			case .chrysanthemum:
				sphereShell(count: Int(rng.range(130, 170)), speed: 0.86 * scale, color: colors.a, life: 2.5, drag: 2.0, shed: 26, shedLife: 0.75)
				if colors.b != colors.a {
					sphereShell(count: 36, speed: 0.40 * scale, color: colors.b, life: 1.8, drag: 2.0, shed: 18, shedLife: 0.5)
				}

			case .willow:
				sphereShell(count: Int(rng.range(110, 140)), speed: 0.64 * scale, color: colors.a, life: 3.8, drag: 1.5, shed: 30, shedLife: 0.95, flags: [.cooling], twinkle: 0.1, size: starSize * 1.15, gravity: 1.15)

			case .ring:
				let tilt = rng.range(0.25, 1.15)
				let rotation = rng.range(0, 2 * .pi)
				// The ring lies in the plane that is perpendicular to the normal.
				let normal = SIMD3<Float>(sin(tilt) * cos(rotation), sin(tilt) * sin(rotation), cos(tilt))
				let helper: SIMD3<Float> = abs(normal.z) < 0.9 ? SIMD3(0, 0, 1) : SIMD3(1, 0, 0)
				let axisU = simd_normalize(simd_cross(normal, helper))
				let axisW = simd_cross(normal, axisU)
				let count = Int(rng.range(64, 84))
				for index in 0..<count {
					let angle = Float(index) / Float(count) * 2 * .pi + rng.range(-0.02, 0.02)
					let direction = axisU * cos(angle) + axisW * sin(angle)
					star(SIMD2(direction.x, direction.y) * 0.84 * scale * (1 + 0.012 * rng.gauss()), color: colors.a * (0.75 + 0.25 * direction.z), life: 2.0 * rng.range(0.94, 1.06), drag: 2.2)
				}
				sphereShell(count: 34, speed: 0.34 * scale, color: colors.b, life: 1.5, drag: 2.2)

			case .palm:
				let arms = Int(rng.range(7, 10))
				let offset = rng.range(0, 6.28)
				for index in 0..<arms {
					let angle = offset + Float(index) / Float(arms) * 2 * .pi + rng.range(-0.12, 0.12)
					let speed = 0.70 * scale * rng.range(0.92, 1.08)
					star(SIMD2(cos(angle), sin(angle)) * speed, color: colors.a, life: 2.9, drag: 1.35, size: starSize * 1.9, gravity: 1.25, flags: [.cooling], shed: 85, shedLife: 1.1, twinkle: 0.1)
				}
				sphereShell(count: 30, speed: 0.28 * scale, color: colors.b, life: 1.2, drag: 2.2)

			case .crossette:
				let count = Int(rng.range(16, 22))
				let splitAge = rng.range(0.78, 0.95)
				for _ in 0..<count {
					let direction = rng.sphere()
					let speed = 0.80 * scale * (1 + 0.04 * rng.gauss())
					star(SIMD2(direction.x, direction.y) * speed, color: colors.a, life: splitAge + 0.5, drag: 2.0, size: starSize * 1.5, shed: 16, shedLife: 0.4, splitAt: splitAge, splitColor: rng.chance(0.5) == true ? colors.a : colors.b)
				}
				sphereShell(count: 40, speed: 0.30 * scale, color: colors.b, life: 1.2, drag: 2.2)

			case .glitter:
				let count = Int(rng.range(150, 190))
				for _ in 0..<count {
					let direction = rng.sphere()
					let speed = 0.82 * scale * (1 + 0.05 * rng.gauss())
					star(SIMD2(direction.x, direction.y) * speed, color: colors.a * (0.7 + 0.3 * direction.z), life: rng.range(2.6, 3.8), drag: 2.0, size: starSize * 1.1, gravity: 1.1, flags: [.strobe], twinkle: 0, rate: rng.range(6, 13))
				}

			case .crackle:
				let count = Int(rng.range(100, 130))
				for _ in 0..<count {
					let direction = rng.sphere()
					let speed = 0.84 * scale * (1 + 0.05 * rng.gauss())
					star(SIMD2(direction.x, direction.y) * speed, color: colors.a * (0.7 + 0.3 * direction.z), life: rng.range(1.1, 2.6), drag: 2.0, flags: [.crackle], shed: 14, shedLife: 0.5)
				}
		}
	}

	private func updateDirector(dt: Float) {
		clock += dt
		guard clock >= nextLaunchTime else { return }

		// Shells in the air, for example from taps, make the show wait a moment.
		guard shells.count < Self.maximumShellsForShow else {
			nextLaunchTime = clock + 0.25
			return
		}

		// A shell never bursts next to the one before it.
		var xFraction = rng.range(0.1, 0.9)
		if abs(xFraction - lastLaunchXFraction) < 0.25 {
			xFraction = (lastLaunchXFraction < 0.5 ? rng.range(lastLaunchXFraction + 0.25, 0.9) : rng.range(0.1, lastLaunchXFraction - 0.25))
		}
		lastLaunchXFraction = xFraction

		let bounds = targetBounds()
		let type = BurstType.random(using: &rng, allEquallyLikely: allTypesEquallyLikely)
		launch(
			targetX: bounds.xMin + (bounds.xMax - bounds.xMin) * xFraction,
			targetY: bounds.yMin + (bounds.yMax - bounds.yMin) * rng.range(0.05, 1.0),
			type: type,
			colors: colors(for: type)
		)
		nextLaunchTime = clock + rng.range(Self.minimumLaunchInterval, Self.maximumLaunchInterval)
	}

	private func targetBounds() -> TargetBounds {
		let radius = Self.referenceBurstRadius * burstScale
		let margin = min(radius * 0.75, viewUnits.x * 0.3)
		let yMin = horizon + 0.60 * (viewUnits.y - horizon)
		let yMax = max(yMin + 0.05, viewUnits.y - radius * 0.9)
		return TargetBounds(xMin: margin, xMax: viewUnits.x - margin, yMin: yMin, yMax: yMax)
	}
}

// MARK: -

private extension FireworksSimulation {
	/// A small and fast random number generator, because the simulation draws many numbers for every frame.
	struct FastRNG {
		init(seed: UInt64 = UInt64.random(in: 1...UInt64.max)) {
			state = seed
		}

		mutating func uint32() -> UInt32 {
			return UInt32(truncatingIfNeeded: next() >> 32)
		}

		/// Uniform from 0 up to, but not including, 1.
		mutating func float() -> Float {
			return Float(next() >> 40) * (1.0 / 16_777_216.0)
		}

		mutating func range(_ low: Float, _ high: Float) -> Float {
			return low + (high - low) * float()
		}

		mutating func chance(_ probability: Float) -> Bool {
			return float() < probability
		}

		/// Approximately normal, with a mean of 0 and a standard deviation of about 1.
		mutating func gauss() -> Float {
			return (float() + float() + float() + float() - 2.0) * 1.7320508
		}

		mutating func unitDisc() -> SIMD2<Float> {
			let angle = float() * 2 * .pi
			let radius = sqrt(float())
			return SIMD2(cos(angle) * radius, sin(angle) * radius)
		}

		/// A uniform point on the unit sphere.
		mutating func sphere() -> SIMD3<Float> {
			let z = range(-1, 1)
			let angle = float() * 2 * .pi
			let radius = sqrt(max(0, 1 - z * z))
			return SIMD3(radius * cos(angle), radius * sin(angle), z)
		}

		private var state: UInt64

		private mutating func next() -> UInt64 {
			state ^= state << 13
			state ^= state >> 7
			state ^= state << 17
			return state
		}
	}

	/// The colors of pyrotechnic stars, in linear HDR values. They follow the chemistry of real stars.
	enum Pyro {
		static let red = SIMD3<Float>(1.00, 0.06, 0.03) * 2.8 // strontium
		static let orange = SIMD3<Float>(1.00, 0.36, 0.05) * 2.5 // calcium
		static let gold = SIMD3<Float>(1.00, 0.60, 0.15) * 2.5 // charcoal and iron
		static let yellow = SIMD3<Float>(1.00, 0.82, 0.22) * 2.3 // sodium
		static let green = SIMD3<Float>(0.10, 1.00, 0.18) * 2.4 // barium
		static let cyan = SIMD3<Float>(0.04, 0.82, 1.00) * 2.4
		// Copper blue looks dim to the eye, so it is brighter.
		static let blue = SIMD3<Float>(0.06, 0.24, 1.00) * 3.4
		static let purple = SIMD3<Float>(0.55, 0.10, 1.00) * 3.0 // strontium and copper
		static let pink = SIMD3<Float>(1.00, 0.16, 0.48) * 2.6
		static let white = SIMD3<Float>(1.00, 0.93, 0.85) * 2.6 // magnesium and aluminium
		static let silver = SIMD3<Float>(0.80, 0.90, 1.00) * 2.6

		static let pairs: [(SIMD3<Float>, SIMD3<Float>)] = [
			(red, red), (red, white), (red, pink), (blue, white), (blue, cyan),
			(green, gold), (green, white), (purple, pink), (pink, white), (orange, yellow),
			(cyan, white), (purple, blue), (white, white), (pink, purple), (green, cyan),
			(blue, pink), (gold, red), (cyan, pink),
		]
	}

	struct ShellColors {
		/// The main color.
		var a: SIMD3<Float>
		/// The color of the inner shell or the pistil.
		var b: SIMD3<Float>
		/// The colors from left to right, for a shell that shows all of them, like a rainbow. A star takes the color of its stripe and the brightness of its color, so a rainbow shell has white for `a` and `b`.
		var stripes = [SIMD3<Float>]()
	}

	enum BurstType: CaseIterable {
		/// A clean sphere of stars.
		case peony
		/// Stars that shed sparks, which makes streaky trails.
		case chrysanthemum
		/// Slow gold stars that droop in long glittering tails.
		case willow
		/// Stars on a tilted ring.
		case ring
		/// A few thick and heavy arms.
		case palm
		/// Stars that split into four.
		case crossette
		/// Strobing silver stars.
		case glitter
		/// A shell inside a shell.
		case doubleShell
		/// Stars that die with a pop.
		case crackle

		var weight: Float {
			switch self {
				case .peony,
						.chrysanthemum:
					return 3

				case .willow,
						.doubleShell:
					return 2

				case .ring,
						.crossette,
						.glitter:
					return 1.5

				case .palm:
					return 1

				case .crackle:
					return 1.2
			}
		}

		static func random(using rng: inout FastRNG, allEquallyLikely: Bool) -> BurstType {
			let totalWeight = allCases.reduce(0) { $0 + (allEquallyLikely == true ? 1 : $1.weight) }
			var remainingWeight = rng.float() * totalWeight
			for type in allCases {
				remainingWeight -= (allEquallyLikely == true ? 1 : type.weight)
				if remainingWeight <= 0 { return type }
			}
			return .peony
		}
	}

	struct Shell {
		var pos: SIMD2<Float>
		var prev: SIMD2<Float>
		var vel: SIMD2<Float>
		var burstVy: Float
		var type: BurstType
		var colors: ShellColors
		var tailAccumulator: Float = 0
	}

	struct Flash {
		var pos: SIMD2<Float>
		/// The color, multiplied by the intensity.
		var color: SIMD3<Float>
		var radius: Float
		var decay: Float
	}

	/// The area in which the shells burst.
	struct TargetBounds {
		var xMin: Float
		var xMax: Float
		var yMin: Float
		var yMax: Float
	}
}

// MARK: -

extension FireworksSimulation {
	/// What the GPU needs to know about the world to move the particles.
	struct ParticleEnvironment {
		/// The gravity on the stars, in units per second squared.
		var gravity: Float
		var burstScale: Float
		/// Particles that fall below this height die.
		var floorY: Float
		/// Particles that leave this range die.
		var minimumX: Float
		var maximumX: Float
	}

	/// The kinds of particles, as the shader knows them.
	enum ParticleKind: UInt32 {
		case star = 0
		case spark = 1
		case flash = 2
	}

	/// The flags of a particle, as the shader knows them.
	struct ParticleFlags: OptionSet {
		/// The particle fades toward ember red as it burns out.
		static let cooling = ParticleFlags(rawValue: 1 << 0)
		/// The particle blinks on and off.
		static let strobe = ParticleFlags(rawValue: 1 << 1)
		/// The particle pops when it dies.
		static let crackle = ParticleFlags(rawValue: 1 << 2)

		let rawValue: UInt32
	}

	/// A particle at birth. The CPU only makes them: the GPU keeps them from there, in the same layout. Matches `Particle` in `FireworksShaders`.
	struct Particle {
		/// A short and bright flash of light.
		static func flash(at position: SIMD2<Float>, color: SIMD3<Float>, life: Float, size: Float) -> Particle {
			return Particle(kind: .flash, pos: position, vel: .zero, color: color, life: life, drag: 0, size: size, gravity: 0)
		}

		/// xy: the position, zw: the position of the last frame.
		var posPrev: SIMD4<Float>
		/// xy: the velocity, z: the age, w: the life.
		var velAgeLife: SIMD4<Float>
		/// xyz: the color, w: the size.
		var colorSize: SIMD4<Float>
		/// x: the drag, y: the gravity factor, z: the depth of the flicker (0 to 1), w: the frequency of the flicker or of the strobe.
		var motion: SIMD4<Float>
		/// x: the phase of the flicker, y: the number of sparks that it sheds in a second, z: the progress to the next spark, w: the mean life of the sparks that it sheds.
		var shedding: SIMD4<Float>
		/// xyz: the color of the stars that a crossette star splits into, w: the age at which it splits. It is negative for any other particle.
		var splitting: SIMD4<Float>
		/// x: the kind, y: the flags.
		var meta: SIMD4<UInt32>

		init(
			kind: ParticleKind,
			pos: SIMD2<Float>,
			vel: SIMD2<Float>,
			color: SIMD3<Float>,
			life: Float,
			drag: Float,
			size: Float,
			gravity: Float = 1,
			flags: ParticleFlags = [],
			shed: Float = 0,
			shedLife: Float = 0.6,
			twinkle: Float = 0,
			rate: Float = 0,
			phase: Float = 0,
			splitAt: Float = -1,
			splitColor: SIMD3<Float> = .zero
		) {
			posPrev = SIMD4(lowHalf: pos, highHalf: pos)
			velAgeLife = SIMD4(vel.x, vel.y, 0, life)
			colorSize = SIMD4(color, size)
			motion = SIMD4(drag, gravity, twinkle, rate)
			shedding = SIMD4(phase, shed, 0, shedLife)
			splitting = SIMD4(splitColor, splitAt)
			meta = SIMD4(kind.rawValue, flags.rawValue, 0, 0)
		}
	}
}
