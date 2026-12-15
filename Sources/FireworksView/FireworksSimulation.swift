//
//  FireworksSimulation.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import Foundation
import simd

/// Plays an endless fireworks show: it schedules the shells, and moves the shells and the particles of their bursts.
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

	/// The amount of smoke in the air, from 0 to 1.
	private(set) var smoke: Float = 0

	/// - Parameter viewUnits: The size of the view, where 1 unit is the shorter side of the view.
	func configure(viewUnits: SIMD2<Float>) {
		self.viewUnits = viewUnits
		let radius = min(Self.referenceBurstRadius, 0.30 * (viewUnits.y - horizon))
		burstScale = radius / Self.referenceBurstRadius
	}

	func update(dt: Float) {
		updateDirector(dt: dt)
		updateShells(dt: dt)
		updateParticles(dt: dt)
		updateFlashes(dt: dt)
		smoke = max(0, smoke - dt * 0.010)
	}

	/// Launches a shell of a random type that bursts near a point, in world units. The point moves into the area where bursts look good.
	func launchShell(towardsX x: Float, y: Float) {
		// Taps wait while the show has many shells in the air.
		guard shells.count < 6 else { return }

		let radius = Self.referenceBurstRadius * burstScale
		let targetX = min(max(x, 0.05 * viewUnits.x), 0.95 * viewUnits.x)
		let targetY = min(max(y, horizon + 0.25 * (viewUnits.y - horizon)), viewUnits.y - radius * 0.5)
		let type = BurstType.random(using: &rng)
		launch(targetX: targetX, targetY: targetY, type: type, colors: colors(for: type))
	}

	/// Fills `out` with one instance for every visible element, and returns the number of instances.
	func writeInstances(into out: UnsafeMutablePointer<ParticleInstance>, capacity: Int) -> Int {
		var count = 0

		for shell in shells where count < capacity {
			out[count] = ParticleInstance(p0: shell.prev, p1: shell.pos, color: SIMD4(SIMD3<Float>(1.0, 0.82, 0.55) * 3.6, 1), radius: 0.0042, halo: 0.8)
			count += 1
		}

		for particle in particles {
			if count >= capacity { break }

			let fraction = particle.age / particle.life
			var brightness: Float
			var color = particle.color
			var radius = particle.size
			let halo: Float

			switch particle.kind {
				case .star:
					let attack = min(1, particle.age * 28)
					let decay: Float = fraction < 0.62 ? 1 : pow((1 - fraction) / 0.38, 1.6)
					brightness = attack * decay
					// A star is white-hot when it ignites.
					let hot = exp(-particle.age * 7.5)
					color = color * (1 + 0.25 * hot) + SIMD3(repeating: 0.7 * hot)
					radius *= 1 + 0.45 * hot
					if particle.flags.contains(.cooling) == true {
						color = simd_mix(color, Pyro.ember, SIMD3(repeating: Self.smoothstep(0.45, 1.0, fraction)))
					}
					if particle.flags.contains(.strobe) == true {
						let phase = (particle.age * particle.rate + particle.phase).truncatingRemainder(dividingBy: 1)
						brightness *= phase < 0.26 ? 2.8 : 0.03
					}
					halo = 0.4

				case .spark:
					let remaining = 1 - fraction
					brightness = min(1, particle.age * 40) * remaining * sqrt(remaining)
					if particle.flags.contains(.cooling) == true {
						color = simd_mix(color, Pyro.ember, SIMD3(repeating: Self.smoothstep(0.25, 1.0, fraction)))
					}
					halo = 0.18

				case .flash:
					let remaining = 1 - fraction
					brightness = remaining * remaining
					radius *= 0.5 + 0.9 * fraction
					halo = 1.0
			}

			if particle.twinkle > 0 {
				brightness *= 1 - particle.twinkle * (0.5 + 0.5 * sin(particle.age * particle.rate + particle.phase))
			}

			out[count] = ParticleInstance(p0: particle.prev, p1: particle.pos, color: SIMD4(color * brightness, 1), radius: radius, halo: halo)
			count += 1
		}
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

	init() {
		particles.reserveCapacity(Self.maxParticles)
	}

	// MARK: - Privates

	private static let referenceBurstRadius: Float = 0.40

	private static func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
		let t = min(max((x - edge0) / (edge1 - edge0), 0), 1)
		return t * t * (3 - 2 * t)
	}

	private var particles = [Particle]()
	private var shells = [Shell]()
	private var flashes = [Flash]()
	private var schedule = [Scheduled]()
	private var viewUnits = SIMD2<Float>(1, 2)
	private var rng = FastRNG()
	private var clock: Float = 0
	private var sequence = 0

	/// Makes the bursts smaller on a view that is not tall.
	private var burstScale: Float = 1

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

	private func updateParticles(dt: Float) {
		let gravity = starGravity * burstScale
		let minimumX: Float = -0.7
		let maximumX = viewUnits.x + 0.7
		let floorY = horizon - 0.02
		var index = 0
		while index < particles.count {
			var particle = particles[index]
			particle.age += dt

			if particle.age >= particle.life {
				if particle.flags.contains(.crackle) == true {
					crackle(at: particle.pos)
				}
				removeParticle(at: index)
				continue
			}

			particle.vel *= exp(-particle.drag * dt)
			particle.vel.y -= gravity * particle.gravity * dt
			particle.prev = particle.pos
			particle.pos += particle.vel * dt

			if particle.shed > 0 && particles.count < Self.maxParticles - 2000 {
				particle.shedAccumulator += particle.shed * dt
				while particle.shedAccumulator >= 1 {
					particle.shedAccumulator -= 1
					shedSpark(from: particle)
				}
			}

			if particle.splitAt > 0 && particle.age >= particle.splitAt {
				split(particle)
				removeParticle(at: index)
				continue
			}

			if particle.pos.y < floorY || particle.pos.x < minimumX || particle.pos.x > maximumX {
				removeParticle(at: index)
				continue
			}

			particles[index] = particle
			index += 1
		}
	}

	@inline(__always)
	private func removeParticle(at index: Int) {
		let last = particles.count - 1
		if index != last { particles[index] = particles[last] }
		particles.removeLast()
	}

	@inline(__always)
	private func addParticle(_ particle: Particle) {
		if particles.count < Self.maxParticles { particles.append(particle) }
	}

	private func addFlash(at position: SIMD2<Float>, color: SIMD3<Float>, radius: Float, decay: Float) {
		if flashes.count >= Self.maxFlashes { flashes.removeFirst() }
		flashes.append(Flash(pos: position, color: color, radius: radius, decay: decay))
	}

	private func shedSpark(from particle: Particle) {
		let position = particle.prev + (particle.pos - particle.prev) * rng.float()
		let velocity = particle.vel * 0.06 + rng.unitDisc() * (0.05 * burstScale)
		var flags = particle.flags
		flags.remove([.strobe, .crackle])
		addParticle(Particle(
			kind: .spark,
			pos: position,
			vel: velocity,
			color: particle.color * 0.55,
			life: particle.shedLife * rng.range(0.6, 1.4),
			drag: 1.3,
			size: particle.size * 0.42,
			gravity: 1.0,
			flags: flags,
			twinkle: 0.55,
			rate: rng.range(50, 130),
			phase: rng.range(0, 6.28)
		))
	}

	private func split(_ particle: Particle) {
		let baseAngle = rng.range(0, .pi / 2)
		let speed = 0.34 * burstScale
		for index in 0..<4 {
			let angle = baseAngle + Float(index) * (.pi / 2)
			let direction = SIMD2<Float>(cos(angle), sin(angle))
			addParticle(Particle(
				kind: .star,
				pos: particle.pos,
				vel: particle.vel * 0.3 + direction * speed * rng.range(0.9, 1.1),
				color: particle.splitColor,
				life: rng.range(0.85, 1.15),
				drag: 2.4,
				size: particle.size * 0.9,
				shed: 14,
				shedLife: 0.4,
				twinkle: 0.25,
				rate: rng.range(30, 60),
				phase: rng.range(0, 6.28)
			))
		}
		addParticle(.flash(at: particle.pos, color: SIMD3(1, 0.95, 0.9) * 3, life: 0.10, size: 0.016 * burstScale))
	}

	private func crackle(at position: SIMD2<Float>) {
		addParticle(.flash(at: position, color: SIMD3(1, 0.95, 0.85) * 4, life: 0.09, size: 0.011 * burstScale))
		for _ in 0..<5 {
			let angle = rng.range(0, 6.2832)
			let velocity = SIMD2<Float>(cos(angle), sin(angle)) * rng.range(0.12, 0.42) * burstScale
			addParticle(Particle(
				kind: .spark,
				pos: position,
				vel: velocity,
				color: SIMD3(1, 0.85, 0.6) * 2.2,
				life: rng.range(0.18, 0.4),
				drag: 3.0,
				size: 0.0022,
				twinkle: 0.4,
				rate: 90,
				phase: rng.range(0, 6.28)
			))
		}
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
				if rng.chance(0.35) == true { return ShellColors(a: Pyro.gold, b: Pyro.gold) }
				if rng.chance(0.4) == true { return ShellColors(a: Pyro.silver, b: Pyro.white) }
				return randomColors()

			case .palm:
				return rng.chance(0.3) == true ? ShellColors(a: Pyro.gold, b: Pyro.orange) : randomColors()

			case .glitter:
				if rng.chance(0.5) == true { return ShellColors(a: Pyro.silver, b: Pyro.white) }
				if rng.chance(0.4) == true { return ShellColors(a: Pyro.gold, b: Pyro.yellow) }
				return randomColors()

			case .crackle:
				if rng.chance(0.4) == true { return ShellColors(a: Pyro.white, b: Pyro.silver) }
				if rng.chance(0.33) == true { return ShellColors(a: Pyro.gold, b: Pyro.white) }
				return randomColors()

			case .peony,
					.chrysanthemum,
					.ring,
					.crossette,
					.doubleShell:
				return randomColors()
		}
	}

	private func randomColors() -> ShellColors {
		let pair = Pyro.pairs[Int(rng.float() * Float(Pyro.pairs.count)) % Pyro.pairs.count]
		return ShellColors(a: pair.0, b: pair.1)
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
			addParticle(Particle(
				kind: .star,
				pos: center,
				vel: velocity + inherit,
				color: color,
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
				splitColor: splitColor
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
		if schedule.isEmpty == true {
			scheduleSequence(start: clock + (sequence == 0 ? 0.4 : rng.range(3.0, 6.0)))
		}
		while let next = schedule.first, next.time <= clock {
			schedule.removeFirst()
			let bounds = targetBounds()
			let targetY = bounds.yMin + (bounds.yMax - bounds.yMin) * next.yFraction
			launch(targetX: next.x, targetY: targetY, type: next.type, colors: next.colors)
		}
	}

	private func targetBounds() -> TargetBounds {
		let radius = Self.referenceBurstRadius * burstScale
		let margin = min(radius * 0.75, viewUnits.x * 0.3)
		let yMin = horizon + 0.50 * (viewUnits.y - horizon)
		let yMax = max(yMin + 0.05, viewUnits.y - radius * 1.05)
		return TargetBounds(xMin: margin, xMax: viewUnits.x - margin, yMin: yMin, yMax: yMax)
	}

	private func scheduleSequence(start: Float) {
		sequence += 1
		let bounds = targetBounds()
		var time = start

		func add(_ at: Float, _ xFraction: Float, _ type: BurstType, _ shellColors: ShellColors? = nil, yFraction: Float? = nil) {
			schedule.append(Scheduled(
				time: at,
				x: bounds.xMin + (bounds.xMax - bounds.xMin) * min(max(xFraction, 0), 1),
				yFraction: yFraction ?? rng.range(0.05, 1.0),
				type: type,
				colors: shellColors ?? colors(for: type)
			))
		}

		if sequence % 8 == 0 {
			// Every eighth sequence is a finale: a rolling barrage that sweeps across the sky.
			let count = Int(rng.range(10, 14))
			let sweepsRight = rng.chance(0.5)
			for index in 0..<count {
				let fraction = Float(index) / Float(count - 1)
				let xFraction = min(max((sweepsRight == true ? fraction : 1 - fraction) + rng.range(-0.18, 0.18), 0), 1)
				let type: BurstType = (index % 4 == 0) ? .willow : (index % 5 == 2 ? .crackle : BurstType.random(using: &rng))
				add(time, xFraction, type)
				time += rng.range(0.25, 0.5)
			}
			add(time + 0.2, 0.5, .willow, yFraction: 0.85)
			add(time + 0.35, 0.2, .palm, yFraction: 0.6)
			add(time + 0.35, 0.8, .palm, yFraction: 0.6)
			return
		}

		switch rng.float() {
			case ..<0.34:
				// A lone shell.
				add(time, rng.range(0.1, 0.9), BurstType.random(using: &rng))

			case ..<0.58:
				// A pair of shells.
				let type = BurstType.random(using: &rng)
				let shellColors = colors(for: type)
				let xFraction = rng.range(0.1, 0.4)
				add(time, xFraction, type, shellColors)
				add(time + rng.range(0.4, 0.8), xFraction + rng.range(0.4, 0.55), type, shellColors)

			case ..<0.84:
				// A fan of matching shells.
				let type = BurstType.random(using: &rng)
				let shellColors = colors(for: type)
				let count = Int(rng.range(2, 4))
				for index in 0..<count {
					add(time, Float(index) / Float(count - 1) * 0.9 + 0.05, type, shellColors, yFraction: rng.range(0.25, 1.0))
					time += rng.range(0.3, 0.5)
				}

			default:
				// A willow volley.
				let shellColors = colors(for: .willow)
				for index in 0..<3 {
					add(time, 0.2 + Float(index) * 0.3 + rng.range(-0.05, 0.05), .willow, shellColors, yFraction: rng.range(0.4, 1.0))
					time += rng.range(0.6, 0.9)
				}
		}
	}
}

// MARK: -

private extension FireworksSimulation {
	/// A small and fast random number generator, because the simulation draws many numbers for every frame.
	struct FastRNG {
		init(seed: UInt64 = UInt64.random(in: 1...UInt64.max)) {
			state = seed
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
		static let ember = SIMD3<Float>(1.00, 0.16, 0.025) * 0.9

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

		static func random(using rng: inout FastRNG) -> BurstType {
			let totalWeight = allCases.reduce(0) { $0 + $1.weight }
			var remainingWeight = rng.float() * totalWeight
			for type in allCases {
				remainingWeight -= type.weight
				if remainingWeight <= 0 { return type }
			}
			return .peony
		}
	}

	enum ParticleKind {
		case star
		case spark
		case flash
	}

	struct ParticleFlags: OptionSet {
		/// The particle fades toward ember red as it burns out.
		static let cooling = ParticleFlags(rawValue: 1 << 0)
		/// The particle blinks on and off.
		static let strobe = ParticleFlags(rawValue: 1 << 1)
		/// The particle pops when it dies.
		static let crackle = ParticleFlags(rawValue: 1 << 2)

		let rawValue: UInt8
	}

	struct Particle {
		/// A short and bright flash of light.
		static func flash(at position: SIMD2<Float>, color: SIMD3<Float>, life: Float, size: Float) -> Particle {
			return Particle(kind: .flash, pos: position, vel: .zero, color: color, life: life, drag: 0, size: size, gravity: 0)
		}

		var pos: SIMD2<Float>
		var prev: SIMD2<Float>
		var vel: SIMD2<Float>
		var color: SIMD3<Float>
		var age: Float = 0
		var life: Float
		var drag: Float
		var gravity: Float
		var size: Float
		var kind: ParticleKind
		var flags: ParticleFlags
		/// The number of sparks that it sheds in a second.
		var shed: Float
		var shedAccumulator: Float = 0
		/// The mean life of the sparks that it sheds.
		var shedLife: Float
		/// The depth of the flicker, from 0 to 1.
		var twinkle: Float
		/// The frequency of the flicker, or of the strobe.
		var rate: Float
		var phase: Float
		/// The age at which a crossette star splits. It is negative for any other particle.
		var splitAt: Float
		var splitColor: SIMD3<Float>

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
			self.kind = kind
			self.pos = pos
			self.prev = pos
			self.vel = vel
			self.color = color
			self.life = life
			self.drag = drag
			self.size = size
			self.gravity = gravity
			self.flags = flags
			self.shed = shed
			self.shedLife = shedLife
			self.twinkle = twinkle
			self.rate = rate
			self.phase = phase
			self.splitAt = splitAt
			self.splitColor = splitColor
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

	struct Scheduled {
		var time: Float
		var x: Float
		var yFraction: Float
		var type: BurstType
		var colors: ShellColors
	}

	/// The area in which the shells burst.
	struct TargetBounds {
		var xMin: Float
		var xMax: Float
		var yMin: Float
		var yMax: Float
	}
}
