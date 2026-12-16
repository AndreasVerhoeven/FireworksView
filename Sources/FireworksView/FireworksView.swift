//
//  FireworksView.swift
//  FireworksView
//
//  Created by Andreas Verhoeven on 15/12/2026.
//  Copyright © 2026 Andreas Verhoeven.
//

import MediaAccessibility
import MetalKit
import UIKit.UIGestureRecognizerSubclass

/// An animated fireworks show for the background of a screen. It runs only while it is in a window. A tap on the empty background of the screen, or on the navigation bar, launches a shell.
public final class FireworksView: MTKView {
	/// Whether the fireworks may show. They do not show with Reduce Motion or Dim Flashing Lights on, because they move and flash.
	public static var isAllowed: Bool {
		if UIAccessibility.isReduceMotionEnabled == true { return false }

		if #available(iOS 16.4, *) {
			return MADimFlashingLightsEnabled() == false
		} else {
			return true
		}
	}

	/// Called when a tap on the background launched a shell, and not when the show launches one itself. A tap does nothing while many shells are in the air, and does not call this then.
	public var manualLaunchCallback: (() -> Void)?

	/// Starts compiling the shaders in the background, so a `FireworksView` can start the moment it is on screen. This is optional: a view does it itself when there is no time to do it before, and doing it again costs nothing.
	public static func prepare() {
		FireworksGPU.prepare()
	}

	/// The view is black and paused until the shaders are compiled, which happens once for all views, in the background.
	///
	/// - Parameter colors: The colors of the stars, in the dark style, in the order of a rainbow: most shells show all colors from left to right, and now and then a shell is white or gold. The show makes the colors glow, and skips colors that are almost black. The view uses its own classic colors when there are none.
	/// - Parameter allTypesEquallyLikely: Whether every type of shell is as likely as every other one. Otherwise the round types come more often than the special ones.
	public init(colors: [UIColor] = [], allTypesEquallyLikely: Bool = false) {
		self.colors = colors.compactMap { SIMD3<Float>(starColor: $0) }
		self.allTypesEquallyLikely = allTypesEquallyLikely

		super.init(frame: .zero, device: nil)

		isUserInteractionEnabled = false
		isOpaque = true
		backgroundColor = .black
		preferredFramesPerSecond = 60
		isPaused = true

		FireworksGPU.load { [weak self] gpu in
			self?.start(with: gpu)
		}
	}

	// MARK: - Privates

	private let colors: [SIMD3<Float>]
	private let allTypesEquallyLikely: Bool

	/// It is `nil` until the shaders are compiled, and when the device has no Metal, and the view stays black then.
	private var renderer: FireworksRenderer?

	private func start(with gpu: FireworksGPU?) {
		guard let gpu else { return }

		renderer = FireworksRenderer(view: self, gpu: gpu, colors: colors, allTypesEquallyLikely: allTypesEquallyLikely)
		isPaused = (window == nil || renderer == nil)
	}

	private lazy var tapObserver: TapObserver = {
		let observer = TapObserver()
		observer.tapCallback = { [weak self] point in
			self?.didTap(atWindowPoint: point)
		}
		return observer
	}()

	private func didTap(atWindowPoint point: CGPoint) {
		guard
			let window,
			isBackground(window.hitTest(point, with: nil))
		else {
			return
		}

		if renderer?.launchShell(at: convert(point, from: window), in: self) == true {
			manualLaunchCallback?()
		}
	}

	/// Whether a view is the empty background of the screen: the view that this view is the background of, or the navigation bar, and not something on them that takes taps.
	private func isBackground(_ view: UIView?) -> Bool {
		var current = view
		while let candidate = current {
			if candidate is UIControl || candidate is UICollectionReusableView || candidate is UITabBar {
				return false
			}

			if candidate === superview || candidate is UINavigationBar {
				return true
			}

			current = candidate.superview
		}
		return false
	}

	// MARK: - MTKView

	@available(*, unavailable)
	public required init(coder: NSCoder) {
		fatalError("Unavailable")
	}

	// MARK: - UIView

	public override func willMove(toWindow newWindow: UIWindow?) {
		super.willMove(toWindow: newWindow)

		window?.removeGestureRecognizer(tapObserver)
	}

	public override func didMoveToWindow() {
		super.didMoveToWindow()

		window?.addGestureRecognizer(tapObserver)
		isPaused = (window == nil || renderer == nil)
	}
}

// MARK: -

private extension FireworksView {
	/// Watches the touches on a window and never recognizes a gesture, so it cannot delay, cancel or block any touch. It tells where the screen was tapped.
	final class TapObserver: UIGestureRecognizer, UIGestureRecognizerDelegate {
		/// Called with the place of a tap, in the coordinates of the window.
		var tapCallback: ((CGPoint) -> Void)?

		init() {
			super.init(target: nil, action: nil)

			cancelsTouchesInView = false
			delaysTouchesBegan = false
			delaysTouchesEnded = false
			delegate = self
		}

		// MARK: - Privates

		private static let maximumTapDuration = TimeInterval(0.35)
		private static let maximumTapTravel = CGFloat(14)

		private var startPoint = CGPoint.zero
		private var startTimestamp = TimeInterval(0)

		// MARK: - UIGestureRecognizer

		override func canPrevent(_ preventedGestureRecognizer: UIGestureRecognizer) -> Bool {
			return false
		}

		override func canBePrevented(by preventingGestureRecognizer: UIGestureRecognizer) -> Bool {
			return false
		}

		override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent) {
			guard let touch = touches.first else { return }

			startPoint = touch.location(in: view)
			startTimestamp = touch.timestamp
		}

		override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent) {
			if let touch = touches.first {
				let point = touch.location(in: view)
				if touch.timestamp - startTimestamp < Self.maximumTapDuration && hypot(point.x - startPoint.x, point.y - startPoint.y) < Self.maximumTapTravel {
					tapCallback?(point)
				}
			}
			state = .failed
		}

		override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent) {
			state = .failed
		}

		// MARK: - UIGestureRecognizerDelegate

		func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer, shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer) -> Bool {
			return true
		}
	}
}

// MARK: -

private extension SIMD3 where Scalar == Float {
	/// A star color from a color: in linear light, with its strongest channel at 1 and brighter for hues that look dim, like blue, so that every color glows as much. It is `nil` for a color that is almost black.
	init?(starColor color: UIColor) {
		var red: CGFloat = 0
		var green: CGFloat = 0
		var blue: CGFloat = 0
		guard color.resolvedColor(with: UITraitCollection(userInterfaceStyle: .dark)).getRed(&red, green: &green, blue: &blue, alpha: nil) == true else { return nil }

		let linear = SIMD3<Float>(Float(pow(red, 2.2)), Float(pow(green, 2.2)), Float(pow(blue, 2.2)))
		let peak = linear.max()
		guard peak > 0.01 else { return nil }

		let normalized = linear / peak
		let luminance = 0.2126 * normalized.x + 0.7152 * normalized.y + 0.0722 * normalized.z
		self = normalized * (2.2 + 1.4 * (1 - luminance))
	}
}
