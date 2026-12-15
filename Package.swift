// swift-tools-version: 5.9

import PackageDescription

let package = Package(
	name: "Fireworks",
	platforms: [
		.iOS(.v16),
	],
	products: [
		.library(name: "Fireworks", targets: ["Fireworks"]),
	],
	targets: [
		.target(name: "Fireworks"),
	]
)
