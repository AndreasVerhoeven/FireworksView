// swift-tools-version: 5.9

import PackageDescription

let package = Package(
	name: "FireworksView",
	platforms: [
		.iOS(.v16),
	],
	products: [
		.library(name: "FireworksView", targets: ["FireworksView"]),
	],
	targets: [
		.target(name: "FireworksView"),
	]
)
