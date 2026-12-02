// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "UnlimitedSVG",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "UnlimitedSVGKit", targets: ["UnlimitedSVGKit"]),
        .executable(name: "unlimited-svg", targets: ["unlimited-svg"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.33.0")),
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.33.0")),
        .package(url: "https://github.com/huggingface/swift-transformers", .upToNextMinor(from: "1.4.0")),
    ],
    targets: [
        .target(
            name: "UnlimitedSVGKit",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Hub", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "unlimited-svg",
            dependencies: ["UnlimitedSVGKit"]
        ),
        .testTarget(
            name: "UnlimitedSVGKitTests",
            dependencies: ["UnlimitedSVGKit"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
