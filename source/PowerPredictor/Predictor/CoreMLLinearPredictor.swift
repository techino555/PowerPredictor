import Foundation
import CoreML
import MLX

enum CoreMLPredictorError: LocalizedError {
    case modelNotFound(String)
    case invalidEmbeddingDimension(expected: Int, actual: Int)
    case missingOutputFeature(String)

    var errorDescription: String? {
        switch self {
        case .modelNotFound(let name):
            return "CoreMLモデル（\(name).mlmodelc）がバンドル内に見つかりません。"
        case .invalidEmbeddingDimension(let expected, let actual):
            return "Embeddingの次元数が不正です（期待: \(expected), 実際: \(actual)）。"
        case .missingOutputFeature(let name):
            return "CoreMLの出力特徴量 '\(name)' を取得できませんでした。"
        }
    }
}

final class CoreMLLinearPredictor: PowerPredicting {
    private var model: MLModel?

    /// バンドル内のモデル名（PowerPredictor.mlpackage → ビルド後は .mlmodelc）
    private let modelName: String
    /// .mlpackage 側の入力特徴量名（変換スクリプトと合わせる）
    private let inputFeatureName: String
    /// .mlpackage 側の出力特徴量名（変換スクリプトと合わせる）
    private let outputFeatureName: String
    /// 期待するEmbeddingの次元数
    private let embeddingDim = 768

    init(
        modelName: String = "PowerPredictor",
        inputFeatureName: String = "embedding",
        outputFeatureName: String = "power"
    ) {
        self.modelName = modelName
        self.inputFeatureName = inputFeatureName
        self.outputFeatureName = outputFeatureName
    }

    /// コンパイル済みCoreMLモデル（.mlmodelc）を読み込む
    func loadWeights() throws {
        guard let url = Bundle.main.url(forResource: modelName, withExtension: "mlmodelc") else {
            throw CoreMLPredictorError.modelNotFound(modelName)
        }
        let config = MLModelConfiguration()
        config.computeUnits = .all
        self.model = try MLModel(contentsOf: url, configuration: config)
    }

    /// MLXArray(768次元) を MLMultiArray に変換して CoreML で推論する
    func predictScore(_ embedding: MLXArray) throws -> Float {
        if model == nil {
            try loadWeights()
        }
        guard let model else {
            throw CoreMLPredictorError.modelNotFound(modelName)
        }

        // 1. MLXArray から Float 配列を取り出し、次元数を検証する
        let values = embedding.asArray(Float.self)
        guard values.count == embeddingDim else {
            throw CoreMLPredictorError.invalidEmbeddingDimension(
                expected: embeddingDim,
                actual: values.count
            )
        }

        // 2. MLMultiArray（shape: [1, 768], Float32）へコピーする
        let multiArray = try MLMultiArray(
            shape: [1, NSNumber(value: embeddingDim)],
            dataType: .float32
        )
        let pointer = multiArray.dataPointer.assumingMemoryBound(to: Float.self)
        values.withUnsafeBufferPointer { buffer in
            guard let baseAddress = buffer.baseAddress else { return }
            pointer.update(from: baseAddress, count: embeddingDim)
        }

        // 3. CoreML 推論を実行する
        let input = try MLDictionaryFeatureProvider(dictionary: [
            inputFeatureName: MLFeatureValue(multiArray: multiArray)
        ])
        let output = try model.prediction(from: input)

        // 4. 出力からスカラー値（Float）を取り出す
        guard let outputArray = output.featureValue(for: outputFeatureName)?.multiArrayValue,
              outputArray.count > 0 else {
            throw CoreMLPredictorError.missingOutputFeature(outputFeatureName)
        }
        return outputArray[0].floatValue
    }
}
