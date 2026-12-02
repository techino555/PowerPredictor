import Foundation
import MLX

/// 推論バックエンドの種類
enum PredictorBackend {
    case mlx
    case coreml
}

/// 戦闘力予測モデルの共通プロトコル
protocol PowerPredicting {
    /// 学習済みモデル・重みを読み込む
    func loadWeights() throws

    /// 768次元のEmbeddingから戦闘力スコア（Float）を推論する
    func predictScore(_ embedding: MLXArray) throws -> Float
}
