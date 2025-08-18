# SBERTインタラクティブクラスタリング分析ツール

このツールは、SBERT（Sentence-BERT）とK-meansクラスタリングを使用して、クラウドファンディングプロジェクトの分析を行うインタラクティブな可視化ツールです。

## 機能

- **インタラクティブな可視化**: Plotlyを使用した動的なクラスタリング結果の可視化
- **LDA風の可視化**: トピックモデリング風のクラスタ可視化
- **詳細分析**: クラスタごとのキーワード分析、タイトル分析
- **包括的ダッシュボード**: 複数の分析結果を統合したダッシュボード
- **SBERT分析**: 文埋め込みベクトルによる文レベル分析

## 必要なファイル(著作権的な観点から分析データは削除しています)

- `data/combined_three_data.csv` - 分析対象のデータ（列構造: URL(0), タイトル(1), 詳細説明(2), 支援額(3), 目標金額(4), 残り日数(5), カテゴリー(6)）
- SBERTモデルは初回実行時に自動ダウンロード（インターネット接続必要）

## セットアップ

### 1. 必要なライブラリのインストール(cdコマンドで実行フォルダに移動後)

```bash
pip install -r requirements_interactive.txt
```

### 2. データの準備(自身で収集してください)

以下のファイルが存在することを確認してください：
- `data/combined_three_data.csv` - 分析対象のデータ

**注意**: SBERTモデルは初回実行時に自動的にダウンロードされます。インターネット接続が必要です。

## 実行方法

### SBERT分析（SBERT_im_interactive.ipynb）

#### 方法1: Jupyterノートブックでの実行（推奨）

1. **Jupyterノートブックの起動**
   ```bash
   jupyter notebook
   ```

2. **SBERT_im_interactive.ipynbを開く**
   - ブラウザでJupyterノートブックが開いたら、`SBERT_im_interactive.ipynb`を選択

3. **セルの実行**

   **方法A: 完全実行（モデル生成から開始）**
   - 各セルを順番に実行（Shift + Enter）
   - または「Cell」→「Run All」で全セルを実行
   - SBERTモデルの初期化から始まり、分析まで全て実行
   - **初回実行時は日本語SBERTモデルのダウンロードが必要（インターネット接続必須）**

   **方法B: 既存モデルを使用（推奨）**
   - 以下のセルから実行開始：
     - 「SBERTInteractiveClusteringAnalyzerの初期化」セル
     - 「SBERTモデルでの分析実行」セル
   - モデル初期化部分はスキップ

4. **分析の実行**
   ```python
   # SBERTモデルでの分析
   analyzer = SBERTInteractiveClusteringAnalyzer()
   analyzer.run_complete_analysis()
   ```

#### 方法2: Pythonスクリプトでの実行

```python
from sbert_interactive_clustering_analysis import SBERTInteractiveClusteringAnalyzer

# アナライザーの初期化
analyzer = SBERTInteractiveClusteringAnalyzer()

# 完全な分析を実行
analyzer.run_complete_analysis()
```

### 個別の分析を実行(成功プロジェクトの場合)

```python
# データの読み込みと前処理
analyzer.load_and_preprocess_data()

# SBERTモデルの初期化
analyzer.initialize_sbert_model()

# 特定のデータセットでクラスタリング
result = analyzer.perform_interactive_clustering("success")

# インタラクティブな可視化
analyzer.create_interactive_plot("success_sbert")

# LDA風の可視化
analyzer.create_lda_style_visualization("success_sbert")

# クラスタキーワード分析
analyzer.analyze_cluster_keywords("success_sbert")

# クラスタタイトル分析
analyzer.analyze_cluster_titles("success_sbert")

# 包括的ダッシュボード
analyzer.create_comprehensive_dashboard("success_sbert")
```

## 出力ファイル(著作権的な観点から一部は削除しています)

分析を実行すると、`interactive_results/`ディレクトリ内に以下のフォルダ構造でファイルが生成されます：

```
interactive_results/
├── success_sbert/         # 成功プロジェクトSBERTモデル分析結果
├── failure_sbert/         # 失敗プロジェクトSBERTモデル分析結果
└── all_sbert/             # 全データSBERTモデル分析結果
```

### 各フォルダ内のファイル構成

#### インタラクティブな可視化
- `interactive_clustering_[type]_sbert.html` - インタラクティブ可視化ファイル
- `cluster_category_interactive_[type]_sbert.html` - カテゴリー別インタラクティブ可視化
- `cluster_goal_interactive_[type]_sbert.html` - 目標金額別インタラクティブ可視化
- `comprehensive_dashboard_[type]_sbert.html` - 包括的ダッシュボード

#### LDA風の可視化
- `lda_style_visualization_[type]_sbert.png` - LDA風可視化
- `cluster_keywords_analysis_[type]_sbert.png` - キーワード分析可視化

#### クラスタ分析結果
- `cluster_titles_[type]_sbert.csv` - クラスタ別タイトル分析
- `cluster_category_statistics_[type]_sbert.csv` - カテゴリー統計
- `simplified_category_statistics_[type]_sbert.csv` - 簡略化カテゴリー統計
- `classification_details_[type]_sbert.csv` - 分類詳細

#### 統計分析結果
- `cluster_statistics_[type]_sbert.txt` - クラスタ統計情報
- `anova_goal_result_[type]_sbert.txt` - ANOVA分析結果
- `anova_boxplot_[type]_sbert.png` - ANOVA分析可視化

#### ヒストグラム可視化
- `goal_hist_cluster[0-14]_[type]_sbert.png` - 各クラスタの目標金額ヒストグラム
- `cluster_category_distribution_[type]_sbert.png` - カテゴリー分布
- `simplified_category_distribution_[type]_sbert.png` - 簡略化カテゴリー分布

### ファイル命名規則
- `[type]`: success（成功）, failure（失敗）, all（全データ）

### 例：success_sbertフォルダ内のファイル
- `interactive_clustering_success_sbert.html`
- `lda_style_visualization_success_sbert.png`
- `cluster_keywords_analysis_success_sbert.png`
- `comprehensive_dashboard_success_sbert.html`
- `anova_boxplot_success_sbert.png`
- `cluster_statistics_success_sbert.txt`
- その他多数の分析結果ファイル

## トラブルシューティング

### よくある問題

1. **ライブラリのインストールエラー**
   ```bash
   pip install --upgrade pip
   pip install -r requirements_interactive.txt
   ```

2. **Jupyterノートブックが起動しない**
   ```bash
   pip install jupyter notebook
   jupyter notebook
   ```

3. **メモリ不足エラー**
   - データサイズを小さくする
   - バッチ処理を使用する

4. **SBERTモデルのダウンロードエラー**
   - インターネット接続を確認
   - ファイアウォール設定を確認
   - プロキシ設定が必要な場合は環境変数を設定

5. **CUDA/GPU関連エラー（SBERT）**
   - CPU版のPyTorchを使用する場合：`pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu`
   - GPU版のPyTorchを使用する場合：適切なCUDAバージョンに合わせてインストール

## 注意事項

- 大量のデータを処理する場合は、十分なメモリを確保してください
- インタラクティブな可視化はブラウザで開く必要があります
- 分析結果は`interactive_results/`ディレクトリに保存されます
- SBERT分析は初回実行時に日本語モデルのダウンロードが必要です（約1GB）
- SBERT分析は計算時間が長くなります
- GPUが利用可能な場合は自動的に使用されます