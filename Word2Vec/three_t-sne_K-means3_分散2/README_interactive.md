# インタラクティブクラスタリング分析ツール

このツールは、Word2VecとK-meansクラスタリングを使用して、クラウドファンディングプロジェクトの分析を行うインタラクティブな可視化ツールです。

## 機能

- **インタラクティブな可視化**: Plotlyを使用した動的なクラスタリング結果の可視化
- **LDA風の可視化**: トピックモデリング風のクラスタ可視化
- **詳細分析**: クラスタごとのキーワード分析、タイトル分析
- **包括的ダッシュボード**: 複数の分析結果を統合したダッシュボード

## 必要なファイル(著作権的な観点から分析データは削除しています)

- `data/combined_three_data.csv` - 分析対象のデータ（列構造: URL(0), タイトル(1), 詳細説明(2), 支援額(3), 目標金額(4), 残り日数(5), カテゴリー(6)）
- `models/word2vec_model_cbow.bin` - CBOWモデル（全データで学習）
- `models/word2vec_model_sg.bin` - Skip-gramモデル（全データで学習）

## セットアップ

### 1. 必要なライブラリのインストール(cdコマンドで実行フォルダに移動後)

```bash
pip install -r requirements_interactive.txt
```

### 2. データ(自身で収集してください)とモデルの準備(自身でプログラムから生成してください)

以下のファイルが存在することを確認してください：
- `data/combined_three_data.csv` - 分析対象のデータ
- `models/word2vec_model_cbow.bin` - CBOWモデル（全データで学習）
- `models/word2vec_model_sg.bin` - Skip-gramモデル（全データで学習）

## 実行方法

### 方法1: Jupyterノートブックでの実行（推奨）

1. **Jupyterノートブックの起動**
   ```bash
   jupyter notebook
   ```

2. **Word2Vec_im_interactive.ipynbを開く**
   - ブラウザでJupyterノートブックが開いたら、`Word2Vec_im_interactive.ipynb`を選択

3. **セルの実行**

   **方法A: 完全実行（モデル生成から開始）**
   - 各セルを順番に実行（Shift + Enter）
   - または「Cell」→「Run All」で全セルを実行
   - モデルの学習から始まり、分析まで全て実行

   **方法B: 既存モデルを使用（推奨）**
   - 以下のセルから実行開始：
     - 「InteractiveClusteringAnalyzerの初期化」セル
     - 「CBOWモデルでの分析実行」セル
     - 「Skip-gramモデルでの分析実行」セル
   - モデル学習部分はスキップ

4. **分析の実行**
   ```python
   # CBOWモデルでの分析
   analyzer = InteractiveClusteringAnalyzer()
   analyzer.run_complete_analysis(model_type='cbow')
   
   # Skip-gramモデルでの分析
   analyzer = InteractiveClusteringAnalyzer()
   analyzer.run_complete_analysis(model_type='sg')
   ```

### 方法2: Pythonスクリプトでの実行

```python
from interactive_clustering_analysis import InteractiveClusteringAnalyzer

# アナライザーの初期化
analyzer = InteractiveClusteringAnalyzer()

# 完全な分析を実行
analyzer.run_complete_analysis()
```

### 個別の分析を実行(成功プロジェクトの場合)

```python
# データの読み込みと前処理
analyzer.load_and_preprocess_data()

# モデルの読み込み
analyzer.load_models()

# 特定のデータセットとモデルでクラスタリング
result = analyzer.perform_interactive_clustering("success", "cbow")

# インタラクティブな可視化
analyzer.create_interactive_plot("success_cbow")

# LDA風の可視化
analyzer.create_lda_style_visualization("success_cbow")

# クラスタキーワード分析
analyzer.analyze_cluster_keywords("success_cbow")

# クラスタタイトル分析
analyzer.analyze_cluster_titles("success_cbow")

# 包括的ダッシュボード
analyzer.create_comprehensive_dashboard("success_cbow")
```

## 出力ファイル(著作権的な観点から一部は削除しています)

分析を実行すると、`interactive_results/`ディレクトリ内に以下のフォルダ構造でファイルが生成されます：

```
interactive_results/
├── success_cbow/          # 成功プロジェクトCBOWモデル分析結果
├── success_sg/            # 成功プロジェクトSkip-gramモデル分析結果
├── failure_cbow/          # 失敗プロジェクトCBOWモデル分析結果
├── failure_sg/            # 失敗プロジェクトSkip-gramモデル分析結果
├── all_cbow/              # 全データCBOWモデル分析結果
└── all_sg/                # 全データSkip-gramモデル分析結果
```

### 各フォルダ内のファイル構成

#### インタラクティブな可視化
- `interactive_clustering_[type]_[model].html` - インタラクティブ可視化ファイル
- `cluster_category_interactive_[type]_[model].html` - カテゴリー別インタラクティブ可視化
- `cluster_goal_interactive_[type]_[model].html` - 目標金額別インタラクティブ可視化
- `comprehensive_dashboard_[type]_[model].html` - 包括的ダッシュボード

#### LDA風の可視化
- `lda_style_visualization_[type]_[model].png` - LDA風可視化
- `cluster_keywords_analysis_[type]_[model].png` - キーワード分析可視化

#### クラスタ分析結果
- `cluster_titles_[type]_[model].csv` - クラスタ別タイトル分析
- `cluster_category_statistics_[type]_[model].csv` - カテゴリー統計
- `simplified_category_statistics_[type]_[model].csv` - 簡略化カテゴリー統計
- `classification_details_[type]_[model].csv` - 分類詳細

#### 統計分析結果
- `cluster_statistics_[type]_[model].txt` - クラスタ統計情報
- `anova_goal_result_[type]_[model].txt` - ANOVA分析結果
- `anova_boxplot_[type]_[model].png` - ANOVA分析可視化

#### ヒストグラム可視化
- `goal_hist_cluster[0-14]_[type]_[model].png` - 各クラスタの目標金額ヒストグラム
- `cluster_category_distribution_[type]_[model].png` - カテゴリー分布
- `simplified_category_distribution_[type]_[model].png` - 簡略化カテゴリー分布

### ファイル命名規則
- `[type]`: success（成功）, failure（失敗）, all（全データ）
- `[model]`: cbow（CBOWモデル）, sg（Skip-gramモデル）

### 例：success_cbowフォルダ内のファイル
- `interactive_clustering_success_cbow.html`
- `lda_style_visualization_success_cbow.png`
- `cluster_keywords_analysis_success_cbow.png`
- `comprehensive_dashboard_success_cbow.html`
- `anova_boxplot_success_cbow.png`
- `cluster_statistics_success_cbow.txt`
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

4. **モデルファイルが見つからない**
   - `models/`ディレクトリにWord2Vecモデルファイルが存在することを確認
   - モデルファイルが破損している場合は再学習が必要

## 注意事項

- 大量のデータを処理する場合は、十分なメモリを確保してください
- インタラクティブな可視化はブラウザで開く必要があります
- 分析結果は`interactive_results/`ディレクトリに保存されます