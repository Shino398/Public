"""
    Word2Vecを使用したクラスタリングのメソッドをまとめたファイル
"""
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt
import numpy as np
import japanize_matplotlib
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from Words_Method import ja_tokenize_wati
import pandas as pd
import os
import umap
from pyclustering.cluster.xmeans import xmeans
from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer
from collections import Counter

# numpy.warningsエラーを回避するためのパッチ
import warnings
if not hasattr(np, 'warnings'):
    np.warnings = warnings

def get_text_vector(text, model):
    """
        テキストの平均ベクトルを取得する関数
        :param text  : ベクトルを取得したいテキスト
        :param model : Word2Vecモデル
        :return : テキストの平均ベクトル
    """
    # テキストを分かち書き
    words = ja_tokenize_wati(text)
    
    # 各単語のベクトルを取得
    vectors = []
    for word in words:
        try:
            vector = model.wv[word]
            vectors.append(vector)
        except KeyError:
            continue
    
    if not vectors:
        return None
    
    # 平均ベクトルを計算
    return np.mean(vectors, axis=0)

def find_optimal_clusters(data, max_clusters=15):
    """
    最適なクラスタ数を自動的に見つける関数
    :param data: クラスタリング対象のデータ
    :param max_clusters: 試行する最大クラスタ数
    :return: 最適なクラスタ数
    """
    # データの標準化
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # エルボー法
    distortions = []
    K = range(1, max_clusters + 1)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data_scaled)
        distortions.append(kmeans.inertia_)

    # エルボー法の結果をプロット
    plt.figure(figsize=(10, 5))
    plt.plot(K, distortions, 'bx-')
    plt.xlabel('k')
    plt.ylabel('Distortion')
    plt.title('Elbow Method')
    plt.show()

    # 各種クラスタリング評価指標の計算
    silhouette_scores = []
    calinski_scores = []
    davies_scores = []
    
    for k in range(2, max_clusters + 1):
        # K-meansクラスタリング
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(data_scaled)
        
        # 各種スコアの計算
        silhouette_scores.append(silhouette_score(data_scaled, labels))
        calinski_scores.append(calinski_harabasz_score(data_scaled, labels))
        davies_scores.append(davies_bouldin_score(data_scaled, labels))

    # 各種スコアのプロット
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(range(2, max_clusters + 1), silhouette_scores, 'bx-')
    plt.xlabel('k')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis')
    
    plt.subplot(1, 3, 2)
    plt.plot(range(2, max_clusters + 1), calinski_scores, 'rx-')
    plt.xlabel('k')
    plt.ylabel('Calinski-Harabasz Score')
    plt.title('Calinski-Harabasz Analysis')
    
    plt.subplot(1, 3, 3)
    plt.plot(range(2, max_clusters + 1), davies_scores, 'gx-')
    plt.xlabel('k')
    plt.ylabel('Davies-Bouldin Score')
    plt.title('Davies-Bouldin Analysis')
    
    plt.tight_layout()
    plt.show()

    # 階層的クラスタリングのデンドログラム
    plt.figure(figsize=(10, 7))
    Z = linkage(data_scaled, method='ward')
    dendrogram(Z, truncate_mode='level', p=5)
    plt.title('Hierarchical Clustering Dendrogram')
    plt.xlabel('Sample Index')
    plt.ylabel('Distance')
    plt.show()

    # 最適なクラスタ数を決定
    # 各指標のスコアを正規化
    def normalize_scores(scores):
        min_score = min(scores)
        max_score = max(scores)
        return [(score - min_score) / (max_score - min_score) for score in scores]

    norm_silhouette = normalize_scores(silhouette_scores)
    norm_calinski = normalize_scores(calinski_scores)
    norm_davies = normalize_scores(davies_scores)

    # 総合スコアの計算
    optimal_k = 2
    max_score = -1

    for k in range(2, max_clusters + 1):
        idx = k - 2
        # エルボー法のスコア（歪みの減少率）
        if k > 2:
            distortion_reduction = (distortions[k-2] - distortions[k-1]) / distortions[k-2]
        else:
            distortion_reduction = 1

        # 重み付けされた総合スコア
        combined_score = (
            0.3 * distortion_reduction +
            0.3 * norm_silhouette[idx] +
            0.2 * norm_calinski[idx] +
            0.2 * (1 - norm_davies[idx])  # Davies-Bouldinスコアは小さいほど良い
        )

        if combined_score > max_score:
            max_score = combined_score
            optimal_k = k

    return optimal_k

def extract_cluster_keywords(cluster_texts, model, top_n=10):
    """
    クラスタの特徴的な単語を抽出する関数
    :param cluster_texts: クラスタに属するテキストのリスト
    :param model: Word2Vecモデル
    :param top_n: 抽出する上位単語数
    :return: 特徴的な単語とその頻度の辞書
    """
    all_words = []
    for text in cluster_texts:
        words = ja_tokenize_wati(text)
        all_words.extend(words)
    
    # 単語の頻度をカウント
    word_counts = Counter(all_words)
    
    # モデルに存在する単語のみを抽出
    valid_words = {word: count for word, count in word_counts.items() if word in model.wv}
    
    # 頻度順にソートして上位N個を取得
    top_words = dict(sorted(valid_words.items(), key=lambda x: x[1], reverse=True)[:top_n])
    
    return top_words

def perform_xmeans_clustering(data, title_prefix, model, output_dir="clustering_results"):
    """
        Word2Vecモデルを使用してx-meansクラスタリングを実行する関数
        :param data         : クラスタリング対象のテキストリスト
        :param title_prefix : グラフのタイトルプレフィックス
        :param model        : Word2Vecモデル
        :param output_dir   : 結果を保存するディレクトリ
    """
    if not data:
        print(f"{title_prefix}のデータがありません")
        return

    # 出力ディレクトリの作成
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 文章ベクトルに変換
    print(f"{title_prefix}のエンコード開始")
    embeddings = []
    valid_indices = []  # 有効なベクトルに対応する元データのインデックス
    for idx, text in enumerate(data):
        vector = get_text_vector(text, model)
        if vector is not None:
            embeddings.append(vector)
            valid_indices.append(idx)
    embeddings = np.array(embeddings)
    print(f"{title_prefix}のエンコード完了:", embeddings.shape)

    # データの形状を確認して必要に応じて修正
    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)

    # データの標準化
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    # UMAPによる次元圧縮
    print("\nUMAPによる次元圧縮開始")
    reducer = umap.UMAP(
        n_components=2,
        random_state=42,
        n_neighbors=15,
        min_dist=0.1
    )
    embeddings_umap = reducer.fit_transform(embeddings_scaled)

    # x-meansクラスタリング
    print("\nx-meansクラスタリング開始")
    initial_centers = kmeans_plusplus_initializer(embeddings_scaled, 2).initialize()
    xmeans_instance = xmeans(embeddings_scaled, initial_centers)
    xmeans_instance.process()
    clusters = xmeans_instance.get_clusters()
    centers = xmeans_instance.get_centers()

    # クラスタラベルの作成
    labels = np.zeros(len(embeddings_scaled))
    for i, cluster in enumerate(clusters):
        labels[cluster] = i

    # クラスタごとの特徴を分析
    cluster_texts = {i: [] for i in range(len(clusters))}
    cluster_indices = {i: [] for i in range(len(clusters))}
    
    for idx, cluster in enumerate(labels):
        cluster_texts[int(cluster)].append(data[valid_indices[idx]])
        cluster_indices[int(cluster)].append(valid_indices[idx])

    print(f"\n{title_prefix}のクラスタ分析結果:")
    for cluster_id, texts in cluster_texts.items():
        print(f"\nクラスタ {cluster_id}:")
        print(f"サンプル数: {len(texts)}")
        print("代表的なテキスト:")
        for text in texts[:2]:
            print(f"- {text[:100]}...")
    
    # CSVファイルに結果を保存
    csv_filename = f"{title_prefix.replace(' ', '_').replace('(', '').replace(')', '')}_clustering_results.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    
    # 結果データフレームの作成
    results_data = []
    for idx, (text_idx, cluster_id) in enumerate(zip(valid_indices, labels)):
        results_data.append({
            'データインデックス': text_idx,
            'クラスタID': int(cluster_id),
            'UMAP_X': embeddings_umap[idx, 0],
            'UMAP_Y': embeddings_umap[idx, 1],
            'テキスト': data[text_idx][:500] + "..." if len(data[text_idx]) > 500 else data[text_idx]
        })
    
    df_results = pd.DataFrame(results_data)
    df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\nクラスタリング結果を保存しました: {csv_path}")

    # クラスタ統計情報のCSVファイルを作成
    cluster_stats = []
    for cluster_id in range(len(clusters)):
        cluster_size = len(cluster_texts[cluster_id])
        cluster_stats.append({
            'クラスタID': cluster_id,
            'サンプル数': cluster_size,
            '割合(%)': round(cluster_size / len(valid_indices) * 100, 2)
        })
    
    stats_filename = f"{title_prefix.replace(' ', '_').replace('(', '').replace(')', '')}_cluster_statistics.csv"
    stats_path = os.path.join(output_dir, stats_filename)
    df_stats = pd.DataFrame(cluster_stats)
    df_stats.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"クラスタ統計情報を保存しました: {stats_path}")

    # クラスタの特徴的な単語を抽出してCSVファイルに保存
    cluster_keywords = []
    for cluster_id in range(len(clusters)):
        if cluster_texts[cluster_id]:  # クラスタにテキストが存在する場合
            keywords = extract_cluster_keywords(cluster_texts[cluster_id], model, top_n=15)
            for rank, (word, count) in enumerate(keywords.items(), 1):
                cluster_keywords.append({
                    'クラスタID': cluster_id,
                    'ランク': rank,
                    '単語': word,
                    '出現回数': count,
                    'クラスタ内サンプル数': len(cluster_texts[cluster_id])
                })
    
    keywords_filename = f"{title_prefix.replace(' ', '_').replace('(', '').replace(')', '')}_cluster_keywords.csv"
    keywords_path = os.path.join(output_dir, keywords_filename)
    df_keywords = pd.DataFrame(cluster_keywords)
    df_keywords.to_csv(keywords_path, index=False, encoding='utf-8-sig')
    print(f"クラスタ特徴単語を保存しました: {keywords_path}")

    # 可視化（UMAP使用）
    plt.figure(figsize=(15, 10))
    scatter = plt.scatter(embeddings_umap[:, 0], embeddings_umap[:, 1], c=labels, cmap="tab10", alpha=0.6)
    plt.title(f"{title_prefix} - Word2Vec + UMAP + x-meansクラスタリング", fontsize=14)
    plt.xlabel("UMAP次元1", fontsize=12)
    plt.ylabel("UMAP次元2", fontsize=12)
    plt.colorbar(scatter, label="クラスタID")
    plt.grid(True, alpha=0.3)
    
    # グラフを保存
    plot_filename = f"{title_prefix.replace(' ', '_').replace('(', '').replace(')', '')}_clustering_plot.png"
    plot_path = os.path.join(output_dir, plot_filename)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"クラスタリング可視化を保存しました: {plot_path}")
    plt.show()

def perform_clustering(data, title_prefix, model):
    """
        Word2Vecモデルを使用してクラスタリングを実行する関数
        :param data         : クラスタリング対象のテキストリスト
        :param title_prefix : グラフのタイトルプレフィックス
        :param model        : Word2Vecモデル
    """
    if not data:
        print(f"{title_prefix}のデータがありません")
        return

    # 文章ベクトルに変換
    print(f"{title_prefix}のエンコード開始")
    embeddings = []
    for text in data:
        vector = get_text_vector(text, model)
        if vector is not None:
            embeddings.append(vector)
    embeddings = np.array(embeddings)
    print(f"{title_prefix}のエンコード完了:", embeddings.shape)

    # データの形状を確認して必要に応じて修正
    if len(embeddings.shape) == 1:
        embeddings = embeddings.reshape(1, -1)

    # データの標準化
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)

    # t-SNEで次元圧縮とクラスタリング
    print("\nt-SNEによる次元圧縮とクラスタリング開始")
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=min(30, len(embeddings)-1),
        n_iter=2000,  # 反復回数を増やす
        learning_rate='auto',
        metric='euclidean',
        init='pca'  # PCA初期化を使用
    )
    embeddings_2d = tsne.fit_transform(embeddings_scaled)

    # 最適なクラスタ数を自動的に見つける
    print("\n最適なクラスタ数の探索:")
    best_n_clusters = find_optimal_clusters(embeddings_2d)
    print(f"最適なクラスタ数: {best_n_clusters}")

    # 階層的クラスタリングの実行
    clustering = AgglomerativeClustering(
        n_clusters=best_n_clusters,
        linkage='ward'
    )
    final_labels = clustering.fit_predict(embeddings_2d)

    # クラスタごとの特徴を分析
    cluster_texts = {i: [] for i in range(best_n_clusters)}
    for idx, cluster in enumerate(final_labels):
        cluster_texts[cluster].append(data[idx])

    print(f"\n{title_prefix}のクラスタ分析結果:")
    for cluster_id, texts in cluster_texts.items():
        print(f"\nクラスタ {cluster_id}:")
        print(f"サンプル数: {len(texts)}")
        print("代表的なテキスト:")
        for text in texts[:2]:
            print(f"- {text[:100]}...")

    # 可視化
    plt.figure(figsize=(15, 10))
    scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=final_labels, cmap="tab10", alpha=0.6)

    plt.title(f"{title_prefix} - Word2Vec + t-SNEクラスタリング", fontsize=14)
    plt.xlabel("t-SNE次元1", fontsize=12)
    plt.ylabel("t-SNE次元2", fontsize=12)
    plt.colorbar(scatter, label="クラスタID")
    plt.grid(True, alpha=0.3)
    plt.show() 