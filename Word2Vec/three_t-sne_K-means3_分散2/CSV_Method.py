"""
    CSVファイルを読み込んだり書き込むメソッドを定義しているファイル
"""
                                                                                    
import  os, csv
import pandas as pd


def CSV_Write(body, filename, items, option_dir = "") :
    """
        CSVファイルに書き込むための関数
        :param items    : 項目名を指定する変数
        :param body     : 書き込みたい内容を指定する変数
        :param filename : 書き込み先のファイルの名前を指定する変数
        :param option_dir  : 特定のディレクトリにfilenameを保存したいときにディレクトリ名を指定する変数
    """
    #現在のディレクトリまでのパスを取得
    current_directory = os.getcwd()
    #他のディレクトリに移動する(他のディレクトリがなければ無視)
    if option_dir != "" :
        current_directory = os.path.join(current_directory, option_dir)
        #ディレクトリが存在しなければ、作成
        if not os.path.exists(current_directory) :
            os.mkdir(current_directory)

    #ファイルのPath設定
    file_path = os.path.join(current_directory, filename)

    data = []
    mode = ''
    if os.path.exists(file_path) :   # ファイルが存在する場合
        mode = 'a'      # 追記モード  
    else :  # ファイルが存在しない場合
        mode = 'w'      # 書き込みモード
        data.extend(items)   # 項目を追加


    data.extend(body) 

    # 空でない行のみをフィルタリング
    data = [row for row in data if row]  # 空でない行を残す

    #ファイルに書き込み(withを使えば、ファイルの作成・閉じるを指定しなくてもやってくれる)
    with open(file_path, mode, encoding='utf-8', newline='') as f :
        # CSVファイルのフォーマットを保つためにwriterを定義
        writer = csv.writer(f, delimiter=",", quotechar='"')

        # 既存のデータの読み込み
        existing_data = []
        if mode == 'a':  # 追記モードの場合
            with open(file_path, 'r', encoding='utf-8') as read_f:
                reader = csv.reader(read_f)
                next(reader)    #1行目は、項目のため、スキップ
                existing_data = [row for row in reader if row]  # 空でない行のみをリストに追加
        #新しいデータを追加する際に重複削除できるようにする処理
        unique_data = []
        # 既存データの二番目と三番目の要素を基準にしたセットを作成
        existing_keys = [row for row in existing_data]  # 既存データの二番目と三番目の要素をセットにする

        # 重複がない場合のみ追加
        for row in data:
            # row[0]が既存データの第一要素と等しくない場合
            if row[0] not in [key[0] for key in existing_keys]:
                unique_data.append(row)  
    
        # unique_dataがリストのリストであることを確認
        if isinstance(unique_data, list) and all(isinstance(row, list) for row in unique_data):
            # writerows()を使うことで、for文を使う必要がなくなる
            writer.writerows(unique_data)
        else:
            print("bodyはリストのリストではありません。")

def CSV_Read(filename, items_skip=False, option_dir="", columns=None, columns_ignore = None):
    """
        CSVファイルを読み込んで、横方向をリスト化したリストを返す関数
        :param filename          : 読み込みたいファイルの名前を指定する変数
        :param option_dir        : 特定のディレクトリにfilenameが保存されているときにディレクトリ名を指定する変数
        :param items_skip        : filenameから項目名を除いて読み込みたいときにTrueを指定する変数
        :param columns           : 返したい列のインデックスを指定する変数
        :param columns_ignore    : 無視したい列のインデックスを指定する変数
    """
    # フィールドの制限を増やす
    csv.field_size_limit(10000000)  

    # 現在のディレクトリまでのパスを取得
    current_directory = os.getcwd()
    # 他のディレクトリに移動する(他のディレクトリがなければ無視)
    if option_dir != "":
        current_directory = os.path.join(current_directory, option_dir)

    # ファイルのPath設定
    file_path = os.path.join(current_directory, filename)

    # ファイルの読み込み
    with open(file_path, "r", encoding="utf-8") as read_f:
        csv_reader = csv.reader(read_f)  # csv.readerを使用してイテレータを作成
        if items_skip:
            next(csv_reader)  # 1行目の項目名をスキップ

        # CSVをリストのリストに変換し、数値をint型として読み込む
        data = []
        for row in csv_reader:
            converted_row = []
            for value in row:
                # 数値に変換できる場合はint型に変換
                try:
                    converted_row.append(int(value))
                except ValueError:
                    converted_row.append(value)  # 数値に変換できない場合はそのまま
            data.append(converted_row)  # 変換した行を追加

    # 特定列のみを返す処理
    if columns is not None:
        data = [[row[i] for i in columns if i < len(row)] for row in data]
    
    # 特定列を無視して返す処理
    if columns_ignore is not None:
        data = [[row[i] for i in range(len(row)) if i not in columns_ignore] for row in data]

    return data

def save_clustering_results(data, labels, texts, title_prefix, output_dir="clustering_results"):
    """
    クラスタリング結果をCSVファイルに保存する関数
    :param data: クラスタリング対象のデータ（UMAP結果など）
    :param labels: クラスタラベル
    :param texts: 元のテキストデータ
    :param title_prefix: ファイル名のプレフィックス
    :param output_dir: 出力ディレクトリ
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 結果データの作成
    results_data = []
    for i, (text, label) in enumerate(zip(texts, labels)):
        results_data.append({
            'インデックス': i,
            'クラスタID': int(label),
            'テキスト': text,
            'UMAP_X': float(data[i, 0]) if data.shape[1] >= 1 else None,
            'UMAP_Y': float(data[i, 1]) if data.shape[1] >= 2 else None
        })
    
    # 結果CSVファイルの保存
    results_filename = f"{title_prefix.replace(' ', '_').replace('(', '').replace(')', '')}_clustering_results.csv"
    results_path = os.path.join(output_dir, results_filename)
    
    df_results = pd.DataFrame(results_data)
    df_results.to_csv(results_path, index=False, encoding='utf-8-sig')
    print(f"クラスタリング結果を保存しました: {results_path}")
    
    # クラスタ統計情報の作成
    cluster_stats = []
    unique_labels = sorted(set(labels))
    
    for label in unique_labels:
        cluster_texts = [text for text, l in zip(texts, labels) if l == label]
        cluster_count = len(cluster_texts)
        cluster_ratio = (cluster_count / len(texts)) * 100
        
        cluster_stats.append({
            'クラスタID': int(label),
            'サンプル数': cluster_count,
            '割合(%)': round(cluster_ratio, 2),
            '代表テキスト1': cluster_texts[0][:100] + "..." if cluster_texts else "",
            '代表テキスト2': cluster_texts[1][:100] + "..." if len(cluster_texts) > 1 else ""
        })
    
    # 統計情報CSVファイルの保存
    stats_filename = f"{title_prefix.replace(' ', '_').replace('(', '').replace(')', '')}_cluster_statistics.csv"
    stats_path = os.path.join(output_dir, stats_filename)
    
    df_stats = pd.DataFrame(cluster_stats)
    df_stats.to_csv(stats_path, index=False, encoding='utf-8-sig')
    print(f"クラスタ統計情報を保存しました: {stats_path}")
    
    return results_path, stats_path