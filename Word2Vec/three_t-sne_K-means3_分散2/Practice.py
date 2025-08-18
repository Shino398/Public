#自分自身が作ったメソッドの呼び出し
from Words_Method import *
from CSV_Method import *
from Words_Method import *
from Group_flag_Method import *

#成功/失敗のリスト作成
data_list2 = CSV_Read("BOOSTER 詳細.csv",items_skip=True, option_dir="data", columns=[3, 4, 6])

# データの数だけ要素を持つリストを初期化
flag_list = [None] * len(data_list2)
for i, data in enumerate(data_list2):
        try:
            # 現在までの支援額
            support_list = ja_tokenize_list(data[0], "現在の支援総額\n", number=True)
            real = int(support_list[0]) if support_list else 0

            # 目標金額
            goal_list = ja_tokenize_list(data[1], "目標金額は", number=True)
            goal = int(goal_list[0])

            # 残り日数
            day_list = ja_tokenize_list(data[2], "募集終了まで残り\n", after=True)
            day = day_list[0] if day_list else ""

            if real >= goal:
                flag_list[i] = 1    # 成功
            elif day == "終了":
                flag_list[i] = 0    # 失敗
            else:
                flag_list[i] = 2    # 不明

        except Exception as e:
            print(f"エラー発生（データ {i}）: {str(e)}")
            print(f"データの内容: {data}")
            flag_list[i] = 2  # エラーの場合は不明とする

# 成功/失敗の不明なデータを削除
data = [d for i, d in enumerate(data_list2) if flag_list[i] != 2]
flag_list = [f for f in flag_list if f != 2]

# Word2Vecモデルの学習
texts = [item[0] for item in data]  # テキストデータの抽出
model = train_word2vec(texts, vector_size=100, window=5, min_count=1)

# モデルの保存
save_word2vec_model(model, "word2vec_model.bin", "models")

# テキストのベクトル化と類似度の計算
text_vectors = []
for text in texts:
    vector = get_text_vector(text)
    if vector is not None:
        text_vectors.append(vector)

# 結果の保存
results = []
for i, (text, flag) in enumerate(zip(texts, flag_list)):
    row = [text, flag]
    if i < len(text_vectors):
        row.extend(text_vectors[i])
    results.append(row)

# CSVファイルとして書き出す
CSV_Write(results, "word2vec_results.csv", [["テキスト", "成功/失敗"] + [f"次元{i+1}" for i in range(100)]], "Word")