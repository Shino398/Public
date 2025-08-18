"""
    文章を処理するメソッドをまとめたファイル
"""
import MeCab
import os
import re
import numpy as np
from gensim.models import Word2Vec
from gensim.models import KeyedVectors
import pickle
from janome.tokenizer import Tokenizer

# Word2Vecモデルを保存するためのグローバル変数
word2vec_model = None

def preprocess_text(text):
    """テキストの前処理を行う関数"""
    # 特殊文字の削除（伸ばし棒や日本語の重要な記号は除外しない）
    # 除去しない記号例：々、ヶ、ゝ、ゞ、ー、～、・、＝、！、？、…、‥、「」
    # 除去する記号のみを明示的に指定
    text = re.sub(r'[【】()（）\[\]{}［］]', '', text)
    # 連続する空白を1つに
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def ja_tokenize_list(text, start, number=False, Eng=False, after=False):
    """
        日本語のテキストから特定の単語を抽出する関数
        :param text    : 解析対象のテキスト
        :param start   : 開始文字 or 抽出文字
        :param number  : True=開始文字以降の数値のみ抽出（省略可）
        :param Eng     : True=開始文字以降の英単語のみ抽出（省略可）
        :param after   : True=開始文字以降の文字列を抽出（省略可）
        :return : 抽出した単語のリスト
    """
    
    result = []
    
    
    if start in text:
        # start以降の文字列を取得
        after_start = text[text.index(start) + len(start):]
        
        # 数値のみを抽出する場合
        if number:
            # カンマを除去してから数値を抽出
            after_start = after_start.replace(',', '')
            numbers = re.findall(r'\d+', after_start)
            if numbers:
                result.extend(numbers)
        # 英単語のみを抽出する場合
        elif Eng:
            words = re.findall(r'[a-zA-Z]+', after_start)
            result.extend(words)
        # start以降の文字列を抽出する場合
        elif after:
            result.append(after_start.strip())
        # 通常の場合（startの文字そのものを抽出）
        else:
            result.append(start)
    
    return result

#分かち書きデータを記憶しておく変数を定義
wt0 = None

def ja_tokenize_wati(texts, s_what = "", pos_tags = ['名詞', '形容詞']) :
    """
        日本語のテキストから指定された品詞を抽出して分かち書きの文字列を作成する関数
        :param texts      : 解析対象のテキスト
        :param s_what     : 分割文字（省略可）
        :param pos_tags   : 抽出する品詞のリスト（省略可、デフォルトは名詞と形容詞）
        :return : 分かち書きの文字列
    """
    res = []
    #テキストをs_whatで分割
    if s_what:  # s_whatが空でない場合のみ分割
        words = texts.split(s_what)
    else:
        words = [texts]  # s_whatが空の場合は、全体を1つの要素としてリストにする
    tokenizer = Tokenizer()  # Tokenizerのインスタンスを作成
    for word in words :
        malist = tokenizer.tokenize(word)  # インスタンスを使ってtokenizeメソッドを呼び出す
        for tok in malist :
            #品詞を、[,]で分割(listは単語の推測が高い順に並んでいる)
            ps = tok.part_of_speech.split(",")[0]
            #指定された品詞以外は無視
            if not ps in pos_tags : continue
            #格納する単語の処理
            w = tok.base_form
            if w == "*" or w == "" : w = tok.surface
            if w == "" or w == s_what : continue
            
            # 日本語、英語の文字、数字（小数点を含む）のみを残す
            w = re.sub(r'[^ぁ-んァ-ン一-龥a-zA-Z0-9.]', '', w)  # 日本語、英語、数字、小数点以外の文字を除外
            
            # 小数点が含まれる数値の形式を確認([.]という文字を含ませたくない)
            if re.match(r'^\d+(\.\d+)?$', w) or re.match(r'^[ぁ-んァ-ン一-龥a-zA-Z]+$', w):
                res.append(w)  # 数値または日本語・英語の単語のみ追加
    return res

def train_word2vec(texts, vector_size=100, window=5, min_count=1, workers=4, sg=0, pos_tags=['名詞', '形容詞'], epochs=5, alpha=0.025):
    """
        Word2Vecモデルを学習する関数
        :param texts       : 学習用のテキストリスト
        :param vector_size : 単語ベクトルの次元数
        :param window      : コンテキストウィンドウのサイズ
        :param min_count   : 単語の最小出現回数
        :param workers     : 並列処理の数
        :param sg         : 0=CBOW, 1=Skip-gram
        :param pos_tags   : 抽出する品詞のリスト
        :param epochs     : 学習回数
        :param alpha      : 学習率
        :return : 学習済みのWord2Vecモデル
    """
    global word2vec_model
    
    # テキストを分かち書きして単語リストを作成
    tokenized_texts = [ja_tokenize_wati(text, pos_tags=pos_tags) for text in texts]
    
    # Word2Vecモデルの学習
    model = Word2Vec(sentences=tokenized_texts,
                    vector_size=vector_size,
                    window=window,
                    min_count=min_count,
                    workers=workers,
                    sg=sg,
                    epochs=epochs,
                    alpha=alpha)
    
    word2vec_model = model
    return model

def save_word2vec_model(model, filename, option_dir=""):
    """
        Word2Vecモデルを保存する関数
        :param model      : 保存するWord2Vecモデル
        :param filename   : 保存先のファイル名
        :param option_dir : 保存先のディレクトリ（省略可）
    """
    current_directory = os.getcwd()
    if option_dir != "":
        current_directory = os.path.join(current_directory, option_dir)
        if not os.path.exists(current_directory):
            os.mkdir(current_directory)
    
    file_path = os.path.join(current_directory, filename)
    model.save(file_path)

def load_word2vec_model(filename, option_dir=""):
    """
        Word2Vecモデルを読み込む関数
        :param filename   : 読み込むファイル名
        :param option_dir : ファイルのあるディレクトリ（省略可）
        :return : 読み込んだWord2Vecモデル
    """
    global word2vec_model
    
    current_directory = os.getcwd()
    if option_dir != "":
        current_directory = os.path.join(current_directory, option_dir)
    
    file_path = os.path.join(current_directory, filename)
    model = Word2Vec.load(file_path)
    word2vec_model = model
    return model

def get_word_vector(word):
    """
        単語のベクトルを取得する関数
        :param word : ベクトルを取得したい単語
        :return : 単語のベクトル（存在しない場合はNone）
    """
    global word2vec_model
    if word2vec_model is None:
        return None
    try:
        return word2vec_model.wv[word]
    except KeyError:
        return None

def get_similar_words(word, topn=10):
    """
        類似単語を取得する関数
        :param word : 類似単語を取得したい単語
        :param topn : 取得する類似単語の数
        :return : 類似単語とその類似度のリスト
    """
    global word2vec_model
    if word2vec_model is None:
        return None
    try:
        return word2vec_model.wv.most_similar(word, topn=topn)
    except KeyError:
        return None

def get_text_vector(text):
    """
        テキストの平均ベクトルを取得する関数
        :param text : ベクトルを取得したいテキスト
        :return : テキストの平均ベクトル
    """
    words = ja_tokenize_wati(text)
    vectors = []
    for word in words:
        vector = get_word_vector(word)
        if vector is not None:
            vectors.append(vector)
    
    if not vectors:
        return None
    
    return np.mean(vectors, axis=0)

def calculate_similarity(text1, text2):
    """
        2つのテキスト間の類似度を計算する関数
        :param text1 : 比較するテキスト1
        :param text2 : 比較するテキスト2
        :return : コサイン類似度（-1から1の間の値）
    """
    vec1 = get_text_vector(text1)
    vec2 = get_text_vector(text2)
    
    if vec1 is None or vec2 is None:
        return None
    
    # コサイン類似度の計算
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0
    
    return np.dot(vec1, vec2) / (norm1 * norm2)

def wati_File_Write(texts,  filename, s_what = "", option_dir = "", append = False) :
    """
        日本語のテキストを「名詞, 形容詞」を抽出して分かち書きしてファイルに保存する関数
        :param texts      : 解析対象のテキスト
        :param filename   : 出力ファイル名
        :param s_what     : 分割文字（省略可）
        :param option_dir : 出力ディレクトリ（省略可）
        :param append     : True=追記モード（省略可）
    """
    #textを分かち書き
    wt = ja_tokenize_wati(texts, s_what)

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


    #ファイルに書き込み(追記モードの処理も必要に応じて行う)
    with open(file_path, 'a' if append else 'w', encoding='utf-8') as f :
        f.write(wt)

"""
    ここからはBoW(Bag of Words)の処理
    実際に使用するときには、「register_dic」「count_freq」を基本的に使えばよい。
"""

#語句IDを管理する辞書を定義
word_dic = {"_MAX" : 0}

#無視する単語のリストを定義
words_ignore = []

def text_to_ids(text) :
    """
        テキストを語句ごとに区切り、語句IDの辞書を作成する関数
        :param text : 対象テキスト
        :return : 語句IDの辞書
    """

    #両端の空白を削除
    text = text.strip()
    #単語に分割
    words = text.split(' ')

    result = []

    #語句IDの生成
    for n in words :
        #両端の空白を削除
        n = n.strip()
        #何もなければ無視
        if n == "" : continue
        if not n in word_dic :
            #語句IDになければword_dicに新しく要素を追加
            w_id = word_dic[n] = word_dic["_MAX"]
            #IDを一意にするために加算
            word_dic["_MAX"] += 1
        else :
            #語句IDの割り当て
            w_id = word_dic[n]
        #語句IDの格納
        result.append(w_id)
    
    return result

def register_dic(filename, option_dir = "", ids = False, include_max_in_map = False) :
    """
        分かち書きされたファイルを読み込んで、語句IDの辞書に全部の単語を登録する関数
        :param filename         : 入力ファイル名
        :param option_dir      : 入力ディレクトリ（省略可）
        :param ids             : True=ID情報も返す（省略可）
        :param include_max_in_map : True=word_id_mapに_MAXを含める（省略可）
        :return : (語句IDのリスト, 単語と語句IDのマッピング辞書)のリスト
    """

    #現在のディレクトリまでのパスを取得
    current_directory = os.getcwd()
    #特定のディレクトリに移動する(特定のディレクトリがなければ無視)
    if option_dir != "" :
        current_directory = os.path.join(current_directory, option_dir)
    
    #ファイルのPath設定
    file_path = os.path.join(current_directory, filename)

    #ファイルを読み込んで固定長シーケンスの語句IDを作成
    with open(file_path, "r", encoding="utf-8") as f :
        text = f.read()
        text_to_ids(text)

    # word_id_mapの作成
    if include_max_in_map:
        word_id_map = word_dic.copy()
    else:
        word_id_map = {k: v for k, v in word_dic.items() if k != "_MAX"}

    # word_idの作成
    if ids:
        word_id = [k for k in word_dic.keys()]
    else:
        word_id = [k for k in word_id_map.keys() if k != "_MAX"]

    return word_id_map, word_id

def count_file_freq(filename, option_dir = "") :
    """
       分かち書きされたファイルの中の単語出現回数を数える関数
       :param filename   : 入力ファイル名
       :param option_dir : 入力ディレクトリ（省略可）
       :return : 語句IDとその単語出現回数の辞書
    """
    #現在のディレクトリまでのパスを取得
    current_directory = os.getcwd()
    #特定ののディレクトリに移動する(特定のディレクトリがなければ無視)
    if option_dir != "" :
        current_directory = os.path.join(current_directory, option_dir)
    
    #ファイルのPath設定
    file_path = os.path.join(current_directory, filename)

    #カウント変数の初期化
    cnt = [0 for n in range(word_dic["_MAX"])]

    #ファイルを読み込んで単語を数える
    with open(file_path, "r", encoding="utf-8") as f :
        text = f.read().strip()
        words = text.split(' ')  # テキストを単語に分割
        for word in words:
            if word in word_dic:  # word_dicに存在する場合のみカウント
                w_id = word_dic[word]
                cnt[w_id] += 1
    
    # カウント結果を辞書形式に変換
    count_dict = {id_num: count for id_num, count in enumerate(cnt)}
    
    return count_dict

def flag_freq(text) :
    """
        テキストの中に語句IDの単語の存在(1,0)を格納した辞書を作成する関数
        :param text : 解析対象テキスト
        :return : 語句IDとその単語の存在(1,0)の辞書
    """
    #textを分かち書きする
    wt = ja_tokenize_wati(text)

    #フラグ変数の初期化
    flag = [0 for n in range(word_dic["_MAX"])]

    #wtの中にword_dicの辞書内の単語があるかどうかを調べる
    words = wt.split(' ')  # テキストを単語に分割
    for word in words :
        if word in word_dic :  # word_dicに存在する場合のみIDを取得
            w_id = word_dic[word]
            flag[w_id] = 1  # IDに基づいてフラグを設定

    # 結果を辞書形式に変換
    flag_dict = {id_num: count for id_num, count in enumerate(flag)} 

    return flag_dict

def count_freq(text) :
    """
        テキストの中に語句IDの単語を数えて格納した辞書を作成する関数
        :param text    : 解析対象テキスト
        :return        : 語句IDとその語句のカウント数の辞書
    """
    #textを分かち書きする
    wt = ja_tokenize_wati(text)

    #フラグ変数の初期化
    cnt = [0 for n in range(word_dic["_MAX"])]

    #wtの中にword_dicの辞書内の単語があるかどうかを調べる
    words = wt.split(' ')  # テキストを単語に分割
    for word in words :
        if word in word_dic :  # word_dicに存在する場合のみIDを取得
            w_id = word_dic[word]
            cnt[w_id] += 1  # IDに基づいてフラグを設定

    # 結果を辞書形式に変換
    count_dict = {id_num: count for id_num, count in enumerate(cnt)} 

    return count_dict

def extraction_propotion(filename, percent, option_dir = "", rate = False):
    """
        出現頻度の低い単語を除外する関数(総割合)
        :param filename    : 入力ファイル名
        :param percent     : 含める割合（0.00～1.00）
        :param option_dir  : 入力ディレクトリ（省略可）
        :param rate        : True=extraction_rateを実行する（省略可）
        :return : 各確率でソートされた語句IDの辞書
    """
    # 単語の出現頻度をカウント
    wt_count = count_file_freq(filename, option_dir)

    # 単語の出現率を計算
    pro_list = {"_MAX": word_dic["_MAX"]}   # _MAXのみ記録したリストを定義
    total_words = sum(v for k, v in wt_count.items() if k != "_MAX")
    count_list = list(wt_count.values())
    word_list = list(word_dic.keys())
    for word, num in zip(word_list, count_list):  # zipを使用して複数のリストを同時にループ
        if word != "_MAX" : 
            probability = num / total_words   # 確率の計算
            pro_list[word] = probability      # 確率を辞書に追加
    
    # 更新されたword_dicの単語のみを含むようにソート
    sorted_pro_words = sorted([(k, v) for k, v in pro_list.items() 
                                if k in word_dic and k != "_MAX"], 
                                key=lambda x: x[1], 
                                reverse=True)

    # _MAXを先頭に追加してから他のソートされた要素を追加
    sorted_dict = {"_MAX": word_dic["_MAX"]}
    # ソートされた要素を追加
    sorted_dict.update(dict(sorted_pro_words))

    pro_list =  sorted_dict
    
    # 出現頻度の低い単語を除外
    current_percent = 0.0
    for word, pro in pro_list.items():
        if word != "_MAX" :
            current_percent += pro
        else :
            continue    #　_MAXは無視
        try:
            if float(current_percent) <= float(percent):  
                continue  # 出現頻度の高いものは、スキップ
        except ValueError as e:
            print(f"警告: 数値比較エラー - word: {word}, pro: {pro}")
            continue


        # 語句IDの辞書からkeyの削除とvalueの更新
        n = int(word_dic[word]) + 1    # id情報の取得
        del word_dic[word]             # 語句IDからwordを除外
        word_list.remove(word)           # id_listからwordを除外



        while n < word_dic["_MAX"]:
            word_dic[word_list[n]] -= 1  # valueを更新
            n += 1                     # nの更新         
        word_dic["_MAX"] -= 1          # 語句IDの総数を更新
        global wt0  # グローバル変数であることを明示
        wt0 = [w for w in wt0 if w in word_dic]  # word_dicに存在する単語のみを保持
    
    

    if rate :
        result_pro = {k: v for k, v in pro_list.items() if k in word_dic}
        # _MAXは必要に応じて追加
        result_pro["_MAX"] = word_dic["_MAX"]

        return word_list, result_pro
    else :
        sorted_pro_words = sorted([(k, v) for k, v in pro_list.items() 
                                if k in word_dic and k != "_MAX"], 
                                key=lambda x: x[1], 
                                reverse=True)
    
        # _MAXを先頭に追加してから他のソートされた要素を追加
        result_dict = {"_MAX": word_dic["_MAX"]}
        # ソートされた要素を追加
        result_dict.update(dict(sorted_pro_words))
        return result_dict
 
def extraction_rate(filename, rate, option_dir = "", propotion = 1.00):
    """
        出現頻度の低い単語を除外する関数(各割合)
        :param filename    : 入力ファイル名
        :param rate        : 除外する割合（0.00～1.00）
        :param option_dir  : 入力ディレクトリ（省略可）
        :param propotion   : extraction_propotionに渡すpercent（省略可）
        :return : 各確率でソートされた語句IDの辞書
    """
    
    # 確率の計算
    word_list, pro_list = extraction_propotion(filename, propotion, option_dir, rate = True)
    
    # 出現頻度の低い単語を除外
    for word, pro in pro_list.items():
        try:
            if float(pro) > float(rate):  # percentとproを両方floatに変換
                continue  # 出現頻度の高いものは、スキップ
        except ValueError as e:
            print(f"警告: 数値比較エラー - word: {word}, pro: {pro}")
            continue
        
        # 語句IDの辞書からkeyの削除とvalueの更新
        n = int(word_dic[word]) + 1    # id情報の取得
        del word_dic[word]             # 語句IDからwordを除外
        word_list.remove(word)           # id_listからwordを除外
        while n < word_dic["_MAX"]:
            word_dic[word_list[n]] -= 1  # valueを更新
            n += 1                     # nの更新         
        word_dic["_MAX"] -= 1          # 語句IDの総数を更新
        global wt0  # グローバル変数であることを明示
        wt0 = [w for w in wt0 if w in word_dic]  # word_dicに存在する単語のみを保持
    
    # return word_dic
    
    # 更新されたword_dicの単語のみを含むようにソート
    sorted_pro_words = sorted([(k, v) for k, v in pro_list.items() 
                          if k in word_dic and k != "_MAX"], 
                          key=lambda x: x[1], 
                          reverse=True)
    
    # _MAXを先頭に追加してから他のソートされた要素を追加
    result_dict = {"_MAX": word_dic["_MAX"]}
    # ソートされた要素を追加
    result_dict.update(dict(sorted_pro_words))
    
    return result_dict

def extraction(items, Join = False):
    """
        ネストされたリストから全ての要素を再帰的に抽出して1次元リストを作成する関数
        :param items : 対象リスト
        :param Join  : True=カンマ区切りで結合（省略可）
        :return : 1次元のリスト
    """
    def flatten(lst):
        result = []
        for item in lst:
            if isinstance(item, (list, tuple)):
                result.extend(flatten(item))
            else:
                result.append(item)
        return result

    # リストを完全にフラット化
    res = flatten(items)
    
    # [,]で結合する処理(オプション)
    if Join:
        res = ','.join(str(x) for x in res)
    
    return res

def is_semantically_related(word1, word2):
    """
    2つの単語が意味的に関連しているかどうかを判断する関数
    :param word1: 単語1
    :param word2: 単語2
    :return: 関連している場合はTrue
    """
    try:
        tokenizer = Tokenizer()
        tokens1 = list(tokenizer.tokenize(word1))
        tokens2 = list(tokenizer.tokenize(word2))
        
        if not tokens1 or not tokens2:
            return False
            
        pos1 = tokens1[0].part_of_speech.split(',')[0]
        pos2 = tokens2[0].part_of_speech.split(',')[0]
        return pos1 == pos2
    except Exception as e:
        print(f"警告: 品詞判定中にエラーが発生しました - {str(e)}")
        return False

def evaluate_model(model, test_words):
    """
    モデルの性能を評価する関数
    :param model: Word2Vecモデル
    :param test_words: テスト用の単語リスト
    :return: 評価結果
    """
    # 過学習のチェック
    overfitting_results = check_overfitting(model, test_words)
    overfitting_score = np.mean([r['variance'] for r in overfitting_results])
    
    # 学習不足のチェック
    underfitting_results = check_underfitting(model, test_words)
    underfitting_score = np.mean([r['avg_similarity'] for r in underfitting_results])
    
    # ノイズのチェック
    noise_results = check_noise(model, test_words)
    noise_score = np.mean([r['unrelated_count'] for r in noise_results])
    
    # 評価結果の出力
    print("\nモデル評価結果:")
    print(f"過学習スコア: {overfitting_score:.3f}")
    print(f"学習不足スコア: {underfitting_score:.3f}")
    print(f"ノイズスコア: {noise_score:.3f}")
    
    # 改善提案
    if overfitting_score > 0.1:
        print("\n過学習の可能性があります。以下の調整を検討してください：")
        print("- min_countを大きくする")
        print("- epochsを減らす")
        print("- alphaを小さくする")
    
    if underfitting_score < 0.5:
        print("\n学習が不十分な可能性があります。以下の調整を検討してください：")
        print("- epochsを増やす")
        print("- alphaを大きくする")
        print("- vector_sizeを大きくする")
    
    if noise_score > 2:
        print("\nノイズが多い可能性があります。以下の調整を検討してください：")
        print("- min_countを大きくする")
        print("- windowを小さくする")
    
    return {
        'overfitting_score': overfitting_score,
        'underfitting_score': underfitting_score,
        'noise_score': noise_score
    }

def check_noise(model, test_words):
    """
    ノイズをチェックする関数
    :param model: Word2Vecモデル
    :param test_words: テスト用の単語リスト
    :return: ノイズの可能性を示す指標
    """
    results = []
    for word in test_words:
        try:
            # 類似単語を取得
            similar_words = model.wv.most_similar(word, topn=5)
            # 意味的に無関係な単語の数をカウント
            unrelated_count = sum(1 for w, _ in similar_words if not is_semantically_related(word, w))
            results.append({
                'word': word,
                'unrelated_count': unrelated_count,
                'similar_words': similar_words
            })
        except KeyError:
            continue
    
    return results

def check_underfitting(model, test_words):
    """
    学習不足をチェックする関数
    :param model: Word2Vecモデル
    :param test_words: テスト用の単語リスト
    :return: 学習不足の可能性を示す指標
    """
    results = []
    for word in test_words:
        try:
            # 類似単語を取得
            similar_words = model.wv.most_similar(word, topn=5)
            # 平均類似度を計算
            avg_similarity = np.mean([sim for _, sim in similar_words])
            results.append({
                'word': word,
                'avg_similarity': avg_similarity,
                'similar_words': similar_words
            })
        except KeyError:
            continue
    
    return results

def check_overfitting(model, test_words):
    """
    過学習をチェックする関数
    :param model: Word2Vecモデル
    :param test_words: テスト用の単語リスト
    :return: 過学習の可能性を示す指標
    """
    results = []
    for word in test_words:
        try:
            # 類似単語を取得
            similar_words = model.wv.most_similar(word, topn=5)
            # 類似度の分散を計算
            similarities = [sim for _, sim in similar_words]
            variance = np.var(similarities)
            results.append({
                'word': word,
                'variance': variance,
                'similar_words': similar_words
            })
        except KeyError:
            continue
    
    return results