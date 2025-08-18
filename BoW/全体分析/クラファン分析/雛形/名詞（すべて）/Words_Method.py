"""
    文章を処理するメソッドをまとめたファイル
"""
from janome.tokenizer import Tokenizer
import os
import re
import glob

def ja_tokenize_wati(texts, s_what = "") :
    """
        日本語のテキストから「名詞, 形容詞, 形容動詞」を抽出して分かち書きする関数
        :param texts      : 解析対象のテキストを格納する変数
        :param s_what     : textsをsplitしたい際に何で分割するのかを指定する変数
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
            #名詞以外は無視
            if not ps in ['名詞'] : continue
            #格納する単語の処理
            w = tok.base_form
            if w == "*" or w == "" : w = tok.surface
            if w == "" or w == s_what : continue
            
            # 日本語、英語の文字、数字（小数点を含む）のみを残す
            w = re.sub(r'[^ぁ-んァ-ン一-龥a-zA-Z0-9.]', '', w)  # 日本語、英語、数字、小数点以外の文字を除外
            
            # 小数点が含まれる数値の形式を確認([.]という文字を含ませたくない)
            if re.match(r'^\d+(\.\d+)?$', w) or re.match(r'^[ぁ-んァ-ン一-龥a-zA-Z]+$', w):
                res.append(w)  # 数値または日本語・英語の単語のみ追加
    #単語を空白で結合
    wt = ' '.join(res)
    return wt


def wati_File_Write(texts,  filename, s_what = "", option_dir = "", append = False) :
    """
        日本語のテキストを「名詞, 形容詞, 形容動詞」を抽出して分かち書きしてファイルに保存する関数
        :param texts      : 解析対象のテキストを格納する変数
        :param filename   : 解析結果の書き込み先のファイルの名前を指定する変数
        :param s_what     : textsをsplitしたい際に何で分割するのかを指定する変数
        :param option_dir : 特定のディレクトリにfilenameを保存したいときにディレクトリ名を指定する変数
        :param append     : 追記モードで書き込む場合はTrueを指定する変数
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


def extraction(items, Join = False):
    """
        ネストされたリストから全ての要素を再帰的に抽出する関数
        :param items          : ネストされたリストを指定する変数
        :param no_ignore_list : 抽出したいitemsの要素の添え字を指定する変数（フラット化時は使用されない）
        :param Join          : 抽出した要素を[,]で結合したい場合はTrueを指定する変数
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


"""
    ここからはBoW(Bag of Words)の処理
    実際に使用するときには、「register_dic」「count_freq」を基本的に使えばよい。
"""

#語句IDを管理する辞書を定義
word_dic = {"_MAX" : 0}

def text_to_ids(text) :
    """
        テキストを語句ごとに区切り、語句を数値のIDに変換して、その結果を返す関数
        :param : IDに変換したいテキストを格納する変換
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

def register_dic(filename, option_dir = "", ids = False) :
    """
        分かち書きされたファイルを読み込んで、語句IDの辞書に全部の単語を登録して、その結果を返す関数
        :param filename   : 分かち書きされたファイルの名前を指定する変数
        :param option_dir : 特定のディレクトリにfilenameを保存しているときにディレクトリ名を指定する変数
        :param ids        : 語句IDの数も取得したいときにTrueを指定する変数
        :return           : (語句IDのリスト, 単語とIDのマッピング辞書)のタプル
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

    if ids == False :
        # word_dicから_MAXキーを除いた単語とIDのマッピング辞書を作成
        word_id_map = {k: v for k, v in word_dic.items() if k != "_MAX"}
        # 値がすべて0の辞書を作成（_MAXを除外）
        word_id = [k for k in word_id_map.keys()]
    else :
        # すべての単語とIDのマッピングを返す（_MAXを含む）
        word_id_map = word_dic.copy()
        # 値がすべて0の辞書を作成（_MAXを含む）
        word_id = [k for k in word_id_map.keys()]
        word_id["_MAX"] = word_dic["_MAX"]

    return word_id_map, word_id  # 2つの辞書を返す

def count_file_freq(filename, option_dir = "") :
    """
       分かち書きされたファイルの中の単語を数えて、その結果を返す関数
       :param filename : 分かち書きされたファイルの名前を指定する変数
       :param option_dir : 特定のディレクトリにfilenameを保存しているときにディレクトリ名を指定する変数
       :return : 語句IDとそのカウント数の辞書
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
        テキストの中に語句IDの単語がないかどうかを1,0の二値で表して格納したリストを返す変数
        :param text    : 語句IDで分析したいテキストを指定する変数
        :return        : 語句IDとその語句の存在(1,0)の辞書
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
        テキストの中に語句IDの単語がないかどうかを1,0の二値で表して格納したリストを返す変数
        :param text    : 語句IDで分析したいテキストを指定する変数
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