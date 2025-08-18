"""
    文章を処理するメソッドをまとめたファイル
"""
from janome.tokenizer import Tokenizer
import os
import re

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

def ja_tokenize_wati(texts, s_what = "") :
    """
        日本語のテキストから「名詞、形容詞」を抽出して分かち書きの文字列を作成する関数
        :param texts      : 解析対象のテキスト
        :param s_what     : 分割文字（省略可）
        :return : 分かち書きの文字列
    """

    global wt0  # グローバル変数であることを明示
    
    if wt0 is not None and texts == getattr(ja_tokenize_wati, '_last_texts', None):
        # 前回と同じテキストの場合はキャッシュを使用
        return ' '.join(wt0)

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
            #形容詞以外は無視
            if not ps in ['名詞', '形容詞'] : continue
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
    wt0 = res           # 値を記憶しておく
    ja_tokenize_wati._last_texts = texts  # 現在のテキストを記憶
    return ' '.join(res)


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