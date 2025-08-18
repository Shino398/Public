"""
    特定の条件でフラグに分類する関連のメソッドを定義しているファイル
"""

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

def n_dev_flag(items, threshold, condition='>='):
    """
        指定された条件に基づいてフラグに分類する関数(数値比較)
        :param items     : 対象リスト
        :param threshold : フラグを1にするための閾値
        :param condition : フラグを設定するための条件（省略可）
        :return : フラグのリスト
    """

    # 数値を判断してフラグに分類
    flags = []
    for item in items:
        if condition == '>=':
            flags.append(1 if item >= threshold else 0)
        elif condition == '<':
            flags.append(1 if item < threshold else 0)
        elif condition == '==':
            flags.append(1 if item == threshold else 0)
        elif condition == '>':
            flags.append(1 if item > threshold else 0)
        elif condition == '<=':
            flags.append(1 if item <= threshold else 0)
        elif condition == '!=':
            flags.append(1 if item <= threshold else 0)
        else:
            raise ValueError(f"無効な条件: {condition}")
    
    return flags 

def categorize_flag(items, category_map):
    """
        指定されたカテゴリーマップに基づいてフラグに分類する関数
        :param items        : 対象リスト
        :param category_map : カテゴリーとフラグのマッピング辞書
        :return : フラグのリスト
    """
    # category_mapをもとにフラグに分類
    flags = []
    for item in items:
        if item in category_map:
            flags.append(category_map[item])
        else:
            raise ValueError(f"無効なカテゴリ: {item}")
    
    return flags 