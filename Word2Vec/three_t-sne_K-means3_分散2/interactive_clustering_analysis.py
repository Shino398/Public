"""
インタラクティブなクラスタリング分析ツール
- Plotlyを使ったインタラクティブな可視化
- LDA風の可視化
- グループごとの詳細分析
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.offline as pyo
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import japanize_matplotlib
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from collections import Counter
import os
import warnings
from wordcloud import WordCloud
import re
from gensim.models import Word2Vec
import pickle
import matplotlib.ticker as ticker
from matplotlib.ticker import MaxNLocator
import random
from sklearn.model_selection import train_test_split
from scipy.stats import f_oneway  # 追加: ANOVA用
import gc

# 既存のメソッドをインポート
from Words_Method import *
from CSV_Method import *
from Cluster_Method import *

# 警告を無視
warnings.filterwarnings('ignore')

from sentence_transformers import SentenceTransformer  # BERT用
import psutil  # メモリ監視用

class InteractiveClusteringAnalyzer:
    def __init__(self, data_path="data/combined_three_data.csv", models_dir="models", output_dir="interactive_results"):
        """
        インタラクティブなクラスタリング分析クラス
        """
        self.data_path = data_path
        self.models_dir = models_dir
        self.output_dir = output_dir
        self.titles = []  # プロジェクトタイトルを保持
        self.processed_data = []
        self.flag_list = []
        self.model_cbow = None
        self.model_sg = None
        self.clustering_results = {}
        self.goals = []  # 目標金額リストを追加
        self.categories = [] # カテゴリー列を追加
        # 共通の色パレットを定義（クラスタごとに一貫した色を割り当てるため）
        # より多くの色を用意してx-meansの自動クラスタ数決定に対応
        self.cluster_colors = [
            '#1f77b4',  # 青
            '#ff7f0e',  # オレンジ
            '#2ca02c',  # 緑
            '#d62728',  # 赤
            '#9467bd',  # 紫
            '#8c564b',  # 茶色
            '#e377c2',  # ピンク
            '#7f7f7f',  # グレー
            '#bcbd22',  # オリーブ
            '#17becf',  # シアン
            '#a6cee3',  # 薄い青
            '#fb9a99',  # 薄い赤
            '#fdbf6f',  # 薄いオレンジ
            '#cab2d6',  # 薄い紫
            '#ffff99',  # 薄い黄色
            '#b15928',  # 濃い茶色
            '#ff9896',  # サーモンピンク
            '#98df8a',  # ライトグリーン
            '#dbb6d2',  # ラベンダー
            '#ffb347',  # ゴールデンオレンジ
            '#87ceeb',  # スカイブルー
            '#da70d6',  # オーキッド
            '#32cd32',  # ライムグリーン
            '#ff6347',  # トマト
            '#40e0d0',  # ターコイズ
            '#ee82ee',  # バイオレット
            '#f5deb3',  # ホイート
            '#dc143c',  # クリムゾン
            '#00ced1',  # ダークターコイズ
            '#ff1493',  # ディープピンク
            '#00ff7f',  # スプリンググリーン
            '#ff4500',  # オレンジレッド
            '#9370db',  # ミディアムパープル
            '#3cb371',  # ミディアムシーグリーン
            '#ff69b4',  # ホットピンク
            '#20b2aa',  # ライトシーグリーン
            '#dbb6d2',  # ラベンダー
            '#ff8c00',  # ダークオレンジ
            '#ba55d3',  # ミディアムオーキッド
            '#cd853f',  # ペルー
            '#ff7f50',  # コーラル
            '#4169e1',  # ロイヤルブルー
            '#8b4513',  # サドルブラウン
            '#2e8b57',  # シーグリーン
            '#daa520',  # ゴールデンロッド
            '#c71585',  # ミディアムバイオレットレッド
            '#191970',  # ミッドナイトブルー
            '#ffd700',  # ゴールド
            '#dc143c',  # クリムゾン
            '#00bfff',  # ディープスカイブルー
            '#ff69b4',  # ホットピンク
            '#32cd32',  # ライムグリーン
            '#ff6347',  # トマト
            '#9370db',  # ミディアムパープル
            '#ff4500',  # オレンジレッド
            '#00ced1',  # ダークターコイズ
            '#ff1493',  # ディープピンク
            '#20b2aa',  # ライトシーグリーン
            '#ba55d3',  # ミディアムオーキッド
            '#ff8c00',  # ダークオレンジ
            '#cd853f',  # ペルー
            '#4169e1',  # ロイヤルブルー
            '#2e8b57',  # シーグリーン
            '#c71585',  # ミディアムバイオレットレッド
            '#191970',  # ミッドナイトブルー
            '#ffd700',  # ゴールド
            '#00bfff',  # ディープスカイブルー
        ]
        # 出力ディレクトリを作成
        os.makedirs(self.output_dir, exist_ok=True)
        self.bert_models = {
            "ku-nlp/deberta-v2-large-japanese": None,
            "ku-nlp/deberta-v2-base-japanese": None,
            "ku-nlp/deberta-v3-large-japanese": None,
            "ku-nlp/deberta-v3-base-japanese": None
        }
        
    def categorize_projects(self, categories, titles):
        """
        プロジェクトを地域活性とガジェットの2つのカテゴリーに分類
        タイトルとカテゴリーの両方を考慮
        """
        # 地域活性に関連するキーワード
        regional_keywords = [
            '地域', '地方', '街', '町', '市', '県', '村', '区',
            '観光', '旅行', 'イベント', '祭り', 'フェス', 'フェスティバル',
            '文化', '伝統', '歴史', '遺産', '保存', '継承',
            '農業', '漁業', '林業', '農産物', '海産物', '特産品',
            '商店街', '商店', '店', '飲食店', 'レストラン', 'カフェ',
            'コミュニティ', '住民', '市民', '地域住民',
            '活性化', '振興', '発展', '発展', '支援', '応援',
            'まちづくり', '街づくり', '地域づくり',
            'アート', 'アートフェア', 'ギャラリー', '美術館',
            '音楽', 'コンサート', 'ライブ', '演奏会',
            'スポーツ', '運動', '健康', 'フィットネス',
            '教育', '学校', '学習', '講座', 'ワークショップ',
            '環境', '自然', 'エコ', 'サステナブル', '再生可能',
            '福祉', '介護', '医療', '健康', 'ケア',
            '子育て', '子ども', '子供', '育児', '保育',
            '高齢者', 'シニア', '老人', '介護',
            '防災', '災害', '安全', '安心',
            '交通', '移動', 'バス', '電車', '車',
            'インフラ', '施設', '設備', '整備',
            '郷土', '地元', 'ローカル', '地域密着',
            '復興', '支援', '応援', '協力',
            '体験', '体験型', '体験学習',
            'ボランティア', '社会貢献', '慈善',
            'クラフト', '手作り', '職人', '工芸',
            '食', '料理', '食材', '地産地消',
            '温泉', '宿', 'ホテル', '旅館',
            '公園', '広場', '公共空間',
            '図書館', '博物館', '資料館',
            '劇場', '映画館', '文化施設',
            '祭', 'お祭り', '祭り', 'イベント',
            'ワークショップ', '講座', 'セミナー',
            'プロジェクト', '企画', '計画',
            '支援', '応援', '協力', '参加',
            '地域', '地方', 'ローカル',
            'コミュニティ', '住民', '市民',
            '活性化', '振興', '発展',
            'まちづくり', '街づくり', '地域づくり',
            '観光', '旅行', 'ツアー',
            '文化', '伝統', '歴史',
            'アート', 'アートフェア', 'ギャラリー',
            '音楽', 'コンサート', 'ライブ',
            'スポーツ', '運動', 'フィットネス',
            '教育', '学校', '学習',
            '環境', '自然', 'エコ',
            '福祉', '介護', '医療',
            '子育て', '子ども', '育児',
            '高齢者', 'シニア', '介護',
            '防災', '災害', '安全',
            '交通', '移動', 'バス',
            'インフラ', '施設', '設備',
            '郷土', '地元', 'ローカル',
            '復興', '支援', '応援',
            '体験', '体験型', '体験学習',
            'ボランティア', '社会貢献',
            'クラフト', '手作り', '職人',
            '食', '料理', '食材',
            '温泉', '宿', 'ホテル',
            '公園', '広場', '公共',
            '図書館', '博物館', '資料館',
            '劇場', '映画館', '文化'
        ]
        
        # ガジェットに関連するキーワード
        gadget_keywords = [
            'ガジェット', 'デバイス', '機器', '装置', '器具',
            'スマートフォン', 'スマホ', 'iPhone', 'Android',
            'タブレット', 'iPad', 'PC', 'パソコン', 'コンピュータ',
            'アプリ', 'アプリケーション', 'ソフトウェア',
            'ウェアラブル', 'スマートウォッチ', 'フィットネストラッカー',
            'IoT', 'インターネット', 'ネットワーク', '通信',
            'AI', '人工知能', '機械学習', '自動化',
            'ロボット', 'ドローン', '無人機',
            'VR', 'AR', 'MR', '仮想現実', '拡張現実',
            '3D', '3Dプリンター', '3Dプリント',
            'センサー', 'センシング', '計測', '測定',
            'カメラ', 'ビデオ', '動画', '写真', '撮影',
            '音響', 'スピーカー', 'マイク', 'オーディオ',
            '照明', 'LED', 'ライト', '明かり',
            '充電', 'バッテリー', '電源', '電力',
            'Bluetooth', 'Wi-Fi', '無線', 'ワイヤレス',
            'USB', 'Type-C', 'コネクタ', 'ケーブル',
            'スタンド', 'ホルダー', 'マウント', '固定',
            '収納', '整理', '整理整頓', '収納用品',
            'キーボード', 'マウス', '入力機器', '操作',
            'ディスプレイ', 'モニター', '画面', '表示',
            'ストレージ', 'メモリ', '記憶', '保存',
            'セキュリティ', '防犯', '監視', '警報',
            '家電', '電化製品', '家電製品',
            '工具', 'DIY', '工作', '製作',
            'プロトタイプ', '試作', '開発', '研究',
            '特許', '発明', '新技術', 'イノベーション',
            '電子', 'デジタル', 'デジタル化',
            'スマート', 'スマートホーム', 'スマート家電',
            'クラウド', 'オンライン', 'ウェブ',
            'データ', 'ビッグデータ', '分析',
            'プログラミング', 'コーディング', '開発',
            'ハードウェア', 'ソフトウェア', 'システム',
            'プラグイン', '拡張機能', 'アドオン',
            'アダプター', '変換器', '変換',
            'ケーブル', 'ワイヤ', '配線',
            'コンセント', '電源コード', '電源',
            '充電器', '充電スタンド', '充電',
            'ケース', 'カバー', '保護',
            'アクセサリー', '付属品', 'オプション',
            'テクノロジー', '技術', '革新',
            'デジタル', 'デジタル化', 'デジタル技術',
            'スマート', 'スマート化', 'スマート技術',
            '自動化', '自動', '自動システム',
            '制御', 'コントロール', 'システム',
            'センサー', 'センシング', '検知',
            '通信', 'ネットワーク', '接続',
            'データ', '情報', '分析',
            'プログラミング', 'コーディング', '開発',
            'アプリ', 'アプリケーション', 'ソフト',
            'ウェブ', 'オンライン', 'インターネット',
            'クラウド', 'クラウドサービス', 'クラウド技術',
            'AI', '人工知能', '機械学習',
            'ロボット', 'ロボティクス', '自動化',
            'ドローン', '無人機', 'UAV',
            'VR', 'AR', 'MR', '仮想現実',
            '3D', '3D技術', '3Dプリント',
            'カメラ', 'ビデオ', '映像',
            '音響', 'オーディオ', '音声',
            '照明', 'LED', 'ライト',
            '充電', 'バッテリー', '電源',
            'Bluetooth', 'Wi-Fi', '無線',
            'USB', 'Type-C', 'コネクタ',
            'スタンド', 'ホルダー', 'マウント',
            '収納', '整理', '収納用品',
            'キーボード', 'マウス', '入力',
            'ディスプレイ', 'モニター', '画面',
            'ストレージ', 'メモリ', '記憶',
            'セキュリティ', '防犯', '監視',
            '家電', '電化製品', '家電',
            '工具', 'DIY', '工作',
            'プロトタイプ', '試作', '開発',
            '特許', '発明', '新技術',
            '電子', 'デジタル', 'デジタル化',
            'スマート', 'スマートホーム', 'スマート家電',
            'クラウド', 'オンライン', 'ウェブ',
            'データ', 'ビッグデータ', '分析',
            'プログラミング', 'コーディング', '開発',
            'ハードウェア', 'ソフトウェア', 'システム',
            'プラグイン', '拡張機能', 'アドオン',
            'アダプター', '変換器', '変換',
            'ケーブル', 'ワイヤ', '配線',
            'コンセント', '電源コード', '電源',
            '充電器', '充電スタンド', '充電',
            'ケース', 'カバー', '保護',
            'アクセサリー', '付属品', 'オプション'
        ]
        
        simplified_categories = []
        classification_reasons = []  # 分類根拠を保存
        
        for i, (category, title) in enumerate(zip(categories, titles)):
            if not category and not title:
                simplified_categories.append('その他')
                classification_reasons.append('データなし')
                continue
                
            category_lower = str(category).lower() if category else ""
            title_lower = str(title).lower() if title else ""
            
            # 地域活性のキーワードチェック（カテゴリー + タイトル）
            regional_match_category = any(keyword in category_lower for keyword in regional_keywords)
            regional_match_title = any(keyword in title_lower for keyword in regional_keywords)
            regional_match = regional_match_category or regional_match_title
            
            # ガジェットのキーワードチェック（カテゴリー + タイトル）
            gadget_match_category = any(keyword in category_lower for keyword in gadget_keywords)
            gadget_match_title = any(keyword in title_lower for keyword in gadget_keywords)
            gadget_match = gadget_match_category or gadget_match_title
            
            # 重み付けスコアリング（タイトルの方が重要視）
            regional_score = 0
            gadget_score = 0
            
            # カテゴリーのスコア（重み: 1）
            if regional_match_category:
                regional_score += 1
            if gadget_match_category:
                gadget_score += 1
                
            # タイトルのスコア（重み: 2）
            if regional_match_title:
                regional_score += 2
            if gadget_match_title:
                gadget_score += 2
            
            # 分類根拠の記録
            reason_parts = []
            if regional_match_category:
                reason_parts.append("カテゴリー:地域活性")
            if regional_match_title:
                reason_parts.append("タイトル:地域活性")
            if gadget_match_category:
                reason_parts.append("カテゴリー:ガジェット")
            if gadget_match_title:
                reason_parts.append("タイトル:ガジェット")
            
            # スコアに基づいて判定
            if regional_score > gadget_score:
                simplified_categories.append('地域活性')
                reason = f"地域活性スコア({regional_score}) > ガジェットスコア({gadget_score}) - {', '.join(reason_parts)}"
            elif gadget_score > regional_score:
                simplified_categories.append('ガジェット')
                reason = f"ガジェットスコア({gadget_score}) > 地域活性スコア({regional_score}) - {', '.join(reason_parts)}"
            elif regional_score == gadget_score and regional_score > 0:
                # 同点の場合は、より具体的なキーワードで判定
                specific_regional = any(keyword in title_lower for keyword in ['地域', '地方', '街', '町', '市', '県', '村', '区', '観光', '文化', '伝統', '農業', '漁業', '商店街', '祭り', 'イベント', 'アート', '音楽', 'スポーツ', '教育', '環境', '福祉', '子育て', '高齢者', '防災', '交通', 'インフラ', '郷土', '地元', 'ローカル', '復興', '体験', 'ボランティア', 'クラフト', '食', '温泉', '宿', 'ホテル', '公園', '広場', '図書館', '博物館', '劇場', '映画館'])
                specific_gadget = any(keyword in title_lower for keyword in ['ガジェット', 'デバイス', 'アプリ', 'スマート', 'IoT', 'AI', 'ロボット', 'ドローン', 'VR', 'AR', '3D', 'センサー', 'カメラ', '音響', '照明', '充電', 'Bluetooth', 'Wi-Fi', 'USB', 'Type-C', 'スタンド', 'ホルダー', 'マウント', '収納', 'キーボード', 'マウス', 'ディスプレイ', 'モニター', 'ストレージ', 'メモリ', 'セキュリティ', '家電', '工具', 'DIY', 'プロトタイプ', '特許', '発明', '電子', 'デジタル', 'クラウド', 'オンライン', 'ウェブ', 'データ', 'プログラミング', 'ハードウェア', 'ソフトウェア', 'システム', 'プラグイン', 'アダプター', 'ケーブル', 'コンセント', '充電器', 'ケース', 'カバー', 'アクセサリー', 'テクノロジー', '技術', '革新', '自動化', '制御', '通信', 'ネットワーク', '情報', '分析', 'アプリケーション', 'ソフト', 'インターネット', 'クラウドサービス', '人工知能', '機械学習', 'ロボティクス', '無人機', 'UAV', '仮想現実', '3D技術', '3Dプリント', '映像', 'オーディオ', '音声', 'LED', 'ライト', 'バッテリー', '電源', '無線', 'コネクタ', '入力', '画面', '記憶', '防犯', '監視', '電化製品', '工作', '試作', '開発', '新技術', 'デジタル化', 'デジタル技術', 'スマート化', 'スマート技術', '自動', '自動システム', 'コントロール', 'センシング', '検知', '接続', 'クラウド技術', 'UAV', '音響', 'オーディオ', '音声', '照明', 'LED', 'ライト', '充電', 'バッテリー', '電源', 'Bluetooth', 'Wi-Fi', '無線', 'USB', 'Type-C', 'コネクタ', 'スタンド', 'ホルダー', 'マウント', '収納', '整理', '収納用品', 'キーボード', 'マウス', '入力', 'ディスプレイ', 'モニター', '画面', 'ストレージ', 'メモリ', '記憶', 'セキュリティ', '防犯', '監視', '家電', '電化製品', '家電', '工具', 'DIY', '工作', 'プロトタイプ', '試作', '開発', '特許', '発明', '新技術', '電子', 'デジタル', 'デジタル化', 'スマート', 'スマートホーム', 'スマート家電', 'クラウド', 'オンライン', 'ウェブ', 'データ', 'ビッグデータ', '分析', 'プログラミング', 'コーディング', '開発', 'ハードウェア', 'ソフトウェア', 'システム', 'プラグイン', 'アダプター', 'ケーブル', 'コンセント', '充電器', 'ケース', 'カバー', 'アクセサリー', 'テクノロジー', '技術', '革新', '自動化', '制御', '通信', 'ネットワーク', '情報', '分析', 'アプリケーション', 'ソフト', 'インターネット', 'クラウドサービス', '人工知能', '機械学習', 'ロボティクス', '無人機', 'UAV', '仮想現実', '3D技術', '3Dプリント', '映像', 'オーディオ', '音声', 'LED', 'ライト', '充電', 'バッテリー', '電源', 'Bluetooth', 'Wi-Fi', '無線', 'USB', 'Type-C', 'コネクタ', 'スタンド', 'ホルダー', 'マウント', '収納', '整理', '収納用品', 'キーボード', 'マウス', '入力', 'ディスプレイ', 'モニター', '画面', 'ストレージ', 'メモリ', '記憶', 'セキュリティ', '防犯', '監視', '家電', '電化製品', '家電', '工具', 'DIY', '工作', 'プロトタイプ', '試作', '開発', '特許', '発明', '新技術', '電子', 'デジタル', 'デジタル化', 'スマート', 'スマートホーム', 'スマート家電', 'クラウド', 'オンライン', 'ウェブ', 'データ', 'ビッグデータ', '分析', 'プログラミング', 'コーディング', '開発', 'ハードウェア', 'ソフトウェア', 'システム', 'プラグイン', '拡張機能', 'アドオン', 'アダプター', '変換器', '変換', 'ケーブル', 'ワイヤ', '配線', 'コンセント', '電源コード', '電源', '充電器', '充電スタンド', '充電', 'ケース', 'カバー', '保護', 'アクセサリー', '付属品', 'オプション'])
                
                if specific_regional and not specific_gadget:
                    simplified_categories.append('地域活性')
                    reason = f"同点({regional_score}) - タイトルで地域活性キーワード検出 - {', '.join(reason_parts)}"
                elif specific_gadget and not specific_regional:
                    simplified_categories.append('ガジェット')
                    reason = f"同点({regional_score}) - タイトルでガジェットキーワード検出 - {', '.join(reason_parts)}"
                else:
                    # どちらにも該当する場合は、カテゴリーを優先
                    if regional_match_category and not gadget_match_category:
                        simplified_categories.append('地域活性')
                        reason = f"同点({regional_score}) - カテゴリー優先で地域活性 - {', '.join(reason_parts)}"
                    elif gadget_match_category and not regional_match_category:
                        simplified_categories.append('ガジェット')
                        reason = f"同点({regional_score}) - カテゴリー優先でガジェット - {', '.join(reason_parts)}"
                    else:
                        # どちらにも該当する場合は、より一般的なキーワードで判定
                        general_regional = any(keyword in title_lower for keyword in ['地域', '地方', '観光', '文化', 'アート', '音楽', 'スポーツ', '教育', '環境', '福祉', '体験', 'ボランティア', '食', '温泉', '宿', '公園', '図書館', '博物館', '劇場'])
                        general_gadget = any(keyword in title_lower for keyword in ['ガジェット', 'デバイス', 'アプリ', 'スマート', 'IoT', 'AI', 'ロボット', 'ドローン', 'VR', 'AR', '3D', 'カメラ', '充電', 'Bluetooth', 'Wi-Fi', 'USB', 'スタンド', '収納', 'キーボード', 'マウス', 'ディスプレイ', 'セキュリティ', '家電', '工具', 'プロトタイプ', '特許', '電子', 'デジタル', 'クラウド', 'オンライン', 'データ', 'プログラミング', 'ハードウェア', 'ソフトウェア', 'システム', 'ケーブル', '充電器', 'ケース', 'テクノロジー', '技術', '自動化', '制御', '通信', 'ネットワーク', '情報', '分析', 'アプリケーション', 'ソフト', 'インターネット', '人工知能', '機械学習', 'ロボティクス', '無人機', '仮想現実', '映像', 'オーディオ', '音声', 'LED', 'ライト', 'バッテリー', '電源', '無線', 'コネクタ', '入力', '画面', '記憶', '防犯', '監視', '電化製品', '工作', '試作', '開発', '新技術', 'デジタル化', 'デジタル技術', 'スマート化', 'スマート技術', '自動', '自動システム', 'コントロール', 'センシング', '検知', '接続', 'クラウド技術', 'UAV', '音響', 'オーディオ', '音声', '照明', 'LED', 'ライト', '充電', 'バッテリー', '電源', 'Bluetooth', 'Wi-Fi', '無線', 'USB', 'Type-C', 'コネクタ', 'スタンド', 'ホルダー', 'マウント', '収納', '整理', '収納用品', 'キーボード', 'マウス', '入力', 'ディスプレイ', 'モニター', '画面', 'ストレージ', 'メモリ', '記憶', 'セキュリティ', '防犯', '監視', '家電', '電化製品', '家電', '工具', 'DIY', '工作', 'プロトタイプ', '試作', '開発', '特許', '発明', '新技術', '電子', 'デジタル', 'デジタル化', 'スマート', 'スマートホーム', 'スマート家電', 'クラウド', 'オンライン', 'ウェブ', 'データ', 'ビッグデータ', '分析', 'プログラミング', 'コーディング', '開発', 'ハードウェア', 'ソフトウェア', 'システム', 'プラグイン', '拡張機能', 'アドオン', 'アダプター', '変換器', '変換', 'ケーブル', 'ワイヤ', '配線', 'コンセント', '電源コード', '電源', '充電器', '充電スタンド', '充電', 'ケース', 'カバー', '保護', 'アクセサリー', '付属品', 'オプション'])
                        
                        if general_regional and not general_gadget:
                            simplified_categories.append('地域活性')
                            reason = f"同点({regional_score}) - 一般的キーワードで地域活性判定 - {', '.join(reason_parts)}"
                        elif general_gadget and not general_regional:
                            simplified_categories.append('ガジェット')
                            reason = f"同点({regional_score}) - 一般的キーワードでガジェット判定 - {', '.join(reason_parts)}"
                        else:
                            simplified_categories.append('その他')
                            reason = f"同点({regional_score}) - 判定不能 - {', '.join(reason_parts)}"
            else:
                # どちらにもマッチしない場合は「その他」に分類
                simplified_categories.append('その他')
                reason = "キーワードマッチなし - その他"
            
            classification_reasons.append(reason)
        
        return simplified_categories, classification_reasons
        
    def test_categorization(self, sample_size=10):
        """
        カテゴリー分類の結果をテスト表示
        """
        print("\n=== カテゴリー分類テスト ===")
        print(f"サンプルサイズ: {sample_size}")
        print("=" * 80)
        
        # サンプルをランダムに選択
        indices = random.sample(range(len(self.titles)), min(sample_size, len(self.titles)))
        
        for i, idx in enumerate(indices, 1):
            title = self.titles[idx]
            original_category = self.original_categories[idx]
            classified_category = self.categories[idx]
            reason = self.classification_reasons[idx]
            
            print(f"\n{i}. プロジェクト {idx}")
            print(f"   タイトル: {title}")
            print(f"   元カテゴリー: {original_category}")
            print(f"   分類結果: {classified_category}")
            print(f"   分類根拠: {reason}")
            print("-" * 60)
        
        # 分類結果の統計
        category_counts = Counter(self.categories)
        total = len(self.categories)
        print(f"\n=== 分類結果統計 (総数: {total}) ===")
        for category, count in category_counts.most_common():
            percentage = (count / total) * 100
            print(f"{category}: {count}件 ({percentage:.1f}%)")
        
        # 分類根拠の統計
        reason_counts = Counter(self.classification_reasons)
        print(f"\n=== 分類根拠統計 (上位10件) ===")
        for reason, count in reason_counts.most_common(10):
            print(f"{reason}: {count}件")
        
    def get_cluster_color(self, cluster_id):
        """
        クラスタIDに対応する色を取得
        色パレットを超えた場合は動的に色を生成
        """
        cluster_id = int(cluster_id)  # numpy.float64対応
        if cluster_id < len(self.cluster_colors):
            return self.cluster_colors[cluster_id]
        else:
            # 色パレットを超えた場合は動的に色を生成
            import colorsys
            # HSV色空間で均等に分布する色を生成
            hue = (cluster_id * 0.618033988749895) % 1.0  # 黄金比を使用して均等分布
            saturation = 0.7 + (cluster_id % 3) * 0.1  # 0.7-0.9の範囲で変化
            value = 0.8 + (cluster_id % 2) * 0.15  # 0.8-0.95の範囲で変化
            rgb = colorsys.hsv_to_rgb(hue, saturation, value)
            return f'rgb({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})'
        
    def load_and_preprocess_data(self):
        """
        データの読み込みと前処理
        """
        print("1. データ読み込み開始")
        try:
            # combined_three_data.csvの列構造に合わせて修正
            # URL(0), タイトル(1), 詳細説明(2), ..., カテゴリー(6), サイト(7)
            titles_and_details = CSV_Read("combined_three_data.csv", option_dir="data", columns=[0, 1, 2, 6, 7], items_skip=True)
            self.titles = [row[1] for row in titles_and_details]  # タイトル列(1)
            data = [[row[1]] for row in titles_and_details]  # 元のdata構造に合わせる
            self.original_categories = [row[3] for row in titles_and_details]  # 6列目(インデックス3)を元カテゴリーに
            self.categories = self.original_categories.copy()  # カテゴリー列をコピー
            self.sites = [row[4] for row in titles_and_details]  # 8列目(インデックス4) サイト名

            success_failure_data = CSV_Read("combined_three_data.csv", option_dir="data", columns=[3, 4, 5], items_skip=True)
            print("2. データ読み込み完了:", len(data), "件")
        except Exception as e:
            print(f"データ読み込みエラー: {str(e)}")
            return False

        # 成功/失敗の判定
        print("3. 成功/失敗の判定開始")
        self.flag_list = [None] * len(data)
        self.goals = [None] * len(data)  # 目標金額リストを初期化
        error_count = 0

        for i, data1 in enumerate(success_failure_data):
            try:
                if not any(data1):
                    self.flag_list[i] = 2
                    self.goals[i] = None
                    continue

                # 支援額の取得（より柔軟な処理）
                support_text = str(data1[0]).strip()
                real = 0
                if support_text and support_text != 'nan':
                    try:
                        real = int(float(support_text.replace(',', '')))
                    except:
                        support_list = ja_tokenize_list(support_text, "現在の支援総額\n", number=True)
                        if support_list:
                            real = int(support_list[0])
                        else:
                            numbers = re.findall(r'\d+', support_text.replace(',', ''))
                            if numbers:
                                real = int(numbers[0])

                # 目標金額の取得（より柔軟な処理）
                goal_text = str(data1[1]).strip()
                goal = 0
                if goal_text and goal_text != 'nan':
                    try:
                        goal = int(float(goal_text.replace(',', '')))
                    except:
                        goal_list = ja_tokenize_list(goal_text, "目標金額は", number=True)
                        if goal_list:
                            goal = int(goal_list[0])
                        else:
                            numbers = re.findall(r'\d+', goal_text.replace(',', ''))
                            if numbers:
                                goal = int(numbers[0])
                self.goals[i] = goal  # 目標金額を格納

                # 残り日数の取得（より柔軟な処理）
                day_text = str(data1[2]).strip()
                day = ""
                day_status = "unknown"  # 日数ステータスを追加
                if day_text and day_text != 'nan':
                    try:
                        day_num = int(float(day_text))
                        if day_num == -1:  # -1は「不明」
                            day = str(day_num)
                            day_status = "unknown"
                        elif day_num == 0:  # 0は「終了」
                            day = "終了"
                            day_status = "finished"
                        else:  # 正の数は「進行中」
                            day = str(day_num)
                            day_status = "ongoing"
                    except:
                        # テキストの場合
                        day_list = ja_tokenize_list(day_text, "募集終了まで残り\n", after=True)
                        if day_list:
                            day = day_list[0]
                            day_status = "text"
                        else:
                            if "終了" in day_text or "完了" in day_text:
                                day = "終了"
                                day_status = "finished"
                            else:
                                day = day_text
                                day_status = "text"

                # 成功/失敗の判定
                if real >= goal and goal > 0:
                    self.flag_list[i] = 1    # 成功（終了でも成功）
                elif real < goal and goal > 0:
                    self.flag_list[i] = 0    # 失敗（終了でも失敗）
                else:
                    self.flag_list[i] = 2    # 不明（目標金額が0など）

            except Exception as e:
                error_count += 1
                print(f"エラー発生（データ {i}）: {str(e)}")
                self.flag_list[i] = 2
                self.goals[i] = None

        print(f"エラー発生件数: {error_count}件")

        # テキストの前処理
        print("4. テキストの前処理開始")
        self.processed_data = [] # 初期化
        for sublist in data:
            project_text = "" # デフォルトは空文字
            try:
                processed_texts = []
                for text in sublist:
                    if text:
                        processed_text = preprocess_text(str(text).replace('\n', '').replace('\t', '').replace('\r', '') + "。")
                        if processed_text.strip():
                            processed_texts.append(processed_text)
                
                if processed_texts:
                    project_text = " ".join(processed_texts).strip()
            except Exception as e:
                print(f"テキスト処理エラー: {str(e)}")
                # project_textは空文字のまま
            
            # 常にリストに追加することで、インデックスのズレを防ぐ
            self.processed_data.append(project_text)

        # カテゴリーを地域活性とガジェットに分類
        self.categories, self.classification_reasons = self.categorize_projects(self.categories, self.titles)

        print(f"成功プロジェクト数: {self.flag_list.count(1)}")
        print(f"失敗プロジェクト数: {self.flag_list.count(0)}")
        
        return True

    def load_models(self, train_indices=None):
        """
        事前学習済みWord2Vecモデル（CBOW/SG両方）をmodelsフォルダからロードする
        """
        print("5. 事前学習済みWord2Vecモデルの読み込み開始")
        try:
            from gensim.models import Word2Vec
            cbow_path = os.path.join(self.models_dir, "word2vec_model_cbow.bin")
            sg_path = os.path.join(self.models_dir, "word2vec_model_sg.bin")
            self.model_cbow = Word2Vec.load(cbow_path)
            self.model_sg = Word2Vec.load(sg_path)
            print(f"CBOWモデルの読み込み完了: {cbow_path}")
            print(f"Skip-gramモデルの読み込み完了: {sg_path}")
            return True
        except Exception as e:
            print(f"モデル読み込みエラー: {str(e)}")
            return False

    def perform_interactive_clustering(self, data_type="success", model_type="cbow", test_size=0.3, random_state=42, split_by_group=False):
        """
        interactive_clustering_analysis2.pyのBERTクラスタリング手法（分散最小基準によるクラスタ数決定、t-SNE、KMeans）をWord2Vecベクトルに適用する。
        """
        try:
            if data_type == "success":
                title_prefix = "成功プロジェクト"
                target_flag = 1
                indices_to_cluster = [i for i, flag in enumerate(self.flag_list) if flag == target_flag]
            elif data_type == "failure":
                title_prefix = "失敗プロジェクト"
                target_flag = 0
                indices_to_cluster = [i for i, flag in enumerate(self.flag_list) if flag == target_flag]
            elif data_type == "all":
                title_prefix = "全体プロジェクト"
                indices_to_cluster = list(range(len(self.processed_data)))
            else:
                raise ValueError(f"未知のdata_type: {data_type}")

            if model_type == "cbow":
                model = self.model_cbow
                model_name = "CBOW"
            else:
                model = self.model_sg
                model_name = "Skip-gram"

            print(f"\n{title_prefix}用{model_name}モデルによるインタラクティブクラスタリング（学習/検証分割）:")

            # 文章ベクトルに変換
            embeddings = []
            valid_original_indices = []  # ベクトル化できた元のデータのインデックスを保持
            for original_idx in indices_to_cluster:
                text = self.processed_data[original_idx]
                vector = get_text_vector(text, model)
                if vector is not None:
                    embeddings.append(vector)
                    valid_original_indices.append(original_idx)
            embeddings = np.array(embeddings)
            print(f"[DEBUG] {model_name}モデル: {len(embeddings)}件のベクトルが得られました（{data_type}）")

            # 分割用ラベル（グループ分割の場合はself.categoriesを使う）
            if split_by_group:
                stratify_labels = [self.categories[i] for i in valid_original_indices]
            else:
                stratify_labels = None

            # 学習/検証分割
            from sklearn.model_selection import train_test_split
            train_idx, test_idx = train_test_split(
                np.arange(len(valid_original_indices)),
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_labels if split_by_group else None
            )
            train_embeddings = embeddings[train_idx]
            test_embeddings = embeddings[test_idx]
            train_indices = [valid_original_indices[i] for i in train_idx]
            test_indices = [valid_original_indices[i] for i in test_idx]

            # データの標準化（学習データでfit、検証データはtransformのみ）
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            train_embeddings_scaled = scaler.fit_transform(train_embeddings)
            test_embeddings_scaled = scaler.transform(test_embeddings)

            # t-SNEによる次元圧縮（学習データでfit、検証データはtransformのみ）
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(train_embeddings_scaled)-1))
            all_embeddings_scaled = np.vstack([train_embeddings_scaled, test_embeddings_scaled])
            all_tsne = reducer.fit_transform(all_embeddings_scaled)
            train_tsne = all_tsne[:len(train_embeddings_scaled)]
            test_tsne = all_tsne[len(train_embeddings_scaled):]

            # K-meansクラスタリング（学習データのみ）
            from sklearn.cluster import KMeans
            max_clusters = min(15, len(train_embeddings_scaled))
            if max_clusters < 2:
                max_clusters = 2
            best_n_clusters = 2
            min_avg_variance = float('inf')
            for n_clusters in range(2, max_clusters + 1):
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                cluster_labels = kmeans.fit_predict(train_embeddings_scaled)
                variances = []
                for i in range(n_clusters):
                    cluster_points = train_embeddings_scaled[cluster_labels == i]
                    if len(cluster_points) > 0:
                        center = cluster_points.mean(axis=0)
                        var = np.mean(np.sum((cluster_points - center) ** 2, axis=1))
                        variances.append(var)
                avg_variance = np.mean(variances) if variances else float('inf')
                if avg_variance < min_avg_variance:
                    min_avg_variance = avg_variance
                    best_n_clusters = n_clusters
            kmeans = KMeans(n_clusters=best_n_clusters, random_state=42, n_init=10)
            train_labels = kmeans.fit_predict(train_embeddings_scaled)
            centers = kmeans.cluster_centers_
            clusters = []
            for i in range(best_n_clusters):
                cluster_indices = np.where(train_labels == i)[0]
                clusters.append(cluster_indices.tolist())
            from sklearn.metrics.pairwise import euclidean_distances
            dists = euclidean_distances(test_embeddings_scaled, centers)
            test_labels = np.argmin(dists, axis=1)
            key = f"{data_type}_{model_type}"
            print(f"[DEBUG] クラスタリング結果をself.clustering_results[{key}]に格納します")
            self.clustering_results[key] = {
                'train_tsne': train_tsne,
                'test_tsne': test_tsne,
                'train_labels': train_labels,
                'test_labels': test_labels,
                'train_indices': train_indices,
                'test_indices': test_indices,
                'clusters': clusters,
                'centers': centers,
                'title_prefix': title_prefix,
                'model_name': model_name,
                'best_n_clusters': best_n_clusters,
                'labels': np.concatenate([train_labels, test_labels]),
                'valid_original_indices': valid_original_indices
            }
            print(f"[DEBUG] self.clustering_results[{key}] 格納完了。returnします。")
            return self.clustering_results[key]
        except Exception as e:
            print(f"[ERROR] perform_interactive_clustering({data_type}, {model_type})で例外発生: {e}")
            import traceback
            traceback.print_exc()
            return None

    def create_interactive_plot(self, result_key):
        """
        Plotlyを使ったインタラクティブな可視化を作成
        1行目:クラスタ色分け、2行目:カテゴリ色分け、3行目:サイト色分け
        各行で学習用・検証用を左右に並べる（計6サブプロット）
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        train_indices = result['train_indices']
        test_indices = result['test_indices']
        train_tsne = result['train_tsne']
        test_tsne = result['test_tsne']
        train_labels = result['train_labels']
        test_labels = result['test_labels']

        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        # サイト名ラベル変換
        site_label_map = {"0": "CAMPFIRE", "1": "BOOSTER", "2": "READYFOR", 0: "CAMPFIRE", 1: "BOOSTER", 2: "READYFOR"}
        site_color_map = {"CAMPFIRE": "#1f77b4", "BOOSTER": "#ff7f0e", "READYFOR": "#2ca02c"}
        # サイト名をラベルに変換
        train_sites = [site_label_map.get(self.sites[i], str(self.sites[i])) for i in train_indices]
        test_sites = [site_label_map.get(self.sites[i], str(self.sites[i])) for i in test_indices]

        # カテゴリ色リスト
        unique_categories = list(set([self.categories[i] for i in train_indices + test_indices]))
        category_color_map = {cat: px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)] for i, cat in enumerate(unique_categories)}
        train_categories = [self.categories[i] for i in train_indices]
        test_categories = [self.categories[i] for i in test_indices]

        df_train = pd.DataFrame({
            'tSNE_X': train_tsne[:, 0],
            'tSNE_Y': train_tsne[:, 1],
            'Cluster': train_labels.astype(int),
            'Title': [self.titles[i] for i in train_indices],
            'Text': [self.processed_data[i][:100] + "..." for i in train_indices],
            'Goal': [self.goals[i] for i in train_indices],
            'Type': '学習',
            'Group': train_categories,
            'Site': train_sites
        })
        df_test = pd.DataFrame({
            'tSNE_X': test_tsne[:, 0],
            'tSNE_Y': test_tsne[:, 1],
            'Cluster': test_labels.astype(int),
            'Title': [self.titles[i] for i in test_indices],
            'Text': [self.processed_data[i][:100] + "..." for i in test_indices],
            'Goal': [self.goals[i] for i in test_indices],
            'Type': '検証',
            'Group': test_categories,
            'Site': test_sites
        })
        df_train['Cluster_Label'] = df_train['Cluster'].apply(lambda x: f"クラスタ{x}")
        df_test['Cluster_Label'] = df_test['Cluster'].apply(lambda x: f"クラスタ{x}")

        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                "学習データ クラスタ色分け", "検証データ クラスタ色分け",
                "学習データ カテゴリ色分け", "検証データ カテゴリ色分け",
                "学習データ サイト色分け", "検証データ サイト色分け"
            ),
            vertical_spacing=0.12,
            horizontal_spacing=0.08
        )

        # 1行目:クラスタ色分け
        for cluster in sorted(df_train['Cluster'].unique()):
            cluster_data = df_train[df_train['Cluster'] == cluster]
            fig.add_trace(
                go.Scatter(
                    x=cluster_data['tSNE_X'],
                    y=cluster_data['tSNE_Y'],
                    mode='markers',
                    name=f'クラスタ{cluster}（学習）',
                    marker=dict(color=self.get_cluster_color(cluster), size=8, opacity=0.8),
                    customdata=cluster_data[['Title', 'Text', 'Goal', 'Type', 'Group', 'Site']].values,
                    hovertemplate='<b>%{customdata[0]}</b><br>目標金額: %{customdata[2]:,}円<br>%{customdata[1]}<br>種別: %{customdata[3]}<br>グループ: %{customdata[4]}<br>サイト: %{customdata[5]}<extra></extra>'
                ),
                row=1, col=1
            )
        for cluster in sorted(df_test['Cluster'].unique()):
            cluster_data = df_test[df_test['Cluster'] == cluster]
            fig.add_trace(
                go.Scatter(
                    x=cluster_data['tSNE_X'],
                    y=cluster_data['tSNE_Y'],
                    mode='markers',
                    name=f'クラスタ{cluster}（検証）',
                    marker=dict(color=self.get_cluster_color(cluster), size=8, opacity=0.8, symbol='x'),
                    customdata=cluster_data[['Title', 'Text', 'Goal', 'Type', 'Group', 'Site']].values,
                    hovertemplate='<b>%{customdata[0]}</b><br>目標金額: %{customdata[2]:,}円<br>%{customdata[1]}<br>種別: %{customdata[3]}<br>グループ: %{customdata[4]}<br>サイト: %{customdata[5]}<extra></extra>'
                ),
                row=1, col=2
            )

        # 2行目:カテゴリ色分け
        for cat in unique_categories:
            cat_data = df_train[df_train['Group'] == cat]
            fig.add_trace(
                go.Scatter(
                    x=cat_data['tSNE_X'],
                    y=cat_data['tSNE_Y'],
                    mode='markers',
                    name=f'{cat}（学習）',
                    marker=dict(color=category_color_map[cat], size=8, opacity=0.8),
                    customdata=cat_data[['Title', 'Text', 'Goal', 'Type', 'Group', 'Site']].values,
                    hovertemplate='<b>%{customdata[0]}</b><br>目標金額: %{customdata[2]:,}円<br>%{customdata[1]}<br>種別: %{customdata[3]}<br>グループ: %{customdata[4]}<br>サイト: %{customdata[5]}<extra></extra>'
                ),
                row=2, col=1
            )
        for cat in unique_categories:
            cat_data = df_test[df_test['Group'] == cat]
            fig.add_trace(
                go.Scatter(
                    x=cat_data['tSNE_X'],
                    y=cat_data['tSNE_Y'],
                    mode='markers',
                    name=f'{cat}（検証）',
                    marker=dict(color=category_color_map[cat], size=8, opacity=0.8, symbol='x'),
                    customdata=cat_data[['Title', 'Text', 'Goal', 'Type', 'Group', 'Site']].values,
                    hovertemplate='<b>%{customdata[0]}</b><br>目標金額: %{customdata[2]:,}円<br>%{customdata[1]}<br>種別: %{customdata[3]}<br>グループ: %{customdata[4]}<br>サイト: %{customdata[5]}<extra></extra>'
                ),
                row=2, col=2
            )

        # 3行目:サイト色分け
        for site in ["CAMPFIRE", "BOOSTER", "READYFOR"]:
            site_data = df_train[df_train['Site'] == site]
            fig.add_trace(
                go.Scatter(
                    x=site_data['tSNE_X'],
                    y=site_data['tSNE_Y'],
                    mode='markers',
                    name=f'{site}（学習）',
                    marker=dict(color=site_color_map[site], size=8, opacity=0.8),
                    customdata=site_data[['Title', 'Text', 'Goal', 'Type', 'Group', 'Site']].values,
                    hovertemplate='<b>%{customdata[0]}</b><br>目標金額: %{customdata[2]:,}円<br>%{customdata[1]}<br>種別: %{customdata[3]}<br>グループ: %{customdata[4]}<br>サイト: %{customdata[5]}<extra></extra>'
                ),
                row=3, col=1
            )
        for site in ["CAMPFIRE", "BOOSTER", "READYFOR"]:
            site_data = df_test[df_test['Site'] == site]
            fig.add_trace(
                go.Scatter(
                    x=site_data['tSNE_X'],
                    y=site_data['tSNE_Y'],
                    mode='markers',
                    name=f'{site}（検証）',
                    marker=dict(color=site_color_map[site], size=8, opacity=0.8, symbol='x'),
                    customdata=site_data[['Title', 'Text', 'Goal', 'Type', 'Group', 'Site']].values,
                    hovertemplate='<b>%{customdata[0]}</b><br>目標金額: %{customdata[2]:,}円<br>%{customdata[1]}<br>種別: %{customdata[3]}<br>グループ: %{customdata[4]}<br>サイト: %{customdata[5]}<extra></extra>'
                ),
                row=3, col=2
            )

        fig.update_layout(
            width=2400,
            height=1800,
            showlegend=True,
            legend_title_text='凡例',
            legend=dict(
                title_text='凡例',
                orientation='v',
                x=1.02,
                y=0.5,
                xanchor='left',
                yanchor='middle',
                font=dict(size=16)
            ),
            title_text=f"{result['title_prefix']} - {result['model_name']}｜クラスタ・カテゴリ・サイト別色分け（学習/検証データ）"
        )
        for row in range(1, 4):
            for col in range(1, 3):
                fig.update_xaxes(title_text='tSNE_X', row=row, col=col)
                fig.update_yaxes(title_text='tSNE_Y', row=row, col=col)

        output_file = os.path.join(sub_output_dir, f"interactive_clustering_{result_key}_compare.html")
        fig.write_html(output_file)
        print(f"クラスタ・カテゴリ・サイト別色分け（学習/検証データ）のインタラクティブ可視化を保存しました: {output_file}")
        return fig

    def create_lda_style_visualization(self, result_key, n_topics=10):
        """
        LDA風の可視化を作成
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        result = self.clustering_results[result_key]
        
        # 有効なデータのみを抽出
        all_indices = result['train_indices'] + result['test_indices']
        valid_data = [self.processed_data[i] for i in all_indices]
        
        # TF-IDFベクトライザーでテキストをベクトル化
        vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words=None,
            ngram_range=(1, 2)
        )
        
        tfidf_matrix = vectorizer.fit_transform(valid_data)
        feature_names = vectorizer.get_feature_names_out()

        # LDAモデルの適用
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=100
        )
        
        lda_output = lda.fit_transform(tfidf_matrix)

        # トピックごとの特徴語とスコアを抽出
        topic_keywords = []
        for topic_idx, topic in enumerate(lda.components_):
            top_features_ind = topic.argsort()[:-11:-1]
            term_score_pairs = [(feature_names[i], topic[i]) for i in top_features_ind]
            topic_keywords.append(term_score_pairs)

        # クラスタごとのトピック分布を計算
        cluster_topic_dist = {}
        for cluster_id in range(len(result['clusters'])):
            cluster_indices = [i for i, label in enumerate(result['labels']) if label == cluster_id]
            if cluster_indices:
                cluster_topics = lda_output[cluster_indices].mean(axis=0)
                cluster_topic_dist[cluster_id] = cluster_topics

        # --- 可視化レイアウトの全面改修 ---
        # constrained_layoutを使用して要素の重なりを自動的に防ぐ
        fig = plt.figure(figsize=(16, 8 + n_topics * 2.5), constrained_layout=True)
        
        # GridSpecを使用して、ヒートマップとテキストリストの領域を定義
        gs = fig.add_gridspec(n_topics + 1, 1, height_ratios=[5] + [1] * n_topics)

        # 1. ヒートマップを上の大きな領域に描画
        ax_heatmap = fig.add_subplot(gs[0, 0])
        if cluster_topic_dist:
            topic_dist_df = pd.DataFrame(cluster_topic_dist).T
            sns.heatmap(topic_dist_df, annot=True, cmap='YlOrRd', ax=ax_heatmap, fmt=".2f")
            ax_heatmap.set_title('クラスタごとのトピック分布', fontsize=16, pad=20)
            ax_heatmap.set_xlabel('トピックID')
            ax_heatmap.set_ylabel('クラスタID')
        
        # 2. トピックごとの特徴語を下にリスト表示
        for i, terms in enumerate(topic_keywords):
            ax_text = fig.add_subplot(gs[i + 1, 0])
            ax_text.axis('off')  # 軸は不要なので非表示

            # 表示するテキストコンテンツを作成
            text_content = f"トピック {i + 1}:\n" + "\n".join([f"  - {term} (スコア: {score:.2f})" for term, score in terms])
            
            # テキストを描画 (family='monospace' を削除して文字化けを修正)
            ax_text.text(0.01, 0.5, text_content, 
                         ha='left', va='center', 
                         fontsize=12,
                         bbox=dict(boxstyle="round,pad=0.5", facecolor='#F0F0F0', alpha=0.9))
        
        # 保存
        output_file = os.path.join(sub_output_dir, f"lda_style_visualization_{result_key}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"LDA風可視化を保存しました: {output_file}")
        plt.show()

        return topic_keywords, cluster_topic_dist

    def analyze_cluster_keywords(self, result_key, top_n=15):
        """
        クラスタごとの特徴的な単語を分析
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        
        if result['model_name'] == "CBOW":
            model = self.model_cbow
        else:
            model = self.model_sg

        # クラスタごとのテキストを整理
        cluster_texts = {i: [] for i in range(len(result['clusters']))}
        all_indices = result['train_indices'] + result['test_indices']
        all_labels = np.concatenate([result['train_labels'], result['test_labels']])
        for i, cluster in enumerate(all_labels):
            original_idx = all_indices[i]
            cluster_texts[int(cluster)].append(self.processed_data[original_idx])

        # 各クラスタの特徴的な単語を抽出
        cluster_keywords = {}
        for cluster_id, texts in cluster_texts.items():
            if texts:
                keywords = extract_cluster_keywords(texts, model, top_n=top_n)
                cluster_keywords[cluster_id] = keywords

        # 可視化
        n_clusters = len(cluster_keywords)
        fig, axes = plt.subplots(2, (n_clusters + 1) // 2, figsize=(20, 12))
        axes = axes.flatten() if n_clusters > 1 else [axes]

        for i, (cluster_id, keywords) in enumerate(cluster_keywords.items()):
            if i < len(axes):
                words = list(keywords.keys())
                counts = list(keywords.values())
                n_words = len(words)
                fontsize = max(6, min(12, 120 // max(n_words, 1)))
                
                # クラスタリングで使用する色を取得
                color = self.get_cluster_color(int(cluster_id))
                # RGB形式の文字列をmatplotlibで使用できる色に変換
                if color.startswith('rgb('):
                    rgb_str = color.replace('rgb(', '').replace(')', '')
                    rgb_values = [int(x.strip()) for x in rgb_str.split(',')]
                    matplotlib_color = tuple([x/255 for x in rgb_values])
                else:
                    matplotlib_color = color
                
                axes[i].barh(range(n_words), counts, color=matplotlib_color, alpha=0.7)
                axes[i].set_yticks(range(n_words))
                axes[i].set_yticklabels(words, fontsize=fontsize)
                axes[i].set_title(f'クラスタ {cluster_id} の特徴語')
                axes[i].set_xlabel('出現回数')
                # y軸の目盛りを1.0刻みに
                max_count = max(counts) if counts else 1
                # 横軸の目盛り数を自動調整し重なりを防ぐ
                axes[i].xaxis.set_major_locator(MaxNLocator(nbins='auto', integer=True, prune=None))
                for label in axes[i].get_xticklabels():
                    label.set_fontsize(10)
                if n_words > 15:
                    fig.set_figheight(12 + (n_words - 15) * 0.5)

        # 余分なサブプロットを非表示
        for i in range(n_clusters, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        
        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        # 保存
        output_file = os.path.join(sub_output_dir, f"cluster_keywords_analysis_{result_key}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"クラスタキーワード分析を保存しました: {output_file}")
        plt.show()

        return cluster_keywords

    def analyze_cluster_titles(self, result_key, top_n=10):
        """
        クラスタごとのタイトル分析
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        
        valid_original_indices = result['valid_original_indices']

        # 各クラスタの代表的なタイトルを抽出
        cluster_titles = {}
        for cluster_id in range(len(result['clusters'])):
            # このクラスタに属する元のデータのインデックスを取得
            indices_in_cluster = [
                valid_original_indices[i] 
                for i, label in enumerate(result['labels']) 
                if label == cluster_id
            ]
            # 実際のタイトルを取得
            titles_in_cluster = [self.titles[i] for i in indices_in_cluster]
            cluster_titles[cluster_id] = titles_in_cluster[:top_n]

        # 結果を表示
        print(f"\n{result['title_prefix']} - {result['model_name']} クラスタごとの代表タイトル:")
        for cluster_id, titles in cluster_titles.items():
            # サンプル数を計算
            sample_count = sum(1 for label in result['labels'] if label == cluster_id)
            print(f"\nクラスタ {cluster_id} (サンプル数: {sample_count}):")
            for i, title in enumerate(titles, 1):
                print(f"  {i}. {title}")

        # CSVファイルに保存
        titles_data = []
        for cluster_id, titles in cluster_titles.items():
            sample_count = sum(1 for label in result['labels'] if label == cluster_id)
            for rank, title in enumerate(titles, 1):
                titles_data.append({
                    'クラスタID': cluster_id,
                    'ランク': rank,
                    'タイトル': title,
                    'クラスタ内サンプル数': sample_count
                })

        df_titles = pd.DataFrame(titles_data)
        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)
        output_file = os.path.join(sub_output_dir, f"cluster_titles_{result_key}.csv")
        df_titles.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"クラスタタイトル分析を保存しました: {output_file}")

        return cluster_titles

    def create_comprehensive_dashboard(self, result_key):
        """
        包括的なダッシュボードを作成
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        
        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        # サブプロットを作成
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('クラスタリング結果', 'クラスタサイズ分布', '全体目標金額分布', '全体特徴語分析', '全体カテゴリー分布', 'クラスタごとカテゴリー分布'),
            specs=[[{"type": "scatter"}, {"type": "bar"}],
                   [{"type": "histogram"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )

        # 1. クラスタリング結果の散布図
        all_tsne = np.vstack([result['train_tsne'], result['test_tsne']])
        all_labels = np.concatenate([result['train_labels'], result['test_labels']])
        all_indices = result['train_indices'] + result['test_indices']
        
        df = pd.DataFrame({
            'tSNE_X': all_tsne[:, 0],
            'tSNE_Y': all_tsne[:, 1],
            'Cluster': all_labels,
            'Title': [self.titles[i] for i in all_indices],
            'Goal': [self.goals[i] for i in all_indices],
            'Category': [self.categories[i] for i in all_indices],
        })

        # --- ANOVA（分散分析）を追加 ---
        # クラスタごとの目標金額リストを作成
        goal_lists = []
        cluster_goals_dict = {}
        for cluster_id in sorted(df['Cluster'].unique()):
            goals_in_cluster = df[df['Cluster'] == cluster_id]['Goal'].dropna().astype(float)
            if len(goals_in_cluster) > 0:
                goal_lists.append(goals_in_cluster.values)
                cluster_goals_dict[cluster_id] = goals_in_cluster.values
        anova_result_str = ""
        p_val = None
        if len(goal_lists) >= 2:
            try:
                f_val, p_val = f_oneway(*goal_lists)
                anova_result_str = f"ANOVA結果: F値 = {f_val:.4f}, p値 = {p_val:.4e}"
                print("\n=== クラスタごとの目標金額に対するANOVA（分散分析） ===")
                print(anova_result_str)
                if p_val < 0.05:
                    print("  → 有意差あり (p < 0.05)")
                else:
                    print("  → 有意差なし (p >= 0.05)")
                # 結果をテキストファイルに保存
                anova_txt_path = os.path.join(sub_output_dir, f'anova_goal_result_{result_key}.txt')
                with open(anova_txt_path, 'w', encoding='utf-8') as f:
                    f.write(anova_result_str + '\n')
                    if p_val < 0.05:
                        f.write('有意差あり (p < 0.05)\n')
                    else:
                        f.write('有意差なし (p >= 0.05)\n')
                print(f"ANOVA結果を保存しました: {anova_txt_path}")
                
                # 箱ひげ図を作成
                self.create_anova_boxplot(result_key, cluster_goals_dict, p_val, result)
                
            except Exception as e:
                print(f"ANOVAの実行中にエラー: {e}")
        else:
            print("クラスタ数が2未満のためANOVAは実施しません")
        # --- ここまでANOVA追加 ---


        # クラスタごとの目標金額代表値を算出
        print("\n--- クラスタごとの目標金額代表値（ダッシュボード） ---")
        for cluster_id in sorted(df['Cluster'].unique()):
            goals_in_cluster = df[df['Cluster'] == cluster_id]['Goal'].dropna().astype(float)
            if len(goals_in_cluster) > 0:
                # Convert to 万円
                goals_in_cluster_man = goals_in_cluster / 10000
                mean_goal = goals_in_cluster_man.mean()
                median_goal = goals_in_cluster_man.median()
                plt.figure(figsize=(8, 4))
                
                # クラスタリングで使用する色を取得
                cluster_color = self.get_cluster_color(int(cluster_id))
                # RGB形式の文字列をmatplotlibで使用できる色に変換
                if cluster_color.startswith('rgb('):
                    rgb_str = cluster_color.replace('rgb(', '').replace(')', '')
                    rgb_values = [int(x.strip()) for x in rgb_str.split(',')]
                    matplotlib_color = tuple([x/255 for x in rgb_values])
                else:
                    matplotlib_color = cluster_color
                
                plt.hist(goals_in_cluster_man, bins=20, color=matplotlib_color, edgecolor='black', label='分布')
                min_goal = goals_in_cluster_man.min()
                max_goal = goals_in_cluster_man.max()
                mean_goal = goals_in_cluster_man.mean()
                median_goal = goals_in_cluster_man.median()
                plt.axvline(mean_goal, color='red', linestyle='--', linewidth=2, label=f'平均: {mean_goal:,.1f}万円')
                plt.axvline(median_goal, color='green', linestyle=':', linewidth=2, label=f'中央値: {median_goal:,.1f}万円')
                plt.title(f'クラスタ {int(cluster_id)} の目標金額分布\n{result["title_prefix"]} - {result["model_name"]}\n(最小: {min_goal:,.1f} 万円, 最大: {max_goal:,.1f} 万円)')
                plt.xlabel('目標金額 (万円)')
                plt.ylabel('件数')
                ax = plt.gca()
                # Remove 万 from tick labels, just show the number
                def to_man(x, pos):
                    return f"{x:,.0f}" if x >= 1 else f"{x:.1f}"
                ax.xaxis.set_major_formatter(ticker.FuncFormatter(to_man))
                plt.xticks(rotation=30)
                plt.legend()
                plt.tight_layout()
                hist_path = os.path.join(sub_output_dir, f'goal_hist_cluster{int(cluster_id)}_{result_key}.png')
                plt.savefig(hist_path, dpi=150)
                plt.close()
                print(f"  → ヒストグラム画像を保存: {hist_path}")
            else:
                print(f"クラスタ {int(cluster_id)}: データなし")

        # 2. 全体目標金額分布（Plotlyヒストグラム）
        all_goals = df['Goal'].dropna().astype(float)
        if len(all_goals) > 0:
            import math
            min_goal = all_goals.min()
            max_goal = all_goals.max()
            N = len(all_goals)
            bin_sturges = int(math.ceil(1 + math.log2(N)))
            bin_sqrt = int(math.ceil(math.sqrt(N)))
            nbins = max(10, min(40, (bin_sturges + bin_sqrt) // 2))
            bin_width = max(10000, min(500000, int((max_goal - min_goal) / nbins)))
            xbins = dict(start=min_goal, end=max_goal + bin_width, size=bin_width)
            fig_width = min(2000, max(1000, nbins * 40))
            
            # 全体のみ
            fig.add_trace(go.Histogram(
                x=all_goals,
                xbins=xbins,
                nbinsx=nbins,
                marker_color='skyblue',
                name='全体目標金額分布',
                opacity=0.85
            ), row=2, col=1)
            
            # 万円単位のカスタムラベル（最大20個程度に間引き）
            tick_step = max(bin_width, int((max_goal - min_goal) / 20))
            tickvals = list(range(int(min_goal), int(max_goal) + bin_width, tick_step))
            ticktext = [f"{int(x/10000)}" for x in tickvals]  # 「万」を削除
            fig.update_xaxes(title_text='目標金額 (万円)', row=2, col=1, tickvals=tickvals, ticktext=ticktext, tickangle=30, range=[min_goal, max_goal + bin_width])
            fig.update_yaxes(title_text='件数', row=2, col=1)
            fig.layout.width = fig_width
            fig.layout.annotations[2].update(text='全体目標金額分布')
        else:
            fig.add_trace(go.Scatter(x=[], y=[]), row=2, col=1)
            fig.layout.annotations[2].update(text='全体目標金額分布（データなし）')

        for cluster_id in sorted(set(all_labels)):
            cluster_data = df[df['Cluster'] == cluster_id]
            fig.add_trace(
                go.Scatter(
                    x=cluster_data['tSNE_X'],
                    y=cluster_data['tSNE_Y'],
                    mode='markers',
                    name=f'クラスタ {int(cluster_id)}',
                    marker=dict(
                        size=8, 
                        opacity=0.7,
                        color=self.get_cluster_color(int(cluster_id))
                    )
                ),
                row=1, col=1
            )

        # 2. クラスタサイズ分布
        cluster_sizes = [len([l for l in all_labels if l == cluster_id]) 
                        for cluster_id in sorted(set(all_labels))]
        cluster_ids = [f'クラスタ {int(i)}' for i in sorted(set(all_labels))]
        
        fig.add_trace(
            go.Bar(x=cluster_ids, y=cluster_sizes, name='サンプル数'),
            row=1, col=2
        )

        # 3. トピック分布（簡略版）
        # ここではクラスタごとの単語頻度を表示
        if result['model_name'] == "CBOW":
            model = self.model_cbow
        else:
            model = self.model_sg

        cluster_texts = {i: [] for i in range(len(result['clusters']))}
        all_indices = result['train_indices'] + result['test_indices']
        all_labels = np.concatenate([result['train_labels'], result['test_labels']])
        for i, cluster in enumerate(all_labels):
            original_idx = all_indices[i]
            cluster_texts[int(cluster)].append(self.processed_data[original_idx])

        # 各クラスタの特徴的な単語を抽出
        top_words_per_cluster = {}
        for cluster_id, texts in cluster_texts.items():
            if texts:
                keywords = extract_cluster_keywords(texts, model, top_n=5)
                top_words_per_cluster[cluster_id] = list(keywords.keys())

        # 4. 全体特徴語分析（Bar）
        all_words = []
        for cluster_id, words in top_words_per_cluster.items():
            all_words.extend(words)
        
        word_counts = Counter(all_words)
        top_words = [word for word, count in word_counts.most_common(10)]
        word_freqs = [count for word, count in word_counts.most_common(10)]

        fig.add_trace(
            go.Bar(x=top_words, y=word_freqs, name='全体特徴語分析',
                   marker_color='lightcoral'),
            row=2, col=2
        )

        # 5. 全体カテゴリー分布
        all_categories = df['Category'].dropna()
        if len(all_categories) > 0:
            category_counts = Counter(all_categories)
            top_categories = [cat for cat, count in category_counts.most_common(10)]
            top_category_counts = [count for cat, count in category_counts.most_common(10)]
            
            fig.add_trace(
                go.Bar(x=top_categories, y=top_category_counts, name='全体カテゴリー分布',
                       marker_color='lightgreen'),
                row=3, col=1
            )

        # 6. クラスタごとカテゴリー分布（上位カテゴリーのみ）
        for cluster_id in sorted(set(all_labels)):
            cluster_data = df[df['Cluster'] == cluster_id]
            cluster_categories = cluster_data['Category'].dropna()
            if len(cluster_categories) > 0:
                category_counts = Counter(cluster_categories)
                top_categories_cluster = [cat for cat, count in category_counts.most_common(3)]
                top_category_counts_cluster = [count for cat, count in category_counts.most_common(3)]
                
                fig.add_trace(
                    go.Bar(x=top_categories_cluster, y=top_category_counts_cluster, 
                           name=f'クラスタ {int(cluster_id)}',
                           marker_color=self.get_cluster_color(int(cluster_id)),
                           opacity=0.7,
                           showlegend=False),
                    row=3, col=2
                )

        # レイアウトの調整
        fig.update_layout(
            title=f"{result['title_prefix']} - {result['model_name']} 包括的ダッシュボード",
            width=1600,
            height=1800,  # 高さを増やして3行に対応
            showlegend=True,
            legend=dict(
                title_text='クラスタ',
                orientation='v',
                x=1.02,
                y=0.5,
                xanchor='left',
                yanchor='middle',
                font=dict(size=16)
            )
        )
        
        # 特徴語分析の軸ラベルを設定
        fig.update_xaxes(title_text='特徴語', row=2, col=2)
        fig.update_yaxes(title_text='出現回数（クラスタ間合計）', row=2, col=2)
        
        # カテゴリー分布の軸ラベルを設定
        fig.update_xaxes(title_text='カテゴリー', row=3, col=1)
        fig.update_yaxes(title_text='出現回数', row=3, col=1)
        fig.update_xaxes(title_text='カテゴリー', row=3, col=2)
        fig.update_yaxes(title_text='出現回数（クラスタ内）', row=3, col=2)

        # HTMLファイルとして保存
        output_file = os.path.join(sub_output_dir, f"comprehensive_dashboard_{result_key}.html")
        fig.write_html(output_file)
        print(f"包括的ダッシュボードを保存しました: {output_file}")

        return fig

    def create_anova_boxplot(self, result_key, cluster_goals_dict, p_val, result):
        """
        ANOVA結果に基づく箱ひげ図を作成
        横軸：クラスタ、縦軸：目標金額、中央値昇順で並べ替え、有意差表記付き
        """
        if not cluster_goals_dict:
            print("クラスタごとの目標金額データがありません")
            return
            
        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)
        
        # クラスタごとの中央値を計算して昇順に並べ替え
        cluster_medians = {}
        for cluster_id, goals in cluster_goals_dict.items():
            cluster_medians[cluster_id] = np.median(goals)
        
        # 中央値で昇順ソート
        sorted_clusters = sorted(cluster_medians.items(), key=lambda x: x[1])
        sorted_cluster_ids = [cluster_id for cluster_id, _ in sorted_clusters]
        
        # 特徴的な5つのクラスタを選択
        # 最小値、25%タイル、中央値、75%タイル、最大値のクラスタを選択
        n_clusters = len(sorted_cluster_ids)
        if n_clusters > 5:
            # 5つの代表的なクラスタを選択
            selected_indices = [
                0,  # 最小値
                n_clusters // 4,  # 25%タイル
                n_clusters // 2,  # 中央値
                3 * n_clusters // 4,  # 75%タイル
                n_clusters - 1  # 最大値
            ]
            selected_cluster_ids = [sorted_cluster_ids[i] for i in selected_indices]
            print(f"特徴的な5つのクラスタを選択: {selected_cluster_ids}")
        else:
            selected_cluster_ids = sorted_cluster_ids
            print(f"全{len(selected_cluster_ids)}つのクラスタを表示")
        
        # 箱ひげ図のデータを準備（選択されたクラスタのみ）
        box_data = []
        cluster_labels = []
        
        for cluster_id in selected_cluster_ids:
            goals = cluster_goals_dict[cluster_id]
            # 万円単位に変換
            goals_man = goals / 10000
            box_data.append(goals_man)
            cluster_labels.append(f'クラスタ {int(cluster_id)}')
        
        # プロット作成
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # 箱ひげ図を描画
        bp = ax.boxplot(box_data, labels=cluster_labels, patch_artist=True)
        
        # クラスタリングで使用する色を設定
        for i, cluster_id in enumerate(selected_cluster_ids):
            color = self.get_cluster_color(int(cluster_id))
            # RGB形式の文字列をmatplotlibで使用できる色に変換
            if color.startswith('rgb('):
                # 'rgb(r,g,b)'形式を(r,g,b)のタプルに変換
                rgb_str = color.replace('rgb(', '').replace(')', '')
                rgb_values = [int(x.strip()) for x in rgb_str.split(',')]
                matplotlib_color = tuple([x/255 for x in rgb_values])
            else:
                matplotlib_color = color
            
            bp['boxes'][i].set_facecolor(matplotlib_color)
            bp['boxes'][i].set_alpha(0.7)
        
                    # ANOVA結果の詳細情報を計算（選択されたクラスタのみ）
            if p_val is not None and len(box_data) >= 2:
                # 選択されたクラスタのみでF値を再計算
                from scipy.stats import f_oneway
                f_val_selected, p_val_selected = f_oneway(*box_data)
                
                # 効果量（η²）を計算
                total_ss = 0
                between_ss = 0
                grand_mean = np.mean([np.mean(data) for data in box_data])
                
                for data in box_data:
                    total_ss += np.sum((data - grand_mean) ** 2)
                    between_ss += len(data) * (np.mean(data) - grand_mean) ** 2
                
                eta_squared = between_ss / total_ss if total_ss > 0 else 0
                
                # ペアワイズ比較のp値を計算（選択されたクラスタ間のみ）
                from scipy.stats import ttest_ind
                pairwise_pvals = {}
                for i in range(len(selected_cluster_ids)):
                    for j in range(i + 1, len(selected_cluster_ids)):
                        cluster1 = selected_cluster_ids[i]
                        cluster2 = selected_cluster_ids[j]
                        _, p_val_pair = ttest_ind(box_data[i], box_data[j])
                        pairwise_pvals[f"{cluster1}-{cluster2}"] = p_val_pair
                
                # 選択されたクラスタのみのANOVA結果を左上に表示
                anova_text = f"ANOVA (選択): F = {f_val_selected:.4f}, p = {p_val_selected:.2e}"
                significance_text = "有意差あり (p < 0.05)" if p_val_selected < 0.05 else "有意差なし (p >= 0.05)"
                
                ax.text(0.02, 0.98, anova_text, 
                       transform=ax.transAxes, 
                       horizontalalignment='left',
                       verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
                       fontsize=11, fontweight='bold')
                
                ax.text(0.02, 0.93, significance_text, 
                       transform=ax.transAxes, 
                       horizontalalignment='left',
                       verticalalignment='top',
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.8),
                       fontsize=10, fontweight='bold')
            
            # クラスタ統計情報を収集（選択されたクラスタのみ）
            cluster_stats = []
            for i, cluster_id in enumerate(selected_cluster_ids):
                data = box_data[i]
                n_samples = len(data)
                median_val = np.median(data)
                mean_val = np.mean(data)
                cluster_stats.append({
                    'cluster_id': cluster_id,
                    'n_samples': n_samples,
                    'median': median_val,
                    'mean': mean_val
                })
            
            # クラスタ統計情報をtxtファイルに保存
            stats_txt_path = os.path.join(sub_output_dir, f'cluster_statistics_{result_key}.txt')
            with open(stats_txt_path, 'w', encoding='utf-8') as f:
                f.write(f"{result['title_prefix']} - {result['model_name']} クラスタ統計情報（選択クラスタ）\n")
                f.write("=" * 50 + "\n\n")
                f.write("選択されたクラスタ:\n")
                f.write(f"{selected_cluster_ids}\n\n")
                f.write("ANOVA結果（選択クラスタ）:\n")
                f.write(f"F値 = {f_val_selected:.4f}\n")
                f.write(f"p値 = {p_val_selected:.2e}\n")
                f.write(f"効果量(η²) = {eta_squared:.4f}\n")
                f.write(f"結果: {significance_text}\n\n")
                
                f.write("クラスタごとの統計情報:\n")
                f.write("-" * 30 + "\n")
                for stat in cluster_stats:
                    f.write(f"クラスタ {stat['cluster_id']}: n={stat['n_samples']}, "
                           f"中央値={stat['median']:.1f}万円, 平均={stat['mean']:.1f}万円\n")
                
                f.write("\nペアワイズ比較結果:\n")
                f.write("-" * 30 + "\n")
                for pair, p_val_pair in pairwise_pvals.items():
                    cluster1, cluster2 = pair.split('-')
                    if p_val_pair < 0.001:
                        sig_text = "***"
                    elif p_val_pair < 0.01:
                        sig_text = "**"
                    elif p_val_pair < 0.05:
                        sig_text = "*"
                    else:
                        sig_text = "n.s."
                    f.write(f"クラスタ{cluster1}-クラスタ{cluster2}: {sig_text} (p={p_val_pair:.2e})\n")
            
            print(f"クラスタ統計情報を保存しました: {stats_txt_path}")
            
            # ペアワイズ比較の結果をグラフ内に表示（統計的優位性があるもののみ）
            y_max = max([np.max(data) for data in box_data])
            y_bracket_start = y_max * 1.15
            bracket_spacing = y_max * 0.1
            
            significant_pairs = []
            for pair, p_val_pair in pairwise_pvals.items():
                if p_val_pair < 0.05:  # 統計的優位性があるもののみ
                    cluster1, cluster2 = pair.split('-')
                    cluster1_idx = selected_cluster_ids.index(int(cluster1)) + 1
                    cluster2_idx = selected_cluster_ids.index(int(cluster2)) + 1
                    significant_pairs.append({
                        'cluster1_idx': cluster1_idx,
                        'cluster2_idx': cluster2_idx,
                        'p_val': p_val_pair
                    })
            
            # 有意なペアをp値でソート（小さい順）
            significant_pairs.sort(key=lambda x: x['p_val'])
            
            # ブラケットを重複しないように配置
            used_y_positions = []
            for i, pair_info in enumerate(significant_pairs):
                y_pos = y_bracket_start + i * bracket_spacing
                
                # 有意差の表記
                if pair_info['p_val'] < 0.001:
                    sig_text = "***"
                elif pair_info['p_val'] < 0.01:
                    sig_text = "**"
                elif pair_info['p_val'] < 0.05:
                    sig_text = "*"
                else:
                    continue
                
                # ブラケットを描画
                cluster1_idx = pair_info['cluster1_idx']
                cluster2_idx = pair_info['cluster2_idx']
                
                # 水平線とブラケット
                ax.plot([cluster1_idx, cluster1_idx, cluster2_idx, cluster2_idx], 
                       [y_pos, y_pos + bracket_spacing*0.3, y_pos + bracket_spacing*0.3, y_pos], 
                       'k-', linewidth=1.5)
                
                # p値を表示
                ax.text((cluster1_idx + cluster2_idx) / 2, y_pos + bracket_spacing*0.4, 
                       f"{sig_text}\np={pair_info['p_val']:.2e}", 
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        # グラフの設定
        ax.set_title(f'{result["title_prefix"]} - {result["model_name"]}\nクラスタごと目標金額分布（中央値昇順）', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('クラスタ', fontsize=12)
        ax.set_ylabel('目標金額 (万円)', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # 中央値をグラフ上に表示（選択されたクラスタのみ）
        for i, cluster_id in enumerate(selected_cluster_ids):
            median = cluster_medians[cluster_id]
            median_man = median / 10000
            ax.text(i + 1, median_man, f'{median_man:.1f}', 
                   ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # レイアウト調整
        plt.tight_layout()
        
        # 保存
        boxplot_path = os.path.join(sub_output_dir, f'anova_boxplot_{result_key}.png')
        plt.savefig(boxplot_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"ANOVA箱ひげ図を保存しました: {boxplot_path}")

    def create_interactive_goal_distribution(self, result_key):
        """
        クラスタごとの目標金額分布をインタラクティブに比較できるHTMLを出力
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return
        # サブディレクトリ作成（必ずここで定義）
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)
        result = self.clustering_results[result_key]
        all_indices = result['train_indices'] + result['test_indices']
        all_labels = np.concatenate([result['train_labels'], result['test_labels']])
        
        # クラスタごとに目標金額リストを抽出
        cluster_goals = {}
        for i, cluster in enumerate(all_labels):
            idx = all_indices[i]
            goal = self.goals[idx]
            if goal is not None:
                cluster_goals.setdefault(int(cluster), []).append(goal)
        
        # 全体分布
        all_goals = [self.goals[i] for i in all_indices if self.goals[i] is not None]
        if not all_goals:
            print("目標金額データがありません")
            return
            
        # 特徴語分析の準備
        if result['model_name'] == "CBOW":
            model = self.model_cbow
        else:
            model = self.model_sg

        cluster_texts = {i: [] for i in range(len(result['clusters']))}
        for i, cluster in enumerate(all_labels):
            original_idx = all_indices[i]
            cluster_texts[int(cluster)].append(self.processed_data[original_idx])

        # 各クラスタの特徴的な単語を抽出
        top_words_per_cluster = {}
        for cluster_id, texts in cluster_texts.items():
            if texts:
                keywords = extract_cluster_keywords(texts, model, top_n=5)
                top_words_per_cluster[cluster_id] = list(keywords.keys())
        
        min_goal = min(all_goals)
        max_goal = max(all_goals)
        N = len(all_goals)
        # bin数自動決定（Sturges' ruleとsqrt法の平均、10～40の範囲で制限）
        import math
        bin_sturges = int(math.ceil(1 + math.log2(N)))
        bin_sqrt = int(math.ceil(math.sqrt(N)))
        nbins = max(10, min(40, (bin_sturges + bin_sqrt) // 2))
        # bin幅自動決定（1万円～50万円幅で制限）
        bin_width = max(10000, min(500000, int((max_goal - min_goal) / nbins)))
        xbins = dict(start=min_goal, end=max_goal + bin_width, size=bin_width)
        # 横幅自動調整（bin数に応じて1000～2000px）
        fig_width = min(2000, max(1000, nbins * 40))
        
        # サブプロットを作成（目標金額分布 + 特徴語分析）
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('クラスタごと目標金額分布', 'クラスタごと特徴語分析'),
            specs=[[{"type": "histogram"}], [{"type": "bar"}]],
            vertical_spacing=0.15
        )
        
        # 1. 目標金額分布ヒストグラム
        for cid in sorted(cluster_goals.keys()):
            goals = cluster_goals[cid]
            if len(goals) > 0:
                goals = [float(g) for g in goals]  # 明示的にfloatに変換
                fig.add_trace(go.Histogram(
                    x=goals,
                    name=f'クラスタ {cid}',
                    marker_color=self.get_cluster_color(int(cid)),
                    opacity=0.7,
                    legendgroup=f"cluster_{cid}",
                    showlegend=True
                ), row=1, col=1)
        
        # 2. クラスタごと特徴語分析
        for cluster_id, words in top_words_per_cluster.items():
            if words:
                word_counts_cluster = Counter(words)
                top_words_cluster = [word for word, count in word_counts_cluster.most_common(5)]  # 上位5語
                word_freqs_cluster = [count for word, count in word_counts_cluster.most_common(5)]
                # バー幅を調整（例: 0.6）
                bar_width = 0.6
                fig.add_trace(
                    go.Bar(
                        x=top_words_cluster,
                        y=word_freqs_cluster,
                        name=f'クラスタ {cluster_id}',
                        marker_color=self.get_cluster_color(cluster_id),
                        opacity=0.7,
                        visible=True,
                        legendgroup=f"cluster_{cluster_id}",  # 追加: クラスタごとにグループ化
                        showlegend=False,  # Bar側は凡例非表示
                        width=[bar_width]*len(top_words_cluster)
                    ),
                    row=2, col=1
                )
        
        # レイアウト
        fig.update_layout(
            barmode='group',  # overlayからgroupに変更
            bargap=0.3,  # バー間隔を広げる
            title=f"{result['title_prefix']} - {result['model_name']}｜目標金額分布・特徴語分析（bin幅: {bin_width//10000}万円, bin数: {nbins}）",
            width=1600,
            height=1200,
            showlegend=True,
            legend_title_text='クラスタ',
            legend=dict(
                title_text='クラスタ',
                orientation='v',
                x=1.02,
                y=0.5,
                xanchor='left',
                yanchor='middle',
                font=dict(size=16)
            )
        )
        
        # 目標金額分布の軸設定
        fig.update_xaxes(title_text='目標金額 (万円)', row=1, col=1)
        fig.update_yaxes(title_text='件数', row=1, col=1)
        
        # 特徴語分析の軸設定
        fig.update_xaxes(title_text='特徴語', row=2, col=1)
        fig.update_yaxes(title_text='出現回数（クラスタ内）', row=2, col=1)
        
        # 万円単位のカスタムラベル（最大20個程度に間引き）
        tick_step = max(bin_width, int((max_goal - min_goal) / 20))
        tickvals = list(range(int(min_goal), int(max_goal) + bin_width, tick_step))
        ticktext = [f"{int(x/10000)}" for x in tickvals]  # 「万」を削除
        fig.update_xaxes(tickvals=tickvals, ticktext=ticktext, tickangle=30, row=1, col=1)
        
        # HTML保存
        output_file = os.path.join(sub_output_dir, f'cluster_goal_interactive_{result_key}.html')
        fig.write_html(output_file)
        print(f"クラスタごとの目標金額分布・特徴語分析（インタラクティブ）を保存しました: {output_file}")

    def analyze_cluster_categories(self, result_key):
        """
        クラスタごとのカテゴリー分布を分析
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        all_indices = result['train_indices'] + result['test_indices']
        labels = result['labels']
        categories = self.categories # カテゴリー列を取得

        # クラスタごとのカテゴリー分布を計算
        cluster_category_dist = {}
        for cluster_id in range(len(result['clusters'])):
            cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
            if cluster_indices:
                # このクラスタに属するカテゴリーのリストを取得
                category_list = [categories[i] for i in cluster_indices]
                # カテゴリーの出現回数をカウント
                category_counts = Counter(category_list)
                # カテゴリー名をキーにして、カウントを値にする辞書に変換
                cluster_category_dist[cluster_id] = dict(category_counts)

        # 可視化
        n_clusters = len(cluster_category_dist)
        fig, axes = plt.subplots(2, (n_clusters + 1) // 2, figsize=(20, 12))
        axes = axes.flatten() if n_clusters > 1 else [axes]

        for i, (cluster_id, category_counts) in enumerate(cluster_category_dist.items()):
            if i < len(axes):
                # カテゴリー名をリストに変換
                categories_in_cluster = list(category_counts.keys())
                # カウントをリストに変換
                counts_in_cluster = list(category_counts.values())
                n_categories = len(categories_in_cluster)
                fontsize = max(6, min(12, 120 // max(n_categories, 1)))
                
                # クラスタリングで使用する色を取得
                color = self.get_cluster_color(int(cluster_id))
                # RGB形式の文字列をmatplotlibで使用できる色に変換
                if color.startswith('rgb('):
                    rgb_str = color.replace('rgb(', '').replace(')', '')
                    rgb_values = [int(x.strip()) for x in rgb_str.split(',')]
                    matplotlib_color = tuple([x/255 for x in rgb_values])
                else:
                    matplotlib_color = color
                
                axes[i].barh(range(n_categories), counts_in_cluster, color=matplotlib_color, alpha=0.7)
                axes[i].set_yticks(range(n_categories))
                axes[i].set_yticklabels(categories_in_cluster, fontsize=fontsize)
                axes[i].set_title(f'クラスタ {cluster_id} のカテゴリー分布')
                axes[i].set_xlabel('出現回数')
                # y軸の目盛りを1.0刻みに
                max_count = max(counts_in_cluster) if counts_in_cluster else 1
                # 横軸の目盛り数を自動調整し重なりを防ぐ
                axes[i].xaxis.set_major_locator(MaxNLocator(nbins='auto', integer=True, prune=None))
                for label in axes[i].get_xticklabels():
                    label.set_fontsize(10)
                if n_categories > 15:
                    fig.set_figheight(12 + (n_categories - 15) * 0.5)

        # 余分なサブプロットを非表示
        for i in range(n_clusters, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        
        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        # 保存
        output_file = os.path.join(sub_output_dir, f"cluster_category_distribution_{result_key}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"クラスタカテゴリー分布を保存しました: {output_file}")
        plt.show()

        # CSVファイルに詳細統計を保存
        category_stats_data = []
        for cluster_id, category_counts in cluster_category_dist.items():
            cluster_size = sum(category_counts.values())
            for category, count in category_counts.items():
                percentage = (count / cluster_size) * 100
                category_stats_data.append({
                    'クラスタID': cluster_id,
                    'カテゴリー': category,
                    '出現回数': count,
                    'クラスタ内割合(%)': round(percentage, 2),
                    'クラスタサイズ': cluster_size
                })

        df_category_stats = pd.DataFrame(category_stats_data)
        csv_output_file = os.path.join(sub_output_dir, f"cluster_category_statistics_{result_key}.csv")
        df_category_stats.to_csv(csv_output_file, index=False, encoding='utf-8-sig')
        print(f"クラスタカテゴリー統計を保存しました: {csv_output_file}")

        # 結果を表示
        print(f"\n{result['title_prefix']} - {result['model_name']} クラスタごとのカテゴリー分布:")
        for cluster_id, category_counts in cluster_category_dist.items():
            cluster_size = sum(category_counts.values())
            print(f"\nクラスタ {cluster_id} (サンプル数: {cluster_size}):")
            # 出現回数でソート
            sorted_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
            for category, count in sorted_categories:
                percentage = (count / cluster_size) * 100
                print(f"  - {category}: {count}件 ({percentage:.1f}%)")

        return cluster_category_dist

    def analyze_simplified_categories(self, result_key):
        """
        簡略化されたカテゴリー（地域活性・ガジェット・その他）の分析
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        all_indices = result['train_indices'] + result['test_indices']
        labels = result['labels']
        categories = self.categories

        # クラスタごとの簡略化カテゴリー分布を計算
        cluster_category_dist = {}
        for cluster_id in range(len(result['clusters'])):
            cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
            if cluster_indices:
                category_list = [categories[i] for i in cluster_indices]
                category_counts = Counter(category_list)
                cluster_category_dist[cluster_id] = dict(category_counts)

        # 可視化
        n_clusters = len(cluster_category_dist)
        fig, axes = plt.subplots(2, (n_clusters + 1) // 2, figsize=(20, 12))
        axes = axes.flatten() if n_clusters > 1 else [axes]

        # 色の定義
        category_colors = {
            '地域活性': '#2ca02c',  # 緑
            'ガジェット': '#1f77b4',  # 青
            'その他': '#ff7f0e'  # オレンジ
        }

        for i, (cluster_id, category_counts) in enumerate(cluster_category_dist.items()):
            if i < len(axes):
                categories_in_cluster = list(category_counts.keys())
                counts_in_cluster = list(category_counts.values())
                n_categories = len(categories_in_cluster)
                
                # 色を指定
                colors = [category_colors.get(cat, '#7f7f7f') for cat in categories_in_cluster]
                
                # 円グラフで表示
                wedges, texts, autotexts = axes[i].pie(
                    counts_in_cluster, 
                    labels=categories_in_cluster,
                    colors=colors,
                    autopct='%1.1f%%',
                    startangle=90
                )
                
                # クラスタリングで使用する色でタイトルの背景色を設定
                cluster_color = self.get_cluster_color(int(cluster_id))
                if cluster_color.startswith('rgb('):
                    rgb_str = cluster_color.replace('rgb(', '').replace(')', '')
                    rgb_values = [int(x.strip()) for x in rgb_str.split(',')]
                    matplotlib_color = tuple([x/255 for x in rgb_values])
                else:
                    matplotlib_color = cluster_color
                
                axes[i].set_title(f'クラスタ {cluster_id} のカテゴリー分布\n(サンプル数: {sum(counts_in_cluster)})', 
                                bbox=dict(boxstyle="round,pad=0.3", facecolor=matplotlib_color, alpha=0.3))
                
                # テキストの色を調整
                for autotext in autotexts:
                    autotext.set_color('white')
                    autotext.set_fontweight('bold')

        # 余分なサブプロットを非表示
        for i in range(n_clusters, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()
        
        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        # 保存
        output_file = os.path.join(sub_output_dir, f"simplified_category_distribution_{result_key}.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"簡略化カテゴリー分布を保存しました: {output_file}")
        plt.show()

        # CSVファイルに詳細統計を保存
        category_stats_data = []
        for cluster_id, category_counts in cluster_category_dist.items():
            cluster_size = sum(category_counts.values())
            for category, count in category_counts.items():
                percentage = (count / cluster_size) * 100
                category_stats_data.append({
                    'クラスタID': cluster_id,
                    'カテゴリー': category,
                    '出現回数': count,
                    'クラスタ内割合(%)': round(percentage, 2),
                    'クラスタサイズ': cluster_size
                })

        df_category_stats = pd.DataFrame(category_stats_data)
        csv_output_file = os.path.join(sub_output_dir, f"simplified_category_statistics_{result_key}.csv")
        df_category_stats.to_csv(csv_output_file, index=False, encoding='utf-8-sig')
        print(f"簡略化カテゴリー統計を保存しました: {csv_output_file}")

        # 分類根拠の詳細CSVファイルも保存
        classification_details = []
        for i, original_idx in enumerate(all_indices):
            classification_details.append({
                'インデックス': original_idx,
                'タイトル': self.titles[original_idx],
                '元カテゴリー': self.categories[original_idx] if hasattr(self, 'original_categories') else 'N/A',
                '分類結果': self.categories[original_idx],
                '分類根拠': self.classification_reasons[original_idx] if hasattr(self, 'classification_reasons') else 'N/A',
                'クラスタID': labels[i]
            })

        df_classification_details = pd.DataFrame(classification_details)
        details_csv_output_file = os.path.join(sub_output_dir, f"classification_details_{result_key}.csv")
        df_classification_details.to_csv(details_csv_output_file, index=False, encoding='utf-8-sig')
        print(f"分類詳細データを保存しました: {details_csv_output_file}")

        # 結果を表示
        print(f"\n{result['title_prefix']} - {result['model_name']} クラスタごとの簡略化カテゴリー分布:")
        for cluster_id, category_counts in cluster_category_dist.items():
            cluster_size = sum(category_counts.values())
            print(f"\nクラスタ {cluster_id} (サンプル数: {cluster_size}):")
            # 出現回数でソート
            sorted_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
            for category, count in sorted_categories:
                percentage = (count / cluster_size) * 100
                print(f"  - {category}: {count}件 ({percentage:.1f}%)")

        # 全体の分布も表示
        all_categories = [categories[i] for i in all_indices]
        all_category_counts = Counter(all_categories)
        total_samples = len(all_categories)
        print(f"\n全体の簡略化カテゴリー分布 (総サンプル数: {total_samples}):")
        for category, count in all_category_counts.most_common():
            percentage = (count / total_samples) * 100
            print(f"  - {category}: {count}件 ({percentage:.1f}%)")

        # 分類根拠の統計も表示
        if hasattr(self, 'classification_reasons'):
            print(f"\n分類根拠の統計:")
            reason_counts = Counter(self.classification_reasons)
            for reason, count in reason_counts.most_common(10):
                print(f"  - {reason}: {count}件")

        return cluster_category_dist

    def create_interactive_category_distribution(self, result_key):
        """
        クラスタごとのカテゴリー分布をインタラクティブに比較できるHTMLを出力
        """
        if result_key not in self.clustering_results:
            print(f"結果キー '{result_key}' が見つかりません")
            return

        result = self.clustering_results[result_key]
        all_indices = result['train_indices'] + result['test_indices']
        labels = result['labels']
        categories = self.categories

        # クラスタごとにカテゴリーリストを抽出
        cluster_categories = {}
        for i, cluster in enumerate(labels):
            idx = all_indices[i]
            category = categories[idx]
            if category:  # カテゴリーが空でない場合のみ
                cluster_categories.setdefault(int(cluster), []).append(category)

        # 全体分布
        all_categories = [categories[i] for i in all_indices if categories[i]]
        if not all_categories:
            print("カテゴリーデータがありません")
            return

        # サブプロットを作成（カテゴリー分布 + クラスタごと詳細）
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('全体カテゴリー分布', 'クラスタごとカテゴリー分布'),
            specs=[[{"type": "bar"}], [{"type": "bar"}]],
            vertical_spacing=0.15
        )

        # 1. 全体カテゴリー分布
        all_category_counts = Counter(all_categories)
        top_categories = [cat for cat, count in all_category_counts.most_common(10)]
        top_counts = [count for cat, count in all_category_counts.most_common(10)]

        fig.add_trace(go.Bar(
            x=top_categories,
            y=top_counts,
            name='全体カテゴリー分布',
            marker_color='lightblue',
            opacity=0.8
        ), row=1, col=1)

        # 2. クラスタごとカテゴリー分布
        for cluster_id in sorted(cluster_categories.keys()):
            categories_in_cluster = cluster_categories[cluster_id]
            if categories_in_cluster:
                category_counts = Counter(categories_in_cluster)
                top_categories_cluster = [cat for cat, count in category_counts.most_common(5)]
                top_counts_cluster = [count for cat, count in category_counts.most_common(5)]

                fig.add_trace(go.Bar(
                    x=top_categories_cluster,
                    y=top_counts_cluster,
                    name=f'クラスタ {cluster_id}',
                    marker_color=self.get_cluster_color(cluster_id),
                    opacity=0.7,
                    visible=True,
                    legendgroup=f"cluster_{cluster_id}",
                    showlegend=False
                ), row=2, col=1)

        # レイアウト
        fig.update_layout(
            barmode='group',
            bargap=0.3,
            title=f"{result['title_prefix']} - {result['model_name']}｜カテゴリー分布分析",
            width=1600,
            height=1200,
            showlegend=True,
            legend_title_text='クラスタ',
            legend=dict(
                title_text='クラスタ',
                orientation='v',
                x=1.02,
                y=0.5,
                xanchor='left',
                yanchor='middle',
                font=dict(size=16)
            )
        )

        # 軸設定
        fig.update_xaxes(title_text='カテゴリー', row=1, col=1)
        fig.update_yaxes(title_text='出現回数', row=1, col=1)
        fig.update_xaxes(title_text='カテゴリー', row=2, col=1)
        fig.update_yaxes(title_text='出現回数（クラスタ内）', row=2, col=1)

        # サブディレクトリ作成
        sub_output_dir = os.path.join(self.output_dir, result_key)
        os.makedirs(sub_output_dir, exist_ok=True)

        # HTML保存
        output_file = os.path.join(sub_output_dir, f'cluster_category_interactive_{result_key}.html')
        fig.write_html(output_file)
        print(f"クラスタごとのカテゴリー分布（インタラクティブ）を保存しました: {output_file}")

    def run_complete_analysis(self, model_type='cbow'):
        """
        完全な分析を実行（CBOWまたはSGのみを個別に実行可能にする）
        model_type: 'cbow' または 'sg'
        """
        import gc
        print(f"=== インタラクティブクラスタリング分析開始（{model_type.upper()}のみ） ===")
        # 1. データの読み込みと前処理
        if not self.load_and_preprocess_data():
            return
        # 2. モデルの読み込み
        if not self.load_models():
            return
        # 2.5. カテゴリー分類のテスト
        self.test_categorization(sample_size=20)
        # 3. 指定モデルのみ全データタイプを順に処理
        for data_type in ["success", "failure", "all"]:
            print(f"\n--- {data_type.upper()} + {model_type.upper()} の分析 ---")
            try:
                # クラスタリング用インデックスを先に取得
                if data_type == "success":
                    target_flag = 1
                    indices_to_cluster = [i for i, flag in enumerate(self.flag_list) if flag == target_flag]
                elif data_type == "failure":
                    target_flag = 0
                    indices_to_cluster = [i for i, flag in enumerate(self.flag_list) if flag == target_flag]
                elif data_type == "all":
                    indices_to_cluster = list(range(len(self.processed_data)))
                else:
                    raise ValueError(f"未知のdata_type: {data_type}")
                from sklearn.model_selection import train_test_split
                train_idx, _ = train_test_split(
                    indices_to_cluster,
                    test_size=0.3,
                    random_state=42,
                    stratify=[self.categories[i] for i in indices_to_cluster] if True else None
                )
                self.load_models(train_indices=train_idx)
                self.evaluate_and_save_models(train_indices=train_idx)
                result = self.perform_interactive_clustering(data_type, model_type, test_size=0.3, random_state=42, split_by_group=True)
                result_key = f"{data_type}_{model_type}"
                self.create_interactive_plot(result_key)
                self.create_lda_style_visualization(result_key)
                self.analyze_cluster_keywords(result_key)
                self.analyze_cluster_titles(result_key)
                self.create_comprehensive_dashboard(result_key)
                self.create_interactive_goal_distribution(result_key)
                self.analyze_cluster_categories(result_key)
                self.create_interactive_category_distribution(result_key)
                self.analyze_simplified_categories(result_key)
            except Exception as e:
                print(f"エラー発生: {data_type} + {model_type} の分析で例外: {e}")
                import traceback
                traceback.print_exc()
        print(f"\n=== {model_type.upper()}の分析完了 ===")
        print(f"生成されたファイルは '{self.output_dir}' フォルダ以下に保存されました:")
        for root, dirs, files in os.walk(self.output_dir):
            for filename in sorted(files):
                print(f"  - {os.path.relpath(os.path.join(root, filename), self.output_dir)}")

    def evaluate_and_save_models(self, train_indices=None):
        """
        Word2Vecモデルの評価を行い、結果をmodelsディレクトリ内に保存する
        """
        from Words_Method import evaluate_model, ja_tokenize_wati
        import os
        # 評価用の単語リストを作成（学習用データから抽出）
        if train_indices is not None:
            texts = [self.processed_data[i] for i in train_indices]
        else:
            texts = self.processed_data
        test_words = []
        for text in texts:
            words = ja_tokenize_wati(text)
            test_words.extend(words)
        test_words = list(set(test_words))[:100]
        # 評価実行
        cbow_result = evaluate_model(self.model_cbow, test_words)
        sg_result = evaluate_model(self.model_sg, test_words)
        # 結果を保存
        os.makedirs(self.models_dir, exist_ok=True)
        cbow_eval_path = os.path.join(self.models_dir, "word2vec_model_cbow_eval.txt")
        sg_eval_path = os.path.join(self.models_dir, "word2vec_model_sg_eval.txt")
        with open(cbow_eval_path, 'w', encoding='utf-8') as f:
            f.write("CBOWモデルの評価結果\n")
            if cbow_result is not None:
                f.write(str(cbow_result) + "\n")
        with open(sg_eval_path, 'w', encoding='utf-8') as f:
            f.write("Skip-gramモデルの評価結果\n")
            if sg_result is not None:
                f.write(str(sg_result) + "\n")
        print(f"CBOWモデルの評価結果を保存しました: {cbow_eval_path}")
        print(f"Skip-gramモデルの評価結果を保存しました: {sg_eval_path}")

# メイン実行部分
if __name__ == "__main__":
    analyzer = InteractiveClusteringAnalyzer()
    # デフォルトはCBOWのみ。SGのみ実行したい場合は下記のコメントを外す。
    analyzer.run_complete_analysis(model_type='cbow')
    # analyzer.run_complete_analysis(model_type='sg')