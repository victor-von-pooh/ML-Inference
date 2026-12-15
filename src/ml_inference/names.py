"""
段階をまたいで出す名前の表

分割, 異常の度合いの決め方, 推論パッケージの種類, 出力の形の名前はここに
1 つだけ置き, 各タスクの文と他の段階の画面はここから読む. 他の段階の画面が
PyTorch を読まずに読めるように, このモジュールは他のモジュールを読まない
"""

# 分割の日本語の名前. 表に無いキーは, 読む側がそれぞれの既定の値で出す
SPLIT_NAMES = {
    "train": "学習用",
    "valid": "検証用",
    "test": "テスト用",
    "unlabeled": "正解なし",
}

# 異常の度合いの決め方 (config の anomaly.score) の日本語の名前. キーは
# 異常の検知の骨組み (ML-Quest) の選択肢と同じ
SCORE_NAMES = {
    "autoencoder": "オートエンコーダーの再構成誤差",
    "distance": "学習用の正常の行の中心からの距離",
}

# 推論パッケージの種類 (bundle.py が kind に書く値) のうち, データの種類
# (ML-EDA の KIND_NAMES) にもタスク (ML-Quest の TASK_NAMES) にも無いものの
# 日本語の名前. 画面は, タスクに当たる種類はタスクの名前で, データの種類は
# ML-EDA の名前で出し, 残りをこの表から引く
BUNDLE_KIND_NAMES = {
    "items": "ファイルの組",
    "noise": "ノイズだけ",
    "ready": "既製のモデル",
    "search": "似た写真の検索",
}

# 推論パッケージの出力の形 (output.form. bundle.py の FORMS) の日本語の名前.
# 学習のプロジェクトの出力の形と同じ値 (class, value, distribution など) は,
# ML-Quest の OUTPUT_NAMES と同じ名前にする
FORM_NAMES = {
    "class": "クラス",
    "value": "値",
    "distribution": "分布",
    "mask": "領域",
    "point_cloud": "点群",
    "vector": "ベクトル",
    "text": "文",
    "image": "画像",
    "table": "表",
    "ranking": "順位",
    "cluster": "グループ",
    "effect": "行動ごとの差",
}
