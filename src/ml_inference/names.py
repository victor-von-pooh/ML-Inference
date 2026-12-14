"""
段階をまたいで出す名前の表

分割と出力の形の名前はここに 1 つだけ置き, 各タスクの文と他の段階の画面は
ここから読む
"""

# 分割の日本語の名前. 表に無いキーは, 読む側がそれぞれの既定の値で出す
SPLIT_NAMES = {
    "train": "学習用",
    "valid": "検証用",
    "test": "テスト用",
    "unlabeled": "正解なし",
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
