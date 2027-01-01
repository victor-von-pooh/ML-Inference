"""
段階をまたいで出す名前の表

分割, 異常の度合いの決め方, 推論パッケージの種類, 出力の形, 方策の外れた
ときの動き, 群の割り当ての表の列と状態の名前はここに 1 つだけ置き, 各タスク
の文と他の段階の画面はここから読む. 他の段階の画面が PyTorch を読まずに
読めるように, このモジュールは他のモジュールを読まない. ただし推論パッケージ
の種類の名前 (BUNDLE_KIND_NAMES) だけは, 初めて使うときに ML-EDA の名前の表を
読む
"""

from typing import Optional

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
# ML-EDA の名前で出し, 残りをこの表から引く. items (ファイルの組) の名前の
# 持ち主は, データセットの形を決める ML-EDA の DATASET_FORM_NAMES. ML-EDA は
# pandas などを読み, 他の名前の表だけを使う画面が重くなるので, 表は初めて
# 使うときに作る (下の __getattr__)
BUNDLE_KIND_NAMES: dict[str, str]

# ML-EDA に名前の無い種類の名前
OWN_BUNDLE_KIND_NAMES = {
    "noise": "ノイズだけ",
    "points": "座標の表",
    "ready": "学習済みのモデル",
    "search": "似た写真の検索",
    "takes": "測ったデータ",
}

# 名前だけを決めた出力の形. この形の推論パッケージは作れず, 読めない
# (bundle.py の FORMS に無い). テンプレートの無い課題の出力にも, 問題の設定と推論の
# 段階で同じ名前を使えるように, 名前だけを決めてある
NAME_ONLY_FORMS = ("action", "boxes", "structured")

# 出力の形 (output.form. bundle.py の FORMS と NAME_ONLY_FORMS) の日本語の
# 名前. 学習のプロジェクトの出力の形と同じ値 (class, value, distribution,
# action など) は, ML-Quest の OUTPUT_NAMES と同じ名前にする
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
    "position": "座標",
    "segments": "時間の区間",
    "audio": "音声",
    "array": "数値の配列",
    "action": "行動",
    "boxes": "バウンディングボックス",
    "structured": "構造化された生成物",
}

# 方策の外れたときの動き (policy.json の guards.fallback.kind. policy.py の
# FALLBACK_KINDS の全て) の日本語の名前
FALLBACK_NAMES = {
    "stop": "止める",
    "handover": "元の制御に戻す",
    "action": "決めた行動にする",
}

# 群の割り当ての表 (群分けの推論パッケージの予測の表) の, 元の列でない列の
# 日本語の名前. far は遠さの上限を持つ推論パッケージだけが書く列
CLUSTER_COLUMN_NAMES = {
    "group": "グループ",
    "distance": "距離",
    "far": "中心から遠い",
    "status": "状態",
    "reason": "理由",
}

# 群の割り当ての表の状態 (status の列の値) の日本語の名前
CLUSTER_STATUS_NAMES = {
    "ok": "割り当て済み",
    "skipped": "割り当て不可",
}

# 初めて使ったときに作った推論パッケージの種類の名前の表
bundle_kind_names: Optional[dict[str, str]] = None


def __getattr__(name: str) -> dict[str, str]:
    """
    推論パッケージの種類の名前の表を, 初めて使うときに作って返す関数

    Parameters
    ----------
    name: str
        名前 (BUNDLE_KIND_NAMES のほかはエラー)

    Returns
    ----------
    names: dict[str, str]
        推論パッケージの種類の名前の表 (2 回目からは同じ辞書)
    """
    global bundle_kind_names
    if name != "BUNDLE_KIND_NAMES":
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )
    if bundle_kind_names is None:
        from ml_eda import DATASET_FORM_NAMES

        bundle_kind_names = {
            "items": DATASET_FORM_NAMES["items"], **OWN_BUNDLE_KIND_NAMES
        }
    names = bundle_kind_names

    return names
