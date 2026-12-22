"""
クラスと値の出力の, 1 件ごとの数と学習しない相手の答えを求める

学習のスクリプトが判定の表を書くときと, 推論の段階が結論を作るときに
同じ関数を呼び, 同じ数を数える. 値の予測は, 前処理の外の標準化を戻した
元の単位で受ける
"""
from typing import Optional

import numpy as np

# 1 件ごとの数を求められる指標 (ML-Quest の問題の設定の指標の名前)
SCORE_METRICS = ("accuracy", "loss", "mae", "rmse")

# 分類の出力の種類 (推論パッケージの output.kind と同じ名前)
OUTPUT_KINDS = ("logits", "probabilities")

# -log p が無限大にならないように, 確率を下から切る値
SMALLEST_PROBABILITY = 1e-12

# 最頻値を値の相手に加える下限 (最頻値の件数が学習用の件数に占める割合)
MODE_SHARE = 0.1

# これより差の小さい答えは同じとみなす
SAME_ANSWER = 1e-9


def negative_log(
    prediction: np.ndarray, target: np.ndarray, kind: str
) -> np.ndarray:
    """
    分類の出力から, 正解のクラスの -log p を 1 件ごとに求める関数

    Parameters
    ----------
    prediction: np.ndarray
        (件数, クラスの数) の出力
    target: np.ndarray
        正解のクラスの番号
    kind: str
        出力の種類 (logits か probabilities)

    Returns
    ----------
    values: np.ndarray
        1 件ごとの -log p (float64)
    """
    # logits は桁あふれしないように最大値を引いた log softmax
    rows = np.arange(target.shape[0])
    if kind == "logits":
        shifted = prediction - prediction.max(axis=1, keepdims=True)
        log_total = np.log(np.exp(shifted).sum(axis=1))
        values = log_total - shifted[rows, target]
        return values

    # 確率は小さい値で切ってから log
    chosen = np.maximum(prediction[rows, target], SMALLEST_PROBABILITY)
    values = -np.log(chosen)

    return values


def item_scores(
    metric: str, prediction: np.ndarray, target: np.ndarray,
    kind: str = "logits"
) -> np.ndarray:
    """
    予測と正解から, 指標の 1 件ごとの数を求める関数

    Parameters
    ----------
    metric: str
        指標 (accuracy, loss, mae, rmse のどれか. loss は cross-entropy)
    prediction: np.ndarray
        予測. 分類 (accuracy と loss) は (件数, クラスの数) の出力. 値 (mae
        と rmse) は target と同じ形の, 元の単位の予測
    target: np.ndarray
        正解. 分類は (件数,) のクラスの番号. 値は元の単位の値
    kind: str = "logits"
        分類の出力の種類 (logits か probabilities). 値では使わない

    Returns
    ----------
    scores: np.ndarray
        1 件ごとの数 (float64). accuracy は当たりなら 1, 外れなら 0. loss は
        正解のクラスの -log p (probabilities では確率を 1e-12 で下から
        切る). mae は絶対誤差, rmse は二乗誤差 (RMSE は二乗誤差の平均の
        平方根)
    """
    # 指標と出力の種類の確認
    if metric not in SCORE_METRICS:
        raise ValueError(
            f"指標 {metric} の 1 件ごとの数は求められません。"
            f"{', '.join(SCORE_METRICS)} のどれかにしてください。"
        )
    if kind not in OUTPUT_KINDS:
        raise ValueError(
            f"出力の種類 {kind} は扱えません。"
            f"{', '.join(OUTPUT_KINDS)} のどちらかにしてください。"
        )
    prediction = np.asarray(prediction, dtype=np.float64)

    # 値: 元の単位の誤差
    if metric in ("mae", "rmse"):
        error = prediction - np.asarray(target, dtype=np.float64)
        scores = error ** 2 if metric == "rmse" else np.abs(error)
        return scores

    # 分類: 出力の形と正解の番号の確認
    labels = np.asarray(target, dtype=np.int64)
    if prediction.ndim != 2 or labels.shape != prediction.shape[:1]:
        raise ValueError(
            "分類の出力は (件数, クラスの数) にし、正解は同じ件数のクラスの"
            f"番号にしてください (出力は {prediction.shape}、正解は "
            f"{labels.shape})。"
        )
    if metric == "accuracy":
        scores = (prediction.argmax(axis=1) == labels).astype(np.float64)
        return scores
    scores = negative_log(prediction, labels, kind)

    return scores


def class_rivals(target: np.ndarray, classes: int) -> dict:
    """
    学習用の分割の正解から, 分類の学習しない相手の答えを求める関数

    Parameters
    ----------
    target: np.ndarray
        学習用の分割の正解のクラスの番号
    classes: int
        クラスの数 (モデルの出力の列の数)

    Returns
    ----------
    rivals: dict
        常に返す答え. mode は最頻値のクラスの番号 (同じ数なら番号の小さい
        方). share はクラスの番号の順の学習用の割合 (float64. 長さは
        classes と, 正解の最も大きい番号 + 1 の大きい方). 割合を全ての
        件の出力として item_scores に渡すと (kind は probabilities),
        常に割合を返す相手の 1 件ごとの数になる
    """
    # クラスごとの件数 (学習用に無いクラスは 0)
    labels = np.asarray(target, dtype=np.int64).reshape(-1)
    if labels.size == 0:
        raise ValueError("学習用の分割に件が無いので、相手を決められません。")
    counts = np.bincount(labels, minlength=classes)
    rivals = {
        "mode": int(counts.argmax()),
        "share": counts.astype(np.float64) / counts.sum(),
    }

    return rivals


def value_rivals(
    target: np.ndarray, mean: Optional[float] = None
) -> list[tuple[str, float]]:
    """
    学習用の分割の 1 つの列から, 値の学習しない相手 (常に同じ値を返す
    モデル) の答えを求める関数

    Parameters
    ----------
    target: np.ndarray
        学習用の分割の 1 つの列の値 (元の単位)
    mean: Optional[float] = None
        平均値の相手が返す値. 学習のスクリプトは標準化の中心をそのまま渡す.
        None なら target の float64 の平均

    Returns
    ----------
    rivals: list[tuple[str, float]]
        (相手の種類, 返す値) の並び. 種類は mean (平均値), median (中央値.
        件数が偶数なら真ん中の 2 つの小さい方), mode (最頻値. 学習用の
        1 割以上を占める場合だけ. 同じ数なら小さい値) の順. 前の相手との
        差が 1e-9 より小さい相手は除く
    """
    # 中央値は小さい順の真ん中 (偶数なら小さい方)
    known = np.asarray(target, dtype=np.float64).reshape(-1)
    if known.size == 0:
        raise ValueError("学習用の分割に件が無いので、相手を決められません。")
    middle = float(np.sort(known)[(known.size - 1) // 2])
    found = [
        ("mean", float(known.mean()) if mean is None else float(mean)),
        ("median", middle),
    ]

    # 0 が多い値では常に 0 を返す相手が手強いので, 多い値も相手に
    values, counts = np.unique(known, return_counts=True)
    if int(counts.max()) >= MODE_SHARE * known.size:
        found.append(("mode", float(values[counts.argmax()])))

    # 同じ値の相手は前の 1 つだけ
    rivals: list[tuple[str, float]] = []
    for name, answer in found:
        if all(abs(answer - value) >= SAME_ANSWER for _, value in rivals):
            rivals.append((name, answer))

    return rivals
