"""
クラス, 値, 文の出力の, 1 件ごとの数と学習しない相手の答えを求める

学習のスクリプトと推論の段階が同じ数を数えるための関数. 値の予測と
正解は, データセットの目的変数の単位 (レシピの変換の後) で受ける
"""
from collections import Counter
from typing import Optional, Sequence

import numpy as np

# 1 件ごとの数を求められる指標 (ML-Quest の問題の設定の指標の名前)
ITEM_SCORE_METRICS = ("accuracy", "loss", "mae", "rmse")

# 分類の出力の種類 (推論パッケージの出力の形 class の output.kind と同じ
# 名前)
CLASS_OUTPUT_KINDS = ("logits", "probabilities")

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


def finite_values(values: np.ndarray, name: str) -> np.ndarray:
    """
    値を float64 にし, 有限でない値 (NaN, inf) があれば止める関数

    Parameters
    ----------
    values: np.ndarray
        値
    name: str
        エラーの文に出す値の呼び方 (正解, 学習用の値など)

    Returns
    ----------
    known: np.ndarray
        float64 の値
    """
    # 欠損と無限大は数えられないので止める
    known = np.asarray(values, dtype=np.float64)
    if not np.isfinite(known).all():
        raise ValueError(
            f"{name}に有限でない値 (NaN か inf) があります。"
            "取り除いてから渡してください。"
        )

    return known


def class_labels(
    target: np.ndarray, classes: Optional[int], name: str
) -> np.ndarray:
    """
    クラスの番号を確かめ, int64 にする関数

    Parameters
    ----------
    target: np.ndarray
        クラスの番号
    classes: Optional[int]
        クラスの数. None なら上の端は確かめない
    name: str
        エラーの文に出す番号の呼び方 (正解, 学習用の正解など)

    Returns
    ----------
    labels: np.ndarray
        int64 の番号
    """
    # 整数の値で, 0 以上かつクラスの数より小さい番号だけを受ける
    values = np.asarray(target)
    if values.dtype == np.bool_ or not np.issubdtype(values.dtype,
                                                     np.number):
        raise ValueError(f"{name}はクラスの番号 (整数) にしてください。")
    known = finite_values(values, name)
    if (known != np.round(known)).any():
        raise ValueError(f"{name}はクラスの番号 (整数) にしてください。")
    labels = known.astype(np.int64)
    upper = "の" if classes is None else f"、クラスの数 {classes} より小さい"
    if labels.size and (labels.min() < 0 or (
            classes is not None and labels.max() >= classes)):
        raise ValueError(
            f"{name}のクラスの番号は 0 以上{upper}整数にしてください "
            f"(今は {labels.min()} から {labels.max()})。"
        )

    return labels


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
        と rmse) は target と同じ形の, データセットの目的変数の単位 (レシピ
        の変換の後) の予測. 予測の NaN はそのまま数に出す
    target: np.ndarray
        正解. 分類は (件数,) のクラスの番号 (0 以上, クラスの数より小さい
        整数). 値は prediction と同じ形の, データセットの目的変数の単位
        (レシピの変換の後) の値. どちらも有限でない値 (NaN, inf) は受けない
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
    if metric not in ITEM_SCORE_METRICS:
        raise ValueError(
            f"指標 {metric} の 1 件ごとの数は求められません。"
            f"{'、'.join(ITEM_SCORE_METRICS)} のどれかにしてください。"
        )
    if kind not in CLASS_OUTPUT_KINDS:
        raise ValueError(
            f"出力の種類 {kind} は扱えません。"
            f"{'、'.join(CLASS_OUTPUT_KINDS)} のどちらかにしてください。"
        )
    prediction = np.asarray(prediction, dtype=np.float64)

    # 値: 同じ形の予測と正解の誤差 (形が違うと numpy が広げてしまう)
    if metric in ("mae", "rmse"):
        known = finite_values(target, "正解")
        if prediction.shape != known.shape:
            raise ValueError(
                "値の予測と正解は同じ形にしてください (予測は "
                f"{prediction.shape}、正解は {known.shape})。"
            )
        error = prediction - known
        scores = error ** 2 if metric == "rmse" else np.abs(error)
        return scores

    # 分類: 出力の形と正解の番号の確認
    shape = np.shape(target)
    if prediction.ndim != 2 or shape != prediction.shape[:1]:
        raise ValueError(
            "分類の出力は (件数, クラスの数) にし、正解は同じ件数のクラスの"
            f"番号にしてください (出力は {prediction.shape}、正解は "
            f"{shape})。"
        )
    labels = class_labels(target, prediction.shape[1], "正解")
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
        学習用の分割の正解のクラスの番号 (0 以上の整数)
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
    labels = class_labels(np.reshape(target, -1), None, "学習用の正解")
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
        学習用の分割の 1 つの列の値 (データセットの目的変数の単位. レシピ
        の変換の後). 有限でない値 (NaN, inf) は受けない
    mean: Optional[float] = None
        平均値の相手が返す値 (標準化の中心と同じ値で比べるときに渡す).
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
    known = finite_values(target, "学習用の値").reshape(-1)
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


def edit_distance(prediction: str, target: str) -> int:
    """
    2 つの文の, 文字の編集の数 (置き換え, 足りない文字, 余分な文字の
    最も少ない数) を求める関数

    Parameters
    ----------
    prediction: str
        予測した文
    target: str
        正解の文

    Returns
    ----------
    count: int
        編集の数 (Levenshtein 距離)
    """
    # 1 行ずつ更新する動的計画法
    previous = list(range(len(target) + 1))
    for i, letter in enumerate(prediction, 1):
        current = [i]
        for j, other in enumerate(target, 1):
            current.append(min(
                previous[j] + 1, current[j - 1] + 1,
                previous[j - 1] + (letter != other),
            ))
        previous = current
    count = previous[-1]

    return count


def text_errors(
    predictions: Sequence[str], targets: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """
    文の出力の 1 件ごとの, 誤った文字の数と正解の文字の数を求める関数

    cer (文字の誤りの率) は比の指標なので, 件ごとの分子と分母を返す. 全体
    の cer は分子の和を分母の和で割る. 文は渡した文字のまま比べる (大文字
    と小文字, 句読点, 空白をそろえない. そろえ方は課題で違うため)

    Parameters
    ----------
    predictions: Sequence[str]
        予測した文の並び
    targets: Sequence[str]
        正解の文の並び (予測と同じ件数)

    Returns
    ----------
    errors: np.ndarray
        (件数,) の編集の数 (float64)
    lengths: np.ndarray
        (件数,) の正解の文字の数 (float64)
    """
    if any(
        isinstance(value, str) or getattr(value, "ndim", 1) == 0
        for value in (predictions, targets)
    ):
        raise ValueError(
            "予測と正解は文の並びで渡してください (文を 1 つだけ渡すと 1 文字"
            "ずつ数えてしまいます)。"
        )
    predictions, targets = list(predictions), list(targets)
    if len(predictions) != len(targets):
        raise ValueError(
            f"予測の文 ({len(predictions)} 件) と正解の文 ({len(targets)} 件)"
            " の件数を同じにしてください。"
        )
    # 文でない値 (None, NaN など) は黙って文字にせずに止める
    if not all(isinstance(v, str) for v in [*predictions, *targets]):
        raise ValueError(
            "予測と正解は文 (str) で渡してください (None や欠損は、数える前に"
            "除くか空の文にしてください)。"
        )
    errors = np.array([
        edit_distance(p, t) for p, t in zip(predictions, targets)
    ], dtype=np.float64)
    lengths = np.array([len(t) for t in targets], dtype=np.float64)

    return errors, lengths


def text_rivals(targets: Sequence[str]) -> str:
    """
    学習用の分割の正解の文から, 常に同じ文を返す相手の答えを返す関数

    Parameters
    ----------
    targets: Sequence[str]
        学習用の分割の正解の文

    Returns
    ----------
    answer: str
        最も多い正解の文 (同じ数なら先に出た文. どれも 1 回なら最初の文)
    """
    if isinstance(targets, str) or getattr(targets, "ndim", 1) == 0:
        raise ValueError("正解は文 (str) の並びで渡してください。")
    if len(targets) == 0:
        raise ValueError("学習用の分割に件が無いので、相手を決められません。")
    if not all(isinstance(t, str) for t in targets):
        raise ValueError(
            "正解は文 (str) の並びで渡してください (None や欠損は、先に除く"
            "か空の文にしてください)。"
        )
    texts = [str(t) for t in targets]
    counts = Counter(texts)
    top = max(counts.values())
    answer = next(t for t in texts if counts[t] == top)

    return answer
