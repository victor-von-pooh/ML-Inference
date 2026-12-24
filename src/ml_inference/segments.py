"""
時間の区間の出力を, 刻みごとのクラスの logits から区間の並びに戻し, 区間で
数える

学習のスクリプト (ML-Quest の出力の部品) と推論が同じ戻し方と数え方を使う
ための関数. 1 つの区間は start (秒), end (秒), label (クラスの名前) を持つ
辞書. 1 件は区間の並び (区間が無ければ空の並び) で, 件の並びを数える関数に
渡す. このモジュールは numpy だけを読む (学習のスクリプトが軽く読めるように)
"""
from collections.abc import Mapping
from numbers import Real
from typing import Any, Optional, Sequence

import numpy as np

# 区間にする確率の境目の既定
DEFAULT_THRESHOLD = 0.5

# これより短い区間と隙間を除く秒の既定
DEFAULT_MIN_SECONDS = 0.1

# この差より小さい秒は同じ長さとみなす (刻みの数 × 1 刻みの秒の丸めの差)
SECONDS_TOLERANCE = 1e-9

# 区間の始まりと終わりの秒を丸める小数の桁
SECONDS_DIGITS = 6


def is_number(value: Any) -> bool:
    """
    有限の数 (真偽値を除く) かを返す関数

    Parameters
    ----------
    value: Any
        確かめる値

    Returns
    ----------
    result: bool
        有限の数なら True
    """
    # numpy の数も受ける
    result = isinstance(value, Real) and not isinstance(
        value, (bool, np.bool_)
    ) and bool(np.isfinite(float(value)))

    return result


def check_segment_settings(
    classes: Any, step: Any, threshold: Any, min_seconds: Any,
    prefix: str = ""
) -> list[str]:
    """
    区間に戻す設定 (クラスの名前, 1 刻みの秒, 境目, 除く秒) を確かめる関数

    Parameters
    ----------
    classes: Any
        クラスの名前の並び
    step: Any
        モデルの出力の 1 刻みの秒
    threshold: Any
        区間にする確率の境目
    min_seconds: Any
        これより短い区間と隙間を除く秒
    prefix: str = ""
        エラーの文で設定の名前の前に付ける文字 (推論パッケージは output.)

    Returns
    ----------
    errors: list[str]
        エラーの一覧 (無ければ空)
    """
    # クラスの名前は空でない文字の並びで, 同じ名前を含めない
    errors = []
    names = list(classes) if isinstance(classes, (list, tuple)) else None
    if not names or not all(
        isinstance(name, str) and name for name in names
    ) or len(set(names)) != len(names):
        errors.append(
            f"{prefix}classes (クラスの名前の並び) は、空でない文字の並びに"
            "し、同じ名前を 2 回書かないでください。"
        )

    # 1 刻みの秒は正の数, 境目は 0 と 1 の間, 除く秒は 0 以上
    if not is_number(step) or float(step) <= 0:
        errors.append(
            f"{prefix}step (モデルの出力の 1 刻みの秒) は 0 より大きい数に"
            "してください。"
        )
    if not is_number(threshold) or not 0 < float(threshold) < 1:
        errors.append(
            f"{prefix}threshold (区間にする確率の境目) は 0 より大きく 1 より"
            "小さい数にしてください。"
        )
    if not is_number(min_seconds) or float(min_seconds) < 0:
        errors.append(
            f"{prefix}min_seconds (これより短い区間と隙間を除く秒) は 0 以上"
            "の数にしてください。"
        )

    return errors


def segment_output(options: dict) -> dict:
    """
    推論パッケージの出力の設定に, 省いた境目と除く秒の既定を足す関数

    Parameters
    ----------
    options: dict
        出力の設定 (form, classes, step, threshold, min_seconds)

    Returns
    ----------
    output: dict
        省いた threshold と min_seconds に既定を入れた設定 (数は Python
        の float. 既定が後で変わっても推論パッケージの予測が変わらない
        ように, 値を推論パッケージに書く)
    """
    # 数は float に (確かめられない値はそのまま残し, 確かめでエラーに)
    output = dict(options)
    output.setdefault("threshold", DEFAULT_THRESHOLD)
    output.setdefault("min_seconds", DEFAULT_MIN_SECONDS)
    for name in ("step", "threshold", "min_seconds"):
        if is_number(output.get(name)):
            output[name] = float(output[name])

    return output


def probabilities_of(logits: np.ndarray) -> np.ndarray:
    """
    logits をシグモイドで確率にする関数 (桁あふれしない形)

    Parameters
    ----------
    logits: np.ndarray
        logits (float64)

    Returns
    ----------
    probability: np.ndarray
        同じ形の確率
    """
    # exp の引数を 0 以下にして, 正と負で式を分ける
    small = np.exp(-np.abs(logits))
    probability = np.where(logits >= 0, 1 / (1 + small), small / (1 + small))

    return probability


def is_short(count: int, step: float, min_seconds: float) -> bool:
    """
    刻みの数で表した長さが, 除く秒より短いかを返す関数

    Parameters
    ----------
    count: int
        刻みの数
    step: float
        1 刻みの秒
    min_seconds: float
        除く秒

    Returns
    ----------
    result: bool
        min_seconds より短ければ True (丸めの差は同じ長さとみなす)
    """
    # 刻みの数 × 1 刻みの秒の丸めで, ちょうど同じ長さを短いとしない
    result = count * step < min_seconds - SECONDS_TOLERANCE

    return result


def class_runs(
    above: np.ndarray, step: float, min_seconds: float
) -> list[tuple[int, int]]:
    """
    1 つのクラスの刻みごとの真偽値から, 区間の刻みの範囲を求める関数

    Parameters
    ----------
    above: np.ndarray
        (刻みの数,) の, 確率が境目以上か
    step: float
        1 刻みの秒
    min_seconds: float
        これより短い区間と隙間を除く秒

    Returns
    ----------
    runs: list[tuple[int, int]]
        区間ごとの (始まりの刻み, 終わりの刻みの次) の並び
    """
    # 境目以上の刻みが続く所
    padded = np.concatenate([[False], above, [False]])
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    found = [(int(a), int(b)) for a, b in changes.reshape(-1, 2)]

    # 短い隙間を先に埋める (1 つの区間が細かく割れたものを除かずに残す
    # ため). 埋めるのは区間どうしの間だけで, 両端の外は埋めない
    joined: list[tuple[int, int]] = []
    for start, end in found:
        if joined and is_short(start - joined[-1][1], step, min_seconds):
            joined[-1] = (joined[-1][0], end)
            continue
        joined.append((start, end))

    # 埋めた後で短い区間を除く
    runs = [
        (start, end) for start, end in joined
        if not is_short(end - start, step, min_seconds)
    ]

    return runs


def segments_from_logits(
    logits: Any, classes: Sequence[str], step: float,
    threshold: float = DEFAULT_THRESHOLD,
    min_seconds: float = DEFAULT_MIN_SECONDS
) -> list[dict]:
    """
    1 件の刻みごとのクラスの logits を, 時間の区間の並びに戻す関数

    シグモイドで確率にし, クラスごとに境目以上の刻みが続く所を区間にする.
    min_seconds より短い隙間を埋めてから, min_seconds より短い区間を除き,
    刻みの番号 × step で秒に戻す. 学習のスクリプトと推論で同じ戻し方に
    するため, 両方がこの関数を使う

    Parameters
    ----------
    logits: Any
        1 件の (刻みの数, クラスの数) の logits (配列か tensor)
    classes: Sequence[str]
        クラスの名前の並び (logits の最後の軸の順)
    step: float
        モデルの出力の 1 刻みの秒
    threshold: float = DEFAULT_THRESHOLD
        区間にする確率の境目 (この値以上の刻みを区間に入れる)
    min_seconds: float = DEFAULT_MIN_SECONDS
        これより短い区間と隙間を除く秒 (0 なら除かない)

    Returns
    ----------
    segments: list[dict]
        区間ごとの start (秒), end (秒), label (クラスの名前), score
        (区間の刻みの確率の平均. 埋めた隙間の刻みも含む) の辞書の並び.
        start の順で, 同じ start なら classes の順. 区間が無ければ空

    Raises
    ----------
    ValueError
        設定の値, logits の形, 有限でない logits の場合
    """
    # 設定と logits の形 (tensor は計算の記録を外して CPU の配列に)
    errors = check_segment_settings(classes, step, threshold, min_seconds)
    if errors:
        raise ValueError("".join(errors))
    if hasattr(logits, "detach"):
        logits = logits.detach().cpu().numpy()
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(classes):
        raise ValueError(
            "時間の区間の logits は 1 件の (刻みの数, クラスの数) にして"
            f"ください (クラスの数は {len(classes)}、今の形は "
            f"{tuple(values.shape)})。"
        )
    if not np.isfinite(values).all():
        raise ValueError(
            "時間の区間の logits に有限でない値 (NaN か inf) があります。"
        )

    # クラスごとに区間を作り, 秒に戻す
    probability = probabilities_of(values)
    found = []
    for index, name in enumerate(classes):
        column = probability[:, index]
        for start, end in class_runs(
            column >= threshold, float(step), float(min_seconds)
        ):
            found.append((start, index, {
                "start": round(start * float(step), SECONDS_DIGITS),
                "end": round(end * float(step), SECONDS_DIGITS),
                "label": name,
                "score": float(column[start:end].mean()),
            }))
    segments = [item for _, _, item in sorted(found, key=lambda v: v[:2])]

    return segments


def item_segments(item: Any, name: str, position: int) -> list[tuple]:
    """
    1 件の区間の並びを確かめ, (start, end, label) の並びにする関数

    Parameters
    ----------
    item: Any
        1 件の区間の並び (start, end, label を持つ辞書の並びか, その列を
        持つ表)
    name: str
        エラーの文に出す呼び方 (予測, 正解など)
    position: int
        件の位置 (0 から)

    Returns
    ----------
    segments: list[tuple]
        (start, end, label) の並び
    """
    # 表は行の辞書に. 1 つの区間 (辞書) や文字は件の並びの取り違え
    if hasattr(item, "to_dict") and hasattr(item, "columns"):
        item = item.to_dict("records")
    if isinstance(item, (Mapping, str)) or not isinstance(
        item, Sequence
    ):
        raise ValueError(
            f"{name}の {position + 1} 件目が区間の並びではありません。区間は"
            "件ごとの並び (区間の無い件は空の並び) にして、その並びを件の数"
            "だけ並べて渡してください。"
        )

    # 区間は 0 以上の start, start より後の end, 文字の label
    segments = []
    for number, segment in enumerate(item, 1):
        start = segment.get("start") if isinstance(segment, Mapping) else None
        end = segment.get("end") if isinstance(segment, Mapping) else None
        label = segment.get("label") if isinstance(segment, Mapping) else None
        if not (is_number(start) and is_number(end)) or not (
            0 <= float(start) < float(end)
        ) or not isinstance(label, str):
            raise ValueError(
                f"{name}の {position + 1} 件目の {number} 個目の区間は、"
                "start (0 以上の秒)、end (start より後の秒)、label (文字) "
                "を持つ辞書にしてください。"
            )
        segments.append((float(start), float(end), label))

    return segments


def merged_spans(spans: list[tuple[float, float]]) -> list[list[float]]:
    """
    秒の範囲の並びを, 重なりと接する所をつないだ範囲の並びにする関数

    Parameters
    ----------
    spans: list[tuple[float, float]]
        (start, end) の並び

    Returns
    ----------
    merged: list[list[float]]
        重ならない [start, end] の並び (start の順)
    """
    # start の順に並べ, 前の範囲にかかる範囲をつなぐ
    merged: list[list[float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            continue
        merged.append([start, end])

    return merged


def spans_length(spans: list[list[float]]) -> float:
    """
    重ならない秒の範囲の長さの和を返す関数

    Parameters
    ----------
    spans: list[list[float]]
        重ならない [start, end] の並び

    Returns
    ----------
    length: float
        長さの和 (秒)
    """
    # 範囲ごとの長さの和
    length = float(sum(end - start for start, end in spans))

    return length


def overlap_length(
    first: list[list[float]], second: list[list[float]]
) -> float:
    """
    重ならない秒の範囲の 2 つの並びが重なる長さを返す関数

    Parameters
    ----------
    first: list[list[float]]
        start の順の重ならない [start, end] の並び
    second: list[list[float]]
        start の順の重ならない [start, end] の並び

    Returns
    ----------
    length: float
        重なる長さ (秒)
    """
    # 2 つの並びを start の順に進め, 重なる所を足す
    length = 0.0
    i = j = 0
    while i < len(first) and j < len(second):
        low = max(first[i][0], second[j][0])
        high = min(first[i][1], second[j][1])
        if high > low:
            length += high - low
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1

    return length


def class_spans(segments: list[tuple]) -> dict:
    """
    1 件の区間を, クラスごとの重ならない秒の範囲にする関数

    Parameters
    ----------
    segments: list[tuple]
        (start, end, label) の並び

    Returns
    ----------
    spans: dict
        クラスの名前ごとの, 重ならない [start, end] の並び
    """
    # 同じクラスの重なる区間は 1 つにつなぐ (同じ秒を 2 度数えない)
    grouped: dict = {}
    for start, end, label in segments:
        grouped.setdefault(label, []).append((start, end))
    spans = {label: merged_spans(found) for label, found in grouped.items()}

    return spans


def items_of(segments: Any, name: str) -> list[list[tuple]]:
    """
    件の並びを確かめ, 件ごとの (start, end, label) の並びにする関数

    Parameters
    ----------
    segments: Any
        件ごとの区間の並びの並び
    name: str
        エラーの文に出す呼び方 (予測, 正解など)

    Returns
    ----------
    items: list[list[tuple]]
        件ごとの (start, end, label) の並び
    """
    # 1 つの表や 1 つの区間を渡したときは, 件に分けるよう案内
    if hasattr(segments, "columns") or isinstance(
        segments, (Mapping, str)
    ) or not isinstance(segments, Sequence):
        raise ValueError(
            f"{name}は件ごとの区間の並びを、件の数だけ並べて渡してください "
            "(1 つの表は、件ごとに分けてから渡してください)。"
        )
    items = [
        item_segments(item, name, position)
        for position, item in enumerate(segments)
    ]

    return items


def segment_error(
    predictions: Sequence[Any], targets: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """
    時間の区間の出力の 1 件ごとの, 誤った秒と正解の区間の秒を求める関数

    segment_error は比の指標なので, 件ごとの分子と分母を返す. 全体の値は
    分子の和を分母の和で割る. クラスごとに, 予測の区間と正解の区間が食い
    違う秒 (正解に無いのに出した秒と, 正解にあるのに出さなかった秒の和)
    を数え, 全てのクラスで足して分子にする. 分母は正解の区間の秒の和
    (違うクラスの重なりはクラスごとに数える). 区間で数え, 刻みでは数え
    ない (刻みの細かさで値が変わらないようにするため)

    Parameters
    ----------
    predictions: Sequence[Any]
        件ごとの予測の区間の並び (start, end, label を持つ辞書の並びか,
        その列を持つ表. 区間の無い件は空の並び)
    targets: Sequence[Any]
        件ごとの正解の区間の並び (予測と同じ件数)

    Returns
    ----------
    errors: np.ndarray
        (件数,) の誤った秒 (float64)
    totals: np.ndarray
        (件数,) の正解の区間の秒 (float64)

    Raises
    ----------
    ValueError
        件の並びでない場合, 件数が違う場合, 区間の形が違う場合
    """
    # 件ごとの区間を確かめ, 件数をそろえる
    predicted = items_of(predictions, "予測")
    expected = items_of(targets, "正解")
    if len(predicted) != len(expected):
        raise ValueError(
            f"予測 ({len(predicted)} 件) と正解 ({len(expected)} 件) の件数を"
            "同じにしてください。"
        )

    # クラスごとの食い違う秒 (2 つの長さの和から重なりの 2 倍を引く)
    errors = np.zeros(len(expected), dtype=np.float64)
    totals = np.zeros(len(expected), dtype=np.float64)
    for position, (guess, truth) in enumerate(zip(predicted, expected)):
        guessed = class_spans(guess)
        known = class_spans(truth)
        for label in {*guessed, *known}:
            mine = guessed.get(label, [])
            real = known.get(label, [])
            shared = overlap_length(mine, real)
            errors[position] += max(
                spans_length(mine) + spans_length(real) - 2 * shared, 0.0
            )
            totals[position] += spans_length(real)

    return errors, totals


def segment_seconds(
    segments: Sequence[Any], classes: Optional[Sequence[str]] = None
) -> dict:
    """
    件ごとの時間の区間から, クラスごとの秒の合計を求める関数

    結論に使う. 1 件の中の同じクラスの重なる区間は 1 つにつないで数え,
    違うクラスの重なりはクラスごとに数える

    Parameters
    ----------
    segments: Sequence[Any]
        件ごとの区間の並び (start, end, label を持つ辞書の並びか, その列を
        持つ表. 区間の無い件は空の並び)
    classes: Optional[Sequence[str]] = None
        クラスの名前の並び. 渡すとこの順で, 区間の無いクラスも 0 秒で
        入れる. 省くと区間に出たクラスを名前の順で

    Returns
    ----------
    seconds: dict
        クラスの名前ごとの秒の合計 (float)

    Raises
    ----------
    ValueError
        件の並びでない場合, 区間の形が違う場合, classes に無いクラスの
        区間がある場合
    """
    # 件ごとのクラスの秒を足す
    totals: dict = {}
    for item in items_of(segments, "区間"):
        for label, spans in class_spans(item).items():
            totals[label] = totals.get(label, 0.0) + spans_length(spans)

    # 渡したクラスの順 (無いクラスは 0 秒), 省けば名前の順
    if classes is None:
        seconds = {label: totals[label] for label in sorted(totals)}
        return seconds
    names = [str(name) for name in classes]
    unknown = sorted(set(totals) - set(names))
    if unknown:
        raise ValueError(
            f"classes に無いクラスの区間があります: {'、'.join(unknown)}。"
        )
    seconds = {name: totals.get(name, 0.0) for name in names}

    return seconds
