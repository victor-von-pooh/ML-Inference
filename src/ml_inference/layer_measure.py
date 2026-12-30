"""
知りたい情報がモデルのどの層に残っているかを, 層ごとに同じ件で測る

層の特徴から答えを当てる簡単な読み取り器 (probes.py) を, 層ごとに同じ組の分け
方で当てはめ, 1 件ごとの数を返す. 数の形は measure_bundle と同じなので, 層どう
しの差も, 同じ件どうしの差として ML-Quest で数えられる.

層の数だけでは, 情報を持っているのが学習したからか, 元の音や画像に近いからか
が分からないので, 同じ形で重みが乱数のモデルと, 中身を見ない答えも一緒に測る
"""
import hashlib
import re
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import torch
from ml_eda import Data, load_data

from ml_inference.class_labels import label_names
from ml_inference.evaluation import (
    EvaluationRows, evaluation_rows, needed_column
)
from ml_inference.layers import LayerValues, PublicModel, public_layers
from ml_inference.measure import (
    CLASS_METRICS, VALUE_METRICS, checked_metrics, class_pairs, item_keys,
    number_values, positive_name, value_pairs
)
from ml_inference.predict import chosen_loader
from ml_inference.probes import (
    FOLDS, blind_guesses, fold_numbers, joined_groups, read_out
)
from ml_inference.ready import folder_options
from ml_inference.sentences import inner

# 1 度に測る件数の上限. 層の計算と読み取り器の当てはめに掛かる時間を抑える
LIMIT = 10000

# 理由の文の中の, 件ごとに違う所 (ファイルの名前と数). 括弧の始めか, コロンの後に
# ある名前には, 空白が入ることがある
NAMED = re.compile(
    r"(?:(?<=[(（])|(?<=: ))[^()（）:、。]+?\.[A-Za-z][A-Za-z0-9]{1,4}\b"
    r"|[^\s(（]+\.[A-Za-z0-9]{2,5}\b|[\d,.]*\d"
)


def read_items(
    source: Union[str, Path, Data], options: dict
) -> tuple[EvaluationRows, Data]:
    """
    評価のデータの, 書かれた順の表と, 中身を読めるデータを返す関数

    Parameters
    ----------
    source: Union[str, Path, Data]
        ファイルかフォルダの場所か, ML-EDA で読んだデータ
    options: dict
        読み込みの設定

    Returns
    ----------
    found: tuple[EvaluationRows, Data]
        評価のデータの表と, 同じ並びの中身

    Raises
    ----------
    ValueError
        読めない場合
    """
    if isinstance(source, Data):
        found = (evaluation_rows(source), source)
        return found
    if not isinstance(source, (str, Path)):
        raise ValueError(
            "評価のデータには、ファイルかフォルダの場所を渡してください。"
        )
    path = Path(source).expanduser()
    if not path.exists():
        raise ValueError(f"{path} がありません。")
    loader = chosen_loader(path, None, options)
    try:
        data = load_data(path, loader=loader, **{
            **options, **folder_options(path, loader)
        })
    except Exception as error:
        raise ValueError(
            f"評価のデータ {path.name} を読めません ({inner(error)})。"
        ) from error
    found = (evaluation_rows(path, options, data), data)

    return found


def read_truth(
    rows: EvaluationRows, target: str, names: list[str], positive: Any
) -> tuple[np.ndarray, Optional[list[str]], Optional[str]]:
    """
    読み取る答えを, 計算に使う形で返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    target: str
        読み取る答えの列
    names: list[str]
        指標の名前
    positive: Any
        陽性のクラス

    Returns
    ----------
    truth: tuple[np.ndarray, Optional[list[str]], Optional[str]]
        件ごとの答え (値は float64 で空は NaN, クラスは番号で空は -1), クラスの
        名前 (値なら None), 陽性のクラスの名前

    Raises
    ----------
    ValueError
        列が無い場合と, 数の指標なのに数が無い場合
    """
    column = needed_column(rows, target, "読み取る答え")
    if names[0] in VALUE_METRICS:
        truth = (number_values(column, f"読み取る答えの列 {target}"), None,
                 None)
        return truth
    labels = label_names(column)
    classes = sorted({name for name in labels if name is not None})
    codes = {name: code for code, name in enumerate(classes)}
    truth = (
        np.array([codes.get(name, -1) for name in labels], dtype=np.int64),
        classes, positive_name(names, positive, classes)
    )

    return truth


def chosen_places(
    known: np.ndarray, ids: Sequence[str], limit: int
) -> np.ndarray:
    """
    測る件の位置を, 上限を超えたら偏らないように間引いて返す関数

    Parameters
    ----------
    known: np.ndarray
        件ごとの, 答えがあるか
    ids: Sequence[str]
        件ごとの識別子
    limit: int
        件数の上限

    Returns
    ----------
    places: np.ndarray
        測る件の位置 (小さい順). 識別子だけで決まり, どのモデルでも同じ件になる
    """
    places = np.flatnonzero(known)
    if len(places) > limit:
        order = sorted(places.tolist(), key=lambda place: hashlib.sha256(
            f"layers {ids[place]}".encode()
        ).digest())
        places = np.sort(np.array(order[:limit], dtype=np.int64))

    return places


def scored(
    guesses: np.ndarray, truth: np.ndarray, names: list[str],
    classes: Optional[list[str]], positive: Optional[str]
) -> dict[str, dict[str, list[float]]]:
    """
    当てた答えを, 指標ごとの 1 件ごとの数にする関数

    Parameters
    ----------
    guesses: np.ndarray
        値の予測か, クラスの確率
    truth: np.ndarray
        正解の値か, クラスの番号
    names: list[str]
        指標の名前
    classes: Optional[list[str]]
        クラスの名前 (値なら None)
    positive: Optional[str]
        陽性のクラス

    Returns
    ----------
    values: dict[str, dict[str, list[float]]]
        指標の名前から, 件ごとの分子 (tops) と分母 (unders)
    """
    if classes is None:
        pairs = value_pairs(names, truth[:, None], guesses[:, None])
    else:
        labels = np.array(classes, dtype=object)
        pairs = class_pairs(
            names, labels[truth], labels[guesses.argmax(axis=1)],
            guesses[np.arange(len(truth)), truth], positive
        )
    values = {
        name: {"tops": tops.tolist(), "unders": unders.tolist()}
        for name, (tops, unders) in pairs.items()
    }

    return values


def check_enough(
    truth: np.ndarray, groups: np.ndarray, classes: Optional[list[str]],
    target: str
) -> None:
    """
    読み取り器を当てはめられるだけの件があるかを確かめる関数

    Parameters
    ----------
    truth: np.ndarray
        測る件の答え
    groups: np.ndarray
        測る件のまとまり
    classes: Optional[list[str]]
        クラスの名前 (値なら None)
    target: str
        読み取る答えの列

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        まとまりの数が組の数の 2 倍より少ない場合, 答えが 1 種類だけの場合, ど
        のクラスにも 2 件以上無い場合
    """
    count = len(np.unique(groups))
    if count < 2 * FOLDS:
        raise ValueError(
            f"答えのある件が、まとまりで数えて {count} 個しか無いので、測れま"
            f"せん。{2 * FOLDS} 個以上にしてください。"
        )
    kinds, sizes = np.unique(truth, return_counts=True)
    if len(kinds) < 2:
        raise ValueError(
            f"読み取る答えの列 {target} の値が、どの件でも同じです。違いのある"
            "列を選んでください。"
        )
    if classes is not None and sizes.max() < 2:
        raise ValueError(
            f"読み取る答えの列 {target} の値が、全ての件で違います。種類を答える"
            "列を選ぶか、数の列なら mae か rmse で測ってください。"
        )


def measure_layers(
    model: dict, source: Union[str, Path, Data], target: str,
    metrics: Union[str, Sequence[str]], options: Optional[dict] = None,
    id_column: Union[str, Sequence[str], None] = None,
    group_column: Optional[str] = None, time_column: Optional[str] = None,
    positive: Any = None, untrained: bool = True, seed: int = 0,
    limit: int = LIMIT, batch_size: int = 32, device: str = "cpu",
    progress: Optional[Callable[[int, int], None]] = None
) -> dict:
    """
    知りたい情報を, 公開のモデルのどの層からどれだけ読み取れるかを測る関数

    件を 5 つの組に分け, 1 組ずつ外して当てはめた線形の読み取り器で, 外した組の
    答えを当てる. 分け方は全ての層で同じ. まとまりが同じ件と, モデルに渡す値が
    同じ件は, 同じ組に入れる

    Parameters
    ----------
    model: dict
        公開のモデル. name (Hugging Face の名前か保存した場所) と, 省ける
        revision (既定は main)
    source: Union[str, Path, Data]
        評価のデータ (画像, 音声, 文). 数の答えは, フォルダの直下の表
        (metadata.csv) の列に書く
    target: str
        読み取る答えの列 (音の高さ, 話している人など). クラスのフォルダに分けた
        データでは label
    metrics: Union[str, Sequence[str]]
        指標の名前の並び. 答えが種類なら accuracy, loss, precision, recall, 数
        なら mae, rmse
    options: Optional[dict] = None
        評価のデータの読み込みの設定
    id_column: Union[str, Sequence[str], None] = None
        件の識別子の列 (省くとデータの中の位置)
    group_column: Optional[str] = None
        まとまり (同じ人の件など) の列. 同じまとまりの件が当てはめと測る側の両方
        に入ると, 知りたい情報でなく人の違いから当てられる
    time_column: Optional[str] = None
        件の時刻の列
    positive: Any = None
        precision と recall の陽性のクラス
    untrained: bool = True
        同じ形で重みが乱数のモデルの層も測るか (時間は 2 倍になる)
    seed: int = 0
        乱数の重みの種
    limit: int = LIMIT
        測る件数の上限. 超えたら, 識別子で決まる順で間引く
    batch_size: int = 32
        1 回に渡す件数の上限
    device: str = "cpu"
        使うデバイス
    progress: Optional[Callable[[int, int], None]] = None
        終わった手間の数と全ての手間の数を受け取る関数. 前の半分は特徴の計算 (終
        わった件数), 後の半分は読み取り器の当てはめ (終わった層の割合)

    Returns
    ----------
    result: dict
        - layers: 層の番号の順の, name (層の番号の文字), width (特徴の数),
          strengths (組ごとの, 重みを小さく保つ強さ), values (指標の名前から,
          件ごとの分子 tops と分母 unders)
        - untrained: 重みが乱数のモデルの, layers と同じ形の並び (測らなければ
          None)
        - blind: 中身を見ずに, 答えの平均か割合を答えたときの values
        - items: 測った件ごとの id, groups, at. values と同じ順
        - left_out: 測らなかった件の数. failed (読めなかった件), unlabeled (答
          えの無い件. 中身は読まない), learned (どの重みの学習に使ったかは分か
          らないので 0)
        - over_limit: 上限を超えたので使わなかった件の数
        - reasons: 読めなかった理由から件の数 (多い順. 数とファイルの名前だけが
          違う理由は, 始めの件の文にまとめる)
        - unit, data_version: measure_bundle と同じ
        - model: 測ったモデルの name と revision と, 読んだ重みの配布元での変更
          の番号 commit (保存した場所から読んだら None)
        - classes: 答えの種類の名前 (数なら None)

    Raises
    ----------
    ValueError
        列か指標が違う場合, 件が少なすぎる場合, 読めない場合
    LayerError
        途中の層を選べないモデルの場合
    """
    # 測るものの確認
    choices = (*CLASS_METRICS, *VALUE_METRICS)
    names = checked_metrics(metrics, choices, positive)
    if set(names) & set(CLASS_METRICS) and set(names) & set(VALUE_METRICS):
        raise ValueError(
            "種類を答えるときの指標と、数を答えるときの指標は、一緒に測れません。"
        )
    name = model.get("name") if isinstance(model, dict) else None
    if not isinstance(name, str) or not name.strip():
        raise ValueError("公開のモデルの名前 (name) を書いてください。")

    if limit < 1 or batch_size < 1:
        raise ValueError(
            "測る件数の上限 (limit) と 1 回に渡す件数 (batch_size) は、1 以上"
            "にしてください。"
        )
    try:
        torch.empty(0, device=device)
    except Exception as error:
        raise ValueError(
            f"計算するデバイス {device} は、この環境では使えません。"
        ) from error

    # 評価のデータと, 読み取る答え
    rows, data = read_items(source, dict(options or {}))
    keys = item_keys(rows, id_column, group_column, time_column)
    truth, classes, chosen = read_truth(rows, target, names, positive)
    known = ~np.isnan(truth) if classes is None else truth >= 0
    ids = [key["id"] for key in keys]
    places = chosen_places(known, ids, limit)
    owners = [None if group_column is None else key["groups"][group_column]
              for key in keys]
    check_enough(truth[places], joined_groups(
        ids, owners
    )[places], classes, target)

    # 層ごとの特徴
    public = PublicModel(name, data.kind, str(model.get("revision") or "main"))
    count = len(places)

    def tell(done: int) -> None:
        if progress is not None:
            progress(done, 2 * count)

    found = public_layers(public, data, places, untrained, seed, batch_size,
                          device, lambda done, _: tell(done))
    result = probed(found, places, keys, owners, truth, classes, names,
                    chosen, target,
                    lambda share: tell(count + int(count * share)))
    result.update({
        "left_out": {"failed": sum(map(bool, found.reasons)),
                     "unlabeled": int((~known).sum()), "learned": 0},
        "over_limit": int(known.sum()) - len(places),
        "unit": rows.unit, "data_version": rows.version,
        "model": {"name": name, "revision": public.revision,
                  "commit": public.commit},
    })

    return result


def probed(
    found: LayerValues, places: np.ndarray, keys: list[dict],
    owners: list[Optional[str]], truth: np.ndarray,
    classes: Optional[list[str]], names: list[str], positive: Optional[str],
    target: str, progress: Callable[[float], None]
) -> dict:
    """
    集めた層ごとの特徴から答えを読み取り, 1 件ごとの数にする関数

    Parameters
    ----------
    found: LayerValues
        層ごとの特徴
    places: np.ndarray
        特徴の件ごとの, 評価のデータの中の位置
    keys: list[dict]
        評価のデータの件ごとの id, groups, at
    owners: list[Optional[str]]
        評価のデータの件ごとの, まとまりの名前
    truth: np.ndarray
        評価のデータの件ごとの答え
    classes: Optional[list[str]]
        クラスの名前 (値なら None)
    names: list[str]
        指標の名前
    positive: Optional[str]
        陽性のクラス
    target: str
        読み取る答えの列
    progress: Callable[[float], None]
        当てはめの終わった層の割合を受け取る関数

    Returns
    ----------
    result: dict
        measure_layers の layers, untrained, blind, items, reasons, classes
    """
    # 読めた件だけを, まとまりを分けずに組に分ける
    fine = np.array([not reason for reason in found.reasons], dtype=bool)
    kept = places[fine]
    ids = [keys[place]["id"] for place in kept]
    groups = joined_groups(
        ids, [owners[place] for place in kept],
        [mark for mark, ok in zip(found.digests, fine) if ok]
    )
    if not fine.any():
        reason = max(set(found.reasons), key=found.reasons.count)
        raise ValueError(f"読めた件が 1 つもありません ({inner(reason)})。")
    part = truth[kept]
    check_enough(part, groups, classes, target)
    numbers = fold_numbers(groups, ids, None if classes is None else part)
    count = None if classes is None else len(classes)

    whole, done = len(found.trained) + len(found.untrained), 0

    def measured_side(side: dict[str, np.ndarray]) -> list[dict]:
        nonlocal done
        entries = []
        for name, features in side.items():
            read = read_out(features[fine], part, numbers, count)
            entries.append({
                "name": name, "width": int(features.shape[1]),
                "strengths": read.strengths,
                "values": scored(read.guesses, part, names, classes, positive)
            })
            done += 1
            progress(done / whole)
        return entries

    result = {
        "layers": measured_side(found.trained),
        "untrained": measured_side(found.untrained) or None,
        "blind": {"values": scored(
            blind_guesses(part, numbers, count), part, names, classes, positive
        )},
        "items": [keys[place] for place in kept],
        "reasons": counted_reasons(found.reasons), "classes": classes,
    }

    return result


def counted_reasons(reasons: Sequence[str]) -> dict[str, int]:
    """
    読めなかった理由ごとの件の数を返す関数

    Parameters
    ----------
    reasons: Sequence[str]
        件ごとの理由 (読めた件は空の文字)

    Returns
    ----------
    counts: dict[str, int]
        理由から件の数 (多い順). 長さなどの数とファイルの名前だけが違う理由は,
        始めの件の文にまとめる
    """
    kinds: dict[str, list] = {}
    for reason in filter(None, reasons):
        key = NAMED.sub("#", reason)
        kind = kinds.setdefault(key, [reason, 0])
        kind[1] += 1
    counts = dict(sorted(kinds.values(), key=lambda kind: -kind[1]))

    return counts


def layer_items(result: dict, entry: dict) -> list[dict]:
    """
    層の 1 つの数を, ML-Quest の measured に渡せる 1 件ごとの形にする関数

    Parameters
    ----------
    result: dict
        measure_layers の結果
    entry: dict
        result の layers か untrained の 1 つか, blind

    Returns
    ----------
    items: list[dict]
        件ごとの id, groups, at, values (指標の名前から [分子, 分母])
    """
    items = [
        {**key, "values": {
            name: [pair["tops"][place], pair["unders"][place]]
            for name, pair in entry["values"].items()
        }}
        for place, key in enumerate(result["items"])
    ]

    return items
