"""
フォルダの件と, 画像と領域の組を足さない理由を数え, 例を添えて知らせる文を作る

1 つの件は 1 つの理由だけに数えるので, 理由ごとの数を足すと, left_out の数になる
"""
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference.add_rules import (
    ADDED, EVALUATION, ITEMS_END, SHOWN, Findings, Model, refused_reason
)
from ml_inference.rewritten import plain_value


class Cause(NamedTuple):
    # left_out のどの理由の中か
    kind: str
    # 断る文での件の呼び方 (「〜件が 3 件」と続ける)
    label: str
    # 知らせる文 ({} は件の数と, 例). 数だけで分かる理由なら空
    note: str
    # 直し方
    advice: str


# 件を足せない理由の文
NOTHING = (
    "足せる件がありません。足すデータのどの件も、学習に渡したデータか今の評価に"
    "もうあるか、学習に渡したデータに同じ人や物の件があります。"
)
UNUSABLE = (
    "足せる件がありません。足すデータのうち、学習に渡したデータにも今の評価にも"
    "見つからない件は {:,} 件ありますが、全て外すことになります。"
)
BIASED = (
    "足すデータのうち、学習に渡したデータにも今の評価にも見つからない件の、半分"
    "より多くを外すことになります。残りの件だけを足すと評価が偏るおそれがあるの"
    f"で、{ITEMS_END}"
)
MOST = "外すのは、{}です。"

# もうあるファイルと同じ名前の件の, 直し方
KEEP_NAMES = (
    "前のものを保存し直したものなら、名前を変えずに、新しい件だけを渡してください。"
    "別のものなら、ファイルの名前を変えてから足してください。"
)

# 件を足さない細かい理由 (1 つの件に 2 つ以上当てはまれば, 先のものに数える)
CAUSES = {
    "names": Cause(
        "undecided", "同じ場所と名前で中身の違うファイルがある",
        "{:,} 件は、学習に渡したデータか今の評価に、同じ場所と名前で中身の違う"
        "ファイルがあります (例: {})。保存し直したものかもしれないので、足して"
        "いません。", KEEP_NAMES
    ),
    "stems": Cause(
        "undecided", "名前が同じで中身の違う画像がある",
        "{:,} 件は、学習に渡したデータか今の評価に、名前が同じで中身の違う画像が"
        "あります (例: {})。保存し直したものかもしれないので、足していません。",
        KEEP_NAMES
    ),
    "masks": Cause(
        "undecided", "前からある 1 件と領域が全く同じ",
        "{:,} 件は、学習に渡したデータか今の評価の 1 件と、領域が全く同じです "
        "(例: {})。画像を保存し直したものかもしれないので、足していません。",
        "前のものを保存し直したものなら、新しい件だけを渡してください。別の画像"
        "なら、領域を取り違えていないかを確かめてください。取り違えていなければ、"
        "この件は足せません。"
    ),
    "keys": Cause(
        "undecided", "人や物の番号が前からあるものと同じかを決められない",
        "{:,} 件は、人や物の番号が前からあるものと同じかを決められないので、足し"
        "ていません (例: {})。番号が空か、数字が無いか、前からある番号と数字だけ"
        "が同じか、桁が落ちています。",
        "番号を、前からあるデータと同じ書き方に直して、足し直してください。"
    ),
    "steps": Cause(
        "undecided", "重複を落とす前の前処理をかけられない",
        "{:,} 件は、重複した件を落とす前の前処理をかけられず、学習に使った件と"
        "重複するかを決められないので、足していません (例: {})。",
        "表の値を、前からあるデータと同じ書き方に直して、足し直してください。"
    ),
    "labels": Cause(
        "undecided", "正解の名前がモデルによって違う",
        "{:,} 件は、正解の名前がモデルによって違うので、足していません "
        "(例: {})。",
        "前処理で正解の名前を変えていないかを、モデルごとに確かめてください。"
    ),
    "unlabeled": Cause(
        "unlabeled", "正解が無い", "",
        "正解を付けて、足し直してください。"
    ),
    "links": Cause(
        "failed", "フォルダの外を指すリンクの",
        "{:,} 件は、足すデータのフォルダの外を指すリンクなので、中身を読まずに"
        "外しました (例: {})。",
        "リンクの代わりに、元のファイルを足すデータのフォルダに置いてください。"
    ),
    "columns": Cause(
        "failed", "モデルが使う列の値が空か、種類が違う",
        "{:,} 件は、モデルが使う列の値が空か、数の列に文字があるなど値の種類が"
        "違うので、足していません (例: {})。",
        "足すデータの表 metadata.csv に、その件の行と値を、学習に渡したデータと"
        "同じ書き方で書いて、足し直してください。"
    ),
    "dropped": Cause(
        "failed", "列の値にモデルの前処理をかけられない",
        "{:,} 件は、列の値にモデルの前処理をかけられないか、前処理で除かれるので、"
        "足していません (例: {})。",
        "値の書き間違いなら、足すデータの表 metadata.csv を直して、足し直して"
        "ください。"
    ),
    "unread": Cause(
        "failed", "ファイルを読めないか、大きさなどがモデルに合わない",
        "{:,} 件は、ファイルを読めないか、大きさなどがモデルに合わないので、足し"
        "ていません (例: {})。",
        "ファイルを開けるかと、大きさが前からある件と同じかを確かめてください。"
    )
}

# 同じ left_out の, ほかのどの理由でもない件を数える理由
REMAINDERS = ("labels", "unlabeled", "unread")

# CAUSES の columns に続ける, 列ごとの件の数の文と, 文に書く列の数の上限
BY_COLUMN = "列ごとの数は、{}です。"
SHOWN_COLUMNS = 5

# 足した件のうち, 前からある件を保存し直したものかもしれないものを知らせる文
SAVED_AGAIN = (
    "前のものを保存し直したものなら、学習に使った件か、もう評価にある件が入って"
    "いるので、測った結果は実際より良く見えることがあります。次に足すときは、その"
    "件を除いてください。"
)
KEPT_NOTES = {
    "namesakes": (
        "足した件のうち {:,} 件は、学習に渡したデータか今の評価の別の場所に、名前"
        "が同じで中身の違うファイルがあります (例: {})。月ごとのフォルダの連番の"
        "ように名前がたまたま重なっただけなら、何もしなくてかまいません。"
    ) + SAVED_AGAIN,
    "shared": (
        "足した件のうち {:,} 件は、学習に渡したデータか今の評価の 2 件以上と、領"
        "域が全く同じです (例: {})。いつも同じ場所を塗る領域のように、違う画像で"
        "も同じになるものなら、何もしなくてかまいません。"
    ) + SAVED_AGAIN
}


@dataclass(kw_only=True)
class ItemFindings(Findings):
    # 足すデータの件ごとの, 文に例として書く場所
    places: list[str]
    # CAUSES の名前から, 件ごとの, 当てはまるか (REMAINDERS は入れない)
    causes: dict[str, np.ndarray]
    # KEPT_NOTES の名前から, 件ごとの, 足すなら知らせるか
    suspects: dict[str, np.ndarray]
    # CAUSES か KEPT_NOTES の名前から, 件の位置を例の文にする関数 (無ければ場所
    # だけを書く)
    examples: dict[str, Callable[[int], str]]
    # モデルが使う列の名前と, 「空の」「数でない」などの組から, 件ごとの, 当ては
    # まるか (causes の columns の内訳. 1 つの件が 2 つ以上に当てはまることもある)
    columns: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)


def known_places(
    model: Model, trained: Sequence[str], before: Sequence[str]
) -> list[str]:
    """
    前からある件の, 文での呼び方を返す関数

    Parameters
    ----------
    model: Model
        比べるモデル
    trained: Sequence[str]
        学習に渡したデータの件の場所
    before: Sequence[str]
        今の評価の件の場所

    Returns
    ----------
    places: list[str]
        どのデータのどこかが分かる呼び方
    """
    places = [f"{data}の {path}" for data, paths in (
        (model.place, trained), (EVALUATION, before)
    ) for path in paths]

    return places


def first_twins(codes: np.ndarray, start: int) -> np.ndarray:
    """
    足す件ごとに, 同じ番号の, 前からある初めの件を探す関数

    Parameters
    ----------
    codes: np.ndarray
        前からある件と足す件の番号
    start: int
        足す件の始まりの位置

    Returns
    ----------
    twins: np.ndarray
        足す件ごとの, 前からある件の位置 (無ければ -1)
    """
    known = pd.Series(codes[:start]).drop_duplicates()
    found = pd.Index(known).get_indexer(codes[start:])
    twins = np.append(known.index.to_numpy(), -1)[found].astype(np.int64)

    return twins


def twin_example(
    places: Sequence[str], known: Sequence[str], twins: np.ndarray
) -> Callable[[int], str]:
    """
    足す件と, それに当たる前からある件の場所を並べる関数を作る関数

    Parameters
    ----------
    places: Sequence[str]
        足す件の場所
    known: Sequence[str]
        known_places の結果
    twins: np.ndarray
        first_twins の結果

    Returns
    ----------
    example: Callable[[int], str]
        足す件の位置を渡すと, 例の文を返す関数
    """
    def example(index: int) -> str:
        return f"{ADDED}の {places[index]} と、{known[twins[index]]}"

    return example


def value_text(place: str, column: str, value: Any) -> str:
    """
    1 件の列の値を, 例の文にする関数

    Parameters
    ----------
    place: str
        件の場所
    column: str
        列の呼び方
    value: Any
        書いてある値

    Returns
    ----------
    text: str
        場所と列と値 (長い値は初めだけ)
    """
    shown = "空" if plain_value(value) is None else f"「{str(value)[:SHOWN]}」"
    text = f"{place} の{column}が{shown}"

    return text


def key_example(
    places: Sequence[str], columns: pd.DataFrame,
    unsure: dict[str, np.ndarray], start: int, label: str = "列 {} "
) -> Callable[[int], str]:
    """
    番号を決められない件の, 列と値を書く関数を作る関数

    Parameters
    ----------
    places: Sequence[str]
        足す件の場所
    columns: pd.DataFrame
        同じ人や物を表す列 (前からある件と足す件)
    unsure: dict[str, np.ndarray]
        列の名前から, つないだ件ごとの, 番号を決められないか
    start: int
        足す件の始まりの位置
    label: str = "列 {} "
        列の呼び方 ({} は列の名前)

    Returns
    ----------
    example: Callable[[int], str]
        足す件の位置を渡すと, 例の文を返す関数
    """
    def example(index: int) -> str:
        name = next(name for name in columns if unsure[name][start + index])
        return value_text(places[index], label.format(name),
                          columns[name].iloc[start + index])

    return example


def counted_causes(
    found: Sequence[ItemFindings], left_out: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """
    足さなかった件を, 細かい理由の 1 つずつに分ける関数

    Parameters
    ----------
    found: Sequence[ItemFindings]
        モデルごとの結果
    left_out: dict[str, np.ndarray]
        chosen_rows の結果

    Returns
    ----------
    counted: dict[str, np.ndarray]
        CAUSES の名前から, 件ごとの真偽値 (当てはまる件の無い理由は入れない)
    """
    left, counted = dict(left_out), {}
    for name, cause in CAUSES.items():
        items = left[cause.kind]
        if name not in REMAINDERS:
            items = items & np.any([one.causes[name] for one in found
                                    if name in one.causes] or [False], axis=0)
        left[cause.kind] = left[cause.kind] & ~items
        if items.any():
            counted[name] = items

    return counted


def example_text(
    found: Sequence[ItemFindings], name: str, index: int
) -> str:
    """
    1 件を例として書く文を返す関数

    Parameters
    ----------
    found: Sequence[ItemFindings]
        モデルごとの結果
    name: str
        CAUSES か KEPT_NOTES の名前
    index: int
        件の位置

    Returns
    ----------
    text: str
        初めに当てはまるモデルでの例 (無ければ件の場所)
    """
    for one in found:
        # 列を使わないモデルのように, その理由を見ないモデルもある
        marked = {**one.causes, **one.suspects}.get(name)
        if marked is not None and name in one.examples and marked[index]:
            return one.examples[name](index)
    text = found[0].places[index]

    return text


def column_counts(
    found: Sequence[ItemFindings], counted: dict[str, np.ndarray]
) -> str:
    """
    列の値のために足さなかった件の, 列ごとの数の文を作る関数

    Parameters
    ----------
    found: Sequence[ItemFindings]
        モデルごとの結果
    counted: dict[str, np.ndarray]
        counted_causes の結果

    Returns
    ----------
    text: str
        文 (当てはまる件が無ければ空の文字)
    """
    items = counted.get("columns")
    if items is None:
        return ""
    keys = dict.fromkeys(key for one in found for key in one.columns)
    counts = {key: int((items & np.any([
        one.columns[key] for one in found if key in one.columns
    ], axis=0)).sum()) for key in keys}
    told = [f"「{name}」が{state}件が {count:,} 件"
            for (name, state), count in counts.items() if count]
    text = BY_COLUMN.format("、".join(told[:SHOWN_COLUMNS]) + (
        "など" if len(told) > SHOWN_COLUMNS else ""
    ))

    return text


def cause_notes(
    found: Sequence[ItemFindings], counted: dict[str, np.ndarray]
) -> list[str]:
    """
    足さなかった理由ごとの数と, 例と, 直し方を知らせる文を作る関数

    Parameters
    ----------
    found: Sequence[ItemFindings]
        モデルごとの結果
    counted: dict[str, np.ndarray]
        counted_causes の結果

    Returns
    ----------
    notes: list[str]
        文 (無ければ空)
    """
    notes = [
        CAUSES[name].note.format(
            int(items.sum()), example_text(found, name, int(items.argmax()))
        ) + (column_counts(found, counted) if name == "columns" else "")
        + CAUSES[name].advice
        for name, items in counted.items() if CAUSES[name].note
    ]

    return notes


def kept_notes(
    found: Sequence[ItemFindings], kept: np.ndarray
) -> list[str]:
    """
    足した件のうち, 前からある件を保存し直したものかもしれないものを知らせる文を
    作る関数

    Parameters
    ----------
    found: Sequence[ItemFindings]
        モデルごとの結果
    kept: np.ndarray
        件ごとの, 足したか

    Returns
    ----------
    notes: list[str]
        文 (無ければ空)
    """
    notes = []
    for name, note in KEPT_NOTES.items():
        items = kept & np.any([one.suspects[name] for one in found
                               if name in one.suspects] or [False], axis=0)
        if items.any():
            example = example_text(found, name, int(items.argmax()))
            notes.append(note.format(int(items.sum()), example))

    return notes


def refused_items(
    kept: np.ndarray, left_out: dict[str, np.ndarray],
    counted: dict[str, np.ndarray], found: Sequence[ItemFindings] = ()
) -> Optional[str]:
    """
    選んだ件を足さない理由の文を, 数の多い理由と, その直し方も入れて返す関数

    Parameters
    ----------
    kept: np.ndarray
        件ごとの, 足すか
    left_out: dict[str, np.ndarray]
        chosen_rows の結果
    counted: dict[str, np.ndarray]
        counted_causes の結果
    found: Sequence[ItemFindings] = ()
        モデルごとの結果 (列の値のために外した件の, 列ごとの数を書くため)

    Returns
    ----------
    reason: Optional[str]
        文 (足してよければ None)
    """
    order = sorted(counted, key=lambda name: -counted[name].sum())
    most = "" if not order else MOST.format("、".join([
        *(["多い順に"] if len(order) > 1 else []),
        *(f"{CAUSES[name].label}件が {counted[name].sum():,} 件"
          for name in order)
    ])) + column_counts(found, counted) + CAUSES[order[0]].advice
    reason = refused_reason(kept, left_out, (NOTHING, UNUSABLE + most,
                                             BIASED + most))

    return reason
