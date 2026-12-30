"""
同じ側に置かないと評価が甘くなる行をつなぐ

学習に使った行と中身が同じ行を評価に入れると, 学習で見た行で測ることになる.
番号や表記だけが違う行は, 元の行の指紋では見つからない. そこで, 書き方をそろ
えた値と, 前処理で重複を落とす手順が比べる値で, 同じ行に同じ番号を付ける
"""
import unicodedata
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
from ml_eda import STEPS

from ml_inference.class_labels import number_name
from ml_inference.truth import is_blank
from ml_inference.written import group_key, is_number

# 重複した行を落とす手順
DEDUPLICATE = "drop_duplicates"

# 同じ文字のつもりでも, 文字コードや入力の方法によって別の文字になる記号と, 比べる
# ときにそろえる文字 (波線, 横線, 引用符, 平行の記号. 全角と半角は NFKC がそろ
# える)
SAME_MARKS = {
    "~": "\u301c\u223c", "-": "\u2010\u2011\u2012\u2013\u2014\u2015\u2212",
    "'": "\u2018\u2019\u201a\u201b", '"': "\u201c\u201d\u201e\u201f",
    "\u2016": "\u2225"
}

# 画面に見えない文字 (幅の無い空白, 書く向きの印, 字の形を選ぶ印など)
UNSEEN = (0xad, *range(0x200b, 0x2010), *range(0x202a, 0x202f),
          *range(0x2060, 0x2070), *range(0xfe00, 0xfe10), 0xfeff,
          *range(0xe0100, 0xe01f0))

# 文字の番号から, そろえた文字 (見えない文字は消す)
PLAIN_MARKS = {**dict.fromkeys(UNSEEN), **{
    ord(mark): plain for plain, marks in SAME_MARKS.items() for mark in marks
}}


def plain_text(text: str) -> str:
    """
    文字コードや入力の方法だけで変わる書き方をそろえる関数

    Parameters
    ----------
    text: str
        文字

    Returns
    ----------
    plain: str
        全角と半角, 同じ形の記号, 空白の数をそろえ, 見えない文字を消した文字
    """
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text).translate(PLAIN_MARKS)
    plain = " ".join(text.split())

    return plain


def loose_key(value: Any) -> Optional[str]:
    """
    書き方だけが違う値を, 同じ名前にする関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    key: Optional[str]
        plain_text の文字の, 大文字と小文字, 数の書き方 (001 と 1.0) を
        そろえたもの (空の値は None)
    """
    if is_blank(value):
        return None
    text = plain_text(group_key(value)).casefold()
    key = number_name(text) or text or None

    return key


def key_codes(keys: Sequence[Any]) -> np.ndarray:
    """
    同じ値に同じ番号を付ける関数

    Parameters
    ----------
    keys: Sequence[Any]
        値の並び (None どうしは同じ値)

    Returns
    ----------
    codes: np.ndarray
        値ごとの, 0 からの番号
    """
    # numpy が bytes の末尾の 0 を落とさないように, object の配列にする
    values = np.array([*keys, None], dtype=object)[:-1]
    codes = pd.factorize(values, use_na_sentinel=False)[0]

    return codes


def distinct_codes(keys: Sequence[Any]) -> np.ndarray:
    """
    同じ値に同じ番号を付け, 分からない値はどれとも違う番号にする関数

    Parameters
    ----------
    keys: Sequence[Any]
        値の並び (分からなければ None)

    Returns
    ----------
    codes: np.ndarray
        値ごとの番号
    """
    codes = key_codes(keys)
    lost = np.array([key is None for key in keys], dtype=bool)
    codes[lost] = len(codes) + np.flatnonzero(lost)

    return codes


def near_rows(marks: np.ndarray, codes: list[np.ndarray]) -> np.ndarray:
    """
    印の付いた行と, どれかの番号が同じ行を返す関数

    linked_rows と違い, 番号が同じ行の先まではたどらない

    Parameters
    ----------
    marks: np.ndarray
        行ごとの真偽値
    codes: list[np.ndarray]
        決まりごとの, 行の番号

    Returns
    ----------
    near: np.ndarray
        行ごとの真偽値 (番号が無ければ全て偽)
    """
    near = np.zeros(len(marks), dtype=bool)
    for numbers in codes:
        near |= (np.bincount(numbers, weights=marks) > 0)[numbers]

    return near


def loose_codes(frame: pd.DataFrame, names: Sequence[str]) -> np.ndarray:
    """
    選んだ列の値が, 書き方の違いを除いて同じ行に, 同じ番号を付ける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    names: Sequence[str]
        比べる列の名前

    Returns
    ----------
    codes: np.ndarray
        行ごとの, 0 からの番号
    """
    codes = np.zeros(len(frame), dtype=np.int64)
    for name in names:
        # 書き方をそろえるのは遅いので, 値の種類ごとに 1 回だけ
        numbers, values = pd.factorize(frame[name], use_na_sentinel=False)
        if not is_number(frame[name]):
            numbers = key_codes([loose_key(value) for value in values])[
                numbers
            ]
        width = int(numbers.max(initial=0)) + 1
        codes = pd.factorize(codes * width + numbers)[0]

    return codes


def stepped(
    frame: pd.DataFrame, spec: dict, targets: Sequence[str]
) -> pd.DataFrame:
    """
    目的変数の他の列に, 当てはめた値のまま前処理の手順を 1 つかける関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    spec: dict
        レシピの手順 (他の行の値を使う手順は渡さない)
    targets: Sequence[str]
        目的変数の名前

    Returns
    ----------
    result: pd.DataFrame
        手順をかけた表 (目的変数だけを変えるか見る手順なら, 渡した表のまま.
        行を落とす手順で落ちた行は無く, 残った行の名前は元のまま)
    """
    op = spec["op"]
    if op in ("condition", "filter_rows") and (
        spec.get("column") in targets or spec.get("name") in targets
    ):
        return frame
    params = {key: value for key, value in spec.items()
              if key not in ("op", "state")}
    state = dict(spec.get("state") or {})

    # 学習に使わない行の目的変数は空のことがあり, 型を変える手順などが失敗
    # するので, かける列から除く
    if isinstance(state.get("columns"), list):
        names = [name for name in state["columns"] if name not in targets]
        if not names:
            return frame
        params["columns"] = state["columns"] = names
    result = STEPS[op].apply(frame, params, state)

    return result


def carried(
    gone: pd.DataFrame, spec: dict, targets: Sequence[str]
) -> pd.DataFrame:
    """
    先の手順で落ちた行に, 値を変える手順だけをかける関数

    Parameters
    ----------
    gone: pd.DataFrame
        先の手順で落ちた行
    spec: dict
        レシピの手順
    targets: Sequence[str]
        目的変数の名前

    Returns
    ----------
    result: pd.DataFrame
        手順をかけた行 (行の数は変わらない)
    """
    if gone.empty:
        return gone

    # 負の数を除いてから対数を取るレシピなど, 落ちた行にはかけられない手順が
    # ある. 重複を比べる列は変えない手順がほとんどなので, 値をそのまま使う
    try:
        result = stepped(gone, spec, targets)
    except (KeyError, TypeError, ValueError):
        return gone

    # 行を落とす手順は値を変えないので, かける前の行のまま
    if len(result) < len(gone):
        return gone

    return result


def blank_rows(frame: pd.DataFrame) -> np.ndarray:
    """
    空の値のある行を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表

    Returns
    ----------
    blank: np.ndarray
        行ごとの真偽値 (空か空白だけの文字も空の値)
    """
    blank = np.zeros(len(frame), dtype=bool)
    for name in frame.columns:
        # 遅いので, 値の種類ごとに 1 回だけ調べる
        numbers, values = pd.factorize(frame[name], use_na_sentinel=False)
        blank |= np.array([is_blank(value) for value in values], dtype=bool)[
            numbers
        ]

    return blank


def deduplicated_codes(
    frame: pd.DataFrame, steps: Sequence[dict], targets: Sequence[str],
    apart: Sequence[str]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    重複した行を落とす手順ごとに, その手順が比べる値の同じ行に同じ番号を
    付ける関数

    落とした行は学習に使っていない行に見えるが, 残した行と同じ中身なので,
    学習に使った行と同じに扱う必要がある. 目的変数は, 元の行の指紋と同じく
    比べない

    Parameters
    ----------
    frame: pd.DataFrame
        前処理の前の表 (行の名前は 0 からの位置)
    steps: Sequence[dict]
        レシピの手順 (他の行の値を使う手順は含まない)
    targets: Sequence[str]
        目的変数の名前
    apart: Sequence[str]
        比べない列の名前 (目的変数と, 目的変数を作る元の列)

    Returns
    ----------
    codes: tuple[list[np.ndarray], list[np.ndarray]]
        手順ごとの行の番号を, 2 通りに付けたもの. それより前の手順で落ちた
        行は, 1 つ目ではどの行とも違う番号になり, 2 つ目では値が同じ行と
        同じ番号になる (手順に書いた列に空の値があれば, 違う番号のまま)

    Raises
    ----------
    ValueError
        手順をかけられない場合
    """
    places = [place for place, spec in enumerate(steps)
              if spec["op"] == DEDUPLICATE]
    codes: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])
    if not places:
        return codes
    shown, gone = frame, frame.iloc[:0]
    for spec in steps[:places[-1] + 1]:
        if spec["op"] != DEDUPLICATE:
            try:
                kept = stepped(shown, spec, targets)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"前処理の手順 {spec['op']} をかけられません。"
                ) from error
            gone = carried(gone, spec, targets)
            lost = shown.index.difference(kept.index)
            if len(lost):
                gone = pd.concat([gone, shown.loc[lost]])
            shown = kept
            continue

        # 列の名前を書いていなければ全ての列で比べる
        chosen = spec.get("columns")
        whole = chosen in (None, "auto", [])
        if whole:
            chosen = list(shown.columns)
        chosen = [chosen] if isinstance(chosen, str) else chosen
        names = [name for name in chosen
                 if name in shown.columns and name not in apart]
        if names:
            numbers = np.arange(len(frame))
            numbers[shown.index] = len(frame) + loose_codes(shown, names)
            codes[0].append(numbers)
            if len(gone):
                rows = pd.concat([shown[names], gone.reindex(columns=names)])
                numbers = np.empty(len(frame), dtype=np.int64)
                numbers[rows.index] = loose_codes(rows, names)

                # 会員の番号などが空の行は, 同じ会員の行とは限らない (全て
                # の列で比べるなら, 空の値も含めて同じ中身の行)
                if not whole:
                    early = gone.index[blank_rows(gone.reindex(columns=names))]
                    numbers[early] = len(frame) + np.arange(len(early))
            codes[1].append(numbers)

    return codes


def repeated_rows(frame: pd.DataFrame, steps: Sequence[dict]) -> np.ndarray:
    """
    重複した行を落とす手順が, 学習のときに落とした行を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        前処理の前の表 (行の名前は 0 からの位置. 目的変数の値のある行だけを,
        学習のときの順に並べたもの)
    steps: Sequence[dict]
        レシピの手順 (他の行の値を使う手順は含まない)

    Returns
    ----------
    places: np.ndarray
        落とした行の名前

    Raises
    ----------
    ValueError
        手順をかけられない場合
    """
    last = max((place for place, spec in enumerate(steps)
                if spec["op"] == DEDUPLICATE), default=-1)
    shown = frame
    lost = [frame.index[:0]]
    for spec in steps[:last + 1]:
        try:
            kept = stepped(shown, spec, [])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"前処理の手順 {spec['op']} をかけられません。"
            ) from error
        if spec["op"] == DEDUPLICATE:
            lost.append(shown.index.difference(kept.index))
        shown = kept
    places = np.concatenate(lost).astype(np.int64)

    return places


def linked_rows(marked: np.ndarray, codes: Sequence[np.ndarray]) -> np.ndarray:
    """
    印の付いた行と, 同じ番号でつながる行を全て返す関数

    Parameters
    ----------
    marked: np.ndarray
        行ごとの, 印が付いているか
    codes: Sequence[np.ndarray]
        決まりごとの, 行の番号 (同じ番号の行は同じ側に置く)

    Returns
    ----------
    linked: np.ndarray
        行ごとの, 印の付いた行か, 印の付いた行とつながる行か
    """
    # 同じ中身の行からまとまりへ, まとまりから別の同じ中身の行へとつながる
    # ので, 増えなくなるまで繰り返す
    linked = marked.copy()
    while True:
        before = int(linked.sum())
        for numbers in codes:
            linked |= (np.bincount(numbers, weights=linked) > 0)[numbers]
        if int(linked.sum()) == before:
            return linked
