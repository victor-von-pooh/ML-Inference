"""
書き直された同じ行を, 値の書き方を読み分けずに見つける

日付や単位の書き方には終わりが無いので, 1 つずつ読み分けても, 学習に使った行を
見落とす. 書き直された同じ行は, 書き方の変わった列のほかは, 前からある行とそろっ
て同じになる. 新しい行がそうなる見込みは, 前からある行どうしで数えられる. そこ
で, 偶然では起きないほど多くの列が前からある行と同じ行を, 学習に使っていないとは
言い切れない行とする
"""
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from math import exp, lgamma, log, log1p
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference.class_labels import number_name
from ml_inference.row_links import loose_key

# 桁区切りの付いた数
GROUPED = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?")

# 年から書いた日付と時刻
DAY = re.compile(
    r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?"
    r"(?:[ t](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?"
)

# 指数で書いた数の, 有効な桁
EXPONENT = re.compile(r"\+?(\d)(?:\.(\d+))?e\+?\d+")

# 表計算のソフトと小数で正しく書ける整数の桁の数. これより長い番号は, 後ろの桁が
# 0 になる
EXACT_DIGITS = 15

# 点の線. 前からある行どうしの点の, この割合より高い行を言い切れない行とする
# (同じ集まりから来た新しい行を誤って外すのは, 残りの割合だけで済む)
USUAL = 0.99

# 型の線. 残りの列が同じ行が偶然の何倍あれば, 書き直された行とするか. 違う列が
# 1 つの型と, 2 つ以上の型 (同じ客がまた来ただけでも, 日付と金額のほかは同じに
# なるので, 高くする)
TIMES = (2, 5)

# 偶然でも型の線を越えることを許す割合 (試した型の数で割って使う)
CHANCE = 0.01

# 型の線で見つけられれば, 見分けられる表とみなす, 書き直された行の数
SOME = 10

# 前からある行どうしの点を求める行の数と, 試す型の数の上限
SAMPLE = 5000
MOST_KINDS = 100

# 1 行の相手を探すときに比べる値の数の目安と, 候補を引く列の組の数の上限
EFFORT = 20000
MOST_INDEXES = 32

# 一度に比べる組の数
PAIRS = 2_000_000


class KeyParts(NamedTuple):
    # 数字の並び (記号や文字で分かれた所ごと)
    runs: tuple[str, ...]
    # 文字だけをつないだもの (記号と空白は除く)
    letters: str


@dataclass
class KnownRows:
    # 全く同じ行を 1 つにした, 行ごと列ごとの値の番号 (空の値は 0)
    codes: np.ndarray
    # 値の番号を混ぜた印. 選んだ列の印の和は, その列の値が全て同じ行だけが同じ
    marks: np.ndarray
    # 列ごとの, 値の番号から行の数
    counts: list[np.ndarray]
    # 候補を引く列の組ごとの, 列の位置, 印の和の順の行の位置, その印の和
    indexes: list[tuple[list[int], np.ndarray, np.ndarray]]


def plain_value(value: Any) -> Optional[str]:
    """
    値の書き方を軽くそろえる関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    plain: Optional[str]
        loose_key のほかに, 数の桁区切りと, 年から書いた日付の書き方もそろえた
        文字 (空の値は None). 読み方が 1 つに決まらない値は, 書いてある文字の
        ままにする
    """
    plain = loose_key(value)
    if plain is None:
        return None
    if GROUPED.fullmatch(plain):
        return number_name(plain.replace(",", ""))
    found = DAY.fullmatch(plain)
    if found is not None:
        year, month, day, *clock = found.groups()
        plain = f"{year}-{int(month):02d}-{int(day):02d}"
        hour, minute, second, part = (text or "0" for text in clock)
        part = part.rstrip("0")
        if part or any(map(int, (hour, minute, second))):
            plain += f"t{int(hour):02d}:{minute}:{int(second):02d}"
            plain += f".{part}" if part else ""

    return plain


def value_form(plain: Optional[str]) -> str:
    """
    値の形を返す関数

    Parameters
    ----------
    plain: Optional[str]
        plain_value の結果

    Returns
    ----------
    form: str
        数字の並びを 9, 文字の並びを a にしたもの (1階 は 9a). 数はどれも 9,
        年から書いた日付はどれも同じ形, 空の値は空の文字
    """
    if plain is None:
        return ""
    if number_name(plain) is not None:
        return "9"
    form = re.sub(r"[^\W\d_]+", "a", re.sub(r"\d+", "9", plain))
    form = re.sub(r"^(9-9-9)a9:9:9(?:\.9)?$", r"\1", form.replace(" ", ""))

    return form


def key_parts(plain: str) -> KeyParts:
    """
    番号を, 数字と文字に分ける関数

    Parameters
    ----------
    plain: str
        plain_value の結果

    Returns
    ----------
    parts: KeyParts
        数字の並びと文字
    """
    parts = KeyParts(
        tuple(re.findall(r"\d+", plain)),
        "".join(letter for letter in plain if letter.isalpha())
    )

    return parts


def same_figures(known: Iterable[str], fresh: Iterable[str]) -> set[str]:
    """
    数字が前からある番号と同じで, 書き方だけの違う同じ番号かもしれない番号を返す
    関数

    1021 と 1021 番, 090-1234 と 0901234 は同じかもしれない. A1 と B1 のように文
    字の片方がもう片方を含まないか, 1-11 と 11-1 のように分かれる所が違えば, 違
    う番号とする. 数字が無い名前は, 文字が全く同じときだけ同じかもしれない

    Parameters
    ----------
    known: Iterable[str]
        前からある番号の plain_value の結果
    fresh: Iterable[str]
        足す番号の plain_value の結果 (前からある番号と同じものは除く)

    Returns
    ----------
    unsure: set[str]
        足す番号のうち, 同じかもしれないもの
    """
    # つないだ数字 (先頭の 0 は除く. 無ければ None) と文字から, 番号と数字の並び
    old, new = {}, {}
    for names, found in ((known, old), (fresh, new)):
        for name in names:
            runs, letters = key_parts(name)
            figures = "".join(runs).lstrip("0") if runs else None
            found.setdefault((figures, letters), []).append((name, runs))

    # 片方の文字の一部を取り出して, もう片方から引く. 全ての組を比べると, 種類の
    # 多い列では終わらない
    unsure = set()
    for inner, outer in ((old, new), (new, old)):
        sizes: dict[Optional[str], set[int]] = {}
        for figures, letters in inner:
            sizes.setdefault(figures, set()).add(len(letters))
        for (figures, letters), names in outer.items():
            parts = {letters} if figures is None else {
                letters[at:at + size] for size in sizes.get(figures, ())
                for at in range(len(letters) - size + 1)
            }
            for part in parts:
                for first, second in product(
                    inner.get((figures, part), ()), names
                ):
                    if first[1] == second[1] or (
                        min(len(first[1]), len(second[1])) < 2
                    ):
                        unsure.add((second if outer is new else first)[0])

    return unsure


def lost_unit(value: Any, plain: str) -> int:
    """
    番号の後ろの桁が落ちているとき, 残った桁の 1 つ分の大きさを返す関数

    Parameters
    ----------
    value: Any
        書いてある値
    plain: str
        plain_value の結果

    Returns
    ----------
    unit: int
        4.90123E+12 なら 10,000,000 (落ちていなければ 0)
    """
    if not plain.isdecimal() or not plain.endswith("0"):
        return 0
    found = EXPONENT.fullmatch(str(value).strip().lower())
    kept = EXACT_DIGITS if found is None else len(
        found[1] + (found[2] or "")
    )
    unit = 10 ** max(len(plain) - kept, 0)

    unit = unit if unit > 1 and int(plain) % unit == 0 else 0

    return unit


def lost_digits(known: dict[str, int], fresh: dict[str, int]) -> set[str]:
    """
    どちらかの桁が落ちていて, 前からある番号と同じかもしれない番号を返す関数

    Parameters
    ----------
    known: dict[str, int]
        前からある番号の plain_value から, lost_unit の結果
    fresh: dict[str, int]
        足す番号の, 同じ辞書

    Returns
    ----------
    unsure: set[str]
        足す番号のうち, 残った桁が前からある番号と同じもの
    """
    whole = sorted(int(text) for text in known if text.isdecimal())
    short: dict[int, list[int]] = {}
    for text, unit in known.items():
        if unit:
            short.setdefault(unit, []).append(int(text))
    short = {unit: sorted(values) for unit, values in short.items()}

    def near(value: int, others: list[int], unit: int) -> bool:
        # 切り捨てても四捨五入しても, 違いは残った桁の 1 つ分より小さい
        return bisect_right(others, value - unit) < (
            bisect_left(others, value + unit)
        )

    unsure = {
        text for text, unit in fresh.items() if text.isdecimal() and (
            unit and near(int(text), whole, unit) or any(
                near(int(text), values, size) for size, values in short.items()
            )
        )
    }

    return unsure


def key_column(
    values: Sequence[Any], count: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    同じ人や物を表す 1 つの列の書き方をそろえ, 前からある値と同じかを言い切れ
    ない件も返す関数

    Parameters
    ----------
    values: Sequence[Any]
        前からある件と足す件を続けて並べた, 書いてある値
    count: int
        前からある件の数

    Returns
    ----------
    found: tuple[np.ndarray, np.ndarray]
        件ごとの plain_value の値 (空の値は None) と, 足す件のうち, 値が空か,
        前からある値と数字だけが同じか, 桁が落ちて同じかもしれないか, 番号の
        列の「不明」のように番号でない件の真偽値 (前からある件は全て False)
    """
    numbers, texts = pd.factorize(
        np.array([*values, None], dtype=object)[:-1], use_na_sentinel=False
    )
    plains = [plain_value(text) for text in texts]
    plain = np.array([*plains, None], dtype=object)[numbers]
    units = {name: lost_unit(text, name) for text, name in zip(texts, plains)
             if name is not None}
    known = {name: units[name] for name in set(plain[:count]) - {None}}
    fresh = {name: units[name]
             for name in set(plain[count:]) - {None, *known}}

    unsure: set[Optional[str]] = {
        None, *lost_digits(known, fresh), *same_figures(known, fresh)
    }
    if known and all(re.search(r"\d", name) for name in known):
        unsure.update(name for name in fresh if not re.search(r"\d", name))
    marks = np.array([name in unsure for name in plain], dtype=bool)
    marks[:count] = False

    return plain, marks


def new_keys(plain: np.ndarray, count: int) -> np.ndarray:
    """
    番号から, 前からある件とは別の人や物だと分かる件を返す関数

    Parameters
    ----------
    plain: np.ndarray
        key_column の値
    count: int
        前からある件の数

    Returns
    ----------
    new: np.ndarray
        足す件のうち, 前からある値と同じ形 (長さもほぼ同じ) で, 値だけが違う件
        の真偽値 (前からある件は全て False)
    """
    known = set(plain[:count]) - {None}
    spans: dict[str, list[int]] = {}
    for name in known:
        spans.setdefault(value_form(name), []).append(len(name))
    clear = {
        name for name in set(plain[count:]) - {None, *known}
        if value_form(name) in spans and (
            min(spans[value_form(name)]) <= len(name)
            <= max(spans[value_form(name)]) + 1
        )
    }
    new = np.array([name in clear for name in plain], dtype=bool)
    new[:count] = False

    return new


def form_codes(
    values: Sequence[Any], count: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    値の形に番号を付け, 前からある件での数も返す関数

    Parameters
    ----------
    values: Sequence[Any]
        前からある件と足す件を続けて並べた, 書いてある値
    count: int
        前からある件の数

    Returns
    ----------
    found: tuple[np.ndarray, np.ndarray]
        件ごとの value_form の番号と, 番号ごとの, 前からある件の数
    """
    numbers, texts = pd.factorize(
        np.array([*values, None], dtype=object)[:-1], use_na_sentinel=False
    )
    codes, _ = pd.factorize(np.array([
        value_form(plain_value(text)) for text in texts
    ], dtype=object))
    forms = codes[numbers] if len(texts) else numbers
    sizes = np.bincount(forms[:count], minlength=len(texts) + 1)

    return forms, sizes


def strange_form(
    values: Sequence[Any], count: int, rows: np.ndarray
) -> Optional[tuple[int, int]]:
    """
    足す件の値のほとんどが, 前からある件に 1 度も無い形かを調べる関数

    Parameters
    ----------
    values: Sequence[Any]
        前からある件と足す件を続けて並べた, 書いてある値
    count: int
        前からある件の数
    rows: np.ndarray
        足す件のうち, 調べるものの位置

    Returns
    ----------
    pair: Optional[tuple[int, int]]
        前からある件で一番多い形と, 前に無い形の, 初めの件の位置. 無い形が半分
        までか, メモの文のように新しい形がよく出る列なら None
    """
    forms, sizes = form_codes(values, count)
    strange = rows[sizes[forms[rows]] == 0]

    # 前に 1 度だけの形の割合が, 新しい形の出る見込みになる
    rate = ((sizes == 1).sum() + 1) / (count + 1)
    if len(strange) <= max(1 / 2, rate) * len(rows) or (
        tail_chance(len(strange), len(rows), rate) >= CHANCE
    ):
        return None
    pair = int((forms[:count] == sizes.argmax()).argmax()), int(strange[0])

    return pair


def strange_columns(
    table: pd.DataFrame, count: int, rows: np.ndarray
) -> list[str]:
    """
    2 つ以上の列の形が前からある行に 1 度も無い行が, 偶然よりはっきり多いとき
    に, その列を返す関数

    書き方の変わった列が 1 つだけなら, 残りの列から書き直された行を見つけられる
    が, 2 つ以上なら見つけられないことがある

    Parameters
    ----------
    table: pd.DataFrame
        前からある行と足す行を続けて並べた, 書いてある値
    count: int
        前からある行の数
    rows: np.ndarray
        足す行のうち, 調べるものの位置

    Returns
    ----------
    names: list[str]
        その行の半分以上で形の変わった列の名前 (多くなければ空)
    """
    lone = np.zeros(count, dtype=np.int64)
    strange = np.zeros((len(rows), len(table.columns)), dtype=bool)
    for place, name in enumerate(table.columns):
        forms, sizes = form_codes(table[name], count)
        lone += sizes[forms[:count]] == 1
        strange[:, place] = sizes[forms[rows]] == 0

    # 前からある行にも, 珍しい形の値がまとまって入っていることがある
    found = strange.sum(axis=1) > 1
    rate = ((lone > 1).sum() + 1) / (count + 1)
    if not beyond_chance(int(found.sum()), len(rows), rate, TIMES[0]):
        return []
    often = strange[found].mean(axis=0)
    names = [name for name, share in zip(table.columns, often)
             if share >= min(1 / 2, np.sort(often)[-2])]

    return names


def value_codes(column: pd.Series) -> np.ndarray:
    """
    列の値に, 書き方を軽くそろえると同じなら同じ番号を付ける関数

    Parameters
    ----------
    column: pd.Series
        書いてある値

    Returns
    ----------
    codes: np.ndarray
        行ごとの, 1 からの番号 (空の値は 0)
    """
    # そろえるのは遅いので, 値の種類ごとに 1 回だけ
    numbers, texts = pd.factorize(column, use_na_sentinel=False)
    plains = np.array([*map(plain_value, texts), None], dtype=object)[:-1]
    codes = (pd.factorize(plains)[0] + 1)[numbers]

    return codes


def value_marks(codes: np.ndarray) -> np.ndarray:
    """
    値の番号を, 列ごとに違う混ぜ方で 64 ビットの印にする関数

    Parameters
    ----------
    codes: np.ndarray
        (行の数, 列の数) の値の番号

    Returns
    ----------
    marks: np.ndarray
        同じ形の印. 列を選んで足すと, その列の値が全て同じ行だけが同じ数になる
    """
    salts = np.random.default_rng(0).integers(
        0, 2 ** 63, codes.shape[1], dtype=np.uint64
    )
    marks = codes.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) + salts
    marks = (marks ^ (marks >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    marks = (marks ^ (marks >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    marks = marks ^ (marks >> np.uint64(31))

    return marks


def mark_sums(marks: np.ndarray, columns: Sequence[int]) -> np.ndarray:
    """
    選んだ列の値が全て同じ行だけが, 同じになる数を返す関数

    Parameters
    ----------
    marks: np.ndarray
        value_marks の結果
    columns: Sequence[int]
        列の位置

    Returns
    ----------
    sums: np.ndarray
        行ごとの数
    """
    sums = np.zeros(len(marks), dtype=np.uint64)
    for column in columns:
        sums += marks[:, column]

    return sums


def index_columns(marks: np.ndarray, count: int) -> list[list[int]]:
    """
    似た行の候補を引く列の組を選ぶ関数

    どの列が書き直されていても, その列を含まない組から候補を引けるように, 値の
    種類の多い列から順に, 始まりの列を変えて組を作る

    Parameters
    ----------
    marks: np.ndarray
        前からある行の一部の, 値の印
    count: int
        前からある行の数

    Returns
    ----------
    chosen: list[list[int]]
        列の位置の組. どの組も, 値が同じ行が多くない列まで足したもの (全ての
        行を比べられるほど少なければ, 空の組だけ)
    """
    rows, width = marks.shape
    if count * width <= EFFORT:
        return [[]]

    def alike(columns: list[int]) -> float:
        # 値が同じ, ほかの行の数の平均
        sizes = np.unique(mark_sums(marks, columns), return_counts=True)[1]
        return (sizes * (sizes - 1.0)).sum() / max(rows - 1, 1) / rows * count

    order = sorted(range(width), key=lambda column: alike([column]))
    starts = [(start, step) for step in (1, 2) for start in range(width)]
    starts = starts[:MOST_INDEXES] if width <= MOST_INDEXES else [
        (start * width // MOST_INDEXES, 1) for start in range(MOST_INDEXES)
    ]
    most = EFFORT / width / len(starts)
    chosen: list[list[int]] = []
    for start, step in starts:
        columns: list[int] = []
        for place in range(start, start + width * step, step):
            column = order[place % width]
            if column in columns:
                continue
            columns.append(column)
            if alike(columns) <= most:
                break
        if sorted(columns) not in chosen:
            chosen.append(sorted(columns))

    return chosen


def distinct_rows(marks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    全く同じ行を 1 つにする関数

    Parameters
    ----------
    marks: np.ndarray
        value_marks の結果

    Returns
    ----------
    found: tuple[np.ndarray, np.ndarray]
        残す行の位置 (前から順) と, 元の行ごとの, 残した行での番号
    """
    _, first, back = np.unique(
        mark_sums(marks, range(marks.shape[1])),
        return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    found = first[order], np.argsort(order)[back]

    return found


def same_counts(
    known: np.ndarray, marks: np.ndarray, columns: Sequence[int]
) -> tuple[np.ndarray, float]:
    """
    選んだ列の値が全て同じ, 前からある行を数える関数

    Parameters
    ----------
    known: np.ndarray
        前からある行の value_marks の結果 (全く同じ行は 1 つにしたもの)
    marks: np.ndarray
        足す行の value_marks の結果
    columns: Sequence[int]
        列の位置

    Returns
    ----------
    found: tuple[np.ndarray, float]
        足す行ごとの, 同じ行の数と, 新しい行が偶然どれかと同じになる見込み (前か
        らある行のうち, 別の行と同じものの割合. 1 行を足して 0 にしない)
    """
    values, sizes = np.unique(mark_sums(known, columns), return_counts=True)
    wanted = mark_sums(marks, columns)
    place = np.minimum(np.searchsorted(values, wanted), len(values) - 1)
    counts = np.where(values[place] == wanted, sizes[place], 0)
    rate = float((sizes[sizes > 1].sum() + 1) / (len(known) + 1))

    return counts, rate


def known_rows(codes: np.ndarray) -> KnownRows:
    """
    前からある行を, 似た行を探せるようにする関数

    Parameters
    ----------
    codes: np.ndarray
        行ごと列ごとの値の番号

    Returns
    ----------
    known: KnownRows
        全く同じ行を 1 つにした行
    """
    marks = value_marks(codes)
    first, _ = distinct_rows(marks)
    codes, marks = codes[first], marks[first]
    indexes = []
    for columns in index_columns(marks[sampled(len(codes))], len(codes)):
        sums = mark_sums(marks, columns)
        order = np.argsort(sums, kind="stable")
        indexes.append((columns, order, sums[order]))
    known = KnownRows(codes, marks, [
        np.bincount(column) for column in codes.T
    ], indexes)

    return known


def sampled(count: int) -> np.ndarray:
    """
    前からある行の一部を選ぶ関数

    Parameters
    ----------
    count: int
        前からある行の数

    Returns
    ----------
    places: np.ndarray
        選んだ行の位置 (いつも同じ選び方)
    """
    if count <= SAMPLE:
        return np.arange(count)
    places = np.sort(np.random.default_rng(0).choice(
        count, SAMPLE, replace=False
    ))

    return places


def value_points(
    known: KnownRows, codes: np.ndarray, own: int
) -> np.ndarray:
    """
    値ごとの, 偶然同じになりにくさの点を返す関数

    Parameters
    ----------
    known: KnownRows
        前からある行
    codes: np.ndarray
        行ごと列ごとの値の番号
    own: int
        その行が前からある行の 1 つなら 1 (自分は数えない)

    Returns
    ----------
    points: np.ndarray
        codes と同じ形の点 (同じ値の行が前に無いか, 空の値なら 0)
    """
    points = np.zeros(codes.shape)
    for place, counts in enumerate(known.counts):
        column = codes[:, place]
        inside = column < len(counts)
        same = np.where(inside, counts[np.where(inside, column, 0)], 0) - own
        points[:, place] = np.where(
            (same > 0) & (column > 0),
            -np.log2((np.maximum(same, 0) + 1) / (len(known.codes) + 1)), 0
        )

    return points


def nearest_rows(
    known: KnownRows, codes: np.ndarray, points: np.ndarray,
    own: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    行ごとに, 同じ値の点の和が一番高い, 前からある行を探す関数

    Parameters
    ----------
    known: KnownRows
        前からある行
    codes: np.ndarray
        探す行の値の番号
    points: np.ndarray
        value_points の結果
    own: Optional[np.ndarray] = None
        行ごとの, 相手にしない前からある行の位置 (探す行が前からある行なら自分)

    Returns
    ----------
    nearest: tuple[np.ndarray, np.ndarray]
        一番高い点と, その行の位置 (同じ値の候補が無ければ 0 と -1)
    """
    best = np.zeros(len(codes))
    partner = np.full(len(codes), -1)
    marks = value_marks(codes)
    for columns, order, sums in known.indexes:
        wanted = mark_sums(marks, columns)
        start = np.searchsorted(sums, wanted, "left")
        sizes = np.searchsorted(sums, wanted, "right") - start
        if columns:
            # 同じ値の行が特に多い所では, 一部だけを比べる
            sizes = np.minimum(sizes, EFFORT // codes.shape[1])
        ends = np.cumsum(sizes)
        cuts = np.searchsorted(ends, np.arange(
            0, ends[-1] if len(ends) else 0, PAIRS
        ), "right")
        for low, high in zip(cuts, [*cuts[1:], len(codes)]):
            rows = np.arange(low, high)[sizes[low:high] > 0]
            if not len(rows):
                continue
            count = sizes[rows]
            first = np.cumsum(count) - count
            row = np.repeat(rows, count)
            other = order[np.arange(len(row)) + np.repeat(
                start[rows] - first, count
            )]
            total = np.zeros(len(row))
            for place in range(codes.shape[1]):
                total += np.where(
                    codes[row, place] == known.codes[other, place],
                    points[row, place], 0
                )
            if own is not None:
                total[other == own[row]] = 0
            top = np.maximum.reduceat(total, first)
            found = np.flatnonzero(total == np.repeat(top, count))
            found = found[np.unique(row[found], return_index=True)[1]]
            higher = top > best[rows]
            best[rows[higher]] = top[higher]
            partner[rows[higher]] = other[found[higher]]

    return best, partner


def tried_kinds(same: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """
    試す型 (前からある行と同じ列の組) を選ぶ関数

    Parameters
    ----------
    same: np.ndarray
        行ごと列ごとの, 一番似た行と同じか
    answers: np.ndarray
        列ごとの, 目的変数か

    Returns
    ----------
    kinds: np.ndarray
        (型の数, 列の数) の, 同じ列か (多い順. 目的変数のほかに同じ列の無い型
        は除く)
    """
    kinds, times = np.unique(same, axis=0, return_counts=True)
    some = kinds[:, ~answers].any(axis=1)
    order = np.argsort(-times[some], kind="stable")
    kinds = kinds[some][order[:MOST_KINDS]]

    return kinds


def tail_chance(count: int, total: int, rate: float) -> float:
    """
    割合 rate で起きることが, total 回のうち count 回以上起きる確率を返す関数

    Parameters
    ----------
    count: int
        起きた回数 (total * rate より多い)
    total: int
        試した回数
    rate: float
        1 回ごとの割合 (0 より大きく 1 より小さい)

    Returns
    ----------
    chance: float
        2 項分布の上側の確率
    """
    first = exp(
        lgamma(total + 1) - lgamma(count + 1) - lgamma(total - count + 1)
        + count * log(rate) + (total - count) * log1p(-rate)
    )
    times = np.arange(count, total)
    ratios = (total - times) / (times + 1) * rate / (1 - rate)
    chance = first * (1 + float(np.cumprod(ratios).sum()))

    return chance


def beyond_chance(
    count: int, total: int, rate: float, times: int, tests: int = 1,
    least: int = 2
) -> bool:
    """
    割合 rate で起きることが, 偶然よりはっきり多く起きたかを返す関数

    Parameters
    ----------
    count: int
        起きた回数
    total: int
        試した回数
    rate: float
        1 回ごとの割合
    times: int
        偶然の何倍からを多いとするか
    tests: int = 1
        ほかにも試したことの数 (多いほど厳しくする)
    least: int = 2
        一番少ない回数. 起きたことを見てから数えることを決めたなら, 1 回だけで
        は偶然と分けられないので 2, 前もって決まっているなら 1

    Returns
    ----------
    beyond: bool
        はっきり多いか
    """
    beyond = count >= least and count >= times * total * rate and (
        tail_chance(count, total, rate) * tests < CHANCE
    )

    return beyond


def repeated_kinds(
    known: KnownRows, codes: np.ndarray, same: np.ndarray,
    answers: np.ndarray
) -> np.ndarray:
    """
    同じ列だけが違う行が, 偶然よりはっきり多いときに, その行を返す関数

    Parameters
    ----------
    known: KnownRows
        前からある行
    codes: np.ndarray
        足す行の値の番号
    same: np.ndarray
        行ごと列ごとの, 一番似た行と同じか
    answers: np.ndarray
        列ごとの, 目的変数か

    Returns
    ----------
    found: np.ndarray
        行ごとの真偽値
    """
    marks, tests = value_marks(codes), []
    for kind in tried_kinds(same, answers):
        columns = np.flatnonzero(kind)
        counts, rate = same_counts(known.marks, marks, columns)
        hit = (counts > 0) & (codes[:, kind & ~answers] > 0).any(axis=1)
        tests.append((rate, len(columns), tuple(kind), hit))

    # 偶然には起きにくい型から順に見て, 説明の付いた行は後の型で数えない
    found = np.zeros(len(codes), dtype=bool)
    for rate, _, kind, hit in sorted(tests, key=lambda test: (
        test[0], -test[1], test[2]
    )):
        rest = hit & ~found
        count, left = int(rest.sum()), int((~found).sum())
        others = int((~np.array(kind) & ~answers).sum())
        times = TIMES[0] if others < 2 else TIMES[1]
        if beyond_chance(count, left, rate, times, len(tests)):
            found |= rest

    return found


def rewritten_rows(
    known: np.ndarray, fresh: np.ndarray, answers: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    前からある行と, 偶然では起きないほど多くの列が同じ行を返す関数

    Parameters
    ----------
    known: np.ndarray
        前からある行の, 列ごとの value_codes の番号
    fresh: np.ndarray
        足す行の, 同じ番号 (前からある行と全ての列が同じ行は除く)
    answers: np.ndarray
        列ごとの, 目的変数か

    Returns
    ----------
    found: tuple[np.ndarray, float]
        行ごとの真偽値と, clear_share の割合
    """
    if not len(known) or answers.all():
        return np.zeros(len(fresh), dtype=bool), 0.0
    rows = known_rows(known)

    # 足す行も, 前からある行と同じく, 全く同じ行を 1 つにして数える
    first, back = distinct_rows(value_marks(fresh))
    fresh = fresh[first]

    # 点が, 前からある行どうしのほとんどより高い行. 目的変数も点に数える (数え
    # ないと, 値の種類の少ない表で, 1 つの列を書き直された行を見落としやすい)
    own = sampled(len(rows.codes))
    points = value_points(rows, rows.codes[own], 1)
    usual, _ = nearest_rows(rows, rows.codes[own], points, own)
    line = np.quantile(usual, USUAL, method="higher") + 1e-9
    best, partner = nearest_rows(rows, fresh, value_points(rows, fresh, 0))
    same = (fresh == rows.codes[partner]) & (partner >= 0)[:, None]
    found = best > line

    # 店番号と住所のように組で決まる列は, まれな値だと点の和が高くなりすぎる.
    # 同じだった列の値が全て同じ行が, 前からある行にほかにもあれば, 新しい行に
    # もあってよい. 正解か空の値だけが同じ行も, ここで除く
    points = value_points(rows, fresh[found], 0) * (same[found] & ~answers)
    second, _ = nearest_rows(rows, fresh[found], points, partner[found])
    found[found] = second < points.sum(axis=1) - 1e-9
    if len(fresh):
        found |= repeated_kinds(rows, fresh, same, answers)

    share = clear_share(rows, answers, line, len(fresh))

    return found[back], share


def clear_share(
    known: KnownRows, answers: np.ndarray, line: float, count: int
) -> float:
    """
    1 つの列だけを書き直された行を見分けられる割合を, 前からある行で数える関数

    Parameters
    ----------
    known: KnownRows
        前からある行
    answers: np.ndarray
        列ごとの, 目的変数か
    line: float
        点の線
    count: int
        足す行の数

    Returns
    ----------
    share: float
        書き直された行が 1 行だけでも点で見分けられる割合か, SOME 行あれば型で見
        分けられる割合の, 高い方 (見分けにくい列での割合. 0 から 1)
    """
    own = sampled(len(known.codes))
    full = value_points(known, known.codes[own], 0)
    shares = []
    for place in np.flatnonzero(~answers):
        others = np.flatnonzero(~answers & (np.arange(len(answers)) != place))
        _, rate = same_counts(known.marks, known.marks[own], others)
        points = full.sum(axis=1) - full[:, place]
        share = float((points > line).mean())
        if beyond_chance(SOME, max(count, SOME), rate, TIMES[0], MOST_KINDS):
            share = max(share, 1 - rate)
        shares.append(share)
    share = min(shares)

    return share


def renewed_rows(
    known: np.ndarray, fresh: np.ndarray, keys: np.ndarray
) -> tuple[np.ndarray, float]:
    """
    番号のほかの列が全て前からある行と同じ行が, 偶然よりはっきり多いときに, その
    行を返す関数

    番号が新しくても, 番号を振り直したか, 氏名の書き方を変えただけの同じ行かもし
    れない

    Parameters
    ----------
    known: np.ndarray
        前からある行の, 列ごとの value_codes の番号 (目的変数は除く)
    fresh: np.ndarray
        番号が前に無い足す行の, 同じ番号
    keys: np.ndarray
        列ごとの, 同じ人や物を表す番号の列か

    Returns
    ----------
    found: tuple[np.ndarray, float]
        行ごとの真偽値と, 番号を振り直された行を見分けられる割合 (前からある行の
        うち, 番号のほかの列が別の行と違うものの割合)
    """
    old, new = value_marks(known), value_marks(fresh)
    old = old[distinct_rows(old)[0]]
    first, back = distinct_rows(new)
    counts, rate = same_counts(old, new[first], np.flatnonzero(~keys))
    found = (counts > 0) & (fresh[first][:, ~keys] > 0).any(axis=1)
    if not beyond_chance(int(found.sum()), len(first), rate, TIMES[0],
                         least=1):
        found[:] = False
    share = 1 - rate

    return found[back], share


def doubtful_rows(
    known: np.ndarray, fresh: np.ndarray, answers: np.ndarray
) -> np.ndarray:
    """
    番号が新しいのに, ほかの列が前からある行と似すぎている行が, 新しい行で普通に
    起きるよりはっきり多いときに, その行を返す関数

    番号を振り直し, ほかの列も書き直した行かもしれない. 同じ客の新しい注文でも似
    るので, 番号を信じて足す行のうち, 使う人に確かめてもらうものを選ぶ. ほかの列
    が全て同じ行は, renewed_rows で見る

    Parameters
    ----------
    known: np.ndarray
        前からある行の, 番号のほかの列ごとの value_codes の番号
    fresh: np.ndarray
        番号が前に無い足す行の, 同じ番号
    answers: np.ndarray
        列ごとの, 目的変数か

    Returns
    ----------
    found: np.ndarray
        行ごとの真偽値
    """
    counts, _ = same_counts(value_marks(known), value_marks(fresh),
                            np.flatnonzero(~answers))
    rest, found = counts == 0, np.zeros(len(fresh), dtype=bool)
    found[rest], _ = rewritten_rows(known, fresh[rest], answers)
    if not beyond_chance(int(found.sum()), int(rest.sum()), 1 - USUAL,
                         TIMES[0]):
        found[:] = False

    return found


def crowded_value(
    known: np.ndarray, fresh: np.ndarray, found: np.ndarray
) -> Optional[tuple[int, np.ndarray]]:
    """
    前からある行ではまれな値の行が急に増え, 似すぎているとして外した行がその値に
    偏っているときに, その値を返す関数

    Parameters
    ----------
    known: np.ndarray
        前からある行の, 列ごとの value_codes の番号
    fresh: np.ndarray
        足す行の, 同じ番号
    found: np.ndarray
        足す行ごとの, 外したか

    Returns
    ----------
    crowd: Optional[tuple[int, np.ndarray]]
        列の位置と, その値の行の真偽値 (外した行が一番多いもの. 無ければ None)
    """
    best, crowd = 0, None
    for column in range(known.shape[1]):
        size = max(known[:, column].max(), fresh[:, column].max(initial=0)) + 1
        old, new, lost = (
            np.bincount(codes, minlength=size) for codes in (
                known[:, column], fresh[:, column], fresh[found, column]
            )
        )
        # 前に無い値と空の値は除き, 多く外れた値から順に見る
        lost[(old == 0) | (np.arange(size) == 0)] = 0
        for value in np.argsort(-lost, kind="stable")[:MOST_KINDS]:
            count, gone = int(new[value]), int(lost[value])
            rate = (old[value] + 1) / (len(known) + 1)
            if gone > best and beyond_chance(
                count, len(fresh), rate, TIMES[0], size
            ) and beyond_chance(gone, count, 1 - USUAL, TIMES[0], size):
                best, crowd = gone, (column, fresh[:, column] == value)

    return crowd
