"""
評価のデータの型を学習のときの型に合わせて, 学習に使った件と照らす

元の行の指紋は値の型で変わる. 同じ行でも, 日付が文字か日時の型か, 001 が
文字か数か, 桁の多い小数を CSV から読んだかで一致しなくなる. 学習のときの
列の型は記録に無いので, 読み込みの記録から分かる型か, ありうる型の全てに
変えて照らし, それでも確かめられない場合を見分ける
"""
import io
import itertools
import re
import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
from ml_eda import LEARNED_SPLITS, Data, row_digests

from ml_inference.bundle import Bundle
from ml_inference.evaluation import exact_numbers, is_dated, kept_zeros
from ml_inference.learned import read_learned, read_learned_columns
from ml_inference.predict import PREPROCESSED, TABLE_KINDS
from ml_inference.truth import INPUT_MARK, is_blank
from ml_inference.written import is_number, read_times, through_loader

# 日時を文字で持つ形式
TEXT_LOADERS = ("csv", "json")

# 型の組み合わせを必ず試す数と, それを超えて試すときの, 組み合わせの数と行の
# 数の積の上限 (10 秒ほど). 行が少なくても, 組み合わせの数は MIN_ROWS 行の
# ときまで
MAX_FORMS = 32
MAX_DIGESTS = 10_000_000
MIN_ROWS = 10_000

# 日付のある文字 (時刻だけの文字は, 読んだ日の日付が付くので照らせない)
DATE_PART = re.compile(r"\d\s*[-/年]\s*\d")


def trained_as_time(source: dict, name: str) -> Optional[bool]:
    """
    日時として読める列が, 学習のときに日時の型だったかを返す関数

    Parameters
    ----------
    source: dict
        学習のデータの読み込みの記録 (dataset.yaml の source)
    name: str
        列の名前

    Returns
    ----------
    timed: Optional[bool]
        日時の型なら True, 文字なら False (記録から決まらなければ None)
    """
    # 設定なしの読み込みは日時として読める列を全て日時にし, 時刻の列を
    # 選んだ読み込みはその列だけ, 表として読む設定は 1 つも変えない
    options = source.get("options") or {}
    chosen = options.get("time_column")
    if "loader" not in source:
        return None
    if name == chosen or (
        chosen is None and options.get("kind") != "table"
    ):
        return True
    timed = False if source["loader"] in TEXT_LOADERS else None

    return timed


def csv_values(column: pd.Series, **options: Any) -> pd.Series:
    """
    列を CSV に書いて読み直す関数

    Parameters
    ----------
    column: pd.Series
        列
    **options: Any
        pandas の読み込みの引数

    Returns
    ----------
    values: pd.Series
        読み直した列 (空の値は欠損)
    """
    text = column.rename("value").to_csv(index=False, na_rep="nan")
    with warnings.catch_warnings():
        # 小数の読み方の指定は, pandas 3.1 から非推奨
        warnings.simplefilter("ignore")
        values = pd.read_csv(io.StringIO(text), **options)["value"]

    return values


def day_numbers(times: pd.Series) -> Optional[pd.Series]:
    """
    日付だけの日時を, 20250101 の形の数にする関数

    Parameters
    ----------
    times: pd.Series
        日時の列

    Returns
    ----------
    numbers: Optional[pd.Series]
        数の列 (空の値は NaN. 時刻や時差のある列と, 空の列は None)
    """
    known = times.dropna()
    if known.empty or known.dt.tz is not None or not (
        known == known.dt.normalize()
    ).all():
        return None
    numbers = times.dt.year * 10000 + times.dt.month * 100 + times.dt.day

    return numbers


def numbered_days(column: pd.Series) -> Optional[pd.Series]:
    """
    20250101 の形の数を日時にする関数

    Parameters
    ----------
    column: pd.Series
        数の列

    Returns
    ----------
    times: Optional[pd.Series]
        日時の列 (空の値は欠損. 日付として読めない数があれば None)
    """
    known = column.dropna()
    if known.empty or not known.between(10000101, 99991231).all() or not (
        known == np.floor(known)
    ).all():
        return None
    days = pd.to_datetime(
        known.astype(np.int64).astype(str), format="%Y%m%d", errors="coerce"
    )
    if days.isna().any():
        return None
    times = days.reindex(column.index)

    return times


def shortest(column: pd.Series) -> pd.Series:
    """
    float32 の値を, 同じ float32 になる最も短い小数にする関数

    Parameters
    ----------
    column: pd.Series
        float32 か float16 の列

    Returns
    ----------
    values: pd.Series
        float64 の列 (0.1 を float32 にした 0.10000000149 は 0.1 に戻る)
    """
    values = pd.Series(
        [float(str(value)) for value in column.to_numpy()],
        index=column.index, dtype=np.float64
    )

    return values


def is_narrow(column: pd.Series) -> bool:
    """
    float64 より桁の少ない小数の型の列かを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    narrow: bool
        float32 か float16 か
    """
    narrow = isinstance(column.dtype, np.dtype) and (
        column.dtype.kind == "f" and column.dtype.itemsize < 8
    )

    return narrow


def narrow_features(bundle: Bundle) -> list[str]:
    """
    学習のときに float32 だった列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    names: list[str]
        前処理の後も float32 の入力の列 (前処理で落とした列は, 記録に型が
        無いので分からない)
    """
    names = [str(item["name"]) for item in bundle.dataset.info["features"]
             if str(item.get("dtype")) == "float32"]

    return names


def date_forms(
    column: pd.Series, timed: Optional[bool], same: bool, numbered: bool
) -> tuple[list[pd.Series], Optional[str]]:
    """
    日時として読める列を, 学習のときにありえた型に変える関数

    Parameters
    ----------
    column: pd.Series
        日時の型か, 日時として読める文字の列
    timed: Optional[bool]
        trained_as_time の結果
    same: bool
        学習のデータと同じ形式のファイルか
    numbered: bool
        学習のときに 20250101 の形の数だった場合も試すか

    Returns
    ----------
    found: tuple[list[pd.Series], Optional[str]]
        column_forms と同じ
    """
    native = pd.api.types.is_datetime64_any_dtype(column)
    times = read_times(column)
    days = day_numbers(times) if numbered else None
    more = [] if days is None else [days]
    if timed:
        dated = native or any(
            DATE_PART.search(value) for value in column.dropna().astype(str)
        )
        return [times, *more], None if dated else "writing"
    if not native:
        words = [column] if timed is False else [column, times]
        return [*words, *more], None

    # 学習のときの文字の書き方は分からないので, CSV に書くときの形
    written = csv_values(column, dtype=str)
    if timed is False:
        return [written, *more], "writing"

    return [column, written, *more], None if same else "writing"


def dated_forms(
    column: pd.Series, timed: Optional[bool]
) -> list[pd.Series]:
    """
    20250101 の形の数の列を, 学習のときにありえた日付の型に変える関数

    Parameters
    ----------
    column: pd.Series
        数の列
    timed: Optional[bool]
        日付なら日時の型だったか (trained_as_time の結果)

    Returns
    ----------
    forms: list[pd.Series]
        日時の列と, 2025-01-01 の文字の列のうちありえたもの (日付として
        読めない数があれば空の並び)
    """
    days = numbered_days(column)
    if days is None:
        return []
    forms = [] if timed is False else [days]
    if not timed:
        forms.append(csv_values(days, dtype=str))

    return forms


def column_forms(
    column: pd.Series, text: Optional[pd.Series], bundle: Bundle, same: bool
) -> tuple[list[pd.Series], Optional[str]]:
    """
    列の値を, 学習のときにありえた型に変える関数

    Parameters
    ----------
    column: pd.Series
        予測したデータの列
    text: Optional[pd.Series]
        CSV に書かれている文字 (分からなければ None)
    bundle: Bundle
        推論パッケージ
    same: bool
        学習のデータと同じ形式のファイルか

    Returns
    ----------
    found: tuple[list[pd.Series], Optional[str]]
        ありえた型の列と, 型を戻せたとは言い切れない理由 (writing は日時を
        文字にした書き方, zeros は落ちた先頭の 0, digits は float32 にして
        落ちた桁. 言い切れるなら None)
    """
    # 同じ CSV どうしなら, 日付の書き方は学習のときと同じとみなす
    name = str(column.name)
    source = bundle.dataset.info.get("source") or {}
    alike = same and text is not None
    if is_dated(column):
        chosen = name == (source.get("options") or {}).get("time_column")
        found = date_forms(column, trained_as_time(source, name), same,
                           not alike and not chosen)
        return found

    if is_number(column):
        kept = kept_zeros(column, text)
        if kept is not column:
            return [column, kept], None

        # 数になった番号の先頭に 0 があったかは分からない (CSV で学習した
        # 列と, 数のまま学習に使った列は数)
        values = column.dropna().to_numpy(dtype=np.float64)
        lost = (
            source.get("loader") != "csv" and not same and text is None
            and name not in number_features(bundle)
            and bool((values == np.floor(values)).all())
        )
        reason = "zeros" if lost else None
        if is_narrow(column) and name not in narrow_features(bundle):
            exact = shortest(column).equals(column.astype(np.float64))
            reason = reason if exact else "digits"

        dates = [] if alike or name in number_features(bundle) else (
            dated_forms(column, trained_as_time(source, name))
        )
        return [column, *dates], reason

    # 数に見える文字は, 学習のときに数として読まれていることがある
    if pd.api.types.is_object_dtype(column) or (
        pd.api.types.is_string_dtype(column)
    ):
        numbers = pd.to_numeric(column.astype(object), errors="coerce")
        if numbers.notna().any() and numbers.notna().equals(column.notna()):
            dates = dated_forms(numbers, trained_as_time(source, name))
            return [column, numbers, *dates], None

    return [column], None


def number_features(bundle: Bundle) -> list[str]:
    """
    学習のときに数のまま使った列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    names: list[str]
        型を変える手順のかかっていない, 数の列
    """
    changed = {
        name for spec in bundle.dataset.recipe.get("steps", [])
        if spec["op"] in ("cast", "label_encode")
        for name in (spec.get("state") or {}).get("columns") or []
    }
    names = [
        str(item["name"]) for item in bundle.dataset.info["features"]
        if str(item.get("dtype")).startswith(("int", "float"))
        and item["name"] not in changed
    ]

    return names


def number_readings(
    frame: pd.DataFrame, texts: pd.DataFrame, from_csv: bool,
    narrow: list[str]
) -> tuple[list[dict], bool]:
    """
    小数の列を, 学習のときにありえた読み方で読み直す関数

    pandas 3.0 までの CSV の読み込みは, 桁の多い小数の最後の桁がずれる

    Parameters
    ----------
    frame: pd.DataFrame
        予測したデータの, 指紋で比べる列
    texts: pd.DataFrame
        CSV に書かれている文字 (無い列もある)
    from_csv: bool
        学習のデータが CSV か
    narrow: list[str]
        学習のときに float32 だった列

    Returns
    ----------
    found: tuple[list[dict], bool]
        列の名前から読み直した列への辞書の並び (正確な値と, 学習のデータが
        CSV なら最後の桁のずれた値. 評価の側だけが float32 の列があれば,
        短い小数に戻した値も) と, ずれた値を作れたか
    """
    names = [name for name in frame.columns
             if pd.api.types.is_float_dtype(frame[name])]
    exact = {name: exact_numbers(frame[name], texts.get(name))
             for name in names}
    exact.update({
        name: exact[name].astype(np.float32).astype(np.float64)
        for name in names if name in narrow
    })
    short = {name: shortest(frame[name]) for name in names
             if is_narrow(frame[name]) and name not in narrow}
    if not from_csv:
        return [exact, {**exact, **short}] if short else [exact], True
    exact.update(short)
    if not names:
        return [exact], True
    try:
        near = {name: csv_values(column, float_precision="high").set_axis(
            column.index
        ) for name, column in exact.items()}
    except TypeError:
        # 読み方を選べない pandas では, 桁の多い値があれば確かめられない
        plain = all(
            float(f"{value:.15g}") == value
            for column in exact.values() for value in column.dropna()
        )
        return [exact], plain
    same = all(exact[name].equals(near[name].astype(exact[name].dtype))
               for name in names)
    found = [exact] if same else [exact, near]

    return found, True


def distinct_forms(forms: list[pd.Series]) -> list[pd.Series]:
    """
    指紋にすると同じになる型を除く関数

    文字の 10001 と数の 10001 は同じ指紋になるので, 両方を試すと組み合わせ
    だけが増える

    Parameters
    ----------
    forms: list[pd.Series]
        1 つの列の, ありえた型の列

    Returns
    ----------
    distinct: list[pd.Series]
        指紋の違うもの (先のものを残す)
    """
    distinct, seen = [], []
    for form in forms:
        digests = row_digests(pd.DataFrame({"value": form}), ["value"])
        if digests not in seen:
            seen.append(digests)
            distinct.append(form)

    return distinct


def form_choices(
    readings: list[dict], forms: dict[str, list[pd.Series]],
    dated: list[str], limit: int
) -> tuple[list[tuple], bool]:
    """
    試す型の組み合わせを返す関数

    日付の列が多いと組み合わせが増えすぎるので, 2025-01-01 の列と 20250101
    の数の列が混ざった表, 日時の型の列と文字の列が混ざった表の順に, 起こり
    にくいものから試すのをやめる

    Parameters
    ----------
    readings: list[dict]
        小数の読み方 (number_readings の結果)
    forms: dict[str, list[pd.Series]]
        列の名前から, ありえた型の列
    dated: list[str]
        日付の列の名前
    limit: int
        試す数の上限

    Returns
    ----------
    found: tuple[list[tuple], bool]
        小数の読み方と列ごとの型の組と, 試さない組み合わせに, 日時の型と
        文字の混ざった表が無いか
    """
    def listed(chosen: dict[str, list[pd.Series]]) -> list[tuple]:
        # (上限を超えたことが分かる数まで)
        return list(itertools.islice(
            itertools.product(readings, *chosen.values()), limit + 1
        ))

    choices = listed(forms)
    if len(choices) <= limit:
        return choices, True

    # 数にするなら, 日付の列は全て数にする
    words = {name: [form for form in forms[name] if not is_number(form)]
             for name in dated}
    numbers = {name: [form for form in forms[name] if is_number(form)]
               or words[name] for name in dated}
    choices = [*listed({**forms, **words}), *listed({**forms, **numbers})]
    if len(choices) <= limit:
        return choices, True

    # 日付の列は全て同じ型
    choices = []
    for picked in (words, numbers):
        for order in range(max(map(len, picked.values()))):
            choices += listed({**forms, **{
                name: [found[min(order, len(found) - 1)]]
                for name, found in picked.items()
            }})

    return choices[:limit], False


def learned_marks(
    bundle: Bundle, data: Data, table: pd.DataFrame, texts: pd.DataFrame,
    same: bool
) -> tuple[np.ndarray, bool, set[bytes]]:
    """
    予測の表の行ごとに, 学習に使った件かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        予測したデータ
    table: pd.DataFrame
        predict の表
    texts: pd.DataFrame
        予測したデータの行ごとの, CSV に書かれている文字 (CSV でなければ空)
    same: bool
        学習のデータと同じ形式のファイルか

    Returns
    ----------
    found: tuple[np.ndarray, bool, set[bytes]]
        行ごとの真偽値, 照らし合わせられたか (偽でも, 学習に使ったと
        分かった行は真にする), 表の行の指紋の記録のうち, データに見つから
        ない指紋 (学習に使った行の一部だけを渡せば, 正しいデータでも空に
        ならない. 行の指紋で比べない場合は空)
    """
    # 書き出した分割は名前で分かる (前処理の後の値なので, 元の行の指紋と
    # は比べられない)
    if data.source.get(PREPROCESSED) is True:
        marks = np.full(
            len(table), data.source.get("split") in LEARNED_SPLITS
        )
        return marks, True, set()

    # 渡したデータに元からある learned の列は, 照らし合わせの結果ではない
    if "learned" not in table.columns or (
        "learned" in data.frame.columns
        and f"learned{INPUT_MARK}" not in table.columns
    ):
        return np.zeros(len(table), dtype=bool), False, set()
    marks = np.array(
        [not is_blank(value) for value in table["learned"]], dtype=bool
    )
    columns = read_learned_columns(bundle.dataset.path)
    if columns is None or data.kind not in TABLE_KINDS:
        return marks, True, set()

    # 学習に使ったファイルそのものなら, 読んだままの値で記録が全て見つかる
    learned = set().union(*read_learned(bundle.dataset.path).values())
    digests = row_digests(data.frame, columns)
    if learned and learned <= set(digests):
        marks |= np.array([one in learned for one in digests], dtype=bool)
        return marks, True, set()

    # 桁区切りの数などは, どの形式で学習しても数として読まれている
    frame = data.frame[columns].reset_index(drop=True)
    words = [name for name in columns if not is_number(frame[name])
             and not pd.api.types.is_bool_dtype(frame[name])
             and not is_dated(frame[name])]
    if words:
        read = through_loader(frame[words], {"kind": "table"}).frame
        frame = frame.assign(**{name: read[name] for name in words
                                if is_number(read[name])})

    # 列ごとにありえた型と, 小数の読み方の, 全ての組み合わせで照らす. 日付
    # の列は同じ値が多いので, 値ごとに 1 回だけ文字に直る型にする
    forms, doubts = {}, {}
    for name in columns:
        found, doubts[name] = column_forms(
            frame[name], texts.get(name), bundle, same
        )
        forms[name] = distinct_forms([
            form.astype("category") if len(form) and is_dated(form)
            and form.notna().all() else form for form in found
        ])
    source = bundle.dataset.info.get("source") or {}
    readings, readable = number_readings(
        frame, texts, source.get("loader") == "csv", narrow_features(bundle)
    )
    choices, whole = form_choices(
        readings, forms, [name for name in columns if is_dated(frame[name])],
        max(MAX_FORMS, MAX_DIGESTS // max(len(frame), MIN_ROWS))
    )
    missing = set(learned)
    for reading, *picked in choices:
        tried = pd.DataFrame(dict(zip(columns, picked))).assign(**{
            name: column for name, column in reading.items()
            if pd.api.types.is_float_dtype(picked[columns.index(name)])
        })
        digests = row_digests(tried, columns)
        marks |= np.array([one in learned for one in digests], dtype=bool)
        missing.difference_update(digests)

    # 文字の書き方は, その列に値のある行が 1 つでも合えば正しい. 落ちた 0
    # と桁は, 落ちていない行だけが合うことがあるので, 全ての行が合う場合だけ
    sure = readable and whole and all(
        reason is None or marks.all() or (
            reason == "writing"
            and bool((marks & frame[name].notna().to_numpy()).any())
        )
        for name, reason in doubts.items()
    )

    return marks, sure, missing
