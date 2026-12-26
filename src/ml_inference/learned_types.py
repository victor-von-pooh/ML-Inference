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
from ml_eda import LEARNED_SPLITS, Data

from ml_inference.bundle import Bundle
from ml_inference.evaluation import (
    exact_numbers, is_dated, is_number, kept_zeros, read_times,
    through_loader
)
from ml_inference.learned import (
    learned_rows, read_learned, read_learned_columns
)
from ml_inference.predict import PREPROCESSED, TABLE_KINDS
from ml_inference.truth import INPUT_MARK, is_blank

# 日時を文字で持つ形式
TEXT_LOADERS = ("csv", "json")

# 型の組み合わせを試す数の上限 (超えたら, 照らせていないとする)
MAX_FORMS = 32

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
        文字にした書き方, zeros は落ちた先頭の 0. 言い切れるなら None)
    """
    name = str(column.name)
    source = bundle.dataset.info.get("source") or {}
    if is_dated(column):
        timed = trained_as_time(source, name)
        native = pd.api.types.is_datetime64_any_dtype(column)
        if timed:
            dated = native or any(
                DATE_PART.search(value) for value in column.dropna()
                .astype(str)
            )
            return [read_times(column)], None if dated else "writing"
        if not native:
            forms = [column] if timed is False else [
                column, read_times(column)
            ]
            return forms, None

        # 学習のときの文字の書き方は分からないので, CSV に書くときの形
        written = csv_values(column, dtype=str)
        if timed is False:
            return [written], "writing"
        return [column, written], None if same else "writing"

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
        return [column], "zeros" if lost else None

    # 数に見える文字は, 学習のときに数として読まれていることがある
    if pd.api.types.is_object_dtype(column) or (
        pd.api.types.is_string_dtype(column)
    ):
        numbers = pd.to_numeric(column.astype(object), errors="coerce")
        if numbers.notna().any() and numbers.notna().equals(column.notna()):
            return [column, numbers], None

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
    frame: pd.DataFrame, texts: pd.DataFrame, from_csv: bool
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

    Returns
    ----------
    found: tuple[list[dict], bool]
        列の名前から読み直した列への辞書の並び (正確な値と, 学習のデータが
        CSV なら最後の桁のずれた値) と, ずれた値を作れたか
    """
    names = [name for name in frame.columns
             if pd.api.types.is_float_dtype(frame[name])]
    exact = {name: exact_numbers(frame[name], texts.get(name))
             for name in names}
    if not names or not from_csv:
        return [exact], True
    try:
        near = {name: csv_values(column, float_precision="high").set_axis(
            column.index
        ) for name, column in exact.items()}
    except TypeError:
        # 読み方を選べない pandas では, 桁の多い値があれば確かめられない
        short = all(
            float(f"{value:.15g}") == value
            for column in exact.values() for value in column.dropna()
        )
        return [exact], short
    same = all(exact[name].equals(near[name].astype(exact[name].dtype))
               for name in names)
    found = [exact] if same else [exact, near]

    return found, True


def learned_marks(
    bundle: Bundle, data: Data, table: pd.DataFrame, texts: pd.DataFrame,
    same: bool
) -> tuple[np.ndarray, bool]:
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
    found: tuple[np.ndarray, bool]
        行ごとの真偽値と, 照らし合わせられたか (偽でも, 学習に使ったと
        分かった行は真にする)
    """
    # 書き出した分割は名前で分かる (前処理の後の値なので, 元の行の指紋と
    # は比べられない)
    if data.source.get(PREPROCESSED) is True:
        marks = np.full(
            len(table), data.source.get("split") in LEARNED_SPLITS
        )
        return marks, True

    # 渡したデータに元からある learned の列は, 照らし合わせの結果ではない
    if "learned" not in table.columns or (
        "learned" in data.frame.columns
        and f"learned{INPUT_MARK}" not in table.columns
    ):
        return np.zeros(len(table), dtype=bool), False
    marks = np.array(
        [not is_blank(value) for value in table["learned"]], dtype=bool
    )
    columns = read_learned_columns(bundle.dataset.path)
    if columns is None or data.kind not in TABLE_KINDS:
        return marks, True

    # 桁区切りの数などは, どの形式で学習しても数として読まれている
    frame = data.frame[columns].reset_index(drop=True)
    words = [name for name in columns if not is_number(frame[name])
             and not pd.api.types.is_bool_dtype(frame[name])
             and not is_dated(frame[name])]
    if words:
        read = through_loader(frame[words], {"kind": "table"}).frame
        frame = frame.assign(**{name: read[name] for name in words
                                if is_number(read[name])})

    # 列ごとにありえた型と, 小数の読み方の, 全ての組み合わせで照らす
    forms, doubts = {}, {}
    for name in columns:
        forms[name], doubts[name] = column_forms(
            frame[name], texts.get(name), bundle, same
        )
    source = bundle.dataset.info.get("source") or {}
    readings, readable = number_readings(
        frame, texts, source.get("loader") == "csv"
    )
    choices = list(itertools.islice(
        itertools.product(readings, *forms.values()), MAX_FORMS + 1
    ))
    learned = read_learned(bundle.dataset.path)
    for reading, *picked in choices[:MAX_FORMS]:
        tried = pd.DataFrame(dict(zip(columns, picked))).assign(**{
            name: column for name, column in reading.items()
            if pd.api.types.is_float_dtype(picked[columns.index(name)])
        })
        marks |= np.array(
            [bool(name) for name in learned_rows(learned, tried, columns)],
            dtype=bool
        )

    # 文字の書き方は, その列に値のある行が 1 つでも合えば正しい. 落ちた 0
    # は, 0 の無い番号の行だけが合うことがあるので, 全ての行が合う場合だけ
    sure = readable and len(choices) <= MAX_FORMS and all(
        reason is None or marks.all() or (
            reason == "writing"
            and bool((marks & frame[name].notna().to_numpy()).any())
        )
        for name, reason in doubts.items()
    )

    return marks, sure
