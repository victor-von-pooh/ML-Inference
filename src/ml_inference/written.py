"""
CSV に書いてある文字と, 列の種類

CSV には列の型が書かれていないので, 「01」「02」のような番号の列は, 「本部」の
ような文字の行が 1 つでもあれば文字の列に, 無ければ数の列になる. 学習のときに
文字だった列が推論のときに数になると, 「01」が 1 になり, モデルは知らない値として
受け取る. 前処理が覚えた値から学習のときの種類を見分け, 書いてある文字で読む
"""
import re
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from ml_eda import Data, load_data

from ml_inference.bundle import Bundle

# 列ごとの値の並びを覚える前処理の手順 (値は文字にして覚えている)
CATEGORY_OPS = ("one_hot", "label_encode")

# 数の列の値を変える前処理の手順. この後に覚えた値からは, 元の列の種類が分から
# ない
VALUE_OPS = ("cast", "clip", "log", "standardize", "minmax")


def is_number(column: pd.Series) -> bool:
    """
    数の型の列か (真偽値は含まない) を返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    number: bool
        整数か小数の型か
    """
    number = pd.api.types.is_numeric_dtype(column) and not (
        pd.api.types.is_bool_dtype(column)
    )

    return number


def derived_specs(options: dict) -> list[dict]:
    """
    読み込みの設定のうち, 条件から列を作る設定を並びにして返す関数

    Parameters
    ----------
    options: dict
        読み込みの設定

    Returns
    ----------
    specs: list[dict]
        derive の列ごとの設定 (無ければ空)
    """
    derive = options.get("derive") or []
    specs = [spec for spec in (
        [derive] if isinstance(derive, dict) else derive
    ) if isinstance(spec, dict)]

    return specs


def derived_names(options: dict) -> list[str]:
    """
    読み込みの設定で作る列の名前を返す関数

    Parameters
    ----------
    options: dict
        読み込みの設定

    Returns
    ----------
    names: list[str]
        derive の列の名前
    """
    names = [str(spec.get("name")) for spec in derived_specs(options)]

    return names


def written_texts(path: Path, data: Data, options: dict) -> pd.DataFrame:
    """
    CSV に書かれている文字を, table_data と同じ行と列の名前で読む関数

    Parameters
    ----------
    path: Path
        表のファイル
    data: Data
        table_data で読んだデータ
    options: dict
        評価のデータの読み込みの設定

    Returns
    ----------
    texts: pd.DataFrame
        文字の表 (CSV でないか, 行の数か列の数が合わなければ空の表. 条件から
        作る列は無い)
    """
    # 読み込みが決めた区切り文字と文字コードで, 同じ行から読む
    sep = data.source.get("sep")
    if data.source.get("loader") != "csv" or sep is None:
        return pd.DataFrame()
    first, start = options.get("header_row"), options.get("data_start")
    shaped = any(options.get(name) is not None for name in (
        "header_row", "data_start", "columns", "names"
    ))
    try:
        if shaped:
            skipped = int(start) if start is not None else (
                0 if first is None else int(first) + 1
            )
            place = {"header": None, "skiprows": skipped}
        else:
            place = {"header": options.get("header", "infer")}
        texts = pd.read_csv(
            path, sep=r"\s+" if sep == " " else sep, dtype=str,
            encoding=data.source.get("encoding"),
            engine="python" if sep == " " else "c", **place
        )
        if shaped and options.get("columns") is not None:
            texts = texts.iloc[:, [int(at) for at in options["columns"]]]
    except (IndexError, TypeError, ValueError):
        return pd.DataFrame()

    # 条件から作る列は, ファイルの列の後ろに並ぶ
    count = len(data.frame.columns) - len(derived_names(options))
    if texts.shape != (len(data.frame), count):
        return pd.DataFrame()
    texts.columns = data.frame.columns[:count]

    return texts


def through_loader(frame: pd.DataFrame, options: dict) -> Data:
    """
    メモリーの表を, ML-EDA の読み込みに通す関数

    日時や桁区切りの数に変える関数は ML-EDA の公開の名前に無い. 決まりを
    写すとずれるので, 表を一時のファイルに書いて読み込みに変えてもらう

    Parameters
    ----------
    frame: pd.DataFrame
        表
    options: dict
        読み込みの設定

    Returns
    ----------
    data: Data
        読んだデータ (時系列は時刻の順に並ぶ)
    """
    # 型の混ざった列は parquet に書けないので文字にする
    plain = pd.DataFrame({
        name: column.astype(object).where(column.isna(), column.astype(str))
        if pd.api.types.is_object_dtype(column) else column
        for name, column in frame.items()
    })
    with tempfile.TemporaryDirectory() as work:
        place = Path(work) / "table.parquet"
        plain.to_parquet(place)
        data = load_data(place, loader="parquet", **options)

    return data


def read_times(column: pd.Series) -> pd.Series:
    """
    列の値を, ML-EDA の読み込みと同じ決まりで日時にする関数

    Parameters
    ----------
    column: pd.Series
        列 (行の名前は 0 からの位置)

    Returns
    ----------
    times: pd.Series
        日時 (行の並びは column と同じ. 日時として読めない値は欠損)
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return column

    # 読み込みは時刻の順に並べ替えるので, 元の位置も一緒に渡して戻す
    data = through_loader(
        pd.DataFrame({"time": column, "place": np.arange(len(column))}),
        {"time_column": "time"}
    )
    times = data.frame.sort_values("place")["time"].reset_index(drop=True)

    return times


def file_texts(path: Path, data: Data, options: dict) -> pd.DataFrame:
    """
    CSV に書かれている文字を, 推論パッケージの読み込みで読んだ行の順に返す関数

    Parameters
    ----------
    path: Path
        表のファイル
    data: Data
        読んだデータ (時系列は時刻の順に並べ替わっている)
    options: dict
        読み込みの設定

    Returns
    ----------
    texts: pd.DataFrame
        文字の表 (CSV でないか, 行の対応が分からなければ空の表)
    """
    texts = written_texts(path, data, options)
    time = data.roles.get("time")
    if data.kind == "timeseries" and time in texts.columns:
        order = read_times(texts[time]).sort_values(kind="stable").index
        texts = texts.iloc[order].reset_index(drop=True)

    return texts


def is_word(value: str) -> bool:
    """
    数の列からは覚えられない値かを返す関数

    Parameters
    ----------
    value: str
        前処理が覚えた値

    Returns
    ----------
    word: bool
        数として読めないか, 数にしてから覚えると違う文字になる (01, 1.0,
        1E5 など) なら True
    """
    # 整数は桁が多くてもそのまま覚え, 整数の値の小数は整数の文字で覚える
    if re.fullmatch(r"-?[1-9][0-9]*|0", value):
        return False
    try:
        number = float(value)
    except ValueError:
        return True
    known = str(int(number)) if number.is_integer() else str(number)

    return value != known


def word_columns(bundle: Bundle) -> list[str]:
    """
    学習のときに, 文字の列だったと分かる列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    names: list[str]
        前処理が覚えた値に, 数の列からは覚えられないものがある列
    """
    names: list[str] = []
    changed: set[str] = set()
    for spec in bundle.dataset.recipe.get("steps", []):
        state = spec.get("state") or {}
        if spec["op"] in VALUE_OPS:
            changed.update(state.get("columns") or [])
        if spec["op"] in CATEGORY_OPS:
            names += [
                name for name, values in state["categories"].items()
                if name not in changed and any(map(is_word, values))
            ]

    return names


def lost_words(bundle: Bundle, data: Data) -> list[str]:
    """
    学習のときは文字の列で, 今は数として読まれた列の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    names: list[str]
        列の名前
    """
    names = [name for name in word_columns(bundle)
             if name in data.frame.columns and is_number(data.frame[name])]

    return names


def as_words(bundle: Bundle, data: Data, texts: pd.DataFrame) -> Data:
    """
    学習のときは文字の列で, 今は数として読まれた列を, CSV に書いてある文字に
    戻す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読んだデータ
    texts: pd.DataFrame
        data の行の順の, CSV に書かれている文字 (分からなければ空の表)

    Returns
    ----------
    table: Data
        文字に戻したデータ (戻す列が無ければ, 渡したもののまま)
    """
    names = [name for name in lost_words(bundle, data)
             if name in texts.columns]
    if not names:
        return data
    table = replace(data, frame=data.frame.assign(
        **{name: texts[name] for name in names}
    ))

    return table
