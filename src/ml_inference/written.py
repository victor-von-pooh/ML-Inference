"""
CSV に書いてある文字と, 列の種類

CSV には列の型が書かれていないので, 「01」「02」のような番号の列は, 「本部」の
ような文字の行が 1 つでもあれば文字の列に, 無ければ数の列になる. 学習のときに
文字だった列が推論のときに数になると, 「01」が 1 になり, モデルは知らない値として
受け取る. 前処理が覚えた値から学習のときの種類を見分け, 数のままでは覚えた値に
合わず, 書いてある文字なら合う値だけを, 文字で読む
"""
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd
from ml_eda import Data, load_data

from ml_inference.bundle import Bundle

# 列ごとの値の並びを覚える前処理の手順 (値は文字にして覚えている)
CATEGORY_OPS = ("one_hot", "label_encode")

# 列の値を元のまま残す前処理の手順 (欠けた値を埋めるか, 書き方をそろえるだけの
# 手順と, 値を別の列に書く手順を含む). ほかの手順が書き換えた列の値からは, 元の列
# の種類が分からない
KEEPING_OPS = (
    "drop_columns", "drop_missing", "drop_duplicates", "filter_rows",
    "impute", "normalize_text", "datetime_parts", "lag", "lead"
)


# 学習のときに文字だった列. values は前処理が覚えた値, tidied は, その前に文字の
# 書き方をそろえる手順があるか
class WordColumn(NamedTuple):
    values: frozenset[str]
    tidied: bool


def group_key(value: Any) -> Optional[str]:
    """
    カテゴリの値を, 前処理と予測誤差の記録が使う名前にそろえる関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    key: Optional[str]
        名前 (整数の値の小数は整数の文字. 欠けた値は None)
    """
    # 空欄で小数に読まれた整数 (1.0) も 1 にそろえる
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    key = str(value)

    return key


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


def listed_names(value: Any) -> list[str]:
    """
    手順に書いた列の名前を並びにする関数

    Parameters
    ----------
    value: Any
        手順の columns (列の名前の並びか, 1 つの名前)

    Returns
    ----------
    names: list[str]
        列の名前 (無ければ空)
    """
    names = [value] if isinstance(value, str) else list(value or [])

    return names


def changed_columns(spec: dict) -> list[str]:
    """
    前処理の手順が, 元と違う値に書き換える列の名前を返す関数

    Parameters
    ----------
    spec: dict
        当てはめた手順

    Returns
    ----------
    names: list[str]
        列の名前 (値を変えない手順は空)
    """
    if spec["op"] in KEEPING_OPS:
        return []
    if spec["op"] == "condition":
        return [spec.get("name") or spec["column"]]
    state = spec.get("state") or {}
    names = listed_names(state.get("columns") or spec.get("columns"))

    return names


def word_columns(bundle: Bundle) -> dict[str, WordColumn]:
    """
    学習のときに, 文字の列だったと分かる列を返す関数

    前処理が覚えた値のうち, 元の列に初めから入っていた値だけから決める. 前の
    手順が入れた「不明」や「多い」は, 数の列にも入る

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    columns: dict[str, WordColumn]
        列の名前から, 前処理が覚えた値への表
    """
    columns: dict[str, WordColumn] = {}
    changed: set[str] = set()
    tidied: set[str] = set()
    filled: dict[str, str] = {}
    for spec in bundle.dataset.recipe.get("steps", []):
        state = spec.get("state") or {}
        if spec["op"] == "normalize_text":
            tidied.update(listed_names(state.get("columns")))
        if spec["op"] == "impute" and spec.get("strategy") == "constant":
            filled.update({name: str(value)
                           for name, value in state["values"].items()})
        if spec["op"] in CATEGORY_OPS:
            columns.update({
                name: WordColumn(frozenset(values), name in tidied)
                for name, values in state["categories"].items()
                if name not in changed and any(
                    is_word(value) for value in values
                    if value != filled.get(name)
                )
            })
        changed.update(changed_columns(spec))

    return columns


def lost_words(bundle: Bundle, data: Data) -> dict[str, WordColumn]:
    """
    学習のときは文字の列で, 今は数として読まれた列を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    data: Data
        読んだデータ

    Returns
    ----------
    columns: dict[str, WordColumn]
        word_columns のうち, 数として読まれた列
    """
    columns = {
        name: found for name, found in word_columns(bundle).items()
        if name in data.frame.columns and is_number(data.frame[name])
    }

    return columns


def read_words(
    column: pd.Series, texts: pd.Series, found: WordColumn
) -> pd.Series:
    """
    数として読まれた列の値のうち, 前処理が覚えた値に無く, 書いてある文字なら
    ある値だけを, その文字に替える関数

    Parameters
    ----------
    column: pd.Series
        数として読まれた列
    texts: pd.Series
        同じ行の, CSV に書かれている文字
    found: WordColumn
        前処理が覚えた値

    Returns
    ----------
    words: pd.Series
        替えた列 (替える値が無ければ, 渡した列のまま)
    """
    # 前処理は, 整数の値の小数を整数の文字にして覚えた値と比べる
    keys = column.map(group_key)
    known = keys.isin(found.values).to_numpy()
    chosen = ~known & texts.isin(found.values).to_numpy()
    if found.tidied:
        # 文字の書き方をそろえる手順は, 数のままではエラーになる
        return keys.where(known, texts)
    if not chosen.any():
        return column

    # 替えない値は数のまま残す. 後で文字にしても覚えた値と同じになるように,
    # 整数の値の小数は整数にする
    words = pd.Series([
        text if replaced else int(value)
        if isinstance(value, float) and value.is_integer() else value
        for value, text, replaced in zip(column, texts, chosen)
    ], index=column.index, name=column.name, dtype=object)

    return words


def as_words(bundle: Bundle, data: Data, texts: pd.DataFrame) -> Data:
    """
    学習のときは文字の列で, 今は数として読まれた列を, 前処理が覚えた値に合う
    ように読み直す関数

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
        読み直したデータ (読み直す列が無ければ, 渡したもののまま)
    """
    columns = {
        name: read_words(data.frame[name], texts[name], found)
        for name, found in lost_words(bundle, data).items()
        if name in texts.columns
    }
    if not columns:
        return data
    table = replace(data, frame=data.frame.assign(**columns))

    return table
