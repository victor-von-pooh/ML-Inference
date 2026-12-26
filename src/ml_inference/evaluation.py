"""
評価のデータを, 推論パッケージに依らない並びで, 書かれた値のまま読む

表の読み込みは, 推論パッケージの設定によって行を時刻の順に並べ替える. 並べ
替えた後の位置を件の識別子にすると, 別のモデルで測ったときに違う件に同じ
識別子が付く. そこで評価のデータはファイルに書かれた順のまま読み, 識別子,
まとまり, 時刻, データの中身の印をこの並びから決める. CSV は数に見える文字を
数に変えて読まれる (001 が 1 になる) ので, 書かれた文字も一緒に読む
"""
import hashlib
import json
import re
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data, load_data, readable_as_datetime, row_digests

from ml_inference.decision import group_key
from ml_inference.learned import file_digest
from ml_inference.predict import (
    TABLE_KINDS, chosen_loader, is_split, table_loader
)
from ml_inference.ready import folder_options
from ml_inference.sentences import inner
from ml_inference.truth import is_blank

# 並びや列の役割だけを決める読み込みの設定 (行の並びを変えるか, 列を足す
# ので, ファイルの順のまま読むときは使わない)
ROLE_OPTIONS = ("time_column", "text_column")

# 識別子の列が複数のときに, 値の間に入れる文字
ID_SEPARATOR = " / "

# 0 で始まる番号 (001 など. 数にすると先頭の 0 が消える. 0.5 は含まない)
ZERO_LED = re.compile(r"\s*[+-]?0\d")

# 年から書いた日付. 時刻だけの文字 (10:30) は読んだ日の日付が付き, 番号
# (1-2-3) も日付に読めるので, 値の書き方をそろえる列はこの形だけにする
YEAR_FIRST = re.compile(r"\s*\d{4}\s*[-/年]\s*\d")


def zero_led(value: Any) -> bool:
    """
    0 で始まる番号の文字かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    led: bool
        001 や 01 のような文字なら True
    """
    led = isinstance(value, str) and ZERO_LED.match(value) is not None

    return led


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


@dataclass
class EvaluationRows:
    # 評価のデータの表 (渡されたときの並びのまま. 行の名前は 0 からの位置)
    frame: pd.DataFrame
    # 数える単位の名前
    unit: str
    # データの中身の印 (sha256 の 16 進の文字)
    version: str = ""
    # CSV に書かれている文字 (frame と同じ行と列の名前. CSV でなければ空)
    texts: pd.DataFrame = field(default_factory=pd.DataFrame)

    def written(self, name: str) -> pd.Series:
        """
        列の値を, 0 で始まる番号を落とさずに返す関数

        Parameters
        ----------
        name: str
            列の名前

        Returns
        ----------
        column: pd.Series
            kept_zeros の列
        """
        column = kept_zeros(self.frame[name], self.texts.get(name))

        return column

    def words(self, name: str) -> pd.Series:
        """
        列の値を, 書かれている文字のまま返す関数

        Parameters
        ----------
        name: str
            列の名前

        Returns
        ----------
        words: pd.Series
            行ごとの文字 (空の値は None. 書かれた文字が分からない表の数は,
            整数の小数を整数の文字にしたもの)
        """
        known = name in self.texts.columns
        column = (self.texts if known else self.frame)[name]
        words = pd.Series(
            [None if is_blank(value) else group_key(value)
             for value in column], dtype=object
        )

        return words

    def lost_zeros(self, name: str) -> bool:
        """
        列が数として渡され, 先頭の 0 が落ちたかを決められないかを返す関数

        Parameters
        ----------
        name: str
            列の名前

        Returns
        ----------
        lost: bool
            数の型の列で, 書かれている文字が分からなければ True
        """
        lost = is_number(self.frame[name]) and (
            name not in self.texts.columns
        )

        return lost


def kept_zeros(column: pd.Series, text: Optional[pd.Series]) -> pd.Series:
    """
    数として読まれた列に 0 で始まる番号があれば, 書かれている文字に戻す関数

    Parameters
    ----------
    column: pd.Series
        読んだ列
    text: Optional[pd.Series]
        同じ行の, CSV に書かれている文字 (分からなければ None)

    Returns
    ----------
    kept: pd.Series
        1 つでも 0 で始まる番号があれば, 全ての値を書かれている文字にした
        列 (空の値は None). 無ければ渡した列のまま
    """
    if text is None or not is_number(column) or not any(
        map(zero_led, text)
    ):
        return column
    kept = text.astype(object).where(text.notna(), None)

    return kept


def exact_numbers(column: pd.Series, text: Optional[pd.Series]) -> pd.Series:
    """
    小数の列を, CSV に書かれた値のとおりに読み直す関数

    pandas 3.0 までの CSV の読み込みは, 桁の多い小数の最後の桁がずれる

    Parameters
    ----------
    column: pd.Series
        読んだ列
    text: Optional[pd.Series]
        同じ行の, CSV に書かれている文字 (分からなければ None)

    Returns
    ----------
    exact: pd.Series
        読み直した列 (小数の列でないか, 書かれた文字が分からないか, 桁区切り
        などを読み込みが直した列なら, 渡した列のまま)
    """
    if text is None or not pd.api.types.is_float_dtype(column):
        return column
    try:
        numbers = np.array([
            float(value) if isinstance(value, str) else known
            for value, known in zip(text, column)
        ], dtype=np.float64)
    except ValueError:
        return column
    if not np.allclose(numbers, column, rtol=1e-9, atol=0, equal_nan=True):
        return column
    exact = pd.Series(numbers, index=column.index, name=column.name)

    return exact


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


def is_dated(column: pd.Series) -> bool:
    """
    日時の列か, 日時として読める文字の列かを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    dated: bool
        日時として扱う列か
    """
    # 全ての値で判定する (選んだ値で判定すると, 同じ中身でも印が変わり
    # うるため)
    dated = bool(readable_as_datetime(column, None))

    return dated


def time_name(time: Any) -> str:
    """
    日時の値を, 元の形式に依らない文字にする関数

    Parameters
    ----------
    time: Any
        日時 (pd.Timestamp)

    Returns
    ----------
    name: str
        日付だけなら 2026-01-01, 時刻もあれば ISO 8601 の文字. 時差のある
        日時は世界時にそろえる
    """
    if time.tzinfo is not None:
        time = time.tz_convert("UTC")
    elif time == time.normalize():
        return time.strftime("%Y-%m-%d")
    name = time.isoformat()

    return name


def plain_column(column: pd.Series) -> pd.Series:
    """
    読み方で変わる値の書き方をそろえる関数

    Parameters
    ----------
    column: pd.Series
        列 (行の名前は 0 からの位置)

    Returns
    ----------
    plain: pd.Series
        日時の型と, 年から書いた日付の文字は time_name の文字 (日時として
        読めない値は元のまま), 空か空白だけの文字は欠損. 他の値はそのまま
        (整数と小数の違いは ML-EDA の row_digests がそろえる)
    """
    # CSV では文字, parquet では日時になる列を同じ文字に
    timed = pd.api.types.is_datetime64_any_dtype(column)
    if not timed and is_dated(column):
        known = column.dropna().astype(str)
        timed = known.map(
            lambda v: YEAR_FIRST.match(v) is not None
        ).mean() >= 0.8
    if timed:
        times = read_times(column)
        plain = pd.Series([
            (None if is_blank(value) or value is pd.NaT else value)
            if pd.isna(time) else time_name(time)
            for time, value in zip(times, column)
        ], dtype=object)
        return plain

    # 空の文字は CSV に書くと欠損になる
    if pd.api.types.is_object_dtype(column) or (
        pd.api.types.is_string_dtype(column)
    ):
        plain = column.astype(object).map(
            lambda v: None if is_blank(v) else v
        )
        return plain

    return column


def plain_rows(rows: EvaluationRows, names: Sequence[str]) -> pd.DataFrame:
    """
    選んだ列の値の書き方をそろえた表を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    names: Sequence[str]
        列の名前

    Returns
    ----------
    plain: pd.DataFrame
        列ごとに plain_column をかけた表 (0 で始まる番号は書かれている文字,
        小数は書かれた値のとおり)
    """
    plain = pd.DataFrame({
        name: plain_column(
            exact_numbers(rows.written(name), rows.texts.get(name))
        ) for name in names
    })

    return plain


def rows_version(rows: EvaluationRows, made: Sequence[Any] = ()) -> str:
    """
    表の中身の印を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ (列の名前は重ならない文字)
    made: Sequence[Any] = ()
        読み込みが足した列の名前 (データの中身ではないので除く)

    Returns
    ----------
    version: str
        列の名前と, 行の順の全ての値の sha256 (16 進の 64 文字). 列の順は
        見ない. 行の順は, 識別子に位置を使うので見る
    """
    # 書き方をそろえた値の指紋を行の順につなぐ
    names = sorted(name for name in rows.frame.columns if name not in made)
    hasher = hashlib.sha256(json.dumps(
        [names, len(rows.frame)], ensure_ascii=False
    ).encode("utf-8"))
    for digest in row_digests(plain_rows(rows, names), names):
        hasher.update(digest)
    version = hasher.hexdigest()

    return version


def path_version(path: Path) -> str:
    """
    画像や音声のファイルかフォルダの, 中身の印を返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ

    Returns
    ----------
    version: str
        ファイルごとの, フォルダからの場所と中身の sha256 (16 進の 64
        文字). フォルダの置き場所は見ない. 名前が「.」で始まるファイルと
        フォルダは除く (OS がフォルダを開いただけで作るため)
    """
    # 1 つのファイルは名前も見ない
    if path.is_file():
        version = hashlib.sha256(file_digest(path)).hexdigest()
        return version
    files = {
        item.relative_to(path).as_posix(): item for item in path.rglob("*")
        if item.is_file() and not any(
            part.startswith(".") for part in item.relative_to(path).parts
        )
    }
    found = [[name, file_digest(files[name]).hex()] for name in sorted(files)]
    version = hashlib.sha256(
        json.dumps(found, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    return version


def named_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """
    列の名前を文字にし, 行の名前を 0 からの位置にした表を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        表 (元は変えない)

    Returns
    ----------
    named: pd.DataFrame
        名前をそろえた表

    Raises
    ----------
    ValueError
        同じ名前の列がある場合
    """
    named = frame.reset_index(drop=True)
    named.columns = [str(name) for name in named.columns]
    if not named.columns.is_unique:
        twins = named.columns[named.columns.duplicated()].unique()
        raise ValueError(
            f"評価のデータに同じ名前の列があります ({'、'.join(twins)})。"
            "列の名前を変えてから渡してください。"
        )

    return named


def table_data(
    path: Path, options: dict, loader: Optional[str] = None
) -> Data:
    """
    表のファイルを, 行を並べ替えずに読む関数

    推論パッケージが学習のときに使った設定は混ぜない (どのモデルで測っても
    同じ表になるように)

    Parameters
    ----------
    path: Path
        表のファイル
    options: dict
        評価のデータの読み込みの設定
    loader: Optional[str] = None
        読み込みの名前 (None なら判定で決める)

    Returns
    ----------
    data: Data
        ファイルに書かれた順の表

    Raises
    ----------
    ValueError
        読めない場合と, 同じ名前の列がある場合
    """
    # 表として読むと, 日時の列があっても並べ替えない
    given = {key: value for key, value in options.items()
             if key not in ROLE_OPTIONS}
    try:
        data = load_data(path, loader=loader or table_loader(path),
                         **{**given, "kind": "table"})
    except Exception as error:
        raise ValueError(
            f"評価のデータ {path.name} を表として読めません ({inner(error)})。"
        ) from error
    data = replace(data, frame=named_frame(data.frame))

    return data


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


def table_rows(
    path: Path, options: dict, loaded: Optional[Data] = None
) -> EvaluationRows:
    """
    表のファイルを, 書かれた順と書かれている文字のまま読む関数

    Parameters
    ----------
    path: Path
        表のファイル
    options: dict
        読み込みの設定
    loaded: Optional[Data] = None
        推論パッケージの読み込みで読んだ同じファイル

    Returns
    ----------
    rows: EvaluationRows
        表 (中身の印は付けない)

    Raises
    ----------
    ValueError
        読めない場合と, 同じ名前の列がある場合
    """
    # 推論パッケージで読めた形式が分かれば, 判定より確か
    loader = loaded.source.get("loader") if (
        loaded is not None and loaded.kind in TABLE_KINDS
    ) else None
    data = table_data(path, options, loader)
    rows = EvaluationRows(data.frame, "行",
                          texts=written_texts(path, data, options))

    return rows


def evaluation_rows(
    source: Any, options: Optional[dict] = None,
    loaded: Optional[Data] = None
) -> EvaluationRows:
    """
    評価のデータを, 渡されたときの並びのまま読む関数

    Parameters
    ----------
    source: Any
        評価のデータ (ファイルかフォルダの場所, 表, ML-EDA で読んだデータ,
        書き出したデータセットの分割)
    options: Optional[dict] = None
        評価のデータの読み込みの設定 (場所を渡した場合だけ使う)
    loaded: Optional[Data] = None
        推論パッケージの読み込みで読んだ同じデータ (画像や音声のフォルダを
        2 度読まないため. 書き出した分割では必ず渡す)

    Returns
    ----------
    rows: EvaluationRows
        表, 単位の名前, 中身の印

    Raises
    ----------
    ValueError
        読めない場合と, 同じ名前の列がある場合
    """
    # 表と, 前処理を済ませた分割
    if isinstance(source, pd.DataFrame):
        rows = EvaluationRows(named_frame(source), "行")
        rows.version = rows_version(rows)
        return rows
    if is_split(source):
        if loaded is None:
            raise ValueError(
                "書き出したデータセットの分割は、推論パッケージを測るときだけ"
                "使えます。元のデータを渡してください。"
            )
        rows = EvaluationRows(named_frame(loaded.frame), "行")
        rows.version = rows_version(rows)
        return rows

    # ML-EDA で読んだデータ (文の長さと語の数は, 読み込みが足した列)
    if isinstance(source, Data):
        frame = named_frame(source.frame)
        if source.kind in (*TABLE_KINDS, "text"):
            rows = EvaluationRows(frame, "行")
            rows.version = rows_version(
                rows, [source.roles.get(name) for name in ("length", "words")]
            )
            return rows
        place = source.source.get("path")
        if place is None or not Path(place).exists():
            raise ValueError(
                "評価のデータの元の場所が分からないので、中身が変わったかを"
                "確かめられません。ファイルかフォルダの場所を渡してください。"
            )
        rows = EvaluationRows(frame, "件", path_version(Path(place)))
        return rows

    # 表のファイル
    path = Path(source).expanduser()
    if not path.exists():
        raise ValueError(f"{path} がありません。")
    given = dict(options or {})
    if path.is_file() and (
        loaded is None or loaded.kind in (*TABLE_KINDS, "text")
    ):
        rows = table_rows(path, given, loaded)
        rows.version = rows_version(rows, derived_names(given))
        return rows

    # 画像や音声のフォルダ (場所の順に並び, 推論パッケージでは変わらない)
    if loaded is None:
        loader = chosen_loader(path, None, given)
        try:
            loaded = load_data(path, loader=loader, **{
                **given, **folder_options(path, loader)
            })
        except Exception as error:
            raise ValueError(
                f"評価のデータ {path.name} を読めません ({inner(error)})。"
            ) from error
    rows = EvaluationRows(named_frame(loaded.frame), "件", path_version(path))

    return rows


def needed_column(rows: EvaluationRows, name: str, what: str) -> pd.Series:
    """
    評価のデータの列を, 無ければ理由を添えて止めて返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    name: str
        列の名前
    what: str
        エラーの文に出す, 列の役割の名前

    Returns
    ----------
    column: pd.Series
        列 (0 で始まる番号は書かれている文字のまま)

    Raises
    ----------
    ValueError
        列が無い場合
    """
    if name not in rows.frame.columns:
        raise ValueError(f"評価のデータに{what}の列 {name} がありません。")
    column = rows.written(name)

    return column


def item_ids(
    rows: EvaluationRows, id_column: Union[str, Sequence[str], None]
) -> list[str]:
    """
    件の識別子を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    id_column: Union[str, Sequence[str], None]
        識別子の列 (複数なら値をつなぐ. None なら表の中の位置)

    Returns
    ----------
    ids: list[str]
        行ごとの識別子. 位置は 0 から

    Raises
    ----------
    ValueError
        列が無いか, 空の値か同じ値の行がある場合
    """
    if id_column is None:
        ids = [str(place) for place in range(len(rows.frame))]
        return ids

    # 空の値と同じ値は, どの件かを決められない
    names = [id_column] if isinstance(id_column, str) else list(id_column)
    if not names:
        raise ValueError("識別子の列を 1 つ以上選んでください。")
    label = "、".join(names)
    parts = [
        [None if is_blank(value) else group_key(value)
         for value in plain_column(needed_column(rows, name, "識別子"))]
        for name in names
    ]
    empty = sum(None in values for values in zip(*parts))
    if empty:
        raise ValueError(
            f"識別子の列 {label} が空の行が {empty:,} 行あります。全ての行に"
            "値のある列を選んでください。"
        )
    ids = [ID_SEPARATOR.join(values) for values in zip(*parts)]
    twins = pd.Series(ids, dtype=object)
    twins = twins[twins.duplicated()]
    if len(twins):
        raise ValueError(
            f"識別子の列 {label} に同じ値の行があります (例: "
            f"{twins.iloc[0]})。行ごとに違う値の列を選んでください。"
        )

    return ids


def item_groups(
    rows: EvaluationRows, group_column: Optional[str]
) -> list[dict]:
    """
    件のまとまりを返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    group_column: Optional[str]
        まとまりの列 (無ければ None)

    Returns
    ----------
    groups: list[dict]
        行ごとの, 列の名前から値の文字への辞書 (空の値は None. 列が無ければ
        空の辞書)
    """
    if group_column is None:
        groups: list[dict] = [{} for _ in range(len(rows.frame))]
        return groups
    groups = [
        {group_column: None if is_blank(value) else group_key(value)}
        for value in plain_column(
            needed_column(rows, group_column, "まとまり")
        )
    ]

    return groups


def item_times(
    rows: EvaluationRows, time_column: Optional[str]
) -> list[Optional[str]]:
    """
    件の時刻を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    time_column: Optional[str]
        時刻の列 (無ければ None)

    Returns
    ----------
    times: list[Optional[str]]
        行ごとの ISO 8601 の文字 (列が無いか, 空の値なら None)

    Raises
    ----------
    ValueError
        列が無いか, 日時として読めない場合
    """
    if time_column is None:
        times: list[Optional[str]] = [None] * len(rows.frame)
        return times
    column = needed_column(rows, time_column, "時刻")
    if len(column) and not is_dated(column):
        raise ValueError(
            f"列 {time_column} は日時として読めません。時刻の列を選び直して"
            "ください。"
        )
    times = [None if pd.isna(value) else value.isoformat()
             for value in read_times(column)]

    return times
