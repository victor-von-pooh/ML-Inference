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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data, load_data, readable_as_datetime, row_digests

from ml_inference.learned import file_digest
from ml_inference.predict import (
    TABLE_KINDS, chosen_loader, is_split, table_loader
)
from ml_inference.ready import IMAGE_LOADER, folder_options
from ml_inference.sentences import inner
from ml_inference.truth import is_blank
from ml_inference.written import (
    derived_names, group_key, is_number, read_times, written_texts
)

# 並びや列の役割だけを決める読み込みの設定 (行の並びを変えるか, 列を足す
# ので, ファイルの順のまま読むときは使わない)
ROLE_OPTIONS = ("time_column", "text_column")

# 画像のフォルダの直下に置くラベルの表の拡張子
LABEL_TABLES = (".csv", ".tsv")

# エラーの文に出す, まとまりの列の役割の名前
GROUP_ROLE = "まとまり"

# 識別子の列が複数のときに, 値の間に入れる文字
ID_SEPARATOR = " / "

# 0 で始まる番号 (001 など. 数にすると先頭の 0 が消える. 0.5 は含まない)
ZERO_LED = re.compile(r"\s*[+-]?0\d")

# 年から書いた日付. 時刻だけの文字 (10:30) は読んだ日の日付が付き, 番号
# (1-2-3) も日付に読めるので, 値の書き方をそろえる列はこの形だけにする
YEAR_FIRST = re.compile(r"\s*\d{4}\s*[-/年]\s*\d")

# 小数で 1 ずつ数えられる整数の上限. これより大きい番号は, 小数で読まれると下の
# 桁が落ち, 別の番号と同じ値になる
LARGEST = 2 ** 53


class MissingColumnError(ValueError):
    def __init__(self, name: str, what: str) -> None:
        # 親クラスのコンストラクタを呼び出す (別のプロセスへ渡せるように
        # 引数をそのまま保存)
        super(MissingColumnError, self).__init__(name, what)

        # 評価のデータに無い列の名前と, 列の役割の名前を保存. 呼ぶ側は, どの役割の
        # 列が無いかで, その列を使わずに測り直すかを決める
        self.name, self.what = name, what

    def __str__(self) -> str:
        """
        エラーメッセージを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        message: str
            無い列の名前と役割
        """
        message = f"評価のデータに{self.what}の列 {self.name} がありません。"

        return message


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


def rounded(column: pd.Series) -> np.ndarray:
    """
    小数で読まれて, 下の桁が落ちたかもしれない値の行を返す関数

    Parameters
    ----------
    column: pd.Series
        読んだ列

    Returns
    ----------
    marks: np.ndarray
        行ごとの真偽値 (小数の列でなければ全て偽)
    """
    if not pd.api.types.is_float_dtype(column):
        return np.zeros(len(column), dtype=bool)
    marks = column.abs().ge(LARGEST).fillna(False).to_numpy(dtype=bool)

    return marks


def exact_rows(rows: EvaluationRows, names: Sequence[str]) -> pd.DataFrame:
    """
    同じ行かを比べるために, 選んだ列の値の書き方をそろえた表を返す関数

    Parameters
    ----------
    rows: EvaluationRows
        評価のデータ
    names: Sequence[str]
        列の名前

    Returns
    ----------
    exact: pd.DataFrame
        plain_rows の表. 桁が落ちた番号のある列は, 書かれている文字にする (文字
        が分からなければ, 数のまま)
    """
    exact = plain_rows(rows, names)
    for name in names:
        if name in rows.texts.columns and rounded(rows.frame[name]).any():
            exact[name] = rows.words(name)

    return exact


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


def labeled_frame(path: Path, data: Data, options: dict) -> pd.DataFrame:
    """
    画像のフォルダの表に, 直下のラベルの表に書いてある正解を足す関数

    推論の読み込みは, 表に無い画像も予測するために, ラベルの表を使わない.
    正解を読むときは, 学習のデータを読むときと同じく使う

    Parameters
    ----------
    path: Path
        フォルダ
    data: Data
        推論の読み込みで読んだデータ
    options: dict
        読み込みの設定

    Returns
    ----------
    frame: pd.DataFrame
        件の並びは変えず, クラスのフォルダが無くラベルの表がある場合だけ,
        正解の列 label を足した表 (表に行の無い画像は None)
    """
    frame = named_frame(data.frame)
    if data.source.get("loader") != IMAGE_LOADER or not path.is_dir() or (
        "label" in frame.columns
        or not any(item.suffix.lower() in LABEL_TABLES
                   for item in path.iterdir())
    ):
        return frame

    # 画像と合わない表は, 正解の表ではない
    try:
        named = load_data(path, loader=IMAGE_LOADER,
                          **{**options, "digest": False})
    except Exception:
        return frame
    if named.source.get("label_table"):
        labels = dict(zip(named.frame["path"], named.frame["label"]))
        frame["label"] = pd.Series(
            [labels.get(place) for place in frame["path"]], dtype=object
        )

    return frame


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
    rows = EvaluationRows(labeled_frame(path, loaded, given), "件",
                          path_version(path))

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
    MissingColumnError
        列が無い場合
    """
    if name not in rows.frame.columns:
        raise MissingColumnError(name, what)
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
            needed_column(rows, group_column, GROUP_ROLE)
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
