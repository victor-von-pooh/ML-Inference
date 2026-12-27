"""
CSV の行を, 書いてある文字のまま取り出す

表として読んだ値を書き直すと, 001 が 1 に, 1,200 が 1200 に変わる. そこで
ファイルのバイト列を行ごとに切り分け, 選んだ行をそのままつなぐ. 引用符の中の
改行では切らない
"""
import csv
import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

# UTF-8 のファイルの先頭に付くことのある印 (BOM)
BOM = b"\xef\xbb\xbf"

# 読み込みの設定のうち, 列の名前の行やデータの始まる行を選ぶもの
SHAPE_OPTIONS = ("header_row", "data_start", "columns", "names", "headers")


@dataclass
class CsvRecord:
    # 1 件分のバイト列 (行の終わりの文字まで)
    raw: bytes
    # 欄の数 (空行は 0)
    width: int


@dataclass
class CsvRows:
    # データの行より前のバイト列 (説明の行と空行も含む. 印は除く)
    before: bytes
    # 列の名前の行 (無ければ None. before には含まない)
    header: Optional[CsvRecord]
    # 列の名前の行とデータの行の間のバイト列
    between: bytes
    # データの行 (空行は除く)
    rows: list[CsvRecord]
    # 列の数
    width: int
    # 文字コード (先頭の印を読まないもの)
    encoding: str
    # 区切り文字 (空白は, 連続した空白を 1 つの区切りとして扱う)
    sep: str
    # 先頭の印 (無ければ空)
    mark: bytes = b""


def csv_records(raw: bytes, encoding: str, sep: str) -> list[CsvRecord]:
    """
    CSV のバイト列を, 引用符の中の改行で切らずに 1 件ずつに分ける関数

    Parameters
    ----------
    raw: bytes
        ファイルの中身 (先頭の印は除く)
    encoding: str
        文字コード
    sep: str
        区切り文字

    Returns
    ----------
    records: list[CsvRecord]
        ファイルの順の件 (空行も 1 件に数える)

    Raises
    ----------
    ValueError
        文字コードで読めない場合
    csv.Error
        CSV として読めない場合
    """
    lines = raw.splitlines(keepends=True)
    texts = [line.decode(encoding) for line in lines]

    # 空白で区切る読み込みは, 引用符を見ない
    if sep == " ":
        records = [CsvRecord(line, len(text.split()))
                   for line, text in zip(lines, texts)]
        return records

    # 読んだ行の数から, 1 件がどこまで続くかが分かる
    reader = csv.reader(iter(texts), delimiter=sep)
    records, start = [], 0
    for cells in reader:
        whole = lines[start:reader.line_num]
        blank = len(cells) <= 1 and not "".join(
            texts[start:reader.line_num]
        ).strip()
        records.append(CsvRecord(b"".join(whole), 0 if blank else len(cells)))
        start = reader.line_num

    return records


def is_shaped(options: dict) -> bool:
    """
    列の名前の行やデータの始まる行を選ぶ設定があるかを返す関数

    Parameters
    ----------
    options: dict
        読み込みの設定

    Returns
    ----------
    shaped: bool
        SHAPE_OPTIONS のどれかが空でなければ True
    """
    shaped = any(options.get(name) not in (None, "", [])
                 for name in SHAPE_OPTIONS)

    return shaped


def header_places(
    records: list[CsvRecord], options: dict
) -> tuple[Optional[int], int]:
    """
    列の名前の行と, データの始まる行の位置を返す関数

    Parameters
    ----------
    records: list[CsvRecord]
        ファイルの順の件
    options: dict
        読み込みの設定

    Returns
    ----------
    places: tuple[Optional[int], int]
        列の名前の行 (無ければ None) と, データの始まる行の位置

    Raises
    ----------
    ValueError
        列の名前の行がファイルに無い場合
    """
    # 行を選ぶ設定は空行も数え, header は空行を数えない (ML-EDA と pandas の
    # 読み方)
    if is_shaped(options):
        first, start = options.get("header_row"), options.get("data_start")
        header = None if first in (None, "") else int(first)
        if start in (None, ""):
            start = 0 if header is None else header + 1
        return header, int(start)
    chosen = options.get("header", "infer")
    if chosen is None:
        return None, 0
    order = 0 if chosen == "infer" else int(chosen)
    filled = [place for place, record in enumerate(records) if record.width]
    if not 0 <= order < len(filled):
        raise ValueError(f"列の名前の行 ({chosen}) がありません。")
    header = filled[order]

    return header, header + 1


def read_rows(raw: bytes, encoding: str, sep: str, options: dict) -> CsvRows:
    """
    CSV のバイト列を, 列の名前の行とデータの行に分ける関数

    Parameters
    ----------
    raw: bytes
        ファイルの中身
    encoding: str
        文字コード
    sep: str
        区切り文字
    options: dict
        読み込みの設定 (header_row, data_start, header など)

    Returns
    ----------
    rows: CsvRows
        分けた行

    Raises
    ----------
    ValueError
        文字コードで読めない場合と, データの行が無い場合
    csv.Error
        CSV として読めない場合
    """
    # 印は先頭だけに置くので, 行からは外しておく
    mark = BOM if raw.startswith(BOM) else b""
    if encoding.lower().replace("_", "-") in ("utf-8-sig", "utf8-sig"):
        encoding = "utf-8"
    records = csv_records(raw[len(mark):], encoding, sep)
    header, start = header_places(records, options)
    body = [record for record in records[start:] if record.width]
    if not body:
        raise ValueError("データの行がありません。")

    # 列の数は, 列の名前の行を読み込みに任せる場合はその行, 他は最初の
    # データの行で決まる
    named = None if header is None else records[header]
    counted = body[0] if named is None or is_shaped(options) else named
    rows = CsvRows(
        b"".join(record.raw for record in records[:(
            start if header is None else header
        )]),
        named,
        b"" if header is None else b"".join(
            record.raw for record in records[header + 1:start]
        ),
        body, counted.width, encoding, sep, mark
    )

    return rows


def quoted(value: str, sep: str) -> str:
    """
    値を CSV の欄の文字にする関数

    Parameters
    ----------
    value: str
        値
    sep: str
        区切り文字

    Returns
    ----------
    cell: str
        区切り文字, 引用符, 改行があれば引用符で囲んだ文字

    Raises
    ----------
    ValueError
        空白で区切る CSV に, 空の値か空白のある値を書く場合
    """
    if sep == " ":
        if len(value.split()) != 1:
            raise ValueError("空白で区切る CSV には書けない値です。")
        return value
    cell = value
    if any(mark in value for mark in (sep, '"', "\r", "\n")):
        cell = '"' + value.replace('"', '""') + '"'

    return cell


def cell_spans(text: str, sep: str) -> list[tuple[int, int]]:
    """
    1 件の文字から, 欄ごとの始まりと終わりの位置を返す関数

    Parameters
    ----------
    text: str
        1 件の文字 (行の終わりの文字は除く)
    sep: str
        区切り文字

    Returns
    ----------
    spans: list[tuple[int, int]]
        欄の順の位置 (囲む引用符も含む)
    """
    if sep == " ":
        spans = [found.span() for found in re.finditer(r"\S+", text)]
        return spans

    # 引用符で始まる欄は, 閉じる引用符まで区切り文字を見ない
    cell = re.compile(
        rf'(?:"[^"]*(?:""[^"]*)*")?[^{re.escape(sep)}]*'
    )
    spans, start = [], 0
    while start <= len(text):
        found = cell.match(text, start)
        spans.append(found.span())
        start = found.end() + 1

    return spans


def with_cell(rows: CsvRows, record: CsvRecord, place: int,
              value: str) -> CsvRecord:
    """
    1 件の 1 つの欄だけを書き換え, 他はバイト列のまま残す関数

    Parameters
    ----------
    rows: CsvRows
        件のある CSV
    record: CsvRecord
        件
    place: int
        書き換える欄の位置 (無い位置なら, 間に空の欄を足す)
    value: str
        書く値

    Returns
    ----------
    changed: CsvRecord
        書き換えた件

    Raises
    ----------
    ValueError
        文字コードで書けない値の場合と, 空白で区切る CSV に欄を足せない
        場合
    """
    # 行の終わりの文字は残す
    text = record.raw.decode(rows.encoding)
    body = re.sub(r"(\r\n|\r|\n)\Z", "", text)
    spans = cell_spans(body, rows.sep)
    added = quoted(value, rows.sep)
    if place < len(spans):
        first, last = spans[place]
    else:
        if rows.sep == " " and place > len(spans):
            raise ValueError("空白で区切る CSV には空の欄を書けません。")
        first = last = len(body)
        added = rows.sep * (place - len(spans) + 1) + added

    # 前後は読み直した文字ではなく, 元のバイト列から取る
    head = len(text[:first].encode(rows.encoding))
    tail = len(text[last:].encode(rows.encoding))
    raw = record.raw[:head] + added.encode(rows.encoding) + (
        record.raw[len(record.raw) - tail:]
    )
    changed = CsvRecord(raw, max(record.width, place + 1))

    return changed


def with_added(rows: CsvRows, record: CsvRecord,
               values: Sequence[str]) -> CsvRecord:
    """
    1 件の後ろに欄を足し, 元の欄はバイト列のまま残す関数

    Parameters
    ----------
    rows: CsvRows
        件のある CSV
    record: CsvRecord
        件 (欄が足りなければ, 間に空の欄を足す)
    values: Sequence[str]
        足す値

    Returns
    ----------
    longer: CsvRecord
        欄を足した件

    Raises
    ----------
    ValueError
        列の数より欄の多い件の場合, 文字コードで書けない値の場合と, 空白で
        区切る CSV に書けない値の場合
    """
    lacking = rows.width - record.width
    if lacking < 0 or (lacking and rows.sep == " "):
        raise ValueError("列の数と欄の数が合わない件です。")
    cells = "".join([
        rows.sep * lacking,
        *(rows.sep + quoted(value, rows.sep) for value in values)
    ])

    # 行の終わりの文字の前に足す
    end = re.search(r"(\r\n|\r|\n)?\Z", record.raw.decode(rows.encoding))
    tail = end.group().encode(rows.encoding)
    raw = record.raw[:len(record.raw) - len(tail)] + (
        cells.encode(rows.encoding) + tail
    )
    longer = CsvRecord(raw, rows.width + len(values))

    return longer


def in_utf8(rows: CsvRows) -> CsvRows:
    """
    CSV の中身を, 書いてある文字を変えずに UTF-8 で書き直す関数

    Parameters
    ----------
    rows: CsvRows
        元の CSV

    Returns
    ----------
    result: CsvRows
        UTF-8 の CSV (先頭の印は付けない)
    """
    def rewritten(raw: bytes) -> bytes:
        return raw.decode(rows.encoding).encode("utf-8")

    result = CsvRows(
        rewritten(rows.before),
        rows.header and CsvRecord(rewritten(rows.header.raw),
                                  rows.header.width),
        rewritten(rows.between),
        [CsvRecord(rewritten(record.raw), record.width)
         for record in rows.rows],
        rows.width, "utf-8", rows.sep
    )

    return result


def joined(rows: CsvRows, records: list[CsvRecord],
           header: Optional[CsvRecord]) -> bytes:
    """
    選んだ件を, 元の説明の行と列の名前の行の後につないだ中身を返す関数

    Parameters
    ----------
    rows: CsvRows
        元の CSV
    records: list[CsvRecord]
        書く件
    header: Optional[CsvRecord]
        列の名前の行 (無ければ None)

    Returns
    ----------
    raw: bytes
        ファイルの中身
    """
    raw = b"".join([
        rows.mark, rows.before, b"" if header is None else header.raw,
        rows.between, *(record.raw for record in records)
    ])

    return raw


def added_options(
    rows: CsvRows, options: dict, names: list[str], added: list[str]
) -> dict:
    """
    列を後ろに足した CSV を読む設定を返す関数

    Parameters
    ----------
    rows: CsvRows
        足す前の CSV
    options: dict
        足す前の読み込みの設定
    names: list[str]
        足す前の列の名前 (使う列の順)
    added: list[str]
        足した列の名前

    Returns
    ----------
    result: dict
        読み込みの設定 (列の名前の行から名前が決まるなら, 元のまま)
    """
    # 列の位置や名前を設定で決めている場合だけ, 足した列も設定に書く
    result: dict[str, Any] = dict(options)
    if not is_shaped(options) and options.get("header", "infer") is not None:
        return result
    places = options.get("columns")
    if places not in (None, "", []):
        result["columns"] = [
            *(int(place) for place in places),
            *(rows.width + order for order in range(len(added)))
        ]
    result["names"] = [*names, *added]
    if options.get("headers") not in (None, "", []):
        result["headers"] = [*options["headers"], *added]

    return result
