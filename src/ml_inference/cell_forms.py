"""
表の 1 つの欄に書いてある数と日付を, 書き方の違いに依らずに読む

「不明」などが 2 割を超えて混ざった列は, 数の列にも日付の列にもならず, 書いてある
文字のまま読まれる. 文字のままでは, 1021 と 1,021 が違う値に見える. そこで, 欄ごと
に書き方の種類と値を読む. 種類が同じなら, 値を比べれば同じ値かが決まる. 種類が違え
ば (1021 と 1021 円, 10:30:15 と 10:30), 同じ値を書き直したものかもしれない, とまで
しか分からない. 時刻や番号の桁が書き出すときに落ちていないかも, 書いてある文字から
調べる
"""
import re
from bisect import bisect_right
from datetime import date, datetime, timedelta
from itertools import accumulate, chain
from typing import Any, Callable, NamedTuple, Optional, Sequence

import numpy as np

from ml_inference.class_labels import number_name
from ml_inference.evaluation import LARGEST
from ml_inference.row_links import plain_text

# 真偽値の文字 (小文字にしたもの) と, 数で書いたときの値
BOOLEANS = {"true": "1", "false": "0"}

# 前に付く通貨の記号と, 後ろに付けたときの単位 (Shift_JIS では ¥ が \ になる)
MONEY = {"¥": "円", "\\": "円", "$": "ドル", "€": "ユーロ", "£": "ポンド"}

# 桁を変えて書き直されることのある単位 (3% と 0.03, 1.2 万円と 12,000 円)
SCALED = ("%", "千円", "万円", "百万円", "億円")

# 桁を変えて書き直しても, 同じ金額になりうる単位
YEN = {"円", "千円", "万円", "百万円", "億円"}

# 字だけが違う同じ単位
SAME_UNITS = {"才": "歳", "名": "人", "ヶ月": "か月", "ヵ月": "か月",
              "カ月": "か月", "ケ月": "か月"}

# 数の後ろに付く単位
UNITS = (
    *SCALED, "円", "ドル", "ユーロ", "ポンド", "個", "件", "人", "名", "本", "回",
    "点", "歳", "才", "冊", "台", "枚", "杯", "匹", "着", "箱", "袋", "年", "か月",
    "ヶ月", "ヵ月", "カ月", "ケ月", "月", "週間", "日", "時間", "分", "秒", "階",
    "番", "号", "位", "度", "°c", "kg", "mg", "g", "t", "km", "cm", "mm", "m",
    "m2", "ml", "l"
)

# 数字
FIGURE = re.compile(r"\d")

# 数 (桁区切り, 通貨の記号, 単位, 指数の付いたもの. ▲ と △ は会計の表の負の数)
NUMBER = re.compile(
    r"([-+▲△]?) ?([¥\\$€£]?) ?(-?)(\d{1,3}(?:,\d{3})+|\d*)(\.\d*)?"
    rf"(e[-+]?\d+)? ?({'|'.join(map(re.escape, UNITS))})?", re.IGNORECASE
)

# 文字の終わりにある時刻と時差
CLOCK = re.compile(
    r"(?<![\d:.])(午前|午後|AM|PM)? ?(?<![\d:.])(\d{1,2})"
    r"(?::(\d{2})(?::(\d{2})(?:[.,](\d+))?)?"
    r"| ?時(?: ?(\d{1,2}) ?分(?: ?(\d{1,2}) ?秒)?)?)"
    r" ?(AM|PM)? ?(Z|UTC|GMT|JST|[-+]\d{2}(?::?\d{2})?)?$", re.IGNORECASE
)

# 日付の後ろに付く曜日
WEEKDAY = re.compile(
    r" ?(?:\([月火水木金土日](?:曜日?)?\)|[月火水木金土日]曜日?)$"
)

# 元号の 1 年の前の年
ERAS = {"令和": 2018, "R": 2018, "平成": 1988, "H": 1988, "昭和": 1925,
        "S": 1925}

# 年から書いた日付, 年と月だけの日付, 年で終わる日付, 月と日だけの日付
YEAR = r"(?:(令和|平成|昭和|[RHS]) ?(元|\d{1,2})|(\d{4})) ?"
FROM_YEAR = re.compile(
    YEAR + r"[-/.年] ?(\d{1,2}) ?[-/.月] ?(\d{1,2}) ?日?", re.IGNORECASE
)
TO_MONTH = re.compile(YEAR + r"[-/年] ?(\d{1,2}) ?月?", re.IGNORECASE)
TO_YEAR = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})")
NO_YEAR = re.compile(r"(\d{1,2})(?:/| ?月 ?)(\d{1,2}) ?日?")

# 数字だけで書いた日付と日時 (20260404, 202604041030)
JOINED_DAY = re.compile(r"((?:19|20)\d{2})(\d{2})(\d{2})(?:(\d{2})(\d{2}))?"
                        r"(\d{2})?")

# 表計算ソフトが日付を数で書くときの 0 の日と, 日付とみなす数の範囲
FIRST_DAY = date(1899, 12, 30)
DAY_NUMBERS = range(20_000, 60_000)

# 日付とみなす年の範囲
YEARS = range(1800, 2201)

# 書き出すときに落ちることのある所の名前
PARTS = ("日", "時刻", "分", "秒", "秒より細かい時刻")

# 片方の側だけどの値も 0 なのは偶然, とはみなさない見込みの上限
CHANCE = 0.05

# 桁が落ちたかもしれない数のある列 (指数の付いた数か, 16 桁以上の数)
SHORTENED = re.compile(r"\d[eEｅＥ][+＋]?\d|\d{16}")

# 表計算ソフトが数で持てる桁数. 後ろの桁は 0 になる
KEPT_DIGITS = 15

# 小数で読んで書いた番号の桁数の下限 (これより短ければ, 丸めて書いた数)
FLOAT_DIGITS = 15


class Cell(NamedTuple):
    # 書き方の種類 (同じ種類の値は key で比べられる)
    form: str
    # 種類の中で, 書き方の違いを除いた値
    key: str
    # 単位を除いた数 (日時なら空)
    amount: str = ""
    # 年の下 2 桁, 月, 日 (年の無い日付は月と日. 日付が無ければ空)
    days: tuple[int, ...] = ()
    # 書いてある所までの時, 分, 秒, ナノ秒
    clock: tuple[int, ...] = ()
    # 年で終わる日付の, 1 つ目と 2 つ目の数
    turn: tuple[int, ...] = ()
    # 時差が付いているか
    zoned: bool = False


class Digits(NamedTuple):
    # 番号の値 (正負は見ない)
    value: int
    # 書いてある, いちばん下の桁の大きさ
    step: int
    # 桁の落ち方の種類 (全ての桁が書いてあれば空)
    kind: str


def read_number(plain: str) -> Optional[Cell]:
    """
    数の欄を読む関数

    Parameters
    ----------
    plain: str
        plain_text の文字

    Returns
    ----------
    cell: Optional[Cell]
        読んだ値 (数だけの欄でなければ None)
    """
    found = NUMBER.fullmatch(plain)
    if found is None:
        return None
    sign, money, inner, digits, part, power, unit = found.groups()
    if not digits and not (part or ".").strip("."):
        return None
    minus = sign in ("-", "▲", "△") or bool(inner)
    bare = "".join([
        "-" if minus else "", digits.replace(",", ""), part or "", power or ""
    ])
    amount = number_name(bare) or bare
    unit = MONEY.get(money) or (unit or "").lower()
    unit = SAME_UNITS.get(unit, unit)
    cell = Cell(f"数{unit}", f"{amount}{unit}", amount)

    return cell


def split_clock(plain: str) -> tuple[str, tuple[int, ...], Optional[int]]:
    """
    文字の終わりにある時刻を切り離す関数

    Parameters
    ----------
    plain: str
        plain_text の文字

    Returns
    ----------
    found: tuple[str, tuple[int, ...], Optional[int]]
        時刻の前の文字, 書いてある所までの時刻 (無いか, 時刻として読めなければ
        空) と, 時差の分 (無ければ None)
    """
    found = CLOCK.search(plain)
    if found is None:
        return plain, (), None
    first, hour, minute, second, part, minute2, second2, last, zone = (
        found.groups()
    )
    hours = int(hour)
    half = (first or last or "").upper()
    if half in ("午後", "PM") and hours < 12:
        hours += 12
    if half in ("午前", "AM") and hours == 12:
        hours = 0
    written = [minute or minute2, second or second2,
               part and part[:9].ljust(9, "0")]
    clock = (hours, *(int(value) for value in written if value is not None))
    if hours > 23 or max(clock[1:3], default=0) > 59:
        return plain, (), None
    offset = None
    if zone:
        digits = re.sub(r"\D", "", zone).ljust(4, "0")
        offset = 540 if zone.upper() == "JST" else (
            int(digits[:2]) * 60 + int(digits[2:4])
        ) * (-1 if zone.startswith("-") else 1)
    rest = plain[:found.start()].rstrip("Tt ,")

    return rest, clock, offset


def valid_day(year: int, month: int, day: int) -> bool:
    """
    暦にある日付かを返す関数

    Parameters
    ----------
    year: int
        年
    month: int
        月
    day: int
        日

    Returns
    ----------
    valid: bool
        YEARS の年の, 暦にある日付か
    """
    try:
        valid = date(year, month, day).year in YEARS
    except ValueError:
        return False

    return valid


def read_day(text: str) -> Optional[tuple[Cell, Optional[date]]]:
    """
    日付の文字を読む関数

    Parameters
    ----------
    text: str
        時刻を除いた文字

    Returns
    ----------
    found: Optional[tuple[Cell, Optional[date]]]
        読んだ値と, 決まるなら日付 (日付でなければ None)
    """
    text = WEEKDAY.sub("", text)
    whole = FROM_YEAR.fullmatch(text)
    found = whole or TO_MONTH.fullmatch(text)
    if found is not None:
        era, count, year, month, *day = found.groups()
        numbers = (
            int(year) if year else ERAS[era.upper()] + int(
                "1" if count == "元" else count
            ), int(month), int(day[0]) if day else 1
        )
        if not valid_day(*numbers):
            return None
        known = date(*numbers)
        cell = Cell("Y" if whole else "YM", known.isoformat(),
                    days=(known.year % 100, known.month, known.day))
        return cell, known

    # 月と日のどちらが先かは, 1 つの値だけでは決まらない
    found = TO_YEAR.fullmatch(text)
    if found is not None:
        first, mark, second, last = found.groups()
        one, two, end = int(first), int(second), int(last)
        year = end if len(last) == 4 else 2000 + end
        orders = [(year, one, two), (year, two, one)]
        if len(last) == 2:
            orders.append((2000 + one, two, end))
        if not any(valid_day(*order) for order in orders):
            return None
        shape = mark.join(["9", "9", "Y" if len(last) == 4 else "9"])
        cell = Cell(
            shape, mark.join(map(str, (one, two, end))),
            days=(end % 100, one, two),
            turn=(one, two) if len(last) == 4 or mark == "/" else ()
        )
        return cell, None
    found = NO_YEAR.fullmatch(text)
    if found is None:
        return None
    one, two = map(int, found.groups())
    if not (valid_day(2000, one, two) or valid_day(2000, two, one)):
        return None
    shape = "9/9" if "/" in text else "9月9日"
    cell = Cell(shape, shape.replace("9", "{}").format(one, two),
                days=(one, two))

    return cell, None


def moment_key(day: str, clock: Sequence[int], zone: str) -> str:
    """
    日時の値を, 時刻をどこまで書いたかに依らない文字にする関数

    Parameters
    ----------
    day: str
        日付の文字 (無ければ空)
    clock: Sequence[int]
        書いてある所までの時, 分, 秒, ナノ秒
    zone: str
        時差の文字 (無ければ空)

    Returns
    ----------
    key: str
        日時の文字. 0 時は, 時刻の無い日付と同じ文字にする
    """
    hour, minute, second, part = (*clock, 0, 0, 0, 0)[:4]
    key = day
    if any(clock) or zone or not day:
        key += f" {hour:02}:{minute:02}:{second:02}"
        key += f".{part:09}".rstrip("0") if part else ""
    key = f"{key}{zone}".strip()

    return key


def read_moment(plain: str) -> Optional[Cell]:
    """
    日付か時刻の欄を読む関数

    Parameters
    ----------
    plain: str
        plain_text の文字

    Returns
    ----------
    cell: Optional[Cell]
        読んだ値 (日付と時刻だけの欄でなければ None). 時差のある日時は, 世界時
        にそろえる
    """
    rest, clock, offset = split_clock(plain)
    found = read_day(rest) if rest else None
    if found is None and (rest or not clock):
        return None
    cell, day = found or (Cell("時刻", ""), None)
    zone = ""
    if offset is not None:
        zone = f"{offset:+}"
        if day is not None:
            hour, minute = (*clock, 0)[:2]
            moved = datetime(day.year, day.month, day.day, hour, minute) - (
                timedelta(minutes=offset)
            )
            clock = (moved.hour, moved.minute, *clock[2:])[:max(len(clock), 2)]
            cell = cell._replace(
                key=moved.date().isoformat(),
                days=(moved.year % 100, moved.month, moved.day)
            )
            zone = "Z"
    cell = cell._replace(
        form=f"{cell.form}{len(clock)}",
        key=moment_key(cell.key, clock, zone), clock=clock,
        zoned=offset is not None
    )

    return cell


def read_cell(text: str) -> Optional[Cell]:
    """
    欄に書いてある数, 日付, 真偽値を読む関数

    Parameters
    ----------
    text: str
        書いてある文字

    Returns
    ----------
    cell: Optional[Cell]
        読んだ値 (どれでもなければ None)
    """
    plain = plain_text(text)
    word = plain.lower()
    if word in BOOLEANS:
        return Cell("真偽値", word, BOOLEANS[word])
    if FIGURE.search(plain) is None:
        return None
    cell = read_number(plain) or read_moment(plain)

    return cell


def dated_cell(text: str, time: Any) -> Cell:
    """
    日付の列の欄を, 列の読み込みが読んだ日時で補って読む関数

    Parameters
    ----------
    text: str
        書いてある文字
    time: Any
        列の読み込みが読んだ日時 (pd.Timestamp)

    Returns
    ----------
    cell: Cell
        読んだ値 (Jan 5, 2026 のように read_cell が読まない日付も読む)
    """
    cell = read_cell(text)
    if cell is None or not (cell.days or cell.clock):
        zoned = time.tzinfo is not None
        time = time.tz_convert("UTC") if zoned else time
        clock = (time.hour, time.minute, time.second,
                 time.microsecond * 1000 + time.nanosecond)
        depth = len(split_clock(plain_text(text))[1])
        cell = Cell(
            f"a{depth}", moment_key(time.strftime("%Y-%m-%d"), clock,
                                    "Z" if zoned else ""),
            days=(time.year % 100, time.month, time.day),
            clock=clock[:depth], zoned=zoned
        )

    return cell


def as_day(cell: Cell) -> Cell:
    """
    日付のある列の, 日付かもしれない数を日付にする関数

    Parameters
    ----------
    cell: Cell
        読んだ値

    Returns
    ----------
    dated: Cell
        数字だけで書いた日付か, 表計算ソフトの日付の数なら, その日付. ほかは
        渡した値のまま
    """
    if cell.form != "数":
        return cell
    found = JOINED_DAY.fullmatch(cell.amount)
    if found is not None:
        year, month, day, *clock = found.groups()
        numbers = int(year), int(month), int(day)
        if not valid_day(*numbers):
            return cell
        return cell._replace(
            days=(numbers[0] % 100, *numbers[1:]),
            clock=tuple(int(value) for value in clock if value is not None)
        )
    whole = cell.amount.split(".")[0]
    if not whole.isdecimal() or int(whole) not in DAY_NUMBERS:
        return cell
    day = FIRST_DAY + timedelta(days=int(whole))
    dated = cell._replace(days=(day.year % 100, day.month, day.day))

    return dated


def rough_values(cells: dict[str, Cell]) -> dict[str, str]:
    """
    書き方の種類が違っても, 同じ値かもしれなければ同じになる値を返す関数

    Parameters
    ----------
    cells: dict[str, Cell]
        1 つの列の, 書いてある文字から読んだ値

    Returns
    ----------
    rough: dict[str, str]
        書いてある文字から, 単位や, 列の中で書いていない値のある時刻の所を
        除いた値. 月と日のどちらが先か分からない日付があれば, その順も見ない
    """
    # 日付のある列では, 数字だけの日付も日付として比べる
    if any(cell.days for cell in cells.values()):
        cells = {text: as_day(cell) for text, cell in cells.items()}
    depth = {
        dated: min((len(cell.clock) for cell in cells.values()
                    if not cell.amount and bool(cell.days) == dated),
                   default=0) for dated in (False, True)
    }
    if any(cell.amount and cell.days for cell in cells.values()):
        depth[True] = 0
    yearless = any(len(cell.days) == 2 for cell in cells.values())
    turned = any(cell.form.startswith("9") for cell in cells.values())
    scaled = any(cell.form[1:] in SCALED for cell in cells.values()
                 if cell.amount)

    rough = {}
    for text, cell in cells.items():
        if cell.days or cell.clock:
            days = cell.days[-2:] if yearless else cell.days
            days = tuple(sorted(days)) if turned else days
            parts = (*days, "", *cell.clock[:depth[bool(cell.days)]])
        elif scaled:
            mantissa = cell.amount.lower().split("e")[0]
            parts = ("数", re.sub(r"\D", "", mantissa).strip("0"))
        else:
            parts = ("数", cell.amount)
        rough[text] = " ".join(map(str, parts))

    return rough


def part_marks(cells: Sequence[Cell]) -> tuple[np.ndarray, np.ndarray]:
    """
    日時の値ごとに, PARTS のどこまで書いてあり, どこが 0 でないかを返す関数

    Parameters
    ----------
    cells: Sequence[Cell]
        日付か時刻の値

    Returns
    ----------
    found: tuple[np.ndarray, np.ndarray]
        値ごとの, PARTS の順の, 書いてあるかと, そこから下が 0 (日なら 1 日) で
        ないか
    """
    written = np.array([
        [not cell.form.startswith("YM"),
         *(len(cell.clock) > place for place in range(4))] for cell in cells
    ], dtype=bool)
    filled = np.array([
        [cell.days[-1:] != (1,), *(
            any(cell.clock[place:]) for place in range(4)
        )] for cell in cells
    ], dtype=bool)

    return written, filled


def lost_part(
    known: Sequence[Cell], fresh: Sequence[Cell]
) -> Optional[tuple[str, bool]]:
    """
    片方の側にだけ無い, 時刻や秒などを返す関数

    秒を書いていない表に書き出すと, 同じ行でも秒が落ちて違う日時になる

    Parameters
    ----------
    known: Sequence[Cell]
        前からある側の, 違う日時の値
    fresh: Sequence[Cell]
        足す側の, 違う日時の値

    Returns
    ----------
    found: Optional[tuple[str, bool]]
        PARTS の名前と, 無いのが足す側か (どちらの側にもあるか, 偶然 0 がそろっ
        ただけかもしれなければ None)
    """
    if not known or not fresh:
        return None
    sides = [part_marks(known), part_marks(fresh)]
    for place, name in enumerate(PARTS):
        for lacking in (True, False):
            (written, filled), (other, others) = (
                sides if lacking else sides[::-1]
            )
            share = filled[:, place].mean()
            if not share or others[:, place].any():
                continue

            # 日は, 書いてあるなら月の初めの日にそろうことがある
            unwritten = written[:, place].all() and not other[:, place].any()
            if unwritten or (
                place and (1 - share) ** len(others) < CHANCE
            ):
                return name, lacking

    # 片方の側だけに無い所は無い
    return None


def turned_days(
    known: dict[str, Cell], fresh: dict[str, Cell]
) -> Optional[tuple[str, str]]:
    """
    月から書いた日付と日から書いた日付が, 前からある側と足す側に分かれているか
    を調べる関数

    Parameters
    ----------
    known: dict[str, Cell]
        前からある側の, 書いてある文字から読んだ値
    fresh: dict[str, Cell]
        足す側の, 書いてある文字から読んだ値

    Returns
    ----------
    found: Optional[tuple[str, str]]
        月から書いた値と日から書いた値の例 (分かれていないか, どちらの数も 12
        以下で分からなければ None)
    """
    def first(cells: dict[str, Cell], place: int) -> Optional[str]:
        return next((text for text, cell in cells.items()
                     if cell.turn and cell.turn[place] > 12), None)

    # 2 つ目の数が 13 以上なら月から, 1 つ目が 13 以上なら日から書いてある
    for months, days in ((known, fresh), (fresh, known)):
        found = first(months, 1), first(days, 0)
        if None not in found:
            return found

    # 分かれていないか, 分からない
    return None


def read_digits(text: str) -> Optional[Digits]:
    """
    整数の番号の, 書いてある桁を読む関数

    Parameters
    ----------
    text: str
        書いてある文字

    Returns
    ----------
    digits: Optional[Digits]
        番号の値と, 桁の落ち方 (整数でないか, 単位の付いた数なら None)
    """
    found = NUMBER.fullmatch(plain_text(text))
    if found is None or found[2] or found[7] or not found[4]:
        return None
    bare, part = found[4].replace(",", ""), (found[5] or "")[1:]
    power = int((found[6] or "e0")[1:])
    if not 0 <= power <= 60:
        return None
    value, below = divmod(int(bare + part) * 10 ** power, 10 ** len(part))
    if below:
        return None

    # 小数にして書くと 2 ** 53 より下の桁が, 指数で書くと書いていない桁が落ちる
    step, kind = 1, ""
    if power > len(part):
        step, kind = 10 ** (power - len(part)), "丸めた数"
    if value >= LARGEST and (found[5] or found[6]) and (
        not kind or len(bare) + len(part) >= FLOAT_DIGITS
    ):
        step, kind = int(np.spacing(float(value))), "小数"
    digits = Digits(value, step, kind)

    return digits


def cut_steps(found: dict[str, Digits]) -> dict[int, int]:
    """
    表計算ソフトが下の桁を 0 にしたかもしれない番号の, 残った桁の大きさを返す
    関数

    Parameters
    ----------
    found: dict[str, Digits]
        1 つの表の番号

    Returns
    ----------
    steps: dict[int, int]
        番号の値から, 残ったいちばん下の桁の大きさ. KEPT_DIGITS より長い番号の
        半分より多くで下の桁が 0 でなければ, 偶然 0 になった番号とみなして空
    """
    steps = {
        value: 10 ** (len(str(value)) - KEPT_DIGITS)
        for value, _, kind in found.values()
        if not kind and len(str(value)) > KEPT_DIGITS
    }
    cut = {value: step for value, step in steps.items() if not value % step}
    if len(cut) < len(steps) / 2:
        return {}

    return cut


def numbered(texts: Sequence[str]) -> dict[str, Digits]:
    """
    番号の欄を全て読む関数

    Parameters
    ----------
    texts: Sequence[str]
        1 つの表の, 違う文字

    Returns
    ----------
    found: dict[str, Digits]
        書いてある文字から, 番号の値と桁の落ち方
    """
    found = {text: digits for text, digits in zip(
        texts, map(read_digits, texts)
    ) if digits is not None}

    # 小数で書いた番号のある表では, 桁の短い数 (1e+17) も丸めたのではない
    if any(digits.kind == "小数" for digits in found.values()):
        found = {
            text: digits if not digits.kind or digits.value < LARGEST else (
                Digits(digits.value, int(np.spacing(float(digits.value))),
                       "小数")
            ) for text, digits in found.items()
        }

    return found


def span_finder(
    spans: Sequence[tuple[int, int]]
) -> Callable[[int, int], bool]:
    """
    番号の範囲が, 並べた範囲のどれかと重なるかを返す関数を作る関数

    Parameters
    ----------
    spans: Sequence[tuple[int, int]]
        範囲の初めと終わりの番号

    Returns
    ----------
    meets: Callable[[int, int], bool]
        初めと終わりの番号を渡すと, 重なるかを返す関数
    """
    ordered = sorted(spans)
    starts = [start for start, _ in ordered]
    ends = list(accumulate((end for _, end in ordered), max))

    def meets(start: int, end: int) -> bool:
        place = bisect_right(starts, end) - 1
        return place >= 0 and ends[place] >= start

    return meets


def unsure_digits(
    known: Sequence[Sequence[str]], added: Sequence[str]
) -> set[str]:
    """
    桁が落ちているために, 前からある番号と同じ番号かを言い切れない文字を返す
    関数

    Parameters
    ----------
    known: Sequence[Sequence[str]]
        学習に渡したデータと今の評価の, 違う文字 (桁の落ち方は表ごとに違う)
    added: Sequence[str]
        足すデータの, 違う文字

    Returns
    ----------
    unsure: set[str]
        added のうち言い切れないもの. どちらの側も同じ落ち方なら, 落ちた後の
        値どうしを比べられるので入れない (1.5e+20 のような測った値の列)
    """
    if not any(map(SHORTENED.search, chain(added, *known))):
        return set()

    # 前からある番号の桁数ごとの落ち方と, 落ちる前にありえた範囲 (丸めた番号,
    # 下の桁が 0 になった番号, 全ての桁が書いてある番号)
    kinds: dict[int, set[str]] = {}
    rounded, cut, whole = [], [], []
    for texts in known:
        old = numbered(texts)
        steps = cut_steps(old)
        for value, step, kind in set(old.values()):
            kinds.setdefault(len(str(value)), set()).add(kind)
            if kind:
                rounded.append((value - step // 2, value + step // 2))
                continue
            whole.append((value, value))
            if value in steps:
                cut.append((value + 1, value + steps[value] - 1))
    in_rounded, in_cut, in_whole = map(span_finder, (rounded, cut, whole))
    new = numbered(added)
    steps = cut_steps(new)

    def doubtful(digits: Digits) -> bool:
        value, _, kind = digits
        if kind:
            # 丸めて桁が上がることがあるので, 1 つ少ない桁数も見る
            count = len(str(value))
            return bool((kinds.get(count, set()) | kinds.get(
                count - 1, set()
            )) - {kind})
        if value not in steps:
            return in_rounded(value, value) or in_cut(value, value)
        end = value + steps[value] - 1
        return in_rounded(value, end) or in_whole(value + 1, end)

    unsure = {text for text, digits in new.items() if doubtful(digits)}

    return unsure


def may_match(form: str, other: str) -> bool:
    """
    違う種類の書き方が, 同じ値を書き直したものでありうるかを返す関数

    Parameters
    ----------
    form: str
        書き方の種類
    other: str
        もう 1 つの種類

    Returns
    ----------
    possible: bool
        ありうるか (3 個と 3 本のように, 違う単位が書いてあれば違う値)
    """
    if form == other:
        return False
    units = {name[1:] for name in (form, other) if name.startswith("数")}
    possible = len(units) < 2 or "" in units or units <= YEN

    return possible


def alike_cells(
    known: Sequence[str], fresh: Sequence[str], cells: dict[str, Cell]
) -> tuple[Optional[tuple[str, str]], bool]:
    """
    書き方の種類が違うだけで, 同じ値かもしれない文字を探す関数

    Parameters
    ----------
    known: Sequence[str]
        前からある側の, 違う文字
    fresh: Sequence[str]
        足す側だけにある, 違う文字
    cells: dict[str, Cell]
        書いてある文字から読んだ値 (数でも日付でもない文字は無い)

    Returns
    ----------
    found: tuple[Optional[tuple[str, str]], bool]
        前からある側に無い種類の書き方で, 前からある値と同じかもしれない足す側の
        文字と, その前からある文字 (無ければ None) と, 前からある側にもある種類
        どうしで, 同じかもしれない値があるか
    """
    if len({cell.form for cell in cells.values()}) < 2:
        return None, False
    rough = rough_values(cells)
    forms = {cells[text].form for text in known if text in cells}

    # おおまかな値と種類ごとに, 違う値を 2 つまで残せば, 違う値があるかが分かる
    groups: dict[str, dict[str, dict[str, str]]] = {}
    mixed = False
    for place, texts in enumerate((known, fresh)):
        for text in texts:
            if text not in cells:
                continue
            form, key = cells[text][:2]
            group = groups.setdefault(rough[text], {})
            other = next((
                example for name, examples in group.items()
                if may_match(name, form)
                for value, example in examples.items() if value != key
            ), None)
            if other is not None and form not in forms:
                return (text, other), mixed
            mixed |= other is not None
            if not place and len(group.setdefault(form, {})) < 2:
                group[form].setdefault(key, text)

    return None, mixed
