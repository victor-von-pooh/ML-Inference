"""
1 つの欄に書いてある数と日付を読む ml_inference.cell_forms のテスト
"""
from typing import Optional

import pandas as pd
import pytest

from ml_inference.cell_forms import (
    alike_cells, dated_cell, lost_part, read_cell, turned_days, unsure_digits
)
from ml_inference.row_links import loose_key, plain_text

# 書き方だけが違う, 同じ値の並び
SAME = [
    ("1021", "1,021", "1021.0", "1.021e3", "１，０２１", "+1021", "01021"),
    ("1021円", "¥1,021", "￥1021", "1,021 円", "１０２１円"),
    ("-300", "▲300", "△300", "−300", "-3e2"),
    ("3.5%", "3.50 ％"), ("20歳", "20 才"), ("3か月", "3ヶ月", "3カ月"),
    ("2026-04-04", "2026/4/4", "2026年4月4日", "2026.04.04", "令和8年4月4日",
     "R8.4.4", "2026-04-04(土)", "２０２６／４／４"),
    ("2026-04-04 15:30", "2026/4/4 15:30", "2026-04-04T15:30",
     "2026-04-04 午後3:30", "2026-04-04 3:30 PM", "2026年4月4日 15時30分"),
    ("2026-04-04T00:30:15+09:00", "2026-04-03T15:30:15Z",
     "2026-04-03 15:30:15+00:00", "2026-04-04 00:30:15 JST"),
    ("4/5/2026", "04/05/2026"), ("9:05", "09:05", "午前9:05", "9時05分"),
    ("TRUE", "true", "Ｔｒｕｅ")
]


@pytest.mark.parametrize("texts", SAME)
def test_writings_of_the_same_value(texts: tuple[str, ...]) -> None:
    """
    書き方だけが違う値が, 同じ種類の同じ値として読まれることを確かめる関数

    Parameters
    ----------
    texts: tuple[str, ...]
        同じ値の文字

    Returns
    ----------
    None
    """
    cells = [read_cell(text) for text in texts]
    assert None not in cells
    assert len({(cell.form, cell.key) for cell in cells if cell}) == 1


@pytest.mark.parametrize("text", [
    "不明", "店 a", "A-1021", "090-1234-5678", "2026-02-30", "2026-13-01",
    "10〜20", "1,02", "1.2.3.4", "25:00", "-", ".", "3 と 4", ""
])
def test_words_are_not_values(text: str) -> None:
    """
    数でも日付でもない文字と, 暦に無い日付を, 値として読まないことを確かめる
    関数

    Parameters
    ----------
    text: str
        書いてある文字

    Returns
    ----------
    None
    """
    assert read_cell(text) is None


@pytest.mark.parametrize("known, fresh, found, mixed", [
    # 前からある側に無い種類の書き方
    (["1021円"], ["1021"], ("1021", "1021円"), False),
    (["2026-04-04"], ["4/4"], ("4/4", "2026-04-04"), False),
    (["2026-04-04"], ["20260404"], ("20260404", "2026-04-04"), False),
    (["2026-04-04"], ["46116"], ("46116", "2026-04-04"), False),
    (["2026-04-04 10:30:15"], ["2026-04-04 10:30"],
     ("2026-04-04 10:30", "2026-04-04 10:30:15"), False),
    (["3%"], ["0.03"], ("0.03", "3%"), False),
    (["4/5/2026"], ["2026-05-04"], ("2026-05-04", "4/5/2026"), False),
    (["12千円"], ["12,000円"], ("12,000円", "12千円"), False),
    # 種類は違っても, 違う値
    (["3個"], ["3本"], None, False),
    (["1021円"], ["1022"], None, False),
    (["2026-04-05"], ["2026-05-04 00:00:00"], None, False),
    (["2026-04-04"], ["2026-04-04 00:00"], None, False),
    # どちらの種類も前からある
    (["1021円", "7"], ["1021"], None, True),
    # 種類が 1 つ
    (["1021", "不明"], ["1021.0", "1022"], None, False),
])
def test_cells_that_may_be_the_same(
    known: list[str], fresh: list[str], found: Optional[tuple[str, str]],
    mixed: bool
) -> None:
    """
    書き方の種類が違うだけで同じ値かもしれない組だけを見つけることを確かめる
    関数

    Parameters
    ----------
    known: list[str]
        前からある文字
    fresh: list[str]
        足す文字
    found: Optional[tuple[str, str]]
        見つかる組
    mixed: bool
        前からある種類どうしで, 同じかもしれない値があるか

    Returns
    ----------
    None
    """
    cells = {text: cell for text in (*known, *fresh)
             if (cell := read_cell(text)) is not None}
    assert alike_cells(known, fresh, cells) == (found, mixed)


@pytest.mark.parametrize("known, fresh, found", [
    (["2026-04-04 10:30:15"], ["2026-05-05 11:20"], ("秒", True)),
    (["2026-04-04 10:30"], ["2026-05-05 11:20:15"], ("秒", False)),
    (["2026-04-04 10:30"], ["2026-05-05"], ("時刻", True)),
    (["2026-04-04"], ["2026-05"], ("日", True)),
    (["10:30:15.25"], ["10:30:15"], ("秒より細かい時刻", True)),
    # 0 の秒は, 書いていなくても落ちていない
    (["2026-04-04 10:30:00"], ["2026-05-05 11:20"], None),
    # 秒の書いてある値が片方に 1 つでもあれば, 落ちたのではない
    (["2026-04-04 10:30:15"], ["2026-05-05 11:20", "2026-05-05 11:20:01"],
     None),
    # 10 個のうち 1 個だけに秒があれば, 3 つ続けて 0 になるのは偶然もある
    ([f"2026-04-04 10:30:{second:02}" for second in (15, *[0] * 9)],
     ["2026-05-05 11:20:00", "2026-05-05 11:21:00", "2026-05-05 11:22:00"],
     None),
    (["2026-04-04"], [], None),
])
def test_parts_that_are_lost(
    known: list[str], fresh: list[str], found: Optional[tuple[str, bool]]
) -> None:
    """
    片方の側にだけ無い時刻や秒を返し, 偶然 0 がそろっただけなら返さないことを
    確かめる関数

    Parameters
    ----------
    known: list[str]
        前からある日時
    fresh: list[str]
        足す日時
    found: Optional[tuple[str, bool]]
        無い所の名前と, 無いのが足す側か

    Returns
    ----------
    None
    """
    sides = [[cell for text in texts if (cell := read_cell(text))]
             for texts in (known, fresh)]
    assert lost_part(*sides) == found


def test_order_of_month_and_day() -> None:
    """
    13 以上の数がどちら側にあるかで, 月と日の順の違いを見つけることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def turned(known: str, fresh: str) -> Optional[tuple[str, str]]:
        return turned_days(*({text: read_cell(text)} for text in (
            known, fresh)))

    assert turned("4/25/2026", "25/4/2026") == ("4/25/2026", "25/4/2026")
    assert turned("25/4/2026", "4/25/2026") == ("4/25/2026", "25/4/2026")
    assert turned("4/25/2026", "5/26/2026") is None
    assert turned("4/5/2026", "25/4/2026") is None


@pytest.mark.parametrize("known, added, unsure", [
    ([["4901234567890"]], ["4.90123E+12"], {"4.90123E+12"}),
    ([["4.90123E+12"], ["7"]], ["4901234567890", "8"], {"4901234567890"}),
    ([["7"], ["4.90123E+12"]], ["4901234567890", "8"], {"4901234567890"}),
    ([["9.99999E+12"]], ["9999994567890", "10000004567890"],
     {"9999994567890"}),
    # 表によって落ち方が違う. 下の桁が 0 になった番号のある表は 1 つだけ
    ([["12345678901234500"], ["98765432109876543"]], ["12345678901234567"],
     {"12345678901234567"}),
    ([["12345678901234567"]], ["12345678901234500"], {"12345678901234500"}),
    # 切りのよい番号が 1 つあるだけの, 続いた番号
    ([[str(10 ** 17 + place) for place in range(9)]],
     [str(10 ** 17 + 500)], set()),
    # どちらの側も同じ落ち方
    ([["1.5e+20"]], ["1.7e+20"], set()),
    ([["12345678901234500"]], ["12345678901234600"], set()),
    # 桁数が違えば, 同じ番号ではない
    ([["4901234567890"]], ["4.90123E+9"], set()),
    # 測った小数
    ([["0.25", "1.5"]], ["2.5e-3"], set()),
])
def test_numbers_that_lost_digits(
    known: list[list[str]], added: list[str], unsure: set[str]
) -> None:
    """
    桁が落ちた番号と, 桁の落ちた番号の元かもしれない番号を返すことを確かめる
    関数

    Parameters
    ----------
    known: list[list[str]]
        表ごとの, 前からある番号
    added: list[str]
        足す番号
    unsure: set[str]
        言い切れない番号

    Returns
    ----------
    None
    """
    assert unsure_digits(known, added) == unsure


def test_dates_that_only_the_column_reads() -> None:
    """
    月の名前で書いた日付は, 列の読み込みが読んだ日時で補うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    cell = dated_cell("Jan 5, 2026 10:30", pd.Timestamp("2026-01-05 10:30"))
    assert cell.days == (26, 1, 5) and cell.clock == (10, 30)
    zoned = dated_cell("Jan 5, 2026 10:30 +09:00",
                       pd.Timestamp("2026-01-05 10:30", tz="Asia/Tokyo"))
    assert zoned.zoned and zoned.key != cell.key
    assert dated_cell("2026-01-05", pd.Timestamp("2026-01-05")) == read_cell(
        "2026/1/5")


def test_marks_are_made_plain() -> None:
    """
    形の同じ記号と見えない文字の違いだけをそろえ, 違う言葉はそろえないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for texts in (("10〜20", "10～20", "10~20"), ("a−b", "a-b", "a－b", "a–b"),
                  ("“a”", '"a"', "＂a＂"), ("‘a’", "'a'"),
                  ("a\u200bb", "ab", "\ufeffab", "a\u00adb"),
                  ("a \u3000 b", " a b ")):
        assert len({plain_text(text) for text in texts}) == 1
    for one, two in (("山田 太郎", "山田太郎"), ("コーヒー", "コ-ヒ-"),
                     ("090-1234", "0901234")):
        assert loose_key(one) != loose_key(two)
    assert loose_key("\u200b") is None
