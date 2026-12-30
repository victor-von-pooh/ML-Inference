"""
列の値が書き換わった行と, モデルの読めない値や前処理をかけられない値のあるデー
タを, add_evaluation_items がどう扱うかのテスト
"""
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import ml_eda
import numpy as np
import pandas as pd
import pytest
from test_add_items import (
    HEADER, NONE, RECIPE, Case, added, check_measures, lines_of, new_line,
    prepared
)
from test_added_writings import quoted_line
from test_set_aside import (
    SIGN, SPLIT, bundle_from, dropping, ids_in, signed_rows, text_bundle,
    write_lines
)

from ml_inference import ModelDataError, add_items, set_aside_rows


def rewritten(lines: list[str], place: int, text: str) -> list[str]:
    """
    1 つの列の値を全て書き換えた行を返す関数

    Parameters
    ----------
    lines: list[str]
        CSV の行
    place: int
        書き換える列の位置
    text: str
        新しい値 ({} には行の位置が入る)

    Returns
    ----------
    changed: list[str]
        書き換えた行
    """
    changed = []
    for number, line in enumerate(lines):
        row = line.split(",")
        row[place] = text.format(number)
        changed.append(",".join(row))

    return changed


@pytest.mark.parametrize("name", [
    "unused", "corrected", "input", "blank", "number"
])
def test_rows_with_a_rewritten_column(tmp_path: Path, name: str) -> None:
    """
    1 つの列だけが書き換わった表を足しても, 学習に使った行も今の評価の行も入ら
    ず, 新しい行だけが入ることを, どのモデルも使わない日付, 正解も直した場合,
    予測に使う数, 空になった列, 番号の列で確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        場合の名前

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    old = [*lines_of(case.rest), *lines_of(case.evaluation)]
    changed = rewritten(old, *{
        "input": (4, "9.{:03d}"), "blank": (3, ""), "number": (0, "7{:03d}")
    }.get(name, (2, "2027-01-15")))
    if name == "corrected":
        changed = [f"{line[:-1]}{1 - int(line[-1])}" for line in changed]
    fresh = [new_line(place) for place in range(5)]
    source = write_lines(tmp_path / "new.csv", HEADER, [*changed, *fresh])
    result = added(case, "more", source)

    # 外した行の方が多くても, 新しい行の偏りではないので足す
    assert result["left_out"] == {**NONE, "undecided": len(old)}
    assert result["notes"] == [
        add_items.ALIKE.format(len(old)) + add_items.ALIKE_NEXT[1]
    ]
    side = result["evaluation"]
    assert lines_of(side) == [*lines_of(case.evaluation), *fresh]
    check_measures(case, side)

    # 新しい行の半分より多くを外すなら断り, 新しい行が無ければ理由に書く
    blank = [new_line(place, y="") for place in range(10, 16)]
    write_lines(source, HEADER, [*changed, *fresh, *blank])
    assert added(case, "blank", source)["reason"] == add_items.BIASED
    write_lines(source, HEADER, changed)
    refused = added(case, "none", source)
    assert refused["reason"] == add_items.UNUSABLE.format(len(old))
    assert "もうある行とほとんど同じ" in refused["reason"]
    assert refused["notes"] == [
        add_items.ALIKE.format(len(old)) + add_items.ALIKE_NEXT[0]
    ]


def test_new_rows_with_a_known_answer(tmp_path: Path) -> None:
    """
    数の正解が前からある行の 1 つと同じだけの新しい行は, 外さないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, [f"{number},{x},{100 * x:.1f}"
                               for number, x in signed_rows()], "id,x,y", {
        "target": "y", "task": "classification", "steps": [
            {"op": "condition", "column": "y", "compare": ">", "value": 0,
             "positive": "高い", "negative": "低い"}, *dropping("id")
        ]
    })
    known = [line.split(",")[2] for line in lines_of(case.rest)]
    source = write_lines(tmp_path / "new.csv", "id,x,y", [
        f"90{place},{float(y) / 100 + 0.0125},{y}"
        for place, y in enumerate(known[:3])
    ])
    result = added(case, "more", source)
    assert result["added"] == 3 and result["left_out"] == NONE


def test_groups_that_are_renamed(tmp_path: Path) -> None:
    """
    人ごとに分けて学習したモデルでは, 人の番号が同じ形で書き直されていても前から
    ある行を足さず, 使う人が番号の列を選んでも, 番号のほかが全て同じ行は足さず,
    次にすることを知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, recipe={**RECIPE, "split": {
        **SPLIT, "method": "group", "column": "person"
    }})
    old = lines_of(case.rest)
    fresh = [new_line(place) for place in range(5)]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *(line.replace(",P", ",Q") for line in old), *fresh
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "undecided": len(old)}
    assert lines_of(result["evaluation"])[-5:] == fresh
    chosen = added(case, "chosen", source, key_columns=["person"])
    assert chosen["left_out"] == result["left_out"]
    assert lines_of(chosen["evaluation"])[-5:] == fresh
    assert chosen["notes"] == [
        add_items.RENEWED.format(len(old), "person")
    ]


def test_columns_of_the_other_model(tmp_path: Path) -> None:
    """
    前のモデルだけが学習に使った行は, 次のモデルの正解も書き換わっていても外し,
    正解は違う列に数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,w,y,z"
    lines = [f"{place},{place / 8},{(place * 7) % 120},{place % 2},"
             f"{place // 2 % 2}" for place in range(120)]
    recipe = {**RECIPE, "steps": dropping("id", "w", "z")}
    case = prepared(tmp_path, lines[:60], header, recipe)
    later = write_lines(tmp_path / "later.csv", header, lines[60:])
    following = bundle_from(tmp_path, "later", later, {
        "target": "z", "task": "classification", "steps": dropping("id", "w",
                                                                   "y")
    }, SIGN)
    old = lines_of(case.rest)
    fresh = ["901,20.5,901,1,1", "902,20.25,902,0,1"]
    source = write_lines(tmp_path / "new.csv", header, [
        *rewritten(rewritten(old, 0, "7{:02d}"), 4, "1"), *fresh
    ])
    models = [case.models()[0], {"bundle": following, "path": later}]
    for name, order in (("a", 1), ("b", -1)):
        result = added(case, name, source, models=models[::order])
        assert result["left_out"] == {**NONE, "undecided": len(old)}
        assert lines_of(result["evaluation"])[-2:] == fresh


def test_tables_that_cannot_tell(tmp_path: Path) -> None:
    """
    番号のほかは値の種類の少ない表では, 番号を書き直した行を見分けられないこと
    を, 番号の列を選んだときも知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,q,x,y"
    case = prepared(tmp_path, [
        f"{number},{place % 5},{(place % 8 - 3.5) / 2},{int(place % 8 > 3)}"
        for place, (number, _) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": dropping("id", "q")})
    old = lines_of(case.rest)
    source = write_lines(tmp_path / "new.csv", header,
                         [*rewritten(old[:3], 0, "7{:03d}"), *old])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": len(old)}
    assert result["added"] == 3
    assert result["notes"] == [add_items.BLURRED + add_items.BLURRED_NEXT[1]]
    keyed = added(case, "keyed", source, key_columns=["id"])
    assert keyed["added"] == 3
    assert keyed["notes"] == [add_items.UNPROVED.format("id")]

    # 前と同じ形の番号でも知らせる. 新しい行が無ければ知らせない
    write_lines(source, header, rewritten(old[:3], 0, "8{:01d}"))
    again = added(case, "again", source, key_columns=["id"])
    assert again["added"] == 3 and again["notes"] == keyed["notes"]
    write_lines(source, header, old)
    none = added(case, "none", source, key_columns=["id"])
    assert none["reason"] and none["notes"] == []


def test_columns_that_are_moved(tmp_path: Path) -> None:
    """
    2 つの列の書き方が変わったデータでは, 学習に使った行を見つけられずに足すこと
    を, 列の名前を付けて知らせ, 1 つの列だけの場合と, 変わった行を全て外せた場合
    は知らせないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,time,size,x,y"

    def line(place: int, time: str = "4 月 {} 日", size: str = "{} hPa") -> str:
        x = (place % 8 - 3.5) / 2
        return (f"{place:03d},{time.format(place)},{size.format(place * 3)},"
                f"{x},{int(x > 0)}")

    recipe = {**RECIPE, "steps": dropping("id", "time", "size")}
    case = prepared(tmp_path, list(map(line, range(60))), header, recipe)
    taught = ids_in(case.rest)
    source = tmp_path / "new.csv"
    alike = add_items.ALIKE.format(len(taught)) + add_items.ALIKE_NEXT[1]
    for name, moved, place, left, note in (
        ("one", {"size": "{}"}, 0, len(taught), alike),
        ("two", {"time": "4/{}", "size": "{}"}, 100, 0,
         add_items.MOVED.format("time、size") + add_items.MOVED_NEXT[1])
    ):
        write_lines(source, header, [
            f"{int(number) + place:03d}{line(int(number), **moved)[3:]}"
            for number in taught
        ] + [line(number, **moved) for number in range(200, 209)])
        result = added(case, name, source)
        assert result["left_out"] == {**NONE, "undecided": left}
        assert result["notes"] == [note]

    (tmp_path / "found").mkdir()
    case = prepared(tmp_path / "found")
    old = lines_of(case.rest)
    fresh = [new_line(place) for place in range(5)]
    write_lines(source, HEADER, [
        *rewritten(rewritten(old, 2, "5 月"), 3, "本店(大阪)"), *fresh
    ])
    result = added(case, "found", source)
    assert lines_of(result["evaluation"])[-5:] == fresh
    assert result["notes"] == [
        add_items.ALIKE.format(len(old)) + add_items.ALIKE_NEXT[1]
    ]


@pytest.mark.parametrize("name", ["filled", "both"])
def test_columns_that_were_blank(tmp_path: Path, name: str) -> None:
    """
    今までの値が全て空の列に値が入っただけなら, 書き方をそろえるようには言わず, 書
    き方の変わった列とは分けて知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        filled (2 つの列に値が入った) か both (もう 1 つの列は書き方が変わった)

    Returns
    ----------
    None
    """
    header = "id,time,size,x,y"
    old, new = {"filled": (",", "4/{0},{0} hPa"),
                "both": ("4 月 {} 日,", "4/{0},{0} hPa")}[name]

    def line(place: int, text: str) -> str:
        x = (place % 8 - 3.5) / 2
        return f"{place:03d},{text.format(place)},{x},{int(x > 0)}"

    case = prepared(tmp_path, [line(place, old) for place in range(60)],
                    header, {**RECIPE, "steps": dropping("id", "time",
                                                         "size")})
    result = added(case, "more", write_lines(tmp_path / "new.csv", header, [
        line(place, new) for place in range(200, 209)
    ]))
    assert result["added"] == 9
    assert result["notes"][0] == {
        "filled": add_items.FILLED.format("time、size")
        + add_items.REFILLED + add_items.FILLED_NEXT[1],
        "both": add_items.MOVED.format("time") + add_items.MOVED_NEXT[1]
        + add_items.FILLED.format("size")
    }[name]
    assert "足し直" not in "".join(result["notes"])


def test_values_that_grow(tmp_path: Path) -> None:
    """
    前に少ししか無い店の行が急に増えて, 外した行がその店に偏ったときは, 列と値と
    件数を知らせ, 1 行ごとに違う番号の列を選べば, 似た行があることを知らせて全て
    足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,shop,name,town,chief,item,size,x,y"
    rng = np.random.default_rng(1)

    def lines(start: int, shops: list[int]) -> list[str]:
        return [
            f"N{start + place:05d},S{shop},{shop}店,{shop}丁目,担当{shop},"
            f"品{rng.integers(30)},{rng.integers(10, 900) * 10},{x},"
            f"{int(x > 0)}" for place, (shop, x) in enumerate(zip(
                shops, rng.normal(size=len(shops)).round(2)
            ))
        ]

    old = lines(0, [*rng.integers(0, 19, 396), *[19] * 4])
    case = prepared(tmp_path, old, header, {**RECIPE, "steps": dropping(
        *header.split(",")[:7]
    )})
    source = write_lines(tmp_path / "new.csv", header, lines(
        1000, [*[19] * 50, *rng.integers(0, 19, 50)]
    ))
    result = added(case, "more", source)
    lost = result["left_out"]["undecided"]
    assert 2 < lost < 20 and result["added"] == 100 - lost
    assert result["notes"] == [
        add_items.ALIKE.format(lost)
        + add_items.CROWDED.format(lost, "shop", "S19", 50)
        + add_items.ALIKE_NEXT[1]
    ]
    trusted = [add_items.TRUSTED.format(lost, "id")
               + add_items.TRUSTED_NEXT[1]]
    keyed = added(case, "keyed", source, key_columns=["id"])
    assert keyed["added"] == 100 and keyed["notes"] == trusted

    # 足した後に, 知らせのとおり番号の列を選んで同じデータを足すと, 残りだけが入る
    longer = replace(case, evaluation=result["evaluation"])
    again = added(longer, "again", source, key_columns=["id"])
    assert again["added"] == lost
    assert again["left_out"] == {**NONE, "repeated": 100 - lost}


DAYS = {"op": "datetime_parts", "columns": ["size"], "parts": ["day"]}
READ: dict[str, tuple[str, str, str, list[dict]]] = {
    "word": ("{}", "不明", "不明", []), "yen": ("{}円", "{}", "7001", []),
    "money": ("{}", "¥{}", "¥7001", []), "flag": ("True", "有", "有", []),
    "day": ("{}-01-05", "令和{}年", "令和7001年", [DAYS])
}


@pytest.mark.parametrize("name", READ)
def test_values_that_the_model_cannot_read(
    tmp_path: Path, name: str
) -> None:
    """
    モデルが使う数, 真偽値, 日付の列に, 前からある値と同じようには読めない値があ
    れば, その行だけを予測できない行に数え, 列の名前と両方の例を知らせることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        READ の名前

    Returns
    ----------
    None
    """
    before, after, shown, steps = READ[name]
    header, weight = "id,size,x,y", [[0.0, 0.0], [0.0, 5.0]]
    case = prepared(tmp_path, [
        f"{number},{before.format(2000 + place)},{x},{int(x > 0)}"
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": [*steps, *dropping("id")]}, weight=(
        [[0.0, 0.0], [5.0, 0.0]] if steps else weight
    ))
    known = lines_of(case.rest)[0].split(",")[1]
    fresh = [f"90{place},{before.format(2100 + place)},{place + 9.5},1"
             for place in range(5)]
    source = write_lines(tmp_path / "new.csv", header, [
        *fresh, f"999,{after.format(7001)},20.5,1", "998,,21.5,1",
        *lines_of(case.rest)
    ])
    result = added(case, "more", source)

    # 空の値の行は予測できないだけなので, 知らせの件数に入れない
    assert result["left_out"] == {**NONE, "learned": 42, "failed": 2}
    assert result["notes"] == [
        add_items.UNREAD.format("size", known, shown, 1)
    ]
    assert lines_of(result["evaluation"])[-5:] == fresh
    check_measures(case, result["evaluation"])

    # 学習に使った行なら, 読めなくても学習に使った行に数える
    write_lines(source, header, [
        *fresh, *rewritten(lines_of(case.rest)[:1], 1,
                           after.format(known[:4]))
    ])
    again = added(case, "again", source)
    assert again["left_out"] == {**NONE, "undecided": 1}


def test_values_that_were_blank_from_the_start(tmp_path: Path) -> None:
    """
    前からある表でも空の値として読まれる書き方なら, 足す行も同じように読んで足し,
    増えすぎて評価の数の列が文字の列になるなら断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,size,x,y"
    case = prepared(tmp_path, [
        quoted_line([number, f"({2000 + place:,})" if place % 8 == 0
                     else f"{2000 + place:,}", str(x), str(int(x > 0))])
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": [
        {"op": "impute", "columns": ["size"]}, *dropping("id")
    ]}, weight=[[0.0, 0.0], [0.0, 5.0]])
    results = [added(case, name, write_lines(tmp_path / "new.csv", header, [
        quoted_line([f"90{place}", size, f"{place + 9.5}", "1"])
        for place, size in enumerate(sizes)
    ])) for name, sizes in (("some", ["7,001", "(7,002)", "7,003"]),
                            ("all", ["(7,001)", "(7,002)", "(7,003)"]))]
    assert results[0]["added"] == 3 and results[0]["notes"] == []
    check_measures(case, results[0]["evaluation"])
    assert results[1]["reason"] == add_items.CHANGED.format(
        "列 (size) がある"
    )


def test_dates_that_were_unreadable_from_the_start(tmp_path: Path) -> None:
    """
    日付の列の「不明」が前からある表にもあれば, 足す行の「不明」を読めない値に
    数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,size,x,y"
    case = prepared(tmp_path, [
        f"{number},{'不明' if place % 8 == 0 else f'{1960 + place}-01-05'},"
        f"{x},{int(x > 0)}" for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": [DAYS, *dropping("id")]},
        weight=[[0.0, 0.0], [5.0, 0.0]])
    source = write_lines(tmp_path / "new.csv", header, [
        "901,不明,9.5,1", "902,未定,8.5,1", "903,2031-01-05,7.5,1"
    ])
    result = added(case, "more", source)
    assert result["notes"] == [
        add_items.UNREAD.format("size", lines_of(case.rest)[0].split(",")[1],
                                "未定", 1)
    ]


def test_many_values_that_the_model_cannot_read(tmp_path: Path) -> None:
    """
    足すデータの行が多く, つないだ表では前からある値の方を読めなくなっても, 読め
    ないのは足すデータの行とみなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,size,x,y"
    case = prepared(tmp_path, [
        f"{number},{2000 + place}円,{x},{int(x > 0)}"
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": dropping("id")},
        weight=[[0.0, 0.0], [0.0, 5.0]])
    known = lines_of(case.rest)[0].split(",")[1]
    source = write_lines(tmp_path / "new.csv", header, [
        quoted_line([f"9{place:03d}", f"{7000 + place:,}", f"{place + 9.5}",
                     "1"]) for place in range(300)
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "failed": 300}
    assert result["notes"] == [
        add_items.UNREAD.format("size", known, "7,000", 300)
    ]


def test_columns_that_a_text_model_ignores(tmp_path: Path) -> None:
    """
    文のモデルが使わない列に前と違う書き方の値があっても, 行を外さないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,size,text,label"
    source = write_lines(tmp_path / "data.csv", header, [
        f"{place:03d},{2000 + place},{place:03d} 番の文,{'ab'[place % 2]}"
        for place in range(60)
    ])
    previous = text_bundle(tmp_path, "previous", source)
    sides = set_aside_rows(previous, source, tmp_path / "aside")
    following = text_bundle(tmp_path, "following", Path(sides["rest"]["path"]),
                            {**SPLIT, "seed": 3})
    case = Case(tmp_path, previous, following, sides["evaluation"],
                sides["rest"])
    result = added(case, "more", write_lines(tmp_path / "new.csv", header, [
        "901,不明,901 番の文,a", "902,7001,902 番の文,b"
    ]))
    assert result["added"] == 2


@pytest.mark.parametrize("name", ["day", "commas"])
def test_keys_in_another_form(tmp_path: Path, name: str) -> None:
    """
    番号の列では, 月から書いた日付と年から書いた日付も, 日付として読めれば同じ値
    とみなし, 数として読めない列の中の桁区切りも同じ値とみなすことと, モデルが使
    わなければ, 番号の形が増えても足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        場合の名前

    Returns
    ----------
    None
    """
    header, dated = "id,key,x,y", name == "day"
    case = prepared(tmp_path, [
        quoted_line([number, f"{place // 28 + 1}/{place % 28 + 1}/2026"
                     if dated else f"{2000 + place:,}", str(x),
                     str(int(x > 0))])
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": dropping("id", "key")})
    known = lines_of(case.rest)[0].split('"')[3]
    if dated:
        month, day, year = known.split("/")
        same = f"{year}-{month:>02}-{day:>02}"
    else:
        same = known.replace(",", "")
    result = added(case, "more", write_lines(tmp_path / "new.csv", header, [
        f"900,{same},9.75,1", *(
            f"9{place:03d}," + (
                f"{2030 + place // 28}-02-{place % 28 + 1:02d}" if dated
                else f"N{place:03d}"
            ) + f",{place + 10.5},1" for place in range(1, 300)
        )
    ]), key_columns=["key"])
    assert result["left_out"] == {**NONE, "grouped": 1}
    assert result["added"] == 299
    assert result["notes"] == [
        *([] if dated else [add_items.RETYPED.format("key")])
    ]


def test_values_that_break_the_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足すデータのどの値のために列を読めなくなったかが分からなければ, 列の名前と両
    方の例を挙げて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        数の書き方の形の置き換え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(add_items, "number_shape", lambda text: "9")
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, x="不明"), new_line(1)
    ])
    known = lines_of(case.rest)[0].split(",")[4]
    with pytest.raises(ValueError, match=re.escape(
        add_items.MIXED.format("x", known, "不明")
    )) as caught:
        added(case, "more", source)
    assert type(caught.value) is ValueError


def test_values_that_the_model_misreads(tmp_path: Path) -> None:
    """
    モデルが使う列の値の書き方が, 足すデータのほとんどで前と違えば, 断らずに列の
    名前と両方の例を知らせ, 同じ書き方なら知らせないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,floor,x,y"
    lines = [f"{number},{place % 3 + 1}階,{x},{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows())]
    case = prepared(tmp_path, lines, header, {
        **RECIPE, "steps": [{"op": "one_hot", "columns": ["floor"]},
                            *dropping("id")]
    }, weight=[[0.0] * 4, [5.0, 0.0, 0.0, 0.0]])
    source = tmp_path / "new.csv"
    for name, form, notes in (("same", "{}階", []), ("other", "{}", [
        add_items.STRANGE.format("floor", "例: 1階", "例: 1")
    ]), ("empty", "", [add_items.STRANGE.format("floor", "例: 1階", "空")])):
        write_lines(source, header, [
            *lines, *(f"90{place},{form.format(place % 3 + 1)},{place + 9.5},1"
                      for place in range(6))
        ])
        result = added(case, name, source)
        assert result["added"] == 6 and result["notes"] == notes


def test_columns_that_change_their_kind(tmp_path: Path) -> None:
    """
    どのモデルも使わない列の値の種類が, 足す行のために変わるなら知らせ, 今の評価
    の行の値が消えるなら断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,price,x,y"
    case = prepared(tmp_path, [
        f'{number},"¥{1000 + place:,}",{x},{int(x > 0)}'
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": dropping("id", "price")})
    fine = [f'9{place},"¥2,{place}00",{place + 0.5},1' for place in range(5)]
    source = write_lines(tmp_path / "new.csv", header, fine)
    result = added(case, "fine", source)
    assert result["added"] == 5 and result["notes"] == []
    write_lines(source, header, [*fine, "800,1000,9.25,1"])
    result = added(case, "mixed", source)
    assert result["added"] == 6
    assert result["notes"] == [add_items.RETYPED.format("price")]
    check_measures(case, result["evaluation"])

    # 記号の無い数のほうが多いと, 前からある行の値が空の値になる
    write_lines(source, header, [
        f"{800 + place},{1000 + place},{place + 0.25},1"
        for place in range(400)
    ])
    refused = added(case, "blank", source)
    assert refused["reason"] == add_items.CHANGED.format(
        "列 (price) がある"
    )


def test_values_that_the_steps_cannot_take(tmp_path: Path) -> None:
    """
    重複を落とす前の前処理をかけられない値が足すデータにあるときは, 学習に渡した
    データのせいにせず, その行だけを予測できない行に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,size,x,y"
    case = prepared(tmp_path, [
        f"{number},{place + 1},{x},{int(x > 0)}"
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": [
        *dropping("id"), {"op": "log", "columns": ["size"]},
        {"op": "drop_duplicates"}
    ]}, weight=[[0.0, 0.0], [0.0, 5.0]])
    twin = lines_of(case.rest)[0].split(",", 1)[1]
    source = write_lines(tmp_path / "new.csv", header, [
        "901,70,9.5,1", "902,-5,9.25,1", "903,71,9.125,1", f"904,{twin}",
        "905,71,9.125,1"
    ])
    result = added(case, "more", source, key_columns=["id"])
    assert result["left_out"] == {
        **NONE, "failed": 1, "grouped": 1, "repeated": 1
    }
    assert result["reason_model"] is None
    check_measures(case, result["evaluation"])


def test_members_that_are_renamed(tmp_path: Path) -> None:
    """
    同じ会員の行が毎月ある表でも, 会員の番号とほかの 1 つの列が書き換わった行を,
    前からある行とほとんど同じ行として知らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header, rng = "member,town,age,kind,month,x,y", np.random.default_rng(2)

    def members(start: int, count: int, months: list[int]) -> list[str]:
        towns, ages = rng.integers(60, size=(2, count))
        kinds = rng.choice(list("abc"), count)
        return [
            f"C{start + place:05d},{towns[place]}町,{ages[place]}歳,"
            f"{kinds[place]},{month} 月,{x},{int(x > 0)}" for month in months
            for place, x in enumerate(rng.normal(size=count).round(4))
        ]

    case = prepared(tmp_path, members(0, 150, [1, 2, 3]), header, {
        **RECIPE, "steps": dropping("member", "town", "age", "kind", "month")
    })
    changed = [rewritten([f"D{place:05d}{line[6:]}"], place, "?")[0]
               for place, line in zip((1, 3, 4), lines_of(case.rest)[::60])]
    source = write_lines(tmp_path / "new.csv", header, [
        *changed, *members(500, 20, [4])
    ])
    result = added(case, "more", source, key_columns=["member"])
    assert result["added"] == 23
    assert result["notes"] == [add_items.TRUSTED.format(3, "member")
                               + add_items.TRUSTED_NEXT[1]]


def test_rows_that_the_steps_never_took(tmp_path: Path) -> None:
    """
    今の評価の行に, 重複を落とす前の前処理をかけられないモデルがあるときは, その
    行との重複を確かめられないので, 行を足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,size,x,y"
    lines = [f"{number},{place + 1},{x},{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows())]
    recipe = {**RECIPE, "steps": dropping("id", "size")}
    (tmp_path / "first").mkdir()
    held = lines_of(prepared(tmp_path / "first", lines, header,
                             recipe).evaluation)[0]
    case = prepared(tmp_path, [
        line.replace(f",{int(line[:3]) + 1},", ",-5,", 1)
        if line == held else line for line in lines
    ], header, recipe)
    assert any(",-5," in line for line in lines_of(case.evaluation))
    bundle = bundle_from(tmp_path, "log", Path(case.rest["path"]), {
        **RECIPE, "steps": [
            *dropping("id"), {"op": "log", "columns": ["size"]},
            {"op": "drop_duplicates"}
        ]
    }, [[0.0, 0.0], [0.0, 5.0]])
    source = write_lines(tmp_path / "new.csv", header, [
        f"90{place},{70 + place},{place + 0.5},1" for place in range(3)
    ])
    models = [*case.models()[:1], {**case.models()[0], "bundle": bundle}]
    assert added(case, "one", source, models=models[:1])["added"] == 3
    refused = added(case, "two", source, models=models)
    assert "前処理をかけられない行があります" in refused["reason"]


def test_steps_that_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    自作の手順が使う列が学習に渡したデータに無いときと, 手順が登録されていない
    ときは, どのモデルのことかが分かる例外になり, 今の評価や足すデータの値で止ま
    るときは, どのデータのことかを書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        手順の登録

    Returns
    ----------
    None
    """
    scales, lacking = {0: 1, 1: 1, 2: 1, 3: 1}, []

    def apply(frame: pd.DataFrame, *given: Any) -> pd.DataFrame:
        if len(frame) in lacking:
            raise IndexError("行が足りません")
        return frame.assign(x=frame["x"] * [
            scales[value] for value in frame["guess"]
        ])

    monkeypatch.setitem(ml_eda.STEPS, "guessed",
                        ml_eda.Step("guessed", None, apply))
    header = "id,guess,x,y"
    case = prepared(tmp_path, [f"{number},{place % 4},{x},{int(x > 0)}"
                               for place, (number, x) in enumerate(
                                   signed_rows())],
                    header, {**RECIPE, "steps": dropping("id", "guess")})
    bundle = bundle_from(tmp_path, "own", Path(case.rest["path"]), {
        **RECIPE, "split": {**SPLIT, "seed": 3},
        "steps": [{"op": "guessed"}, *dropping("id", "guess")]
    }, SIGN)
    source = write_lines(tmp_path / "new.csv", header,
                         ["901,1,0.5,1", "902,2,-0.5,0"])
    first = case.models()[0]
    second = {"bundle": bundle, "path": case.rest["path"]}
    assert added(case, "more", source, models=[first, second])["added"] == 2

    # 足すデータの値か, 今の評価の行の数が原因
    def failure(path: Path) -> str:
        with pytest.raises(ValueError) as caught:
            added(case, "other", path, models=[first, second])
        assert type(caught.value) is ValueError
        return str(caught.value).split("。")[0]

    other = write_lines(tmp_path / "other.csv", header, ["901,9,0.5,1"])
    words = "に、学習のときの前処理をかけられません"
    assert failure(other) == (
        "学習に渡したデータ (data_rest.csv)、今の評価、足すデータをつないだ表"
        f"{words} (KeyError: 9)"
    )
    for count, place in ((18, "今の評価"), (20, "行を足した評価")):
        lacking[:] = [count]
        assert failure(source) == (
            f"{place}{words} (IndexError: 行が足りません)"
        )
    lacking.clear()

    # 文は, 何番目に渡しても同じ
    second["path"] = write_lines(tmp_path / "lacking.csv", "id,x,y", [
        "{0},{2},{3}".format(*line.split(",")) for line in lines_of(case.rest)
    ])
    for models in ([first, second], [second, first], [second]):
        with pytest.raises(ModelDataError) as caught:
            added(case, "lost", source, models=models)
        assert models[caught.value.position] is second
        assert type(caught.value.__cause__) is KeyError
        assert str(caught.value) == (
            "学習に渡したデータ (lacking.csv) に、学習のときの前処理をかけられま"
            "せん (KeyError: 'guess')。学習のときと同じ列と値があるかを確かめて"
            "ください。"
        )

    # 手順を登録していないプロセスで読む
    second["path"] = case.rest["path"]
    monkeypatch.delitem(ml_eda.STEPS, "guessed")
    for models in ([first, second], [second, first]):
        with pytest.raises(ModelDataError, match="KeyError: 'guessed'") as (
            caught
        ):
            added(case, "lost", source, models=models)
        assert models[caught.value.position] is second
        assert type(caught.value.__cause__) is KeyError


def test_failures_of_one_model() -> None:
    """
    モデルの位置が分かる所ではどの例外も, そのモデルのデータの例外にまとめて元の
    例外を残し, 分からない所では, 前処理の中の例外だけを直すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def failing(error: Exception, **given: Any) -> Exception:
        with pytest.raises(Exception) as caught:
            with add_items.reading("今の評価", **given):
                raise error
        return caught.value

    text = "今の評価に、学習のときの前処理をかけられません (KeyError: 'x')。"
    for error in (KeyError("x"), OSError("x"), MemoryError()):
        found = failing(error, position=1)
        assert type(found) is ModelDataError and found.position == 1
        assert found.__cause__ is error
        assert failing(error) is error
        found = failing(error, steps=True)
        if type(error) is not KeyError:
            assert found is error
            continue
        assert type(found) is ValueError and found.__cause__ is error
        assert str(found).startswith(text)


def test_bundles_that_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージのフォルダが無いか, 読む途中で止まるときも, 何番目のモデルかが
    分かり, 書くために作った親のフォルダも残さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論パッケージの読み込みの置き換え

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER, [new_line(0)])
    first, second = case.models()
    lacking = {**second, "bundle": tmp_path / "nothing"}
    with pytest.raises(ModelDataError, match=re.escape(
        f"推論パッケージ {tmp_path / 'nothing'} がありません。"
    )) as caught:
        added(case, "deep/er/more", source, models=[first, lacking])
    assert caught.value.position == 1
    result = added(case, "deep/er/more", write_lines(
        tmp_path / "known.csv", HEADER, lines_of(case.rest)
    ))
    assert result["reason"] == add_items.NOTHING
    assert not (case.root / "deep").exists()
    assert added(case, "deep/er/more", source)["added"] == 1
    assert [place.name for place in (case.root / "deep" / "er").iterdir()] == [
        "more"
    ]

    def broken(path: Path) -> None:
        raise KeyError("model")

    monkeypatch.setattr(add_items, "load_bundle", broken)
    with pytest.raises(ModelDataError, match=re.escape(
        "学習に渡したデータ (data_rest.csv) で学習した推論パッケージを読めません "
        "(KeyError: 'model')。"
    )) as caught:
        added(case, "more", source)
    assert caught.value.position == 0
    assert type(caught.value.__cause__) is KeyError


@pytest.mark.parametrize("step", [
    None, {"op": "clip", "columns": ["y"], "factor": 3.0},
    {"op": "standardize", "columns": ["y"]}
], ids=["alone", "clip", "standardize"])
def test_words_among_answers_that_are_split(
    tmp_path: Path, step: dict
) -> None:
    """
    正解を数の境で 2 つに分けるモデルでは, 数として読めない正解の行だけを正解の
    無い行に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    step: dict
        分ける前にかける手順

    Returns
    ----------
    None
    """
    header = "id,x,y"
    case = prepared(tmp_path, [f"{number},{x},{100 * x:.1f}"
                               for number, x in signed_rows()], header, {
        "target": "y", "task": "classification", "steps": [
            *([] if step is None else [step]),
            {"op": "condition", "column": "y", "compare": ">", "value": 0,
             "positive": "高い", "negative": "低い"}, *dropping("id")
        ]
    })
    source = write_lines(tmp_path / "new.csv", header, [
        "901,0.5,70", "902,-0.5,-200", "903,0.25,不明", "904,1.25,90.5"
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "unlabeled": 1}
    assert lines_of(result["evaluation"])[-3:] == [
        "901,0.5,高い", "902,-0.5,低い", "904,1.25,高い"
    ]
    check_measures(case, result["evaluation"])
