"""
取り分けた評価に後から行を足す add_evaluation_items のテスト
"""
import pickle
import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import pytest
from test_set_aside import (
    SIGN, SPLIT, bundle_from, dropping, ids_in, signed_rows, text_bundle,
    write_lines
)

from ml_inference import (
    ModelDataError, add_evaluation_items, add_item_reasons, add_items,
    add_rules, load_bundle, measure_bundle, set_aside_rows, widen_evaluation
)

HEADER = "id,person,day,shop,x,y"

# x が 0 より大きければ正解になるレシピ (ほかの列は使わない)
RECIPE = {"target": "y", "task": "classification",
          "steps": dropping("id", "person", "day", "shop")}

# 足さなかった行が無いときの数
NONE = dict.fromkeys(add_items.LEFT_OUT, 0)


@dataclass
class Case:
    # 作業のディレクトリ
    root: Path
    # 評価を取り分けた前のモデルと, 残りで学習した次のモデル
    previous: Path
    following: Path
    # set_aside_rows の evaluation と rest
    evaluation: dict
    rest: dict

    def models(self) -> list[dict]:
        """
        比べる 2 つのモデルを, 渡す形で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        models: list[dict]
            モデルの並び
        """
        models = [{"bundle": bundle, "path": self.rest["path"],
                   "options": self.rest["options"]}
                  for bundle in (self.previous, self.following)]

        return models


def table_lines(count: int = 120) -> list[str]:
    """
    番号, 人, 日付, 店, x, 正解の行を返す関数

    Parameters
    ----------
    count: int = 120
        行の数 (2 行ずつ同じ人)

    Returns
    ----------
    lines: list[str]
        CSV の行
    """
    lines = [
        f"{number},P{place // 2:02d},2026-{place % 12 + 1:02d}-"
        f"{place % 28 + 1:02d},店 {'abc'[place % 3]},{x},{int(x > 0)}"
        for place, (number, x) in enumerate(signed_rows(count))
    ]

    return lines


def new_line(place: int, **changed: Any) -> str:
    """
    新しく集めた行を返す関数

    Parameters
    ----------
    place: int
        行の番号
    **changed: Any
        値を変える列

    Returns
    ----------
    line: str
        元のデータに無い番号, 人, x の行
    """
    x = (place + 1) / 8 * (-1) ** place
    row = {"id": 900 + place, "person": f"N{place:02d}", "day": "2026-05-06",
           "shop": "店 a", "x": x, "y": int(x > 0), **changed}
    line = ",".join(map(str, row.values()))

    return line


def prepared(
    root: Path, lines: Optional[list[str]] = None, header: str = HEADER,
    recipe: Optional[dict] = None, load: Optional[dict] = None,
    weight: Optional[list] = None
) -> Case:
    """
    評価を取り分け, 残りの行で次のモデルを学習する関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    lines: Optional[list[str]] = None
        問題のデータの行
    header: str = HEADER
        列の名前の行
    recipe: Optional[dict] = None
        レシピ
    load: Optional[dict] = None
        問題のデータの読み込みの設定
    weight: Optional[list] = None
        前のモデルの重み (次のモデルは向きを逆にする)

    Returns
    ----------
    case: Case
        2 つのモデルと, 評価と残り
    """
    recipe, weight = recipe or RECIPE, weight or SIGN
    source = write_lines(root / "data.csv", header, lines or table_lines())
    previous = bundle_from(root, "previous", source, recipe, weight, load)
    sides = set_aside_rows(previous, source, root / "aside", load)
    assert sides["reason"] is None
    split = {**SPLIT, **recipe.get("split", {}), "seed": 2}
    following = bundle_from(
        root, "following", Path(sides["rest"]["path"]),
        {**recipe, "split": split}, (-np.array(weight)).tolist(),
        sides["rest"]["options"]
    )
    case = Case(root, previous, following, sides["evaluation"], sides["rest"])

    return case


def snapshot(root: Path) -> dict[Path, tuple[bytes, int]]:
    """
    フォルダの中の全てのファイルの, 中身と更新時刻を返す関数

    Parameters
    ----------
    root: Path
        フォルダ

    Returns
    ----------
    files: dict[Path, tuple[bytes, int]]
        場所から, 中身と更新時刻 (ナノ秒)
    """
    files = {path: (path.read_bytes(), path.stat().st_mtime_ns)
             for path in root.rglob("*") if path.is_file()}

    return files


def added(case: Case, name: str, path: Path, **given: Any) -> dict:
    """
    評価に行を足し, どの場合にも守ることを確かめる関数

    Parameters
    ----------
    case: Case
        2 つのモデルと, 今の評価
    name: str
        書くディレクトリの名前
    path: Path
        足すデータ
    **given: Any
        add_evaluation_items の引数 (models は省くと 2 つのモデル)

    Returns
    ----------
    result: dict
        add_evaluation_items の値
    """
    files = snapshot(case.root)
    old = case.evaluation
    result = add_evaluation_items(old["path"], path, case.root / name, **{
        "models": case.models(), "evaluation_options": old["options"], **given
    })

    # 前からあるファイルは中身も更新時刻も変わらず, 書けたときだけ 1 つ増える
    side = result["evaluation"]
    place = [] if side is None else [Path(side["path"])]
    after = snapshot(case.root)
    assert {key: after[key] for key in files} == files
    assert set(after) - set(files) == set(place)
    assert not list(case.root.glob(".*"))
    assert (case.root / name).exists() == (result["reason"] is None)
    if side is None:
        assert result["added"] == 0
        return result

    # 今の評価はバイト列のまま先頭に残り, 数が渡した行の数と合う
    assert place[0].read_bytes().startswith(Path(old["path"]).read_bytes())
    assert result["added"] + sum(result["left_out"].values()) == (
        result["given"]
    )
    assert side["rows"] == result["before"] + result["added"]

    return result


def measured(bundle: Path, side: dict, metric: str = "accuracy") -> dict:
    """
    評価を, 件の識別子を位置のままにして測る関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    side: dict
        評価
    metric: str = "accuracy"
        指標

    Returns
    ----------
    result: dict
        measure_bundle の値
    """
    result = measure_bundle(bundle, side["path"], metric,
                            options=side["options"])

    return result


def check_measures(
    case: Case, side: dict, metric: str = "accuracy", failed: int = 0
) -> None:
    """
    足した後の評価を 2 つのモデルで測れて, 前からある行の識別子と値が変わら
    ないことを確かめる関数

    Parameters
    ----------
    case: Case
        2 つのモデルと, 足す前の評価
    side: dict
        足した後の評価
    metric: str = "accuracy"
        指標
    failed: int = 0
        測れない行の数

    Returns
    ----------
    None
    """
    versions = set()
    for bundle in (case.previous, case.following):
        old = measured(bundle, case.evaluation, metric)
        new = measured(bundle, side, metric)
        assert new["items"][:len(old["items"])] == old["items"]
        assert len(new["items"]) == side["rows"] - failed
        assert new["left_out"]["learned"] == 0 and new["learned_checked"]
        assert new.get("unknown_classes", {}) == {}
        versions.add(new["data_version"])
        assert new["data_version"] != old["data_version"]
    assert len(versions) == 1


def lines_of(side: dict) -> list[str]:
    """
    CSV のデータの行を返す関数

    Parameters
    ----------
    side: dict
        evaluation か rest

    Returns
    ----------
    lines: list[str]
        書いてある文字の行
    """
    text = Path(side["path"]).read_text(encoding="utf-8")
    lines = text.splitlines()[1:]

    return lines


def test_rows_are_added_behind_the_evaluation(tmp_path: Path) -> None:
    """
    学習に使った行, 残りにある行, もう評価にある行, 重なる行, 正解の無い行が
    理由ごとに外れ, 新しい行だけが今の評価の後ろに並ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 正解の無い行は学習に使われず, 残りに入る
    lines = table_lines()
    lines[5] = lines[5][:-1]
    case = prepared(tmp_path, lines)
    held, rest = lines_of(case.evaluation), lines_of(case.rest)
    unused = next(line for line in rest if line.startswith("005"))
    fresh = [new_line(place) for place in range(12)]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        rest[0], rest[1], f"{unused}1", *held[:3], *fresh, fresh[4],
        new_line(20, y=""), new_line(21, x="")
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {
        **NONE, "learned": 2, "rest": 1, "repeated": 4, "unlabeled": 1,
        "failed": 1
    }
    assert (result["before"], result["given"], result["added"]) == (36, 21, 12)
    assert result["unit"] == "行" and result["unused_columns"] == []
    side = result["evaluation"]
    assert Path(side["path"]).name == "data_evaluation_added.csv"
    assert lines_of(side) == [*held, *fresh]
    assert side["loader"] == "csv"
    check_measures(case, side)

    # 前のモデルは全て当たり, 向きが逆の次のモデルは全て外れる
    for bundle, top in ((case.previous, 1), (case.following, 0)):
        assert {item["values"]["accuracy"][0]
                for item in measured(bundle, side)["items"]} == {top}


def test_every_model_is_compared(tmp_path: Path) -> None:
    """
    2 つ目のモデルだけが学習に使った行も外れ, 学習に渡したデータのうちテスト用
    だった行は別の理由で数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    fresh = [new_line(place) for place in range(40)]
    later = write_lines(tmp_path / "later.csv", HEADER,
                        [*lines_of(case.rest), *fresh[:30]])
    case.following = bundle_from(tmp_path, "later", later, RECIPE,
                                 [[0.0], [-5.0]])
    source = write_lines(tmp_path / "new.csv", HEADER, fresh)
    second = {"bundle": case.following, "path": later}
    result = added(case, "both", source, models=[case.models()[0], second])

    # テスト用だった行は, 学習に渡したデータだけにある
    left_out = result["left_out"]
    assert left_out["learned"] + left_out["rest"] == 30
    assert left_out["learned"] > 0 and left_out["rest"] > 0
    assert lines_of(result["evaluation"])[36:] == fresh[30:]
    check_measures(case, result["evaluation"])

    # 順を入れ替えても同じ. 1 つ目のモデルだけを見ると, 全て足してしまう
    swapped = added(case, "swapped", source,
                    models=[second, case.models()[0]])
    assert swapped["left_out"] == left_out
    alone = added(case, "alone", source, models=case.models()[:1])
    assert alone["added"] == 40
    bad = measured(case.following, alone["evaluation"])
    assert bad["left_out"]["learned"] == left_out["learned"]


REWRITTEN: dict[str, Callable[[list[str]], list[str]]] = {
    "date": lambda row: [*row[:2], row[2].replace("-0", "/").replace(
        "-", "/"), *row[3:]],
    "japanese_date": lambda row: [*row[:2], "{}年{}月{}日".format(
        *map(int, row[2].split("-"))), *row[3:]],
    "zeros": lambda row: [str(int(row[0])), *row[1:]],
    "wide": lambda row: [row[0], *(
        "".join(chr(ord(one) + 0xFEE0) if one.isascii() and one.isalnum()
                else one for one in row[place]) if place != 2 else row[2]
        for place in (1, 2, 3)
    ), *row[4:]],
    "spaces": lambda row: [*row[:3], row[3].replace(" ", "　 "), *row[4:]],
    "digits": lambda row: [*row[:4], f"{float(row[4]):.9f}", row[5]],
    "answer": lambda row: [*row[:5], str(1 - int(row[5]))],
}


@pytest.mark.parametrize("name", REWRITTEN)
def test_other_writings_are_the_same_row(tmp_path: Path, name: str) -> None:
    """
    日付, 番号の先頭の 0, 全角と半角, 空白, 小数の桁, 正解だけが違う行は, 学習
    に使った行か, もう評価にある行として外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        変える書き方

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    change = REWRITTEN[name]
    held, rest = lines_of(case.evaluation), lines_of(case.rest)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *(",".join(change(line.split(","))) for line in (*rest, *held)),
        *(new_line(place) for place in range(9))
    ])
    assert not set(source.read_text(encoding="utf-8").splitlines()[1:]) & (
        set(rest) if name != "zeros" else set()
    )
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 84, "repeated": 36}
    assert result["added"] == 9
    check_measures(case, result["evaluation"])


def test_dates_from_the_day_are_compared(tmp_path: Path) -> None:
    """
    年から書かない日付の列でも, 0 の有る無しだけが違う行を足さず, 新しい行は,
    年から書いた日付が混ざっていても足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    def turned(line: str, short: bool = False) -> str:
        row = line.split(",")
        year, month, day = row[2].split("-")
        if short:
            month, day = str(int(month)), str(int(day))
        row[2] = f"{month}/{day}/{year}"
        return ",".join(row)

    case = prepared(tmp_path, [turned(line) for line in table_lines()],
                    load={"kind": "table"})
    fresh = [new_line(place, day="5/6/2026") for place in range(9)]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *(turned(line, True) for line in table_lines()), *fresh
    ])
    result = added(case, "more", source)
    assert sum(result["left_out"].values()) == 120 and result["added"] == 9
    assert ids_in(result["evaluation"])[36:] == [
        line.split(",")[0] for line in fresh
    ]
    check_measures(case, result["evaluation"])
    write_lines(source, HEADER, [*fresh, new_line(10)])
    assert added(case, "mixed", source)["added"] == 10


def test_rows_of_the_same_person(tmp_path: Path) -> None:
    """
    key_columns の値が学習に渡したデータにある行と, 値の無い行は足さず, 評価
    だけにいる人の行は足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習に渡したデータにも, 人の分からない行がある
    lines = table_lines()
    lines[0] = lines[0].replace("P00", "")
    lines[1] = lines[1].replace("P00", "")
    case = prepared(tmp_path, lines)
    taught = {line.split(",")[1] for line in lines_of(case.rest)} - {""}
    alone = sorted({line.split(",")[1] for line in lines_of(case.evaluation)}
                   - {"", *taught})
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, person=min(taught)),
        new_line(1, person=min(taught).replace("P", "ｐ")),
        new_line(2, person=alone[0]), new_line(3), new_line(4, person="")
    ])
    result = added(case, "more", source, key_columns=["person"])
    assert result["left_out"] == {**NONE, "grouped": 2, "undecided": 1}
    assert ids_in(result["evaluation"])[36:] == ["902", "903"]
    check_measures(case, result["evaluation"])

    # 1 つの名前だけでも渡せる. 書かなければ, 人が同じだけの行も足す (店も同じ
    # 行は, 前からある同じ人の行がどれも店を変えているので外す)
    same = added(case, "same", source, key_columns="person")
    assert same["left_out"] == result["left_out"]
    write_lines(source, HEADER, [
        new_line(0, person=min(taught), shop="店 z"), new_line(3)
    ])
    assert added(case, "all", source)["added"] == 2
    with pytest.raises(ValueError, match="同じ人や物を表す列 \\(member\\)"):
        added(case, "none", source, key_columns=["member"])


def test_groups_of_the_split_are_kept_apart(tmp_path: Path) -> None:
    """
    人ごとに分けて学習したモデルでは, 書かなくても同じ人の行が外れ, 同じ中身
    の行からその人の別の行へとつながる行も外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    recipe = {**RECIPE, "split": {**SPLIT, "method": "group",
                                  "column": "person"}}
    case = prepared(tmp_path, recipe=recipe)
    held, rest = lines_of(case.evaluation), lines_of(case.rest)
    taught, known = rest[0].split(",")[1], held[0].split(",")[1]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, person=taught), new_line(1, person=known), new_line(2),
        new_line(3), new_line(4), new_line(5, person="")
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "grouped": 1, "undecided": 1}
    assert result["added"] == 4
    check_measures(case, result["evaluation"])

    # 学習に使った人の行 → 店が同じ行 → その行と同じ人の別の行
    chained = write_lines(tmp_path / "chained.csv", HEADER, [
        new_line(0, person=taught, shop="店 z"), new_line(1, shop="店 z"),
        new_line(2, person="N01"), *(new_line(place) for place in range(3, 7))
    ])
    shops = {"店 a", "店 b", "店 c"}
    text = chained.read_text(encoding="utf-8")
    for place in range(3, 7):
        text = text.replace(new_line(place),
                            new_line(place, shop=f"新 {place}"))
    chained.write_text(text.replace("N01,2026-05-06,店 a",
                                    "N01,2026-05-06,新 0"), encoding="utf-8")
    assert not shops & set(pd.read_csv(chained)["shop"])
    result = added(case, "chained", chained, key_columns=["shop"])
    assert result["left_out"] == {**NONE, "grouped": 3}


def test_adding_again(tmp_path: Path) -> None:
    """
    同じデータをもう一度足すと 0 件で, 書き出し直した全体からは新しい行だけが
    入り, 1 回目に足した行も残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    fresh = [new_line(place) for place in range(20)]
    source = write_lines(tmp_path / "new.csv", HEADER, fresh[:12])
    first = added(case, "first", source)
    case.evaluation = first["evaluation"]
    again = added(case, "again", source)
    assert again["evaluation"] is None and again["added"] == 0
    assert again["left_out"] == {**NONE, "repeated": 12}
    assert "足せる行がありません。足すデータのどの行も" in again["reason"]

    # 今の評価そのものも 0 件
    itself = added(case, "itself", Path(case.evaluation["path"]))
    assert itself["left_out"] == {**NONE, "repeated": 48}

    whole = write_lines(tmp_path / "whole.csv", HEADER,
                        [*fresh[::-1], *table_lines()])
    second = added(case, "second", whole)
    assert second["left_out"] == {**NONE, "learned": 84, "repeated": 48}
    assert Path(second["evaluation"]["path"]).name == (
        "data_evaluation_added.csv"
    )
    assert lines_of(second["evaluation"])[36:] == [
        *fresh[:12], *fresh[:11:-1]
    ]
    check_measures(case, second["evaluation"])


def test_columns_are_matched_by_name(tmp_path: Path) -> None:
    """
    列の並びが違っても, 今の評価に無い列があっても, 同じファイルになり, 列が
    足りなければ名前を挙げて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *table_lines(), *(new_line(place) for place in range(8))
    ])
    plain = added(case, "plain", source)
    frame = pd.read_csv(source, dtype=str)
    turned = frame[frame.columns[::-1]].assign(memo="メモ", other="1")
    turned.to_csv(tmp_path / "turned.csv", index=False)
    result = added(case, "turned", tmp_path / "turned.csv")
    assert result["unused_columns"] == ["memo", "other"]
    assert result["left_out"] == plain["left_out"]
    assert Path(result["evaluation"]["path"]).read_bytes() == (
        Path(plain["evaluation"]["path"]).read_bytes()
    )
    frame.drop(columns=["day", "y"]).to_csv(tmp_path / "short.csv",
                                            index=False)
    with pytest.raises(ValueError, match="今の評価にある列 \\(day、y\\) が"):
        added(case, "short", tmp_path / "short.csv")

    # 文字のまま読む列が無いときも, 同じ文で断る
    with pytest.raises(ValueError, match="今の評価にある列 \\(day、y\\) が"):
        added(case, "short", tmp_path / "short.csv",
              options={"as_written": ["day"]})


@pytest.mark.parametrize("encoding, mark, end, sep", [
    ("utf-8", b"\xef\xbb\xbf", "\r\n", ","), ("cp932", b"", "\r\n", "\t"),
    ("euc-jp", b"", "\n", ";")
])
def test_bytes_of_the_evaluation_are_kept(
    tmp_path: Path, encoding: str, mark: bytes, end: str, sep: str
) -> None:
    """
    今の評価の文字コード, 区切り文字, 行の終わりに合わせて足し, 引用符と改行の
    ある値も, 最後の改行の無い評価も崩れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    encoding: str
        文字コード
    mark: bytes
        先頭の印
    end: str
        行の終わりの文字
    sep: str
        区切り文字

    Returns
    ----------
    None
    """
    def line_of(number: Any, memo: str, x: float) -> str:
        shown = memo.replace('"', '""')
        return sep.join([str(number), f'"{shown}"', str(x), str(2 * x)]) + end

    memo = f'能表 1{end}"引用", 終;わり\tです'
    lines = [line_of(number, f"{memo}{number}", x)
             for number, x in signed_rows(60)]
    source = tmp_path / "data.csv"
    source.write_bytes(mark + "".join([
        sep.join(["id", "memo", "x", "y"]) + end, *lines
    ]).encode(encoding))
    recipe = {"target": "y", "task": "regression",
              "steps": dropping("id", "memo")}
    previous = bundle_from(tmp_path, "previous", source, recipe, [[2.0]])
    sides = set_aside_rows(previous, source, tmp_path / "aside")
    following = bundle_from(tmp_path, "following",
                            Path(sides["rest"]["path"]), recipe, [[1.0]],
                            sides["rest"]["options"])
    case = Case(tmp_path, previous, following, sides["evaluation"],
                sides["rest"])

    # 最後の改行を消しても, 行はつながらない
    place = Path(case.evaluation["path"])
    raw = place.read_bytes().removesuffix(end.encode())
    place.write_bytes(raw)
    fresh = [line_of(f"{700 + number}", f'{memo}"新"{number}', number / 4)
             for number in range(5)]
    new = tmp_path / "new.csv"
    new.write_text(
        f"id{sep}memo{sep}x{sep}y\n" + "".join([lines[0], *fresh]),
        encoding="utf-8", newline=""
    )
    result = added(case, "more", new)
    assert result["added"] == 5
    side = result["evaluation"]
    text = "".join(fresh).encode(encoding)
    quoted = Path(side["path"]).read_bytes()[len(raw):]
    assert quoted == end.encode() + text
    assert side["options"]["sep"] == sep
    check_measures(case, side, "mae")


def test_words_that_the_encoding_lacks(tmp_path: Path) -> None:
    """
    Shift_JIS の評価に, Shift_JIS では書けない文字の行を足すと, 今の行の文字を
    変えずに全体を UTF-8 で書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    place = Path(case.evaluation["path"])
    text = place.read_text(encoding="utf-8")
    place.write_text(text, encoding="cp932")
    given = {**case.evaluation["options"], "encoding": "cp932"}
    source = write_lines(tmp_path / "new.csv", HEADER,
                         [new_line(1, shop="店 😀"), new_line(2)])
    result = add_evaluation_items(place, source, tmp_path / "more",
                                  case.models(), given)
    side = result["evaluation"]
    assert side["options"]["encoding"] == "utf-8"
    assert Path(side["path"]).read_text(encoding="utf-8") == (
        f"{text}{new_line(1, shop='店 😀')}\n{new_line(2)}\n"
    )
    case.evaluation = {**case.evaluation, "options": given}
    check_measures(case, side)


@pytest.mark.parametrize("suffix", ["xlsx", "parquet", "json"])
def test_other_formats_are_added(tmp_path: Path, suffix: str) -> None:
    """
    CSV でない表を足しても, 日付や番号の型の違いに関わらず, 学習に使った行と
    評価の行が外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        足すデータの形式

    Returns
    ----------
    None
    """
    if suffix == "xlsx":
        pytest.importorskip("openpyxl")
    case = prepared(tmp_path)
    frame = pd.read_csv(write_lines(tmp_path / "all.csv", HEADER, [
        *table_lines(), *(new_line(place) for place in range(8))
    ]))
    frame["day"] = pd.to_datetime(frame["day"])
    place = tmp_path / f"new.{suffix}"
    {
        "xlsx": lambda: frame.to_excel(place, index=False),
        "parquet": lambda: frame.to_parquet(place),
        "json": lambda: frame.assign(day=frame["day"].astype(str)).to_json(
            place, orient="records"),
    }[suffix]()
    result = added(case, "more", place)
    assert result["left_out"] == {**NONE, "learned": 84, "repeated": 36}
    assert lines_of(result["evaluation"])[36:] == [
        new_line(place) for place in range(8)
    ]
    check_measures(case, result["evaluation"])


@pytest.mark.parametrize("suffix", ["parquet", "json"])
def test_models_trained_on_other_formats(tmp_path: Path, suffix: str) -> None:
    """
    CSV でない表で学習したモデルに, 学習に渡したデータと違う形式の行を照らせる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        学習に渡したデータの形式

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    rest = pd.read_csv(case.rest["path"])
    if suffix == "parquet":
        rest["day"] = pd.to_datetime(rest["day"])
    place = tmp_path / f"rest.{suffix}"
    (rest.to_parquet if suffix == "parquet" else lambda path: rest.to_json(
        path, orient="records"))(place)
    case.following = bundle_from(tmp_path, "other", place, RECIPE, SIGN)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *table_lines(), *(new_line(place) for place in range(8))
    ])
    models = [case.models()[0], {"bundle": case.following, "path": place}]
    for name, chosen in (("both", models), ("second", models[1:])):
        result = added(case, name, source, models=chosen)
        left_out = result["left_out"]
        assert left_out["learned"] + left_out["rest"] == 84
        assert (left_out["rest"] > 0) == (name == "second")
        assert left_out["repeated"] == 36 and result["added"] == 8


@pytest.mark.parametrize("change", [
    {"day": "未定"}, {"day": "2026-13-40"}, {"day": "5/1/2026"},
    {"day": "20260501"}, {"day": ""}
])
@pytest.mark.parametrize("many", [False, True])
def test_values_that_no_model_uses(
    tmp_path: Path, change: dict, many: bool
) -> None:
    """
    モデルが使わない列なら, 日付として読めない値や書き方の違う日付が 1 行でも全
    ての行でも, 断らずに足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        値を変える列
    many: bool
        今の行よりずっと多い行を, 全て変えるか

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *(new_line(place, **(change if many else {}))
          for place in range(900 if many else 9)), new_line(950, **change)
    ])
    result = added(case, "more", source)
    assert result["added"] == result["given"] and result["notes"] == []


@pytest.mark.parametrize("answer", ["はい", "1 個"])
def test_classes_that_nobody_knows(tmp_path: Path, answer: str) -> None:
    """
    知らないクラスの行が 1 行でもあれば, クラスの名前を挙げて断ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    answer: str
        クラスの名前

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *map(new_line, range(9)), new_line(950, y=answer)
    ])
    with pytest.raises(ValueError, match=(
        f"今の評価にもモデルにも無いクラス \\({answer}\\)"
    )):
        added(case, "more", source)


def test_known_words_and_blanks(tmp_path: Path) -> None:
    """
    前からある「不明」と空の値は, 足す行にもあってよいことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    for place in range(0, 120, 10):
        row = lines[place].split(",")
        lines[place] = ",".join([*row[:2], "不明", "", *row[4:]])
    case = prepared(tmp_path, lines, load={"kind": "table"})
    source = write_lines(tmp_path / "new.csv", HEADER, [
        *lines, new_line(0, day="不明"), new_line(1, day=""),
        new_line(2, shop="")
    ])
    result = added(case, "more", source)
    assert result["added"] == 3
    assert result["left_out"] == {**NONE, "learned": 84, "repeated": 36}
    check_measures(case, result["evaluation"])


def test_split_target_is_added_as_its_class(tmp_path: Path) -> None:
    """
    条件で分けて学習した目的変数は, 足す行の元の値を, 今の評価と同じ分けた後の
    名前で書き, 数にできない正解は正解の無い行に数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0 なら 1 に分ける
    header = "id,active,x"
    rule = {"column": "active", "compare": "==", "value": 0, "positive": 1,
            "negative": 0}
    recipe = {"target": "active", "task": "classification",
              "steps": [{"op": "condition", **rule}, *dropping("id")]}
    case = prepared(tmp_path, [f"{number},{int(x <= 0)},{x}"
                               for number, x in signed_rows()], header, recipe)
    source = write_lines(tmp_path / "new.csv", header, [
        "901,0,0.5", "902,1,-0.5", "903,不明,0.25", "904,0.0,0.75",
        "905,,-1.5"
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "unlabeled": 2}
    assert lines_of(result["evaluation"])[18:] == [
        "901,1,0.5", "902,0,-0.5", "904,1,0.75"
    ]
    check_measures(case, result["evaluation"])
    assert all(item["values"]["accuracy"] == [1, 1] for item in measured(
        case.previous, result["evaluation"])["items"])


@pytest.mark.parametrize("before, load, given, line", [
    ("id,x,amount\n", {}, {}, "{0},{1},{2}"),
    ("", {"header": None}, {"header": None}, "{0},{1},{2}"),
    ("売上の表\n\nid,x,amount\n番号,m,円\n",
     {"header_row": 2, "data_start": 4}, {}, "{0},{1},{2}"),
    ("id,memo,x,amount\n",
     {"header_row": 0, "columns": [0, 2, 3],
      "names": ["id", "x", "amount"], "headers": ["id", "x", "amount"]}, {},
     "{0},メモ,{1},{2}"),
], ids=["header", "no_header", "title", "chosen_columns"])
def test_derived_target_and_shapes(
    tmp_path: Path, before: str, load: dict, given: dict, line: str
) -> None:
    """
    読み込みの設定で作る目的変数と, 列の名前の行が無い表, 説明の行がある表, 列
    を選んで読む表でも, 今の評価の列の位置に合わせて足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: str
        データの行より前の文字
    load: dict
        問題のデータの読み込みの設定
    given: dict
        足すデータの読み込みの設定
    line: str
        1 行の形

    Returns
    ----------
    None
    """
    bare = load.get("header", "infer") is None
    load = {**load, "derive": [
        {"name": "big", "column": 2 if bare else "amount", "compare": ">",
         "value": 100, "positive": "大, きい", "negative": "小"}
    ]}
    lines = [line.format(number, x, 150 if x > 0 else 50)
             for number, x in signed_rows()]
    source = tmp_path / "data.csv"
    source.write_text(before + "\n".join(lines) + "\n", encoding="utf-8")
    recipe = {"target": "big", "task": "classification",
              "steps": dropping(*(("0", "2") if bare else ("id", "amount")))}
    weight = SIGN[::-1]
    previous = bundle_from(tmp_path, "previous", source, recipe, weight, load)
    sides = set_aside_rows(previous, source, tmp_path / "aside")
    following = bundle_from(tmp_path, "following",
                            Path(sides["rest"]["path"]), recipe, SIGN,
                            sides["rest"]["options"])
    case = Case(tmp_path, previous, following, sides["evaluation"],
                sides["rest"])
    new = write_lines(tmp_path / "new.csv",
                      "701,1.5,120" if bare else "id,x,amount", [
                          *(["701,1.5,120"] if not bare else []),
                          "702,-1.5,30", "703,0.5,99",
                          "704,2.5,"
                      ])
    result = added(case, "more", new, options=given)
    assert result["left_out"] == {**NONE, "unlabeled": 1}
    assert lines_of(result["evaluation"])[-3:] == [
        f"{line.replace('メモ', '').format(number, x, amount)},{name}"
        for number, x, amount, name in (
            (701, 1.5, 120, '"大, きい"'), (702, -1.5, 30, "小"),
            (703, 0.5, 99, "小")
        )
    ]
    check_measures(case, result["evaluation"])


def test_class_names_follow_the_evaluation(tmp_path: Path) -> None:
    """
    数のクラスを 1.0 と書いた行は 1 として足し, 書き方の違うクラスは断り, 学習
    に使った行だけにある知らないクラスは止めないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    taught = lines_of(case.rest)[0].rsplit(",", 1)[0]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, y="0.0"), new_line(2, y="1.0"), new_line(3, y="0.0")
    ])
    result = added(case, "more", source)
    assert [line[-2:] for line in lines_of(result["evaluation"])[36:]] == [
        ",0", ",1", ",0"
    ]
    check_measures(case, result["evaluation"])
    write_lines(source, HEADER, [f"{taught},はい", new_line(0), new_line(1)])
    assert added(case, "other", source)["left_out"] == {**NONE, "learned": 1}


def test_numbers_as_answers(tmp_path: Path) -> None:
    """
    値を予測するモデルでは, 数として読めない正解を正解の無い行に数え, 前のモデ
    ルの誤差が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, [f"{number},{x},{2 * x}"
                               for number, x in signed_rows()], "id,x,y", {
        "target": "y", "task": "regression", "steps": dropping("id")
    }, weight=[[2.0]])
    source = write_lines(tmp_path / "new.csv", "id,x,y", [
        "901,1.5,3.5", "902,2.5,5", "903,0.5,不明", "904,1.25,"
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "unlabeled": 2}
    check_measures(case, result["evaluation"], "mae")
    items = measured(case.previous, result["evaluation"], "mae")["items"]
    assert items[-2]["values"]["mae"] == pytest.approx([0.5, 1])


def test_texts_are_added(tmp_path: Path) -> None:
    """
    文の表では, 番号が違っても学習に使った文や評価の文と同じ文が外れることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,text,label"
    source = write_lines(tmp_path / "data.csv", header, [
        f"{place:03d},{place:03d} 番の文,{'ab'[place % 2]}"
        for place in range(60)
    ])
    previous = text_bundle(tmp_path, "previous", source)
    sides = set_aside_rows(previous, source, tmp_path / "aside")
    rest = Path(sides["rest"]["path"])
    following = text_bundle(tmp_path, "following", rest, {**SPLIT, "seed": 3})
    case = Case(tmp_path, previous, following, sides["evaluation"],
                sides["rest"])
    taught, held = ids_in(case.rest)[0], ids_in(case.evaluation)[0]
    new = write_lines(tmp_path / "new.csv", header, [
        f"900,{taught}　番の文,a", f"901,{held} 番の文,b", "902,900 番の文,a",
        "903,901 番の文,b", "904,900　番の文,a", "905,,b",
        f"906,{''.join(chr(ord(one) + 0xFEE0) for one in taught)} 番の文,b"
    ])
    result = added(case, "more", new)
    assert result["left_out"] == {**NONE, "learned": 2, "repeated": 2,
                                  "failed": 1}
    assert ids_in(result["evaluation"])[-2:] == ["902", "903"]
    check_measures(case, result["evaluation"])


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_long_numbers_are_told_apart(tmp_path: Path, suffix: str) -> None:
    """
    18 桁の番号が続いていても別の行と見分け, 小数の列で渡されて桁が落ちた番号
    は, 言い切れない行として外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        足すデータの形式

    Returns
    ----------
    None
    """
    header, start = "id,x,y", 10 ** 17
    recipe = {**RECIPE, "steps": dropping("id")}
    case = prepared(tmp_path, [
        f"{start + place * 2},{x},{int(x > 0)}"
        for place, (_, x) in enumerate(signed_rows())
    ], header, recipe)
    new = write_lines(tmp_path / "new.csv", header, [
        *(f"{start + place * 2 + 1},{x},{int(x > 0)}"
          for place, (_, x) in enumerate(signed_rows(80)[60:])),
    ])
    if suffix == "parquet":
        new = tmp_path / "new.parquet"
        pd.read_csv(tmp_path / "new.csv").astype({"id": float}).to_parquet(new)
        result = added(case, "more", new)
        assert result["added"] == 0
        assert result["left_out"]["undecided"] > 0
        return
    result = added(case, "more", new)
    assert result["added"] == 20
    check_measures(case, result["evaluation"])

    # 番号の空の行を足すと列が小数になり, 今の行の番号の桁が落ちる
    write_lines(new, header, [
        *lines_of(case.rest), f"{start + 1},0.5,1", ",0.75,1"
    ])
    refused = added(case, "blank", new)
    assert "違う値として読まれる列 (id) がある" in refused["reason"]
    assert refused["left_out"] == {**NONE, "learned": 42}


def test_duplicates_of_the_steps(tmp_path: Path) -> None:
    """
    会員ごとに最初の 1 行だけを使うモデルでは, 学習の側の会員の行も, 評価の
    会員の 2 行目も, 新しい会員の 2 行目も足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    recipe = {**RECIPE, "steps": [
        {"op": "drop_duplicates", "columns": ["person"]}, *RECIPE["steps"]
    ]}
    case = prepared(tmp_path, recipe=recipe)
    held, rest = lines_of(case.evaluation), lines_of(case.rest)
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, person=rest[0].split(",")[1]),
        new_line(1, person=held[0].split(",")[1]), new_line(2),
        new_line(3, person="N02"), new_line(4)
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "grouped": 1, "repeated": 2}
    assert ids_in(result["evaluation"])[-2:] == ["902", "904"]
    check_measures(case, result["evaluation"])


def test_duplicates_dropped_early(tmp_path: Path) -> None:
    """
    欠損や条件の手順で先に落ちた行の会員も, 学習の側か評価にいる会員として扱う
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 会員 P00 は, x の無い 1 行だけが残りに入る
    lines = [line for place, line in enumerate(table_lines()) if place != 1]
    row = lines[0].split(",")
    lines[0] = ",".join([*row[:4], "", row[5]])
    case = prepared(tmp_path, lines, recipe={**RECIPE, "steps": [
        {"op": "drop_missing", "columns": ["x"]},
        {"op": "drop_duplicates", "columns": ["person"]}, *RECIPE["steps"]
    ]})
    held = lines_of(case.evaluation)[0].split(",")[1]
    assert any(",P00," in line for line in lines_of(case.rest))
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, person="P00"), new_line(1, person=held, x=""),
        new_line(2), new_line(3)
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "grouped": 1, "repeated": 1}
    check_measures(case, result["evaluation"])


def test_earlier_row_does_not_replace_the_evaluation(tmp_path: Path) -> None:
    """
    時刻の順で会員の最初の行を使うモデルでも, 評価の会員の前の日付の行を足さず,
    今の行を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,person,day,x,y"
    days = pd.date_range("2026-01-01", periods=60).strftime("%Y-%m-%d")
    case = prepared(tmp_path, [
        f"{number},P{place // 2:02d},{days[place]},{x},{int(x > 0)}"
        for place, (number, x) in enumerate(signed_rows())
    ], header, {**RECIPE, "steps": [
        {"op": "drop_duplicates", "columns": ["person"]},
        *dropping("id", "person", "day")
    ]}, {"time_column": "day"})
    held = lines_of(case.evaluation)[0].split(",")[1]
    source = write_lines(tmp_path / "new.csv", header, [
        f"901,{held},2020-01-01,0.5,1", "902,N1,2020-01-02,0.25,1"
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "repeated": 1}
    check_measures(case, result["evaluation"])


def test_time_sorted_table_is_added_in_file_order(tmp_path: Path) -> None:
    """
    時刻の順に並べ替えて読むモデルでも, 前の日付の行を足して今の行の位置が
    変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    days = pd.date_range("2026-01-01", periods=60)[
        np.random.default_rng(5).permutation(60)
    ].strftime("%Y-%m-%d")
    lines = [f"{number},{day},{x},{2 * x + place}" for place, (
        (number, x), day) in enumerate(zip(signed_rows(), days))]
    case = prepared(tmp_path, lines, "id,day,x,y", {
        "target": "y", "task": "regression", "steps": dropping("id", "day")
    }, {"time_column": "day"}, [[2.0]])
    source = write_lines(tmp_path / "new.csv", "id,day,x,y", [
        "901,2027-01-01,1,2.5", *lines[::-1], "902,2020/1/5,2,4.25"
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 42, "repeated": 18}
    check_measures(case, result["evaluation"], "mae")
    items = measured(case.previous, result["evaluation"], "mae")["items"]
    assert [item["values"]["mae"][0] for item in items[-2:]] == (
        pytest.approx([0.5, 0.25])
    )


def test_rows_that_cannot_be_found(tmp_path: Path) -> None:
    """
    1 行だけの書き直しは, 1 つの列だけなら見つけ, 多くの列が変わっていれば見分
    けられずに足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    other = lines_of(case.rest)[1].split(",")
    other[4] = f"{float(other[4]):.2f}"
    source = write_lines(tmp_path / "new.csv", HEADER, [
        ",".join(other), new_line(0)
    ])
    assert added(case, "one", source)["left_out"] == {
        **NONE, "undecided": 1
    }
    other[0], other[2], other[3] = "", "", ""
    write_lines(source, HEADER, [",".join(other), new_line(0)])
    assert added(case, "more", source)["added"] == 2

    # 同じ人を表す列があれば外せる
    result = added(case, "keyed", source, key_columns=["person"])
    assert result["left_out"] == {**NONE, "grouped": 1}


def test_most_rows_left_out(tmp_path: Path) -> None:
    """
    候補の半分を超えて外したときは, 残りが偏りうるので書かず, ちょうど半分なら
    書き, 1 行も使えなければその数を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    blank = [new_line(place, y="") for place in range(4)]
    fresh = [new_line(place) for place in range(10, 14)]
    source = write_lines(tmp_path / "new.csv", HEADER, [*blank, *fresh])
    result = added(case, "half", source)
    assert result["added"] == 4 and result["left_out"]["unlabeled"] == 4
    write_lines(source, HEADER, [*blank, *fresh[:3], *table_lines()])
    refused = added(case, "more", source)
    assert "見つからない行の、半分より多くを外す" in refused["reason"]
    assert refused["left_out"]["unlabeled"] == 4
    write_lines(source, HEADER, [*blank, *table_lines()])
    refused = added(case, "none", source)
    assert "見つからない行は 4 行ありますが" in refused["reason"]


def test_reasons_not_to_add(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習に使った行を言い切れないモデルが 1 つでもあれば, 理由を返して何も書か
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の置き換え

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER,
                         [new_line(place) for place in range(5)])
    first, second = case.models()

    def reason_of(
        name: str, model: dict, path: Path = source, position: int = 1
    ) -> str:
        result = added(case, name, path, models=[first, model])
        assert result["evaluation"] is None
        reason = result["reason"]
        assert not [word for word in ("取り分けられ", "抜き出", "この", "目の")
                    if word in reason]

        # モデルのことなら, 学習に渡したデータの名前と何番目かが分かる
        whose = path == source
        assert (f"学習に渡したデータ ({Path(model['path']).name})" in reason
                ) == whose
        assert result["reason_model"] == (position if whose else None)
        return reason

    # 学習の記録が無いモデル
    bare = tmp_path / "bare"
    shutil.copytree(case.following, bare)
    (bare / "dataset" / "learned.npz").unlink()
    assert "学習に使った行の記録がありません" in reason_of(
        "a", {**second, "bundle": bare})

    # 学習に渡したデータの行が消えたか, 列が無いか, 違うデータの場合
    rest = lines_of(case.rest)
    short = write_lines(tmp_path / "short.csv", HEADER, rest[:-20])
    assert "学習のときから変わっています" in reason_of(
        "b", {"bundle": case.following, "path": short})
    frame = pd.read_csv(case.rest["path"], dtype=str)
    frame.drop(columns="shop").to_csv(tmp_path / "lost.csv", index=False)
    assert "学習のときから変わっています" in reason_of(
        "c", {"bundle": case.following, "path": tmp_path / "lost.csv"})

    # 今の評価の行も学習に使ったモデル
    whole = bundle_from(tmp_path, "whole", tmp_path / "data.csv",
                        {**RECIPE, "split": {**SPLIT, "seed": 5}}, SIGN)
    assert "学習したモデルが学習に使った行があります" in reason_of(
        "d", {"bundle": whole, "path": tmp_path / "data.csv"})

    # 日付の書き方だけを変えたデータで学習していても, 同じ行と分かる
    other = write_lines(tmp_path / "other.csv", HEADER, [
        line.replace("2026-", "2026/") for line in table_lines()
    ])
    dated = bundle_from(tmp_path, "dated", other, RECIPE, SIGN,
                        {"kind": "table"})
    seen = measured(dated, case.evaluation)
    assert seen["left_out"]["learned"] == 0
    dated = bundle_from(tmp_path, "dated2", other, {
        **RECIPE, "split": {**SPLIT, "seed": 5}
    }, SIGN, {"kind": "table"})
    seen = measured(dated, case.evaluation)
    assert seen["left_out"]["learned"] == 0
    assert "学習したモデルが学習に使った行があります" in reason_of(
        "dates", {"bundle": dated, "path": other})

    # 時間の順で分けたモデルと, 前後の行を使うモデル
    for name, recipe, words in (
        ("time", {**RECIPE, "split": {"method": "time", "column": "day"}},
         "時間のつながりが切れるので、評価に行を足せません。"),
        ("lag", {**RECIPE, "steps": [
            {"op": "lag", "columns": ["x"], "lags": [1]},
            {"op": "drop_missing"}, *RECIPE["steps"]
        ]}, "予測が変わるので、評価に行を足せません。"),
    ):
        width = 2 if name == "lag" else 1
        bundle = bundle_from(tmp_path, name, Path(case.rest["path"]), recipe,
                             [[0.0] * width, [5.0] * width])
        assert words in reason_of(name + "s", {
            "bundle": bundle, "path": case.rest["path"]
        })
    # 学習に使った行の記録を照らし合わせられない場合
    read = add_items.read_table
    with monkeypatch.context() as patch:
        patch.setattr(add_items, "read_table",
                      lambda *given: replace(read(*given), sure=False))
        assert "先頭の 0 が学習のときと違う可能性" in reason_of(
            "f", second, position=0)
    empty = write_lines(tmp_path / "empty.csv", HEADER, [])
    assert "行が 1 つも無い" in reason_of("e", second, empty)


def test_marks_of_the_record_are_enough(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    つないだ表で, 学習に使ったと記録から分かった行は, 残りに同じ中身の行が無く
    ても外れることを確かめる関数

    使う列だけの指紋のように, 記録の側の照らし方が増えたときのため

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の置き換え

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER,
                         [new_line(place) for place in range(6)])
    read = add_items.read_table

    def marking(bundle: Any, path: Path, options: dict) -> Any:
        table = read(bundle, path, options)
        marks = (table.rows.frame["id"].astype(int) == 902).to_numpy()
        return replace(table, learned=table.learned | marks)

    with monkeypatch.context() as patch:
        patch.setattr(add_items, "read_table", marking)
        result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": 1}
    assert "902" not in ids_in(result["evaluation"])


def test_models_that_disagree_on_the_answer(tmp_path: Path) -> None:
    """
    正解の分け方がモデルによって逆なら, どちらの名前を書くかを決められないので
    足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,active,x"
    rule = {"op": "condition", "column": "active", "compare": "==",
            "value": 0, "positive": 1, "negative": 0}
    recipe = {"target": "active", "task": "classification",
              "steps": [rule, *dropping("id")]}
    case = prepared(tmp_path, [f"{number},{int(x <= 0)},{x}"
                               for number, x in signed_rows()], header, recipe)
    turned = {**rule, "positive": 0, "negative": 1}
    bundle = bundle_from(tmp_path, "turned", Path(case.rest["path"]), {
        **recipe, "steps": [turned, *dropping("id")]
    }, SIGN, case.rest["options"])
    source = write_lines(tmp_path / "new.csv", header,
                         ["901,0,0.5", "902,1,-0.5"])
    result = added(case, "more", source, models=[
        case.models()[0], {**case.models()[1], "bundle": bundle}
    ])
    assert result["left_out"] == {**NONE, "undecided": 2}
    assert "見つからない行は 2 行ありますが" in result["reason"]
    assert "正解の名前がモデルによって違う" in result["reason"]


def test_answers_changed_by_two_steps(tmp_path: Path) -> None:
    """
    数の手順をかけてから言葉のクラスに分けた目的変数でも, 今の評価に書いてある
    分けた後の名前に影響されずに, 足す行の名前を決めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,y"
    case = prepared(tmp_path, [f"{number},{x},{100 * x:.1f}"
                               for number, x in signed_rows()], header, {
        "target": "y", "task": "classification", "steps": [
            {"op": "clip", "columns": ["y"], "factor": 1.5},
            {"op": "condition", "column": "y", "compare": ">", "value": 0,
             "positive": "高い", "negative": "低い"}, *dropping("id")
        ]
    })
    source = write_lines(tmp_path / "new.csv", header,
                         ["901,9.5,71.3", "902,-9.5,-21.3", "903,9.25,"])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "unlabeled": 1}
    assert lines_of(result["evaluation"])[-2:] == [
        "901,9.5,高い", "902,-9.5,低い"
    ]
    check_measures(case, result["evaluation"])


def test_model_with_more_columns(tmp_path: Path) -> None:
    """
    今の評価に無い列で学習したモデルは断り, 先に行を足してから列の値を入れれば,
    そのモデルが学習に使った行だけが外れて測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    fresh = [new_line(place) for place in range(20)]
    source = write_lines(tmp_path / "new.csv", HEADER, fresh)
    wide = write_lines(tmp_path / "wide.csv", f"{HEADER},calls", [
        f"{line},{place % 7}"
        for place, line in enumerate([*table_lines(), *fresh])
    ])
    trained = write_lines(tmp_path / "trained.csv", f"{HEADER},calls", [
        line for line in wide.read_text(encoding="utf-8").splitlines()[1:]
        if line.rsplit(",", 1)[0] in {*lines_of(case.rest), *fresh[:5]}
    ])
    bundle = bundle_from(tmp_path, "calls", trained, {
        **RECIPE, "split": {**SPLIT, "test": 0.0}
    }, [[0.0, 0.0], [5.0, 0.0]])
    with pytest.raises(
        ValueError, match="\\(trained.csv\\) にある列 \\(calls\\) が、今の"
    ):
        added(case, "early", source, models=[
            case.models()[0], {"bundle": bundle, "path": trained}
        ])

    # 足した評価に列の値を入れる
    longer = added(case, "more", source, models=case.models()[:1])
    side = longer["evaluation"]
    result = widen_evaluation(case.previous, side["path"], wide,
                              tmp_path / "widened", bundle, side["options"])
    assert result["left_out"] == {"learned": 5, "undecided": 0, "missing": 0}
    found = measured(bundle, result["evaluation"])
    assert len(found["items"]) == 51 and found["left_out"]["learned"] == 0

    # 列の値を入れた評価にも, 列の無いデータで学習した前のモデルと, 列のある
    # データで学習したモデルを一緒に照らして足せる
    case.evaluation, case.following = result["evaluation"], bundle
    more = write_lines(tmp_path / "later.csv", f"{HEADER},calls", [
        *wide.read_text(encoding="utf-8").splitlines()[1:],
        f"{new_line(30)},3", f"{new_line(31)},4"
    ])
    again = added(case, "again", more, models=[
        case.models()[0], {"bundle": bundle, "path": trained}
    ])
    assert again["left_out"] == {**NONE, "learned": 89, "repeated": 51}
    assert again["added"] == 2
    check_measures(case, again["evaluation"])

    # 前のモデルの学習に渡したデータに無い列では, 同じ人や物かを比べられない
    with pytest.raises(ModelDataError) as caught:
        added(case, "keys", more, key_columns=["calls"], models=[
            {"bundle": bundle, "path": trained}, case.models()[0]
        ])
    assert caught.value.position == 1 and str(caught.value) == (
        "同じ人や物を表す列 (calls) が、学習に渡したデータ (data_rest.csv) に"
        "ありません。"
    )

    # 前のモデルの学習に渡したデータとは, 両方にある列だけで比べる
    for name in ("date", "wide"):
        other = write_lines(tmp_path / f"{name}.csv", f"{HEADER},calls", [
            ",".join(REWRITTEN[name](line.split(",")))
            for line in more.read_text(encoding="utf-8").splitlines()[1:]
        ])
        again = added(case, name, other, models=case.models()[:1])
        assert again["left_out"]["learned"] == 84


def test_failure_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書き込みの途中, 読み直し, 名前を移すところで失敗しても書きかけが残らず, 同じ
    場所でやり直せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の置き換え

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER,
                         [new_line(place) for place in range(5)])
    write = Path.write_bytes

    def half(path: Path, raw: bytes) -> int:
        # ほかのディスクからは移せないので, 書き出し先の隣に書く
        assert tmp_path in path.parents
        write(path, raw[:len(raw) // 2])
        raise OSError(28, "No space left on device")

    def failing(*given: Any) -> None:
        raise OSError("失敗")

    for target, name, changed in (
        (Path, "write_bytes", half), (Path, "rename", failing),
        (add_items, "check_longer", failing),
        (add_items, "check_model", failing)
    ):
        files = snapshot(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(target, name, changed)
            with pytest.raises(OSError):
                add_evaluation_items(
                    case.evaluation["path"], source, tmp_path / "more",
                    case.models(), case.evaluation["options"]
                )
        assert snapshot(tmp_path) == files
        assert not (tmp_path / "more").exists()
        assert not list(tmp_path.glob(".*"))

    # 書きかけに使いそうな名前の, 使う人のフォルダには触らない
    mine = [tmp_path / name for name in (".more.writing", ".writing-more")]
    for folder in mine:
        folder.mkdir()
        write_lines(folder / "memo.csv", "a", ["1"])
    files = snapshot(tmp_path)
    result = add_evaluation_items(
        case.evaluation["path"], source, tmp_path / "more", case.models(),
        case.evaluation["options"]
    )
    after = snapshot(tmp_path)
    assert result["added"] == 5
    assert set(after) - set(files) == {Path(result["evaluation"]["path"])}
    assert {path: after[path] for path in files} == files
    assert sorted(tmp_path.glob(".*")) == sorted(mine)

    # 書いたフォルダは, ふつうに作ったフォルダと同じく読める. 親のフォルダが無
    # ければ作る
    (tmp_path / "plain").mkdir()
    assert (tmp_path / "more").stat().st_mode == (
        tmp_path / "plain"
    ).stat().st_mode
    deep = add_evaluation_items(
        case.evaluation["path"], source, tmp_path / "a" / "b" / "more",
        case.models(), case.evaluation["options"]
    )
    assert deep["added"] == 5 and len(list(tmp_path.glob("a/b/*"))) == 1


def test_written_file_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いた評価を読み直し, 今の行か足した行が変わっているか, 行の数が違うか, 学習
    に使った行があれば, 書かずに理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の置き換え

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER,
                         [new_line(place) for place in range(5)])
    make = add_items.longer_file
    held, rest = lines_of(case.evaluation), lines_of(case.rest)

    def refused(name: str, change: Callable[[str], str]) -> str:
        def changed(*given: Any) -> tuple[bytes, dict]:
            raw, options = make(*given)
            return change(raw.decode("utf-8")).encode("utf-8"), options

        with monkeypatch.context() as patch:
            patch.setattr(add_items, "longer_file", changed)
            result = add_evaluation_items(
                case.evaluation["path"], source, tmp_path / name,
                case.models(), case.evaluation["options"]
            )
        assert result["evaluation"] is None and result["added"] == 0
        assert not (tmp_path / name).exists()
        return result["reason"]

    words = "書いてある文字のまま行を取り出せない"
    assert words in refused("a", lambda text: text.replace(
        held[3], rest[3]))
    assert words in refused("b", lambda text: text.replace(
        new_line(1), new_line(7)))
    assert words in refused("c", lambda text: text.replace(
        f"{held[3]}\n", ""))
    assert words in refused("d", lambda text: f"{text}{new_line(8)}\n")
    with monkeypatch.context() as patch:
        patch.setattr(add_items, "check_longer", lambda *given: None)
        assert "学習に使った行が評価に混ざりうる" in refused(
            "e", lambda text: text.replace(new_line(1), rest[3]))
        assert "違う値として読まれるので" in refused(
            "f", lambda text: text.replace(new_line(1), new_line(7)))

    # 予測できるかどうかだけが変わる場合
    read = add_items.read_table

    def ready(bundle: Any, path: Path, options: dict) -> Any:
        table = read(bundle, path, options)
        return table if Path(path).parent.name != "g" else (
            replace(table, ready=np.ones_like(table.ready))
        )

    lines = lines_of(case.evaluation)
    row = lines[0].split(",")
    lines[0] = ",".join([*row[:4], "", row[5]])
    write_lines(Path(case.evaluation["path"]), HEADER, lines)
    assert add_evaluation_items(
        case.evaluation["path"], source, tmp_path / "fine", case.models(),
        case.evaluation["options"]
    )["added"] == 5
    with monkeypatch.context() as patch:
        patch.setattr(add_items, "read_table", ready)
        assert "違う値として読まれるので" in refused("g", lambda text: text)


def test_places_and_kinds(tmp_path: Path) -> None:
    """
    既にある場所, 無いデータ, モデルの無い呼び出し, フォルダと表の組み合わせを
    断り, 表のモデルとフォルダには足せない理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER, [new_line(0)])
    (tmp_path / "file").write_text("前の結果", encoding="utf-8")
    for name in ("aside", "file"):
        files = snapshot(tmp_path)
        with pytest.raises(FileExistsError, match="既にあります"):
            add_evaluation_items(case.evaluation["path"], source,
                                 tmp_path / name, case.models())
        assert snapshot(tmp_path) == files
    with pytest.raises(ValueError, match="none.csv がありません"):
        added(case, "more", tmp_path / "none.csv")
    with pytest.raises(ValueError, match="gone.csv がありません"):
        added(case, "more", source, models=[
            {"bundle": case.previous, "path": tmp_path / "gone.csv"}
        ])
    with pytest.raises(ValueError, match="モデルを 1 つ以上"):
        added(case, "more", source, models=[])

    # フォルダ. 片方だけがフォルダなら, 理由ではなく例外で止める
    folder = tmp_path / "pets"
    folder.mkdir()
    with pytest.raises(ValueError, match="種類が、今の評価と違います"):
        added(case, "more", folder)
    with pytest.raises(ValueError, match="種類が、今の評価と違います"):
        added(case, "more", source, models=[
            {"bundle": case.previous, "path": folder}
        ])
    result = add_evaluation_items(folder, folder, tmp_path / "more", [
        {"bundle": case.previous, "path": folder}
    ])
    assert result["evaluation"] is None and result["unit"] == "件"
    assert "1 つの表のファイルではない" in result["reason"]
    assert not (tmp_path / "more").exists()


def test_loaded_bundles_and_long_names(tmp_path: Path) -> None:
    """
    読み込んだ推論パッケージも渡せ, 長い名前の評価では書く名前を縮めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    place = tmp_path / f"{'評' * 80}.csv"
    shutil.copy(case.evaluation["path"], place)
    case.evaluation = {**case.evaluation, "path": str(place)}
    source = write_lines(tmp_path / "new.csv", HEADER, [new_line(0)])
    models = [{**model, "bundle": load_bundle(model["bundle"])}
              for model in case.models()]
    result = added(case, "more", source, models=models)
    name = Path(result["evaluation"]["path"]).name
    assert name.startswith("評" * 79) and name.endswith("_added.csv")
    assert len(name.encode("utf-8")) <= 255


def test_names_of_the_data_in_reasons() -> None:
    """
    取り分けの理由の文を使い回すときに, どのデータのことかを書き, 取り分けの話を
    残さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in add_items.REASONS:
        reason = add_rules.added_reason(text, "学習に渡したデータ (a.csv) ")
        assert not re.search("この(表|デ|種)|取り分け|抜き出|\\{", reason)
        assert reason.endswith("評価に行を足せません。")

    assert add_rules.added_reason(
        "この表には、書けない列があるので、評価に使う行を取り分けられません。",
        add_items.ADDED
    ) == "足すデータには、書けない列があるので、評価に行を足せません。"

    # もう行を足せない理由の文なら, そのまま
    for text in (add_items.NOTHING, add_items.BIASED, add_items.UNWRITTEN):
        assert add_rules.added_reason(text, "今の評価") == text


def test_model_whose_data_fails(tmp_path: Path) -> None:
    """
    学習に渡したデータのファイルの名前が同じモデルが並んでいても, 何番目のデータ
    を読めないかが分かり, 文はそのモデルだけを渡したときと同じことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    source = write_lines(tmp_path / "new.csv", HEADER,
                         [new_line(place) for place in range(5)])
    first, second = case.models()
    text = Path(case.rest["path"]).read_text(encoding="utf-8")
    contents = {
        "empty": "", "torn": 'id,x\n"1,2\n3,4\n',
        "lost": text.replace(",x,", ",z,"), "missing": None, "folder": None
    }
    for name in ("good", *contents):
        (tmp_path / name).mkdir()
    shutil.copy(case.rest["path"], tmp_path / "good" / "train.csv")
    first["path"] = tmp_path / "good" / "train.csv"
    words = {"empty": "train.csv は空です", "torn": "列の数が違います",
             "lost": "学習に使う列が足りません: x", "missing": "がありません。",
             "folder": "学習に渡したデータ (train.csv) の種類が"}
    for name, content in contents.items():
        path = tmp_path / name / "train.csv"
        if content is not None:
            path.write_text(content, encoding="utf-8")
        elif name == "folder":
            path.mkdir()
        broken = {**second, "path": path}
        said = []
        for models in ([first, broken], [broken, first], [broken]):
            with pytest.raises(ModelDataError, match=re.escape(
                words[name]
            )) as caught:
                added(case, "more", source, models=models)
            assert models[caught.value.position] is broken
            assert type(caught.value.__cause__) is ValueError
            said.append(str(caught.value))
        assert len(set(said)) == 1 and "目の" not in said[0]

    # 元の例外から, その元の例外へもたどれる
    broken = {**second, "path": tmp_path / "empty" / "train.csv"}
    with pytest.raises(ModelDataError) as caught:
        added(case, "more", source, models=[first, broken])
    assert caught.value.__cause__.__cause__ is not None
    again = pickle.loads(pickle.dumps(caught.value))
    assert (str(again), again.position) == (str(caught.value), 1)

    # 渡し忘れたもの
    for name, word in (("path", "学習に渡したデータの場所 (path)"),
                       ("bundle", "推論パッケージ (bundle)")):
        lacking = {key: value for key, value in second.items() if key != name}
        with pytest.raises(ModelDataError, match=re.escape(
            f"{word} の無いモデルがあります。"
        )) as caught:
            added(case, "more", source, models=[first, lacking])
        assert caught.value.position == 1


def test_data_that_fails_apart_from_models(tmp_path: Path) -> None:
    """
    今の評価か足すデータが原因の失敗は, どのモデルのことともせず, どちらのデータ
    のことかを書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    fresh = [new_line(place) for place in range(5)]
    source = write_lines(tmp_path / "new.csv", HEADER, fresh)
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")

    def error_of(path: Path, **given: Any) -> ValueError:
        with pytest.raises(ValueError) as caught:
            added(case, "more", path, **given)
        assert not isinstance(caught.value, ModelDataError)
        return caught.value

    error = error_of(empty)
    assert str(error) == (
        "足すデータ empty.csv を表として読めません (empty.csv は空です)。"
    )
    assert "空です" in str(error.__cause__)
    assert "今の評価にある列 (x) が" in str(error_of(write_lines(
        tmp_path / "lost.csv", HEADER.replace("x", "z"), fresh)))
    assert "無いクラス (多い)" in str(error_of(write_lines(
        tmp_path / "word.csv", HEADER, [new_line(0, y="多い")])))
    assert str(error_of(source, key_columns=["member"])) == (
        "同じ人や物を表す列 (member) が、今の評価にありません。"
    )
    held, case.evaluation = case.evaluation, {
        **case.evaluation, "path": str(empty)
    }
    assert str(error_of(source)) == (
        "今の評価 empty.csv を表として読めません (empty.csv は空です)。"
    )
    case.evaluation = held

    # 1 つのモデルのことではない理由と, 足せた場合
    known = write_lines(tmp_path / "known.csv", HEADER, lines_of(case.rest))
    result = added(case, "known", known)
    assert result["reason"] == add_items.NOTHING
    assert result["reason_model"] is None
    result = added(case, "more", source)
    assert result["reason"] is None and result["reason_model"] is None


def test_swapped_data_of_two_models(tmp_path: Path) -> None:
    """
    2 つのモデルの学習に渡したデータを取り違えると, 行の足りないデータを渡した
    モデルが何番目かを返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path)
    fresh = [new_line(place) for place in range(30)]
    source = write_lines(tmp_path / "new.csv", HEADER, fresh)
    (tmp_path / "later").mkdir()
    later = write_lines(tmp_path / "later" / "data_rest.csv", HEADER,
                        [*lines_of(case.rest), *fresh[:20]])
    other = bundle_from(tmp_path, "later_model", later, RECIPE, SIGN)
    first = case.models()[0]
    second = {"bundle": other, "path": later}
    right = added(case, "right", source, models=[first, second])
    assert right["added"] == 10 and right["reason_model"] is None

    first["path"], second["path"] = second["path"], first["path"]
    for name, models in (("a", [first, second]), ("b", [second, first])):
        result = added(case, name, source, models=models)
        assert "(data_rest.csv) が、学習のときから変わっています" in (
            result["reason"]
        )
        assert models[result["reason_model"]] is second


def test_people_linked_by_the_same_text(tmp_path: Path) -> None:
    """
    学習に渡したデータの文と同じ文に別の人の番号が付いていれば, その文を学習に
    使っていなくても, その人の別の行を外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,person,text,label"
    source = write_lines(tmp_path / "data.csv", header, [
        f"{place:03d},P{place:02d},{place:03d} 番の文,{'ab'[place % 2]}"
        for place in range(60)
    ])
    previous = text_bundle(tmp_path, "previous", source)
    sides = set_aside_rows(previous, source, tmp_path / "aside")
    following = text_bundle(tmp_path, "following", Path(sides["rest"]["path"]),
                            {**SPLIT, "seed": 3})
    case = Case(tmp_path, previous, following, sides["evaluation"],
                sides["rest"])
    given = ids_in(case.rest)
    new = write_lines(tmp_path / "new.csv", header, [
        *(f"7{number},N{number},{number} 番の文,a" for number in given),
        *(f"8{number},N{number},8{number} 番の文,b" for number in given),
        *(f"90{place},M{place},90{place} 番の文,a" for place in range(3))
    ])
    result = added(case, "more", new, key_columns=["person"],
                   models=case.models()[1:])
    left_out = result["left_out"]
    assert left_out["learned"] + left_out["rest"] == len(given)
    assert left_out["rest"] > 0 and left_out["grouped"] == len(given)
    assert ids_in(result["evaluation"])[-3:] == ["900", "901", "902"]


def test_people_linked_by_the_steps(tmp_path: Path) -> None:
    """
    前処理が学習の側の行と重複とみなす行と, 同じ物の番号を持つ行も外すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    case = prepared(tmp_path, recipe={**RECIPE, "steps": [
        {"op": "drop_duplicates", "columns": ["person"]}, *RECIPE["steps"]
    ]})
    taught = lines_of(case.rest)[0].split(",")[1]
    source = write_lines(tmp_path / "new.csv", HEADER, [
        new_line(0, person=taught, shop="新"), new_line(1, shop="新"),
        new_line(2, shop="他"), new_line(3, shop="別")
    ])
    result = added(case, "more", source, key_columns=["shop"])
    assert result["left_out"] == {**NONE, "grouped": 2}
    assert ids_in(result["evaluation"])[-2:] == ["902", "903"]


def test_source_of_the_target_is_not_compared(tmp_path: Path) -> None:
    """
    目的変数を条件で作った元の列の値だけが違う行も, 学習に使った行として外す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,score,x"
    load = {"derive": [{"name": "high", "column": "score", "compare": ">=",
                        "value": 50, "positive": "高い", "negative": "低い"}]}
    case = prepared(tmp_path, [
        f"{number},{60 if x > 0 else 10},{x}" for number, x in signed_rows()
    ], header, {"target": "high", "task": "classification",
                "steps": dropping("id", "score")}, load)
    rows = [line.split(",") for line in lines_of(case.rest)]
    source = write_lines(tmp_path / "new.csv", header, [
        *(f"{row[0]},{int(row[1]) + 1},{row[2]}" for row in rows),
        *(f"90{place},70,{place + 0.5}" for place in range(3))
    ])
    result = added(case, "more", source)
    assert result["left_out"] == {**NONE, "learned": len(rows)}
    assert result["added"] == 3


def test_target_of_another_model_is_not_compared(tmp_path: Path) -> None:
    """
    2 つ目のモデルだけが予測する列の値が違う行も, 学習に使った行として外すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,y,z"
    case = prepared(tmp_path, [
        f"{number},{x},{int(x > 0)},{int(x > 0.5)}"
        for number, x in signed_rows()
    ], header, {**RECIPE, "steps": dropping("id", "z")})
    fresh = [f"9{place:02d},{place / 8 + 3},1,1" for place in range(50)]
    later = write_lines(tmp_path / "later.csv", header,
                        [*lines_of(case.rest), *fresh[:20]])
    other = bundle_from(tmp_path, "other", later, {
        "target": "z", "task": "classification", "steps": dropping("id", "y")
    }, SIGN)
    source = write_lines(tmp_path / "new.csv", header,
                         [f"{line[:-1]}0" for line in fresh])
    for name, models in (("a", 1), ("b", -1)):
        result = added(case, name, source, models=[
            case.models()[0], {"bundle": other, "path": later}
        ][::models])
        assert result["left_out"]["learned"] > 0
        assert sum(result["left_out"].values()) == 20
        assert ids_in(result["evaluation"])[-30:] == [
            line[:3] for line in fresh[20:]
        ]


def test_notes_of_two_models() -> None:
    """
    モデルごとの結果が違っても, 理由の決まった行だけを数え, どれかのモデルの
    知らせを 1 度ずつ返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def marked(*places: int) -> np.ndarray:
        """
        6 行のうち, 選んだ行だけが True の真偽値を返す関数

        Parameters
        ----------
        *places: int
            行の位置

        Returns
        ----------
        rows: np.ndarray
            行ごとの真偽値
        """
        rows = np.isin(np.arange(6), places)

        return rows

    # 3 と 4 の行は, もう片方のモデルが学習に使った行
    first = add_items.RowFindings(
        {}, [], before=None, inputs={}, alike=marked(0, 3),
        renewed=marked(0, 3), doubtful=marked(), crowd=None, clear=1.0,
        notes={"x": "1 つ目。"}
    )
    second = replace(
        first, alike=marked(1, 4), renewed=marked(), doubtful=marked(3, 5),
        crowd="偏り。", clear=0.0, notes={"x": "2 つ目。"}
    )
    kept, undecided = marked(5), marked(0, 1, 2)
    for done in (False, True):
        assert add_items.found_notes([first, second], kept, undecided,
                                     ["番号"], done) == [
            "1 つ目。", add_items.RENEWED.format(1, "番号"),
            add_items.ALIKE.format(1) + "偏り。",
            add_items.TRUSTED.format(1, "番号")
            + add_items.TRUSTED_NEXT[done],
            add_items.UNPROVED.format("番号")
        ]

    # 番号の列の勧めは 1 度だけ
    found = [replace(one, renewed=marked(), doubtful=marked())
             for one in (first, second)]
    for done, rest in ((False, ""), (True, add_items.IF_NEW)):
        assert add_items.found_notes(found, kept, undecided, [], done) == [
            "1 つ目。",
            add_items.ALIKE.format(2) + "偏り。" + add_items.ALIKE_NEXT[done],
            add_items.BLURRED + rest
        ]
        assert add_items.found_notes(found, kept, marked(2), [], done) == [
            "1 つ目。", add_items.BLURRED + add_items.BLURRED_NEXT[done]
        ]


def test_notes_of_moved_columns() -> None:
    """
    書き方の変わった列の知らせで, どのモデルから見ても今までの値が全て空の列だけ
    を直さなくてよいとし, 足した後には足し直しを勧めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def told(done: bool, *models: tuple[list, set]) -> list[str]:
        """
        書き方の変わった列と値のある列の名前から, 知らせの文を作る関数

        Parameters
        ----------
        done: bool
            行を足したか
        *models: tuple[list, set]
            モデルごとの, RowFindings の moved と written

        Returns
        ----------
        notes: list[str]
            文
        """
        rows = np.zeros(1, dtype=bool)
        notes = add_items.found_notes([add_items.RowFindings(
            {}, [], before=None, inputs={}, alike=rows, renewed=rows,
            doubtful=rows, crowd=None, clear=1.0, notes={}, moved=moved,
            written=written
        ) for moved, written in models], rows, rows, [], done)

        return notes

    assert told(True, ([], {"a"})) == []
    for done in (False, True):
        changed, filled = add_items.MOVED_NEXT, add_items.FILLED_NEXT
        assert told(done, (["a", "b"], {"a", "b", "c"})) == [
            add_items.MOVED.format("a、b") + changed[done]
        ]
        assert told(done, ([], {"c"}), (["a", "b"], {"c"})) == [
            add_items.FILLED.format("a、b") + add_items.REFILLED
            + filled[done]
        ]
        assert told(done, (["a", "b"], {"c"}), ([], {"a"})) == [
            add_items.MOVED.format("a") + changed[done]
            + add_items.FILLED.format("b")
        ]


def test_next_steps_after_adding() -> None:
    """
    足した行のことを知らせる文は, 足した後には, 足した行を除いて足し直すようには
    勧めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for before, after in (add_items.MOVED_NEXT, add_items.FILLED_NEXT,
                          add_items.BLURRED_NEXT, add_items.TRUSTED_NEXT):
        assert before.endswith("。") and "足し直してください" in before
        assert "足し直" not in after and "そのままでかまいません" in after
        assert "次に足すときは" in after
    for note in add_item_reasons.KEPT_NOTES.values():
        assert "足し直" not in note and "次に足すときは" in note
