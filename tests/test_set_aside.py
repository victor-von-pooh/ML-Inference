"""
評価に使う行を取り分ける set_aside_rows のテスト
"""
import csv
import io
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec, save_weights
from ml_eda import export_dataset, load_data, load_tables
from test_measure import values_of
from test_truth_metric import segment_bundle

from ml_inference import (
    make_bundle, measure_answers, measure_bundle, predict, set_aside_rows
)
from ml_inference import set_aside
from ml_inference.csv_rows import (
    CsvRecord, cell_spans, csv_records, read_rows, with_cell
)

# 学習用 5 割, 検証用 2 割, テスト用 3 割
SPLIT = {"method": "random", "valid": 0.2, "test": 0.3, "seed": 1}

# x が 0 より大きければ 2 つ目のクラスを答える重み
SIGN = [[0.0], [5.0]]


def bundle_from(
    root: Path, name: str, source: Path, recipe: dict, weight: list,
    load: Optional[dict] = None
) -> Path:
    """
    ファイルのデータを分けて, 重みを決めた全結合の 1 層の推論パッケージを
    作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    source: Path
        学習のデータ
    recipe: dict
        レシピ (format_version, steps, split は省ける)
    weight: list
        (出力の幅, 入力の列の数) の重み
    load: Optional[dict] = None
        学習のデータの読み込みの設定

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    dataset = root / f"{name}_dataset"
    export_dataset(
        load_data(source, **(load or {})),
        {"format_version": 1, "steps": [], "split": SPLIT, **recipe}, dataset
    )
    torch.save({
        "nodes.head.weight": torch.tensor(weight, dtype=torch.float32),
        "nodes.head.bias": torch.zeros(len(weight)),
    }, root / f"{name}.pt")
    make_bundle(root / name, linear_spec(len(weight[0]), len(weight)),
                dataset, root / f"{name}.pt")

    return root / name


def dropping(*columns: str) -> list[dict]:
    """
    列を入力から外す手順を返す関数

    Parameters
    ----------
    *columns: str
        列の名前

    Returns
    ----------
    steps: list[dict]
        手順の並び
    """
    steps = [{"op": "drop_columns", "columns": list(columns)}]

    return steps


def ids_in(side: dict) -> list[str]:
    """
    書き出した CSV の, 先頭の列の値を返す関数

    Parameters
    ----------
    side: dict
        set_aside_rows の evaluation か rest

    Returns
    ----------
    ids: list[str]
        書いてある文字 (ファイルの順)
    """
    text = Path(side["path"]).read_text(encoding="utf-8-sig")
    ids = [row[0] for row in csv.reader(io.StringIO(text, newline=""))][1:]
    assert len(ids) == side["rows"]

    return ids


def signed_rows(count: int = 60) -> list[tuple[str, float]]:
    """
    番号と, 0 をまたぐ x の組を返す関数

    Parameters
    ----------
    count: int = 60
        行の数

    Returns
    ----------
    rows: list[tuple[str, float]]
        001 の形の番号と, 行ごとに違う x
    """
    x = np.random.default_rng(3).normal(size=count).round(4)
    rows = [(f"{place:03d}", float(value)) for place, value in enumerate(x)]

    return rows


def write_lines(path: Path, header: str, lines: list[str]) -> Path:
    """
    CSV を書く関数

    Parameters
    ----------
    path: Path
        場所
    header: str
        列の名前の行
    lines: list[str]
        データの行

    Returns
    ----------
    path: Path
        渡した場所
    """
    path.write_text("\n".join([header, *lines, ""]), encoding="utf-8")

    return path


@pytest.mark.parametrize("encoding, mark, end", [
    ("utf-8", b"", "\n"), ("utf-8", b"\xef\xbb\xbf", "\r\n"),
    ("cp932", b"", "\r\n"), ("euc-jp", b"", "\n")
])
def test_rows_keep_their_bytes(
    tmp_path: Path, encoding: str, mark: bytes, end: str
) -> None:
    """
    2 つに分けた行が, 元のファイルのバイト列のままで, 重ならず全て揃い,
    評価の行を測った数が手計算と合うことを確かめる関数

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

    Returns
    ----------
    None
    """
    # 先頭の 0, 桁区切り, 引用符, 引用符の中の改行と区切り文字, 空の正解,
    # 桁の多い小数, 余分な空白, 空行
    header = '"番,号",量,メモ,x,y'
    rows, lines = signed_rows(), []
    for place, (number, x) in enumerate(rows):
        y = "" if place % 9 == 4 else f"{2 * x + place / 10:.17g}"
        lines.append(
            f'{number},"1,{place:03d}","能表 {place}{end}""引用"", 終" ,'
            f" {x:.6f},{y}"
        )
    body = [f"{line}{end}".encode(encoding) for line in lines]
    raw = mark + b"".join([
        f"{header}{end}".encode(encoding), *body[:30], end.encode(),
        *body[30:]
    ])
    source = tmp_path / "data.csv"
    source.write_bytes(raw)
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression",
        "steps": dropping("番,号", "量", "メモ")
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None

    # バイト列のまま, 元の順で, どちらか片方にだけある
    parts = {}
    for name in ("evaluation", "rest"):
        found = Path(result[name]["path"]).read_bytes()
        first = mark + f"{header}{end}".encode(encoding)
        assert found.startswith(first)
        parts[name] = [line for line in body if line in found]
        assert found == first + b"".join(parts[name])
        assert result[name]["rows"] == len(parts[name])
    assert sorted(parts["evaluation"] + parts["rest"]) == sorted(body)

    # 一部の行で文字コードの判定が変わらないように, 設定に書いてある
    for name in parts:
        options = result[name]["options"]
        assert options["encoding"].replace("-sig", "") == encoding
        assert options["sep"] == ","

    # 正解のある 53 行の 3 割がテスト用. 空の正解は残りの側
    assert len(parts["evaluation"]) == 16
    assert not any(line.endswith(f",{end}".encode())
                   for line in parts["evaluation"])

    # 学習に使った件が無く, 絶対誤差が手計算と合う
    measured = measure_bundle(
        bundle, result["evaluation"]["path"], "mae", id_column="番,号",
        options=result["evaluation"]["options"]
    )
    assert measured["left_out"] == {"failed": 0, "unlabeled": 0,
                                    "learned": 0}
    assert measured["learned_checked"]
    values = values_of(measured, "mae")
    assert len(values) == 16
    for number, (error, one) in values.items():
        assert error == pytest.approx(int(number) / 10, abs=1e-5)
        assert one == 1


def test_next_model_never_learns_evaluation(tmp_path: Path) -> None:
    """
    残りの行だけで別のモデルを学習すると, 評価の行が 1 件もその学習に
    使った件にならず, 2 つのモデルを同じ件で比べられることを確かめる関数

    丸ごと渡した場合は学習に使った件が混ざることも確かめる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_lines(tmp_path / "data.csv", "id,x,active", [
        f"{number},{x},{0 if x > 0 else 1}" for number, x in signed_rows()
    ])
    split_target = {"op": "condition", "column": "active", "compare": "==",
                    "value": 0, "positive": 1, "negative": 0}
    recipe = {"target": "active", "task": "classification",
              "steps": [split_target, *dropping("id")]}
    bundle = bundle_from(tmp_path, "first", source, recipe, SIGN)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    evaluation, rest = result["evaluation"], result["rest"]

    # 次のモデルは分け方を変えて, 残りの行か, 丸ごとのデータで学習する
    for seed in range(4):
        split = {**SPLIT, "seed": seed, "test": 0.1}
        for path, load, clean in (
            (rest["path"], rest["options"], True), (source, {}, False)
        ):
            other = bundle_from(
                tmp_path, f"next{seed}{clean}", Path(path),
                {**recipe, "split": split}, [[0.0], [-1.0]], load
            )
            measured = measure_bundle(other, evaluation["path"], "accuracy",
                                      options=evaluation["options"])
            assert measured["learned_checked"]
            assert (measured["left_out"]["learned"] == 0) == clean
            if clean:
                # 向きが逆のモデルなので, 全て外れる
                assert len(measured["items"]) == evaluation["rows"] == 18
                assert not any(
                    top for top, _ in values_of(measured, "accuracy").values()
                )
    first = measure_bundle(bundle, evaluation["path"], "accuracy",
                           options=evaluation["options"])
    assert set(map(tuple, values_of(first, "accuracy").values())) == {(1, 1)}


@pytest.mark.parametrize("derived", [False, True])
def test_split_target_is_written_after_split(
    tmp_path: Path, derived: bool
) -> None:
    """
    条件で分けた目的変数は, 評価の行の正解だけ分けた後の値で書き, 残りの
    行は元の値のままで, 数にできない正解は残りの側に入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    derived: bool
        前処理の手順ではなく, 読み込みの設定で分けるか

    Returns
    ----------
    None
    """
    # 0 なら 1 に分ける. 「不明」の行は x が正でも負でもある
    rows = signed_rows()
    lines = [
        f"{number},{'不明' if place % 7 == 3 else int(x <= 0)},{x}"
        for place, (number, x) in enumerate(rows)
    ]
    source = write_lines(tmp_path / "data.csv", "id,active,x", lines)
    rule = {"column": "active", "compare": "==", "value": "0",
            "positive": 1, "negative": 0}
    steps = dropping("id", "active") if derived else [
        {"op": "condition", **rule}, *dropping("id")
    ]
    bundle = bundle_from(tmp_path, "signs", source, {
        "target": "left" if derived else "active", "steps": steps,
        "task": "classification"
    }, SIGN, {"derive": [{"name": "left", **rule}]} if derived else None)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    x_of = dict(rows)
    chosen = ids_in(result["evaluation"])
    assert not any(int(number) % 7 == 3 for number in chosen)
    text = Path(result["evaluation"]["path"]).read_text(encoding="utf-8")
    assert text.splitlines()[1:] == [
        f"{number},{int(x_of[number] <= 0)},{x_of[number]},"
        f"{int(x_of[number] > 0)}" if derived
        else f"{number},{int(x_of[number] > 0)},{x_of[number]}"
        for number in chosen
    ]
    rest = Path(result["rest"]["path"]).read_text(encoding="utf-8")
    assert rest.splitlines()[1:] == [
        line for line in lines if line[:3] not in chosen
    ]
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              "accuracy",
                              options=result["evaluation"]["options"])
    assert all(top == 1 for top, _ in values_of(measured,
                                                "accuracy").values())


@pytest.mark.parametrize("before, load, after", [
    ("id,x,amount\n", {}, "id,x,amount,big\n"),
    ("", {"header": None}, ""),
    ("売上の表\n\nid,x,amount\n番号,m,円\n", {"header_row": 2, "data_start": 4},
     "売上の表\n\nid,x,amount,big\n番号,m,円\n"),
    ("id,x,amount\n", {"header_row": 0, "columns": "1,0,2",
                       "names": ["x", "id", "amount"],
                       "headers": ["x", "id", "amount"]},
     "id,x,amount,big\n"),
], ids=["header", "no_header", "title", "chosen_columns"])
def test_derived_target_becomes_a_column(
    tmp_path: Path, before: str, load: dict, after: str
) -> None:
    """
    読み込みの設定で作る目的変数は, 評価の行に分けた後の値の列を足し, 返す
    設定では作り方を外すことを, 列の名前の決め方ごとに確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: str
        データの行より前の文字
    load: dict
        読み込みの設定
    after: str
        評価の CSV の, データの行より前の文字

    Returns
    ----------
    None
    """
    # 「不明」は条件に合わない値として読まれるが, 答えは分からない. 桁の足り
    # ない行 (amount が無い) にも, 足した列の位置をそろえる
    rows = signed_rows()
    lines = [
        f"{number},{x},{'不明' if place % 11 == 2 else 150 if x > 0 else 50}"
        for place, (number, x) in enumerate(rows)
    ]
    source = tmp_path / "data.csv"
    source.write_text(before + "\n".join(lines) + "\n", encoding="utf-8")
    amount = 2 if load.get("header", "infer") is None else "amount"
    load = {**load, "derive": [
        {"name": "big", "column": amount, "compare": ">", "value": 100,
         "positive": "大, きい", "negative": "小"}
    ]}
    drop = ("0", "2") if amount == 2 else ("id", "amount")
    bundle = bundle_from(tmp_path, "sizes", source, {
        "target": "big", "task": "classification", "steps": dropping(*drop)
    }, SIGN[::-1], load)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    evaluation, rest = result["evaluation"], result["rest"]

    # 評価には列を足し, 残りはそのまま
    found = Path(evaluation["path"]).read_text(encoding="utf-8")
    assert found.startswith(after)
    written = found[len(after):].splitlines()
    kept = [line for line in lines
            if any(row.startswith(f"{line},") for row in written)]
    assert written == [
        f'{line},{chr(34)}大, きい{chr(34)}' if line.endswith("150")
        else f"{line},小" for line in kept
    ]
    assert not any("不明" in line for line in kept)
    assert Path(rest["path"]).read_text(encoding="utf-8") == (
        before + "\n".join(line for line in lines if line not in kept) + "\n"
    )
    assert evaluation["options"]["derive"] is None
    assert rest["options"]["derive"] == load["derive"]

    # 評価は推論パッケージでも, 答えの並びでも測れる
    options = evaluation["options"]
    measured = measure_bundle(bundle, evaluation["path"], "accuracy",
                              options=options)
    assert len(measured["items"]) == evaluation["rows"]
    assert all(top == 1 for top, _ in values_of(measured,
                                                "accuracy").values())
    answered = measure_answers(evaluation["path"],
                               ["小"] * evaluation["rows"], "accuracy",
                               target="big", options=options)
    assert answered["data_version"] == measured["data_version"]

    # 残りの行だけで学習したモデルも, 同じ評価の行で測れる
    other = bundle_from(tmp_path, "next", Path(rest["path"]), {
        "target": "big", "task": "classification", "steps": dropping(*drop)
    }, SIGN[::-1], rest["options"])
    again = measure_bundle(other, evaluation["path"], "accuracy",
                           options=options)
    assert again["left_out"]["learned"] == 0 and again["learned_checked"]
    assert len(again["items"]) == evaluation["rows"]


def test_other_derived_columns_stay(tmp_path: Path) -> None:
    """
    目的変数のほかにも条件から作る列があれば, その作り方は評価の行の設定に
    残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_lines(tmp_path / "data.csv", "id,x,amount", [
        f"{number},{x},{150 if x > 0 else 50}" for number, x in signed_rows()
    ])
    high = {"name": "high", "column": "x", "compare": ">", "value": 1}
    big = {"name": "big", "column": "amount", "compare": ">", "value": 100}
    bundle = bundle_from(tmp_path, "sizes", source, {
        "target": "big", "task": "classification",
        "steps": dropping("id", "amount")
    }, [[0.0, 0.0], [5.0, 0.0]], {"derive": [high, big]})
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["evaluation"]["options"]["derive"] == [high]
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              "accuracy",
                              options=result["evaluation"]["options"])
    assert len(measured["items"]) == result["evaluation"]["rows"]
    assert all(top == 1 for top, _ in values_of(measured,
                                                "accuracy").values())


def test_renamed_classes_are_written(tmp_path: Path) -> None:
    """
    表記をそろえてから番号にしたクラスは, 番号ではなく, そろえた後の名前で
    評価の行に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = [("no", "yes"), ("NO", "Yes "), ("ｎｏ", "ＹＥＳ")]
    source = write_lines(tmp_path / "data.csv", "id,x,label", [
        f"{number},{x},{names[place % 3][int(x > 0)]}"
        for place, (number, x) in enumerate(signed_rows())
    ])
    bundle = bundle_from(tmp_path, "words", source, {
        "target": "label", "task": "classification", "steps": [
            {"op": "normalize_text", "columns": ["label"],
             "lowercase": True},
            {"op": "label_encode", "columns": ["label"]}, *dropping("id")
        ]
    }, SIGN)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    found = pd.read_csv(result["evaluation"]["path"])
    assert found["label"].tolist() == [
        "yes" if x > 0 else "no" for x in found["x"]
    ]
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              "accuracy")
    assert measured["unknown_classes"] == {}
    assert all(top == 1 for top, _ in values_of(measured,
                                                "accuracy").values())


def test_same_rows_stay_together(tmp_path: Path) -> None:
    """
    残りの行と中身が同じ行は評価に入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 200 行に, 目的変数だけが違う重複を 2 行足す. 重複の片方は正解が空か,
    # 日付と数の書き方が違う
    rows = signed_rows(200)
    lines = [f"2026-01-{place % 28 + 1:02d},{x},{2 * x}"
             for place, (_, x) in enumerate(rows)]
    source = write_lines(tmp_path / "data.csv", "day,x,y", lines)
    recipe = {"target": "y", "task": "regression", "steps": dropping("day")}
    bundle = bundle_from(tmp_path, "alone", source, recipe, [[2.0]])
    alone = set_aside_rows(bundle, source, tmp_path / "alone_aside")
    assert alone["evaluation"]["rows"] == 60

    # 評価に入った行のうち 2 つを, 正解の無い行として残りにも置く
    found = Path(alone["evaluation"]["path"]).read_text().splitlines()[1:]
    day, x, _ = found[0].split(",")
    other, more, _ = found[1].split(",")
    for order, twin in enumerate([
        f"{day},{x},", f"{other.replace('-', '/')},{float(more):.8f},"
    ]):
        twins = write_lines(tmp_path / f"twins{order}.csv", "day,x,y",
                            [*lines, twin])
        result = set_aside_rows(bundle, twins, tmp_path / f"aside{order}")
        left = Path(result["evaluation"]["path"]).read_text().splitlines()
        assert left[1:] == [line for line in found if line != found[order]]


def test_same_numbers_stay_together(tmp_path: Path) -> None:
    """
    数の列の 001 と 1 のように読むと同じになる行と, 目的変数を作る元の列
    だけが違う行も, 残りの行にあれば評価に入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = [f"{number},{x},{150 if x > 0 else 50}"
             for number, x in signed_rows(200)]
    source = write_lines(tmp_path / "data.csv", "id,x,amount", lines)
    bundle = bundle_from(tmp_path, "sizes", source, {
        "target": "big", "task": "classification",
        "steps": dropping("id", "amount")
    }, SIGN, {"derive": [
        {"name": "big", "column": "amount", "compare": ">", "value": 100}
    ]})
    alone = set_aside_rows(bundle, source, tmp_path / "alone")
    chosen = ids_in(alone["evaluation"])
    assert len(chosen) == 60
    number, x, _ = lines[int(chosen[0])].split(",")
    assert number.startswith("0")
    twins = write_lines(tmp_path / "twins.csv", "id,x,amount",
                        [*lines, f"{int(number)},{x},"])
    result = set_aside_rows(bundle, twins, tmp_path / "aside")
    assert ids_in(result["evaluation"]) == chosen[1:]


def test_groups_stay_whole(tmp_path: Path) -> None:
    """
    まとまりで分けた推論パッケージでは, 評価の側にあるまとまりが残りの側に
    1 行も無く, 正解の無い行のあるまとまりは残りに入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 店の名前は表記がゆれる. 空の店も 1 つのまとまり
    shops = ["a店", "Ａ店 ", "b店", "c店", "d店", "e店", "f店", "g店", "h店",
             "", "j店", "k店"]
    rows = signed_rows(240)
    lines = [f"{number},{shops[place % 12]},{x},{2 * x}"
             for place, (number, x) in enumerate(rows)]
    split = {"method": "group", "column": "shop", "valid": 0.2, "test": 0.4}
    source = write_lines(tmp_path / "data.csv", "id,shop,x,y", lines)
    seen = set()
    for seed in range(6):
        bundle = bundle_from(tmp_path, f"shops{seed}", source, {
            "target": "y", "task": "regression",
            "split": {**split, "seed": seed}, "steps": [
                {"op": "normalize_text", "columns": ["shop"],
                 "lowercase": True}, *dropping("id", "shop")
            ]
        }, [[2.0]])
        result = set_aside_rows(bundle, source, tmp_path / f"aside{seed}")
        sides = [
            {shops[int(number) % 12].strip().upper().replace("Ａ", "A")
             for number in ids_in(result[name])}
            for name in ("evaluation", "rest")
        ]
        assert not sides[0] & sides[1]
        assert len(sides[0]) >= 3 and len(sides[0] | sides[1]) == 11
        seen |= sides[0]

        # 評価に入った店の 1 行だけ正解を消すと, その店は残りに移る
        chosen = ids_in(result["evaluation"])
        gone = int(chosen[0])
        fewer = list(lines)
        fewer[gone] = lines[gone].rsplit(",", 1)[0] + ","
        changed = write_lines(tmp_path / f"fewer{seed}.csv", "id,shop,x,y",
                              fewer)
        moved = set_aside_rows(bundle, changed, tmp_path / f"moved{seed}")
        shop = shops[gone % 12].strip().upper().replace("Ａ", "A")
        assert ids_in(moved["evaluation"]) == [
            number for number in chosen
            if shops[int(number) % 12].strip().upper().replace("Ａ", "A")
            != shop
        ]
    assert {"", "A店"} <= seen


def test_same_content_moves_whole_group(tmp_path: Path) -> None:
    """
    評価のまとまりの中の 1 行が残りの行と同じ中身なら, まとまりごと残りに
    移り, それにつられて同じ中身になった別のまとまりも移ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # まとまりの違う行が同じ中身になるのは, 文だけを比べる文の表
    lines = [f"{'pqrstuvwxy'[place // 4]},文{place},{'ab'[place % 2]}"
             for place in range(40)]
    source = write_lines(tmp_path / "data.csv", "user,text,label", lines)
    split = {"method": "group", "column": "user", "valid": 0.2, "test": 0.5,
             "seed": 0}
    bundle = text_bundle(tmp_path, "people", source, split)
    plain = set_aside_rows(bundle, source, tmp_path / "plain")
    users = list(dict.fromkeys(ids_in(plain["evaluation"])))
    assert len(users) == 5

    # 正解の無い行 → 1 人目 → 2 人目 の順に同じ文でつながる
    first, second = users[:2]
    chained = [
        *lines, "z,つながり 1,", f"{first}, つながり  1,a",
        f"{first},つながり２,a", f"{second},つながり2,b"
    ]
    linked = write_lines(tmp_path / "linked.csv", "user,text,label", chained)
    result = set_aside_rows(bundle, linked, tmp_path / "aside")
    assert list(dict.fromkeys(ids_in(result["evaluation"]))) == users[2:]
    assert {"z", first, second} <= set(ids_in(result["rest"]))


def text_bundle(
    root: Path, name: str, source: Path, split: Optional[dict] = None
) -> Path:
    """
    文を 2 クラスに分ける推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    source: Path
        text と label の列のある CSV
    split: Optional[dict] = None
        分割 (None なら SPLIT)

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # 文字の番号の並びを埋め込んで平らにし, 2 クラスを出すモデル
    export_dataset(load_data(source, text_column="text"), {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [], "split": split or SPLIT, "item_steps": [
            {"op": "vocabulary", "unit": "char", "length": 8,
             "max_tokens": 60}
        ],
    }, root / f"{name}_dataset")
    spec = {
        "format_version": 1,
        "inputs": {"ids": {"shape": [2, 8], "dtype": "int64"}},
        "nodes": {
            "emb": {"unit": "nn.Embedding", "inputs": "ids",
                    "params": {"num_embeddings": 64, "embedding_dim": 2}},
            "flat": {"unit": "nn.Flatten", "inputs": "emb"},
            "head": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": 16, "out_features": 2}},
        },
        "outputs": {"logits": "head"},
    }
    weights = save_weights(spec, root / f"{name}.pt")
    make_bundle(root / name, spec, root / f"{name}_dataset", weights)

    return root / name


def test_texts_are_set_aside(tmp_path: Path) -> None:
    """
    文の表も取り分けられ, 書き方だけが違う文は残りの側に入ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 引用符の中の改行のある文と, 予測できない空の文
    lines = [f'{place:03d},"文 {place:03d}\n次, 行目",{"ab"[place % 2]}'
             for place in range(60)]
    lines[7] = "007,,a"
    source = write_lines(tmp_path / "data.csv", "id,text,label", lines)
    bundle = text_bundle(tmp_path, "texts", source)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    chosen = ids_in(result["evaluation"])
    assert len(chosen) >= 17 and "007" not in chosen
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              ["accuracy", "loss"], id_column="id",
                              options=result["evaluation"]["options"])
    assert measured["left_out"] == {"failed": 0, "unlabeled": 0,
                                    "learned": 0}

    # 1 件ごとの損失が, 元のデータを推論した確率と合う
    table = predict(bundle, source).set_index("id")
    for number, (loss, _) in values_of(measured, "loss").items():
        row = table.loc[int(number)]
        assert loss == pytest.approx(-np.log(row[f"p:{row['label']}"]),
                                     rel=1e-6)

    # 評価に入る文と全角と半角や空白だけが違う, 正解の無い行を足す
    wide = "".join(chr(ord(digit) + 0xFEE0) for digit in chosen[0])
    twins = write_lines(tmp_path / "twins.csv", "id,text,label",
                        [*lines, f'100,"文　{wide} 次,  行目",'])
    again = set_aside_rows(bundle, twins, tmp_path / "again")
    assert ids_in(again["evaluation"]) == chosen[1:]

    # 前処理は先頭の 8 文字だけを使うので, 後ろだけが違う文も同じになる
    tails = write_lines(tmp_path / "tails.csv", "id,text,label",
                        [*lines, f'101,"文 {chosen[1]}\n次, 行目の後ろ",'])
    again = set_aside_rows(bundle, tails, tmp_path / "tails")
    assert ids_in(again["evaluation"]) == [chosen[0], *chosen[2:]]


def test_rows_out_of_reach_stay_in_rest(tmp_path: Path) -> None:
    """
    前処理で除かれて予測できない行は, 学習に使っていなくても残りの側に入る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 東の店だけで学習する. 西の行と x の無い行は予測できない
    lines = [
        f"{number},{'東' if place % 2 else '西'},"
        f"{'' if place % 10 == 1 else x},{2 * x}"
        for place, (number, x) in enumerate(signed_rows(100))
    ]
    source = write_lines(tmp_path / "data.csv", "id,area,x,y", lines)
    bundle = bundle_from(tmp_path, "east", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "filter_rows", "column": "area", "compare": "==",
             "value": "東"},
            {"op": "drop_missing", "columns": ["x"]}, *dropping("id", "area")
        ]
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    chosen = ids_in(result["evaluation"])
    assert len(chosen) == 12
    assert all(int(number) % 2 and int(number) % 10 != 1 for number in chosen)


def test_time_sorted_table_keeps_file_order(tmp_path: Path) -> None:
    """
    時刻の順に並べ替えて読む推論パッケージでも, ファイルの順の正しい行を
    取り出すことを確かめる関数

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
    source = write_lines(tmp_path / "data.csv", "id,day,x,y", [
        f"{number},{day},{x},{2 * x + place}"
        for place, ((number, x), day) in enumerate(zip(signed_rows(), days))
    ])
    bundle = bundle_from(tmp_path, "days", source, {
        "target": "y", "task": "regression", "steps": dropping("id", "day")
    }, [[2.0]], {"time_column": "day"})
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["evaluation"]["rows"] == 18
    measured = measure_bundle(bundle, result["evaluation"]["path"], "mae",
                              id_column="id",
                              options=result["evaluation"]["options"])
    assert measured["left_out"]["learned"] == 0
    for number, (error, _) in values_of(measured, "mae").items():
        assert error == pytest.approx(int(number), abs=1e-4)


@pytest.mark.parametrize("suffix", ["xlsx", "parquet", "json"])
def test_other_formats_become_csv(tmp_path: Path, suffix: str) -> None:
    """
    CSV でない表は, CSV に書いても値が変わらなければ取り分け, 「NA」の
    ように空の値に変わる文字があれば理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        ファイルの形式

    Returns
    ----------
    None
    """
    writers: dict[str, Any] = {
        "xlsx": lambda frame, path: frame.to_excel(path, index=False),
        "parquet": lambda frame, path: frame.to_parquet(path),
        "json": lambda frame, path: frame.to_json(path, orient="records"),
    }
    if suffix == "xlsx":
        pytest.importorskip("openpyxl")
    rows = signed_rows()
    frame = pd.DataFrame({
        "id": [number for number, _ in rows],
        "memo": ['改\n行, "引用"' if place % 2 else None
                 for place in range(60)],
        "x": [x for _, x in rows], "y": [2 * x for _, x in rows],
    })
    recipe = {"target": "y", "task": "regression",
              "steps": dropping("id", "memo")}
    source = tmp_path / f"data.{suffix}"
    writers[suffix](frame, source)
    bundle = bundle_from(tmp_path, "line", source, recipe, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    assert sorted(path.name for path in (tmp_path / "aside").iterdir()) == [
        "evaluation.csv", "rest.csv"
    ]
    # Excel の番号は, 元から数として読まれる
    assert sorted(
        ids_in(result["evaluation"]) + ids_in(result["rest"]), key=int
    ) == [str(int(number)) if suffix == "xlsx" else number
          for number, _ in rows]
    measured = measure_bundle(bundle, result["evaluation"]["path"], "mae",
                              options=result["evaluation"]["options"])
    assert len(measured["items"]) == 18 and measured["learned_checked"]
    assert all(top == pytest.approx(0, abs=1e-5)
               for top, _ in values_of(measured, "mae").values())

    # CSV の「NA」は空の値として読まれる (Excel は元からそう読まれている)
    writers[suffix](frame.assign(memo=["NA", "EU"] * 30), source)
    bundle = bundle_from(tmp_path, "areas", source, recipe, [[2.0]])
    refused = set_aside_rows(bundle, source, tmp_path / "refused")
    if suffix == "xlsx":
        assert refused["reason"] is None
        return
    assert "CSV に書くと値が変わる列 (memo)" in refused["reason"]
    assert refused["evaluation"] is None and refused["rest"] is None
    assert not (tmp_path / "refused").exists()


@pytest.mark.parametrize("split, steps, reason", [
    ({"method": "time"}, [], "時間の順で分けて学習した"),
    ({"method": "group_time", "column": "user"}, [],
     "時間の順で分けて学習した"),
    ({"method": "none"}, [], "全ての行を学習か検証に使っている"),
    ({"test": 0.0}, [], "全ての行を学習か検証に使っている"),
    ({}, [{"op": "lag", "columns": ["x"], "lags": [1]},
          {"op": "drop_missing"}], "前後の行の値も使って予測します"),
    ({}, [{"op": "aggregate_rows", "by": ["day", "user"],
           "columns": ["x", "y"]}], "前後の行の値も使って予測します"),
])
def test_reasons_not_to_set_aside(
    tmp_path: Path, split: dict, steps: list[dict], reason: str
) -> None:
    """
    取り分けられない推論パッケージでは, 理由の文を返して何も書かないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    split: dict
        分割
    steps: list[dict]
        列を外す前の手順
    reason: str
        理由の文の一部

    Returns
    ----------
    None
    """
    days = pd.date_range("2026-01-01", periods=60).strftime("%Y-%m-%d")
    source = write_lines(tmp_path / "data.csv", "day,user,x,y", [
        f"{day},{'abcdefghij'[int(number) % 10]},{x},{2 * x}"
        for (number, x), day in zip(signed_rows(), days)
    ])
    lagged = any(step["op"] == "lag" for step in steps)
    bundle = bundle_from(tmp_path, "days", source, {
        "target": "y", "task": "regression", "split": {**SPLIT, **split},
        "steps": [*steps, *dropping("day", "user")]
    }, [[2.0, 0.0]] if lagged else [[2.0]], {"time_column": "day"})
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["evaluation"] is None and result["rest"] is None
    assert reason in result["reason"]
    assert not list(tmp_path.glob("*aside*"))


def test_reasons_from_the_data(tmp_path: Path) -> None:
    """
    記録の無い推論パッケージ, 1 つの表でないデータ, 評価の行か残りの行が
    無いデータでは, 理由の文を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = signed_rows()
    lines = [f"{number},{x},{2 * x}" for number, x in rows]
    source = write_lines(tmp_path / "data.csv", "id,x,y", lines)
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression", "steps": dropping("id")
    }, [[2.0]])

    def reason_of(path: Path, name: str) -> str:
        """
        取り分けられない理由を返す関数

        Parameters
        ----------
        path: Path
            データ
        name: str
            書くディレクトリの名前

        Returns
        ----------
        reason: str
            理由の文
        """
        result = set_aside_rows(bundle, path, tmp_path / name)
        assert result["evaluation"] is None and result["rest"] is None
        assert not (tmp_path / name).exists()

        return result["reason"]

    # 学習に使った行が 1 つも無いデータと, 評価の候補の正解が全て空のデータ
    new = write_lines(tmp_path / "new.csv", "id,x,y",
                      [f"9{line}" for line in lines])
    assert "次の問題に渡す行が残らない" in reason_of(new, "a")
    kept = set_aside_rows(bundle, source, tmp_path / "kept")
    chosen = set(ids_in(kept["evaluation"]))
    empty = write_lines(tmp_path / "empty.csv", "id,x,y", [
        line.rsplit(",", 1)[0] + "," if line[:3] in chosen else line
        for line in lines
    ])
    assert "使っていない行は 18 行ありますが" in reason_of(empty, "b")
    assert "1 つの表のファイルではない" in reason_of(tmp_path, "c")

    # 文字の番号で学習した推論パッケージに, 番号が数になった表を渡す
    frame = pd.read_csv(source, dtype={"id": str})
    frame.to_parquet(tmp_path / "words.parquet")
    frame.assign(id=range(60)).to_json(tmp_path / "numbers.json",
                                       orient="records")
    line, bundle = bundle, bundle_from(
        tmp_path, "words", tmp_path / "words.parquet",
        {"target": "y", "task": "regression", "steps": dropping("id")},
        [[2.0]]
    )
    assert "先頭の 0 が学習のときと違う可能性" in (
        reason_of(tmp_path / "numbers.json", "e")
    )

    # 2 つのファイルをつないで学習した推論パッケージ
    halves = [write_lines(tmp_path / f"half{part}.csv", "id,x,y",
                          lines[30 * part:30 * part + 30])
              for part in range(2)]
    export_dataset(load_tables(halves), {
        "format_version": 1, "target": "y", "task": "regression",
        "steps": dropping("id"), "split": SPLIT
    }, tmp_path / "halves_dataset")
    bundle = tmp_path / "halves"
    make_bundle(bundle, linear_spec(1, 1), tmp_path / "halves_dataset",
                tmp_path / "line.pt")
    assert "1 つの表のファイルではない" in reason_of(source, "f")

    # 評価で測れない種類の推論パッケージ
    bundle, _ = segment_bundle(tmp_path / "sounds")
    assert "まだ評価で測れません" in reason_of(source, "g")

    # 記録の無い推論パッケージ
    bundle = line
    (bundle / "dataset" / "learned.npz").unlink()
    assert "学習に使った行の記録が無いか" in reason_of(source, "d")


def test_changed_reading_is_refused(tmp_path: Path) -> None:
    """
    行を抜き出すと列の読まれ方が変わり, 予測に使う値が元の表と違ってしまう
    場合は取り分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 行だけ「不明」のある列は, その行の無い評価の CSV では数として読まれ,
    # 1 と 1.0 の違いが消える. 違いが無ければ取り分けられる
    for name, kinds, refused in (("same", "123", False),
                                 ("mixed", ("1", "1.0", "2"), True)):
        source = write_lines(tmp_path / f"{name}.csv", "id,kind,x,y", [
            f"{number},{'不明' if place == 0 else kinds[place % 3]},{x},"
            f"{2 * x}" for place, (number, x) in enumerate(signed_rows())
        ])
        bundle = bundle_from(tmp_path, name, source, {
            "target": "y", "task": "regression", "steps": [
                {"op": "label_encode", "columns": ["kind"]}, *dropping("id")
            ]
        }, [[0.0, 2.0]])
        result = set_aside_rows(bundle, source, tmp_path / f"{name}_aside")
        assert ("違う値として読まれる" in (result["reason"] or "")) == refused
        assert (result["evaluation"] is None) == refused


def test_written_files_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いた CSV の文字が元の表と違うか, 学習に使った行が評価に混ざっていれば,
    取り分けたことにしないのを確かめる関数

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
    source = write_lines(tmp_path / "data.csv", "id,x,y", [
        f"{number},{x},{2 * x}" for number, x in signed_rows()
    ])
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression", "steps": dropping("id")
    }, [[2.0]])
    joined = set_aside.joined
    with monkeypatch.context() as patch:
        patch.setattr(set_aside, "joined", lambda *given: joined(
            *given
        ).replace(b"\n01", b"\n1"))
        result = set_aside_rows(bundle, source, tmp_path / "words")
    assert "書いてある文字のまま行を取り出せない" in result["reason"]
    with monkeypatch.context() as patch:
        patch.setattr(set_aside, "held_rows",
                      lambda *given: np.arange(60) < 59)
        result = set_aside_rows(bundle, source, tmp_path / "rows")
    assert "学習に使った行が評価に混ざりうる" in result["reason"]
    assert not (tmp_path / "words").exists()
    assert not (tmp_path / "rows").exists()


def test_existing_directory_is_kept(tmp_path: Path) -> None:
    """
    書く場所が既にある場合と, 学習のときの列が無い表は, 例外で止めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = [f"{number},{x},{2 * x}" for number, x in signed_rows()]
    source = write_lines(tmp_path / "data.csv", "id,x,y", lines)
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression", "steps": dropping("id")
    }, [[2.0]])
    place = tmp_path / "aside"
    place.mkdir()
    (place / "evaluation.csv").write_text("前の評価", encoding="utf-8")
    with pytest.raises(FileExistsError, match="既にあります"):
        set_aside_rows(bundle, source, place)
    assert (place / "evaluation.csv").read_text(encoding="utf-8") == "前の評価"
    with pytest.raises(ValueError, match="がありません"):
        set_aside_rows(bundle, tmp_path / "none.csv", tmp_path / "new")
    short = write_lines(tmp_path / "short.csv", "id,x", [
        line.rsplit(",", 1)[0] for line in lines
    ])
    with pytest.raises(ValueError, match="学習のときにあった列 \\(y\\)"):
        set_aside_rows(bundle, short, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_csv_records_follow_quotes() -> None:
    """
    引用符の中の改行と区切り文字では切らず, 欄の途中の引用符は文字として
    扱うことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    raw = b'a,b\r\n"1\r\n2",x"y\n\n  \n"q""\n,",\r"",\n'
    records = csv_records(raw, "utf-8", ",")
    assert [record.raw for record in records] == [
        b"a,b\r\n", b'"1\r\n2",x"y\n', b"\n", b"  \n", b'"q""\n,",\r',
        b'"",\n'
    ]
    assert [record.width for record in records] == [2, 2, 0, 0, 2, 2]
    assert b"".join(record.raw for record in records) == raw

    # 欄の位置は, 囲む引用符も含む
    text = '"a, ""b""",c"d,,"x"y'
    assert [text[slice(*span)] for span in cell_spans(text, ",")] == [
        '"a, ""b"""', 'c"d', "", '"x"y'
    ]
    assert cell_spans("a,", ",") == [(0, 1), (2, 2)]
    assert cell_spans(" a  b", " ") == [(1, 2), (4, 5)]
    assert json.dumps(cell_spans("", ",")) == "[[0, 0]]"


def test_one_cell_is_rewritten() -> None:
    """
    1 つの欄だけを書き換えても, 他の欄のバイト列が変わらないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 同じ文字に 2 つのバイト列があり, 書き直すと片方が変わる文字 (髙)
    record = b'\xfb\xfc,"1,0",\xfb\xfc\r\n'
    rows = read_rows(b"a,b,c\r\n" + record, "cp932", ",", {})
    assert rows.rows[0].raw == record
    assert record.decode("cp932").encode("cp932") != record
    assert with_cell(rows, rows.rows[0], 1, "大").raw == (
        b"\xfb\xfc,\x91\xe5,\xfb\xfc\r\n"
    )

    # 足りない欄は空で足し, 区切り文字と引用符のある値は引用符で囲む
    short = CsvRecord(b"1", 1)
    assert with_cell(rows, short, 3, 'x,"y"').raw == b'1,,,"x,""y"""'

    # 空白で区切る CSV には, 空白のある値も空の欄も書けない
    spaced = read_rows(b"a b\n 1  2\n", "utf-8", " ", {})
    assert with_cell(spaced, spaced.rows[0], 1, "9").raw == b" 1  9\n"
    assert with_cell(spaced, spaced.rows[0], 2, "9").raw == b" 1  2 9\n"
    for place, value in ((3, "9"), (1, "a b"), (1, "")):
        with pytest.raises(ValueError):
            with_cell(spaced, spaced.rows[0], place, value)
