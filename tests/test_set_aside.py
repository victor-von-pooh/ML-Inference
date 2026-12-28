"""
評価に使う行を取り分ける set_aside_rows のテスト
"""
import csv
import io
import json
import unicodedata
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec, save_weights
from ml_eda import export_dataset, load_data, load_dataset, load_tables
from test_measure import values_of
from test_truth_metric import segment_bundle

from ml_inference import (
    load_bundle, make_bundle, measure_answers, measure_bundle, predict,
    set_aside_rows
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


@pytest.mark.parametrize("changes", [
    [("label_encode", {}), ("cast", {"to": "float"})],
    [("minmax", {}), ("cast", {"to": "float"})],
    [("minmax", {}), ("cast", {"to": "int"}), ("label_encode", {})],
])
def test_changed_classes_stay_as_written(
    tmp_path: Path, changes: list[tuple[str, dict]]
) -> None:
    """
    番号に変えるか目盛りを変えた後に型を変えたクラスは, 評価の行に書いてある
    値を残し, 次のモデルとも同じ値で比べられることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    changes: list[tuple[str, dict]]
        目的変数にかける手順の名前と引数

    Returns
    ----------
    None
    """
    source = write_lines(tmp_path / "data.csv", "id,x,label", [
        f"{number},{x},{2 if x > 0 else 1}" for number, x in signed_rows()
    ])
    encode = {"op": "label_encode", "columns": ["label"]}
    recipe = {"target": "label", "task": "classification"}
    bundle = bundle_from(tmp_path, "typed", source, {**recipe, "steps": [
        *({"op": op, "columns": ["label"], **params}
          for op, params in changes), *dropping("id")
    ]}, SIGN)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    found = pd.read_csv(result["evaluation"]["path"])
    assert found["label"].tolist() == [
        2 if x > 0 else 1 for x in found["x"]
    ]

    # 型を変えずに学習した次のモデルでも, 同じ正解になる
    other = bundle_from(tmp_path, "plain", source, {
        **recipe, "steps": [encode, *dropping("id")]
    }, SIGN)
    for path in (bundle, other):
        measured = measure_bundle(path, result["evaluation"]["path"],
                                  "accuracy")
        assert measured["unknown_classes"] == {}
        assert all(top == 1 for top, total in values_of(
            measured, "accuracy"
        ).values())


def test_same_rows_stay_together(tmp_path: Path) -> None:
    """
    書き方だけが違う同じ中身の行は, 評価と残りの同じ側に入ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 店の名前と日付のある 200 行
    rows = signed_rows(200)
    lines = [f"2026-01-{place % 28 + 1:02d},店 a{place % 3},{x},{2 * x}"
             for place, (_, x) in enumerate(rows)]
    source = write_lines(tmp_path / "data.csv", "day,shop,x,y", lines)
    recipe = {"target": "y", "task": "regression",
              "steps": dropping("day", "shop")}
    bundle = bundle_from(tmp_path, "alone", source, recipe, [[2.0]])
    alone = set_aside_rows(bundle, source, tmp_path / "alone_aside")
    assert alone["evaluation"]["rows"] == 60

    # 日付, 数, 店の名前の書き方だけが違う行を足す. 学習に使った行と同じ
    # 行は残りに, 評価の行と同じ行は (正解が無くても) 評価に入る
    def written_again(line: str) -> list[str]:
        """
        書き方だけを変えた行を返す関数

        Parameters
        ----------
        line: str
            元の行

        Returns
        ----------
        lines: list[str]
            日付と数を変えた行と, 店の名前を変えた行
        """
        day, shop, x, _ = line.split(",")
        lines = [f"{day.replace('-', '/')},{shop},{float(x):.8f},",
                 f"{day},{shop.replace(' ', '　').replace('a', 'Ａ')},{x},"]

        return lines

    found = Path(alone["evaluation"]["path"]).read_text().splitlines()[1:]
    used = [line for line in lines if line not in found]
    for order, twins in enumerate([
        written_again(used[0]), written_again(found[0])
    ]):
        labeled = [f"{twin}{order}" for twin in twins]
        for blank, added in enumerate([twins, labeled]):
            changed = write_lines(tmp_path / f"twins{order}{blank}.csv",
                                  "day,shop,x,y", [*lines, *added])
            result = set_aside_rows(bundle, changed,
                                    tmp_path / f"aside{order}{blank}")
            left = Path(result["evaluation"]["path"]).read_text().splitlines()
            assert left[1:] == [*found, *(added if order else [])]


def test_same_numbers_stay_together(tmp_path: Path) -> None:
    """
    数の列の 001 と 1 のように読むと同じになる行も, 目的変数を作る元の列と,
    前処理が重複を見る前に外す番号だけが違う行も, 同じ側に入ることを確かめる
    関数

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
        "steps": [*dropping("id"), {"op": "drop_duplicates"},
                  *dropping("amount")]
    }, SIGN, {"derive": [
        {"name": "big", "column": "amount", "compare": ">", "value": 100}
    ]})
    # (x が同じ 2 行があり, 1 行は重複として外れる)
    alone = set_aside_rows(bundle, source, tmp_path / "alone")
    chosen = ids_in(alone["evaluation"])
    assert (len(chosen), alone["excluded"]) == (59, 1)
    used = next(number for number, _ in signed_rows(200)
                if number not in chosen)
    twins = []
    for number in (chosen[0], used):
        assert number.startswith("0")
        x = lines[int(number)].split(",")[1]
        twins += [f"{int(number)},{x},120", f"9{number},{x},130"]
    changed = write_lines(tmp_path / "twins.csv", "id,x,amount",
                          [*lines, *twins])
    result = set_aside_rows(bundle, changed, tmp_path / "aside")
    assert ids_in(result["evaluation"]) == [
        *chosen, str(int(chosen[0])), f"9{chosen[0]}"
    ]


@pytest.mark.parametrize("steps", [
    [*dropping("id"), {"op": "drop_duplicates"}],
    [{"op": "normalize_text", "columns": ["shop"]}, *dropping("id"),
     {"op": "drop_duplicates"}],
    [*dropping("id"), {"op": "drop_duplicates"},
     {"op": "normalize_text", "columns": ["shop"]}],
    [{"op": "drop_missing", "columns": ["y"]},
     {"op": "drop_duplicates", "columns": "id"},
     {"op": "drop_duplicates", "columns": ["shop", "x", "y"]},
     *dropping("id")],
    [{"op": "filter_rows", "column": "y", "compare": "notna"},
     {"op": "standardize", "columns": ["x", "y"]},
     *dropping("id"), {"op": "drop_duplicates"}],
])
def test_dropped_duplicates_stay_in_rest(
    tmp_path: Path, steps: list[dict]
) -> None:
    """
    前処理が重複として落とした行は, 学習に使った行と同じ中身なら評価に入ら
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict]
        店の列を外す前の手順

    Returns
    ----------
    None
    """
    # 番号だけが違う行と, 店の名前の書き方や目的変数も違う行がある
    shops = ["東店 1", "東店 １", " 東店 1", "西店", "ﾆｼ店", "ニシ店"]
    draws = np.random.default_rng(0)
    values = [x for _, x in signed_rows(120)]
    lines = []
    for place in range(240):
        x = values[draws.integers(120)]
        y = "" if place % 11 == 0 else 2 * x + place % 2
        lines.append(f"n{place},{shops[draws.integers(6)]},{x},{y}")
    source = write_lines(tmp_path / "data.csv", "id,shop,x,y", lines)
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression",
        "steps": [*steps, *dropping("shop")]
    }, [[1.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    contents = []
    for side in ("evaluation", "rest"):
        ids = ids_in(result[side])
        rows = [lines[int(number[1:])].split(",") for number in ids]
        contents.append({
            (unicodedata.normalize("NFKC", shop).strip(), x)
            for _, shop, x, _ in rows
        })
        assert len(contents[-1]) < len(ids)
    assert len(contents[0]) >= 15 and not contents[0] & contents[1]


@pytest.mark.parametrize("columns, load, places", [
    # 会員ごとに最初の 1 行. 1 人 1 行の会員と 1 人 2 行の会員がいる
    (["member"], {}, range(200)),
    # 全ての会員に 2 行ずつある
    (["member"], {}, range(100, 200)),
    # 会員が同じでも, 正解が違う行は落とさない
    (["member", "y"], {}, range(200)),
    # 目的変数を読み込みの設定で作る
    (["member"], {"derive": {"name": "y", "column": "amount",
                             "compare": ">", "value": 0}}, range(200)),
])
def test_dropped_rows_go_to_neither_side(
    tmp_path: Path, columns: list[str], load: dict, places: range
) -> None:
    """
    会員ごとに 1 行だけ残す推論パッケージでは, 残した行だけを評価に入れ, 同じ
    会員の他の行はどちらの側にも入れずに数を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    columns: list[str]
        重複を比べる列
    load: dict
        学習のデータの読み込みの設定
    places: range
        使う行の位置 (100 からは 1 人 2 行)

    Returns
    ----------
    None
    """
    # 同じ会員の 2 行は x が違う
    member = {place: place if place < 100 else 100 + place // 2
              for place in range(200)}
    lines = {place: f"{number},m{member[place]},{x}" for place, (number, x)
             in enumerate(signed_rows(200)) if place in places}
    answers = {place: str(2 * float(line.split(",")[2]))
               for place, line in lines.items()}
    truth = "amount" if load else "y"
    source = write_lines(tmp_path / "data.csv", f"id,member,x,{truth}", [
        f"{line},{answers[place]}" for place, line in lines.items()
    ])
    steps = [{"op": "drop_duplicates", "columns": columns},
             *dropping("id", "member", *(["amount"] if load else []))]
    bundle = bundle_from(tmp_path, "members", source, {
        "target": "y", "steps": steps,
        "task": "classification" if load else "regression"
    }, SIGN if load else [[2.0]], load)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = result["evaluation"]
    chosen = [int(number) for number in ids_in(held)]

    # 評価には落とさない行だけが元の行のまま入り, 同じ会員の行は残りに無い
    kept = [int(number) for number in ids_in(result["rest"])]
    assert "y" in columns or all(
        place < 100 or place % 2 == 0 for place in chosen
    )
    written = Path(held["path"]).read_text(encoding="utf-8").splitlines()
    assert written[1:] == [f"{lines[place]},{answers[place]}" + (
        f",{int(float(answers[place]) > 0)}" if load else ""
    ) for place in chosen]
    held_members = {member[place] for place in chosen}
    assert not held_members & {member[place] for place in kept}
    left = set(lines) - {*chosen, *kept}
    assert result["excluded"] == len(left) == len(lines) - (
        held["rows"] + result["rest"]["rows"]
    )
    assert {member[place] for place in left} <= held_members
    assert (len(left) == 0) == ("y" in columns)

    # 測る件は, 学習のときのテスト用と同じ (正解の違う行を残す学習では, 同じ
    # 会員の行が学習用にもあれば評価に入れないので減る)
    metric = "accuracy" if load else "mae"
    measured = measure_bundle(bundle, held["path"], metric,
                              options=held["options"])
    assert len(measured["items"]) == len(chosen)
    assert all(top == pytest.approx(1 if load else 0, abs=1e-5)
               for top, _ in values_of(measured, metric).values())
    splits = load_dataset(tmp_path / "members_dataset").info["splits"]
    assert (splits["test"]["rows"] == len(chosen)) == ("y" not in columns)


@pytest.mark.parametrize("kinds", [200, 40])
def test_first_row_follows_the_time(tmp_path: Path, kinds: int) -> None:
    """
    時刻の順に読む表では一番早い来店の行を, 同じ日が多くてファイルの順に読む
    表では先に書かれた行を評価に入れ, 評価の行だけを読んでも同じ値で測ること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kinds: int
        日付の種類の数 (40 なら, 評価の行だけを見ると日付の重なりが少なくな
        り, 時刻の順に読む表に見える)

    Returns
    ----------
    None
    """
    # 1 人 2 行で, 後に書かれた行の方が来店が早い
    days = pd.date_range("2026-01-01", periods=kinds).strftime("%Y-%m-%d")
    lines = [
        f"{number},m{place // 2},{days[-1 - place % kinds]},{x},{2 * x}"
        for place, (number, x) in enumerate(signed_rows(200))
    ]
    source = write_lines(tmp_path / "data.csv", "id,member,day,x,y", lines)
    bundle = bundle_from(tmp_path, "visits", source, {
        "target": "y", "task": "regression",
        "split": {**SPLIT, "test": 0.15}, "steps": [
            {"op": "drop_duplicates", "columns": ["member"]},
            *dropping("id", "member", "day")
        ]
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = result["evaluation"]
    chosen = [int(number) for number in ids_in(held)]
    assert len(chosen) == result["excluded"] == 15
    assert {place % 2 for place in chosen} == {int(kinds == 200)}
    measured = measure_bundle(bundle, held["path"], "mae",
                              options=held["options"])
    assert len(measured["items"]) == 15
    assert all(top == pytest.approx(0, abs=1e-5)
               for top, _ in values_of(measured, "mae").values())


@pytest.mark.parametrize("dates", [1, 2])
def test_added_rows_keep_the_time_order(tmp_path: Path, dates: int) -> None:
    """
    時刻の順に読んで学習した後に同じ日の行が増え, 時系列と読まれなくなった
    表でも, 測るときと同じ行を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    dates: int
        日付の列の数 (1 つなら学習のときと同じく一番早い来店の行を残す. 2 つ
        ならどちらの順かが分からないので, 先に書かれた行を残す. 評価の行だけ
        を読むと日付の重なりが無くなり, 時刻の順に読む表に見える)

    Returns
    ----------
    None
    """
    # 1 人 2 行で, 後に書かれた行の方が来店が早い
    days = pd.date_range("2026-01-01", periods=200).strftime("%Y-%m-%d")
    lines = [
        f"{number},m{place // 2},{days[-1 - place]},{x},{2 * x}"
        + f",{days[-1 - place]}" * (dates - 1)
        for place, (number, x) in enumerate(signed_rows(200))
    ]
    head = "id,member,day,x,y" + ",paid" * (dates - 1)
    source = write_lines(tmp_path / "data.csv", head, lines)
    bundle = bundle_from(tmp_path, "visits", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "drop_duplicates", "columns": ["member"]},
            *dropping("id", "member", "day", *["paid"] * (dates - 1))
        ]
    }, [[2.0]])
    assert load_bundle(bundle).kind == "timeseries"

    # 新しい会員の来店は全て同じ日 (日付が 2 列の表では正解がまだ無い)
    new = range(200, 500)
    lines += [
        f"{number},n{number},2026-08-01,{number}.5," + (
            f"{number * 2 + 1}" if dates == 1 else ",2026-08-01"
        ) for number in new
    ]
    write_lines(source, head, lines)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = result["evaluation"]
    chosen = [int(number) for number in ids_in(held)]
    old = [number for number in chosen if number < 200]
    assert len(old) == result["excluded"] == 30
    assert {number % 2 for number in old} == {int(dates == 1)}
    assert len(chosen) - len(old) == (len(new) if dates == 1 else 0)
    measured = measure_bundle(bundle, held["path"], "mae", id_column="id",
                              options=held["options"])
    errors = values_of(measured, "mae")
    assert {int(number) for number in errors} == set(chosen)
    assert all(top == pytest.approx(0, abs=1e-3)
               for top, _ in errors.values())


@pytest.mark.parametrize(("dates", "added", "load", "kinds"), [
    # 今いる会員の来店が増え, 残りの行は時系列と読まれない
    (200, "visits", {}, ("timeseries", "table")),
    # 新しい会員が同じ日に増え, 残りの行だけが時系列と読まれる
    (90, "members", {}, ("table", "timeseries")),
    # 次の問題で時刻の列を選んでいる
    (90, "members", {"time_column": "day"}, ("table", "timeseries")),
])
def test_next_model_keeps_the_same_rows(
    tmp_path: Path, dates: int, added: str, load: dict,
    kinds: tuple[str, str]
) -> None:
    """
    残りの行から同じ重みで作ったモデルは, 表の読み方が前のモデルと違っても,
    評価の行の同じ来店の値で予測し, 正解率が同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    dates: int
        学習のときの日付の種類の数 (200 行の半分より少なければ, 時系列と
        読まれない)
    added: str
        学習の後に増えた行 (visits は今いる会員の来店, members は新しい会員)
    load: dict
        次の問題で選んだ読み込みの設定
    kinds: tuple[str, str]
        前のモデルと次のモデルのデータの種類

    Returns
    ----------
    None
    """
    # 1 人 2 行の新しい順で, 正解の 5 件に 1 件は x と合わない
    days = pd.date_range("2026-01-01", periods=dates).strftime("%Y-%m-%d")
    lines = [
        f"{number},m{place // 2},{days[-1 - place % dates]},{x},"
        f"{int((x > 0) != (place % 5 == 0))}"
        for place, (number, x) in enumerate(signed_rows(200))
    ]
    head = "id,member,day,x,active"
    source = write_lines(tmp_path / "data.csv", head, lines)
    recipe = {"target": "active", "task": "classification", "steps": [
        {"op": "drop_duplicates", "columns": ["member"]},
        *dropping("id", "member", "day")
    ]}
    first = bundle_from(tmp_path, "first", source, recipe, SIGN)

    # 増えた行は, 新しいので先頭に足す
    write_lines(source, head, [
        f"{number},{'m' if added == 'visits' else 'n'}{number % 100},"
        f"2026-08-0{1 + number % 2},{x},{int(x > 0)}"
        for number, (_, x) in enumerate(signed_rows(300), 1000)
    ] + lines)
    result = set_aside_rows(first, source, tmp_path / "aside")
    held, rest = result["evaluation"], result["rest"]
    # 読み方は測るモデルが決めるので, 行の順のための設定は書かない
    assert not {"kind", "time_column"} & {*held["options"], *rest["options"]}
    second = bundle_from(tmp_path, "second", Path(rest["path"]), recipe, SIGN,
                         {**rest["options"], **load})
    assert (load_bundle(first).kind, load_bundle(second).kind) == kinds

    # 重みが同じなので, 1 件ごとの当たり外れも同じ
    values = []
    for bundle in (first, second):
        measured = measure_bundle(bundle, held["path"], "accuracy",
                                  id_column="id", options=held["options"])
        assert measured["left_out"]["learned"] == 0
        values.append(values_of(measured, "accuracy"))
    assert values[0] == values[1]
    rate = np.mean([top for top, _ in values[0].values()])
    assert len(values[0]) >= 30 and 0.5 < rate < 1


@pytest.mark.parametrize("suffix, op, load", [
    ("csv", "one_hot", {}), ("parquet", "one_hot", {}),
    ("csv", "label_encode", {}), ("csv", "label_encode", {"kind": "table"}),
    ("csv", "lag", {"time_column": "day"}),
    ("parquet", "lag", {"time_column": "day"})
])
def test_next_model_reads_dates_its_own_way(
    tmp_path: Path, suffix: str, op: str, load: dict
) -> None:
    """
    前のモデルが使わなかった日付の列を, 次のモデルが種類や時刻の順として使っ
    ても, 学習のときと同じ読み方で測り, 推論と同じ値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        ファイルの形式 (parquet の日付は日時の型)
    op: str
        次のモデルが日付の列か時刻の順を使う手順
    load: dict
        次の問題で選んだ読み込みの設定

    Returns
    ----------
    None
    """
    # 1 人 2 行の新しい順. 種類として使う日付は 11 日だけで, 同じ日が多い
    kinds = 400 if op == "lag" else 11
    days = pd.date_range("2026-01-01", periods=kinds)
    places = np.arange(400)[::-1]
    values = np.array([x for _, x in signed_rows(400)])
    frame = pd.DataFrame({
        "id": [f"a{place}" for place in places],
        "member": [f"m{place // 2}" for place in places],
        "day": days[places % kinds], "x": values, "y": 2 * values
    })
    source = tmp_path / f"data.{suffix}"
    if suffix == "csv":
        frame.to_csv(source, index=False, date_format="%Y-%m-%d")
    else:
        frame.to_parquet(source)
    recipe = {"target": "y", "task": "regression"}
    first = bundle_from(tmp_path, "first", source, {**recipe, "steps": [
        {"op": "drop_duplicates", "columns": ["member"]},
        *dropping("id", "member", "day")
    ]}, [[1.0]])
    result = set_aside_rows(first, source, tmp_path / "aside")
    held, rest = result["evaluation"], result["rest"]
    assert held["rows"] == result["excluded"] == 60

    # 日付ごとに違う値を足す重みにする
    steps, weight = {
        "one_hot": ([{"op": op, "columns": ["day"]}],
                    [1.0, *map(float, range(11))]),
        "label_encode": ([{"op": op, "columns": ["day"]}], [1.0, 1.0]),
        "lag": ([{"op": op, "columns": ["x"], "lags": [1]},
                 *dropping("day")], [1.0, 0.5])
    }[op]
    second = bundle_from(tmp_path, "second", Path(rest["path"]), {
        **recipe, "steps": [*steps, *dropping("id", "member")]
    }, [weight], {**rest["options"], **load})
    measured = measure_bundle(second, held["path"], "mae", id_column="id",
                              options=held["options"])
    table = predict(second, held["path"], options=held["options"])
    table = table[table["prediction"].notna()].set_index("id")
    errors = {name: top for name, (top, _)
              in values_of(measured, "mae").items()}
    assert errors == pytest.approx(
        (table["prediction"] - table["y"]).abs().to_dict(), abs=1e-4
    )
    if op == "lag":
        # 時刻の順で最初の行だけは, 前の行が無い
        assert len(errors) == 59
        return
    whole = predict(second, source, options=load).set_index("id")
    assert table["prediction"].to_dict() == pytest.approx(
        whole.loc[table.index, "prediction"].to_dict(), abs=1e-4
    )
    added = (table["prediction"] - table["x"]).round()
    assert len(errors) == 60 and added.nunique() == 11


def test_next_model_uses_earlier_rows(tmp_path: Path) -> None:
    """
    店ごとに分けて学習したなら, 同じ中身の行を落とす前処理があっても, 正解の
    無い行を含めて店の行が揃い, 前の日の値を使う次のモデルを推論と同じ値で
    測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 20 店の 10 日分. 3 日に 1 日は正解が無い
    days = pd.date_range("2026-01-01", periods=10).strftime("%Y-%m-%d")
    source = write_lines(tmp_path / "data.csv", "id,shop,day,x,y", [
        f"n{number},s{place // 10},{days[place % 10]},{x},"
        + ("" if place % 3 == 0 else f"{x + 1}")
        for place, (number, x) in enumerate(signed_rows(200))
    ])
    recipe = {"target": "y", "task": "regression"}
    first = bundle_from(tmp_path, "first", source, {
        **recipe, "split": {**SPLIT, "method": "group", "column": "shop"},
        "steps": [*dropping("id"), {"op": "drop_duplicates"},
                  *dropping("shop", "day")]
    }, [[1.0]])
    result = set_aside_rows(first, source, tmp_path / "aside")
    held, rest = result["evaluation"], result["rest"]
    assert held["rows"] % 10 == 0 and result["excluded"] == 0
    second = bundle_from(tmp_path, "second", Path(rest["path"]), {
        **recipe, "steps": [{"op": "lag", "columns": ["x"], "lags": [1],
                             "by": ["shop"]}, *dropping("id", "shop", "day")]
    }, [[1.0, 0.5]], {**rest["options"], "time_column": "day"})
    measured = measure_bundle(second, held["path"], "mae", id_column="id",
                              options=held["options"])
    # 店の最初の日と, 正解の無い日は測れない
    whole = predict(second, source).set_index("id")
    whole = whole.loc[[name for name in ids_in(held)
                       if int(name[1:]) % 10 and int(name[1:]) % 3]]
    assert len(whole) > 20
    assert {
        name: top for name, (top, _) in values_of(measured, "mae").items()
    } == pytest.approx(
        (whole["prediction"] - whole["y"]).abs().to_dict(), abs=1e-4
    )


def test_second_row_is_kept_after_unlabeled_row(tmp_path: Path) -> None:
    """
    会員の最初の行に正解が無ければ, 学習に残った 2 行目をその行の値で測り,
    最初の行はどちらの側にも入れずに数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 人 2 行で x が違う. 3 人に 2 人は最初の行に正解が無い
    lines, member = [], {}
    for place, (number, x) in enumerate(signed_rows(200)):
        member[place] = place // 2
        blank = place % 2 == 0 and member[place] % 3 < 2
        lines.append(f"{number},m{member[place]},{x},"
                     + ("" if blank else f"{2 * x}"))
    source = write_lines(tmp_path / "data.csv", "id,member,x,y", lines)
    bundle = bundle_from(tmp_path, "members", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "drop_duplicates", "columns": ["member"]},
            *dropping("id", "member")
        ]
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    chosen = [int(number) for number in ids_in(result["evaluation"])]
    kept = [int(number) for number in ids_in(result["rest"])]

    # 評価には学習のときに残した行だけが入る. 同じ会員のもう 1 行は残りにも
    # 入れず, 3 つを足すと元の行の数になる
    assert {(member[place] % 3, place % 2) for place in chosen} == {
        (0, 1), (1, 1), (2, 0)
    }
    left = set(member) - {*chosen, *kept}
    assert left == {place + 1 - 2 * (place % 2) for place in chosen}
    assert result["excluded"] == len(left)
    assert len(chosen) + len(kept) + result["excluded"] == len(lines)
    splits = load_dataset(tmp_path / "members_dataset").info["splits"]
    assert splits["test"]["rows"] == len(chosen)

    # 最初の行の値で予測していれば, 正解と合わない
    measured = measure_bundle(bundle, result["evaluation"]["path"], "mae",
                              id_column="id")
    errors = values_of(measured, "mae")
    assert {int(number) for number in errors} == set(chosen)
    assert all(top == pytest.approx(0, abs=1e-5)
               for top, _ in errors.values())
    whole = predict(bundle, source)
    assert np.allclose(whole["prediction"], 2 * whole["x"], atol=1e-5)


@pytest.mark.parametrize("before", [
    # 欠損のある行
    [{"op": "drop_missing", "columns": ["z"]}],
    # 条件に合わない行. 2 つ目の条件にも合わず, 負の数なので対数を取れない.
    # 会員の番号の尺度は, 落ちた行も同じく変えないと比べられない
    [{"op": "filter_rows", "column": "z", "compare": ">=", "value": 0},
     {"op": "filter_rows", "column": "z", "compare": "!=", "value": -5},
     {"op": "log", "columns": ["z"]},
     {"op": "standardize", "columns": ["member"]}],
])
@pytest.mark.parametrize("grouped", [False, True])
def test_rows_dropped_early_leave_the_rest(
    tmp_path: Path, before: list[dict], grouped: bool
) -> None:
    """
    重複を除く前に欠損や条件の手順で落ちた行も, 評価で測る会員の行なら残りに
    入れず, 測る行は減らさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: list[dict]
        重複を除く前の手順
    grouped: bool
        店ごとに分けるか

    Returns
    ----------
    None
    """
    # 1 人 3 行. 5 人に 1 人は全ての行が, ほかの会員は 2 行目が落ちる. 落ちる
    # 行の店は, 会員の他の行と違う
    missing = before[0]["op"] == "drop_missing"
    lines, early = [], set()
    for place, (number, x) in enumerate(signed_rows(300)):
        person = place // 3
        shop, z = person % 20, 1.0
        if person % 5 == 0 or place % 3 == 1:
            early.add(place)
            shop, z = (person + 7) % 20, "" if missing else -5.0
        lines.append(f"{number},{person},s{shop},{x},{z},{2 * x}")
    recipe = {
        "target": "y", "task": "regression", "steps": [
            *before, {"op": "drop_duplicates", "columns": ["member"]},
            *dropping("id", "member", "shop", "z")
        ],
        "split": {**SPLIT, "method": "group", "column": "shop"}
        if grouped else SPLIT
    }
    source = write_lines(tmp_path / "data.csv", "id,member,shop,x,z,y", lines)
    bundle = bundle_from(tmp_path, "members", source, recipe, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held, rest = result["evaluation"], result["rest"]
    measured = measure_bundle(bundle, held["path"], "mae", id_column="id",
                              options=held["options"])
    chosen = [int(item["id"]) for item in measured["items"]]
    kept = {int(number) for number in ids_in(rest)}
    people = {place // 3 for place in chosen}
    assert len(chosen) > 10 and all(place % 3 == 0 for place in chosen)

    # 評価で測る会員の行は残りに無い. どちらにも入れないのは, その会員の行
    # だけ (店ごとに分けると, 落ちた行も店ごと評価に入ることがある)
    assert not people & {place // 3 for place in kept}
    sides = kept | {int(number) for number in ids_in(held)}
    left = set(range(300)) - sides
    assert {place // 3 for place in left} <= people
    assert left & early and result["excluded"] == len(left)

    # 評価で測る行の無い会員の行は, 落ちた行も残りに入る
    assert kept & early and {place // 3 for place in kept & early} & set(
        range(0, 100, 5)
    )

    # 測る行は, 落ちる行が初めから無い表を取り分けたときと同じ
    plain = write_lines(tmp_path / "plain.csv", "id,member,shop,x,z,y", [
        line for place, line in enumerate(lines) if place not in early
    ])
    other = bundle_from(tmp_path, "plain", plain, recipe, [[2.0]])
    again = set_aside_rows(other, plain, tmp_path / "again")
    assert [int(number) for number in ids_in(again["evaluation"])] == chosen


@pytest.mark.parametrize("names", [["member"], ["member", "shop"]])
def test_rows_without_number_stay_in_the_rest(
    tmp_path: Path, names: list[str]
) -> None:
    """
    会員の番号が空の行は, 前処理が同じ会員とみなしても別の人のことがあるので,
    先に落ちた行なら, 評価で測る行に空の行があっても残りに入ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: list[str]
        重複を比べる列

    Returns
    ----------
    None
    """
    # 1 人 3 行で, 2 行目は z が無いので落ちる. 2 人に 1 人は番号が空
    lines, early, empty = [], set(), set()
    for place, (number, x) in enumerate(signed_rows(300)):
        person = place // 3
        member, z = str(person), "1"
        if person % 2:
            empty.add(place)
            member = ""
        if place % 3 == 1:
            early.add(place)
            z = ""
        lines.append(f"{number},{member},s{person % 3},{x},{z},{2 * x}")
    source = write_lines(tmp_path / "data.csv", "id,member,shop,x,z,y", lines)
    bundle = bundle_from(tmp_path, "members", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "drop_missing", "columns": ["z"]},
            {"op": "drop_duplicates", "columns": names},
            *dropping("id", "member", "shop", "z")
        ], "split": {**SPLIT, "seed": 2}
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = {int(number) for number in ids_in(result["evaluation"])}
    kept = {int(number) for number in ids_in(result["rest"])}

    # 番号が空の行を評価で測っていても, 先に落ちた空の行は全て残りにある
    assert held & empty and early & empty <= kept

    # 番号のある会員は, 先に落ちた行も残りに入れない
    people = {place // 3 for place in held - empty}
    assert people and not people & {place // 3 for place in kept}


def test_same_rows_with_blanks_leave_the_rest(tmp_path: Path) -> None:
    """
    全ての列で重複を比べる推論パッケージでは, 空の値も含めて同じ中身の行を,
    先に落ちていても残りに入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 同じ中身の 2 行のうち, 2 行目は z が無いので落ちる. memo はどちらも空
    # のことがある
    lines = [
        f"{x},{'' if place % 3 else 'a'},{z},{2 * x}"
        for place, (_, x) in enumerate(signed_rows(120)) for z in ("1", "")
    ]
    source = write_lines(tmp_path / "data.csv", "x,memo,z,y", lines)
    bundle = bundle_from(tmp_path, "whole", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "drop_missing", "columns": ["z"]}, *dropping("z"),
            {"op": "drop_duplicates"}, *dropping("memo")
        ]
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held, kept = ids_in(result["evaluation"]), ids_in(result["rest"])
    assert len(held) > 10 and not set(held) & set(kept)
    assert result["excluded"] == len(held)


def test_one_row_for_each_answer(tmp_path: Path) -> None:
    """
    会員と正解が同じ行を 1 行だけ残す推論パッケージでは, 会員と正解の組ごとに
    1 行だけを評価に入れ, 正解の無い行は入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 人 4 行で, 偶数の会員は最後の行, 奇数の会員は最初の行に正解が無い
    lines = [
        f"{number},m{place // 4},{x},"
        + ("" if place % 8 in (3, 4) else "yes" if x > 0 else "no")
        for place, (number, x) in enumerate(signed_rows(400))
    ]
    source = write_lines(tmp_path / "data.csv", "id,member,x,y", lines)
    bundle = bundle_from(tmp_path, "members", source, {
        "target": "y", "task": "classification",
        "split": {**SPLIT, "method": "group", "column": "member"}, "steps": [
            {"op": "drop_duplicates", "columns": ["member", "y"]},
            *dropping("id", "member")
        ]
    }, SIGN)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = result["evaluation"]
    chosen = [int(number) for number in ids_in(held)]
    members = {place // 4 for place in chosen}
    first: dict[tuple, int] = {}
    for place in range(400):
        cells = lines[place].split(",")
        if place // 4 in members and cells[3]:
            first.setdefault((cells[1], cells[3]), place)
    assert chosen == sorted(first.values()) and len(chosen) > 40
    assert result["excluded"] == 4 * len(members) - len(chosen)
    measured = measure_bundle(bundle, held["path"], "accuracy",
                              id_column="id")
    assert len(measured["items"]) == len(chosen)
    assert all(top == 1 for top, _ in values_of(measured, "accuracy").values())


@pytest.mark.parametrize("named", [False, True])
def test_copies_are_counted_once(tmp_path: Path, named: bool) -> None:
    """
    重複を落として学習した推論パッケージでは, 同じ中身の写しが何行あっても
    1 件だけを測り, 正解の違う行は学習のときと同じく別の件として測ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    named: bool
        正解がクラスの名前か (偽なら数)

    Returns
    ----------
    None
    """
    # 60 件が 4 行ずつあり, 4 行目だけ正解が違う
    lines = [
        f"{copy}{number},{x}," + (
            ("yes" if (x > 0) != (copy == 3) else "no") if named
            else str(2 * x + (copy == 3))
        ) for copy in range(4) for number, x in signed_rows()
    ]
    source = write_lines(tmp_path / "data.csv", "id,x,y", lines)
    bundle = bundle_from(tmp_path, "copies", source, {
        "target": "y", "task": "classification" if named else "regression",
        "steps": [*dropping("id"), {"op": "drop_duplicates"}]
    }, SIGN if named else [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    held = result["evaluation"]
    chosen = ids_in(held)
    copies = [name[0] for name in chosen]
    assert copies == sorted("03" * (len(chosen) // 2)) and copies
    assert result["excluded"] == len(chosen)
    assert not {name[1:] for name in chosen} & {
        name[1:] for name in ids_in(result["rest"])
    }
    measured = measure_bundle(bundle, held["path"],
                              "accuracy" if named else "mae",
                              options=held["options"])
    assert len(measured["items"]) == len(chosen)


@pytest.mark.parametrize("suffix, load", [
    ("csv", {}), ("parquet", {"kind": "table"})
])
def test_blank_dates_with_duplicates(
    tmp_path: Path, suffix: str, load: dict
) -> None:
    """
    空のある日付の列と重複を落とす手順がそろっても取り分けられ, 空の日付
    どうしは同じ値とみなすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        ファイルの形式
    load: dict
        学習のデータの読み込みの設定

    Returns
    ----------
    None
    """
    # 60 件が 2 行ずつあり, 退会日はほとんど空
    rows = [(f"{copy}{number}", x) for copy in range(2)
            for number, x in signed_rows()]
    frame = pd.DataFrame({
        "id": [f"n{number}" for number, _ in rows],
        "left": [pd.Timestamp("2026-01-05") if int(number) % 5 == 0 else
                 pd.NaT for number, _ in rows],
        "x": [x for _, x in rows], "y": [2 * x for _, x in rows]
    })
    source = tmp_path / f"data.{suffix}"
    if suffix == "csv":
        frame.to_csv(source, index=False)
    else:
        frame.to_parquet(source)
    bundle = bundle_from(tmp_path, "left", source, {
        "target": "y", "task": "regression", "steps": [
            *dropping("id"), {"op": "drop_duplicates"}, *dropping("left")
        ]
    }, [[2.0]], load)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    held, kept = (ids_in(result[side]) for side in ("evaluation", "rest"))
    assert len(held) == result["excluded"] == 18
    assert not {name[2:] for name in held} & {name[2:] for name in kept}


@pytest.mark.parametrize("count", [4, 7, 12])
def test_many_dates_are_set_aside(tmp_path: Path, count: int) -> None:
    """
    日付の列が多い parquet も取り分けられ, 書いた CSV を測ると, 型の組み
    合わせを試しきれる数の列なら, 学習に使った件を照らせることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    count: int
        日付の列の数

    Returns
    ----------
    None
    """
    # 最後の日付の列だけは文字
    names = [f"d{place}" for place in range(count)]
    days = pd.date_range("2025-01-01", periods=60)
    rows = signed_rows()
    frame = pd.DataFrame({
        "id": [f"n{number}" for number, _ in rows],
        **{name: days + pd.Timedelta(days=place)
           for place, name in enumerate(names)},
        "x": [x for _, x in rows], "y": [2 * x for _, x in rows],
    })
    frame[names[-1]] = frame[names[-1]].dt.strftime("%Y-%m-%d")
    source = tmp_path / "data.parquet"
    frame.to_parquet(source)
    bundle = bundle_from(tmp_path, "days", source, {
        "target": "y", "task": "regression",
        "steps": dropping("id", *names)
    }, [[2.0]], {"kind": "table"})
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert result["reason"] is None
    assert result["evaluation"]["rows"] == 18

    # 残りの CSV は, どの行も学習に使ったと分かる. 12 列では組み合わせが多く
    # て全ては試せないので, 照らし合わせたことにしない
    for side, learned in (("evaluation", 0), ("rest", 42)):
        measured = measure_bundle(bundle, result[side]["path"], "mae",
                                  options=result[side]["options"])
        assert measured["learned_checked"] is (count < 12)
        if count < 12:
            assert measured["left_out"]["learned"] == learned


@pytest.mark.parametrize("suffix", ["parquet", "json"])
def test_numbers_kept_as_words(tmp_path: Path, suffix: str) -> None:
    """
    番号や正解が 10001 や 0 のような文字で入った表は, 数として読んでも同じ
    値なので取り分け, 片方の側だけが数になる列があれば断ることを確かめる
    関数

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
    # 時刻の順に読まれる表で, ファイルには新しい順に書かれている
    rows = signed_rows()
    days = pd.date_range("2026-01-01", periods=60).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "id": [f"n{number}" for number, _ in rows], "day": days[::-1],
        "code": [str(10001 + place) for place in range(60)],
        "x": [x for _, x in rows],
        "y": [str(int(x > 0)) for _, x in rows],
    })
    # (番号は空のこともある)
    frame.loc[::7, "code"] = None
    source = tmp_path / f"data.{suffix}"

    def written(name: str, table: pd.DataFrame) -> tuple[Path, dict]:
        if suffix == "json":
            table.to_json(source, orient="records")
        else:
            table.to_parquet(source)
        bundle = bundle_from(tmp_path, name, source, {
            "target": "y", "task": "classification",
            "steps": dropping("id", "day", "code")
        }, SIGN)

        return bundle, set_aside_rows(bundle, source, tmp_path / f"{name}_to")

    bundle, result = written("codes", frame)
    assert result["reason"] is None
    held = result["evaluation"]
    measured = measure_bundle(bundle, held["path"], "accuracy",
                              options=held["options"])
    assert len(measured["items"]) == 18 and measured["learned_checked"]
    assert all(top == 1 for top, _ in values_of(measured, "accuracy").values())

    # 「不明」のある側だけが文字の列になる. 00012 はどちらの側でも 12 になる
    first, last = ids_in(held)[1], ids_in(result["rest"])[1]
    for name, number, word, passed in (
        ("held", first, "不明", False), ("kept", last, "不明", True),
        ("zeros", first, "00012", False), ("lost", last, "00012", False)
    ):
        odd = frame.copy()
        odd.loc[odd["id"] == number, "code"] = word
        _, refused = written(name, odd)
        assert (refused["reason"] is None) == passed
        assert passed or "読まれていた列 (code) が" in refused["reason"]


def test_failing_step_before_duplicates(tmp_path: Path) -> None:
    """
    重複を落とす前の手順をかけられない行があれば, 重複を見分けられないので
    取り分けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 数にできない x は, 正解が無く学習に使わない行だけにある
    lines = [f"{number},{x},{2 * x}" for number, x in signed_rows()]
    source = write_lines(tmp_path / "data.csv", "id,x,y",
                         [*lines, "900,不明,"])
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "cast", "columns": ["x"], "to": "float"},
            *dropping("id"), {"op": "drop_duplicates"}
        ]
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert "重複した行を落とす前の前処理をかけられない" in result["reason"]

    # 学習の後に, 正解だけを数にできない値に書き換えた行がある
    source = write_lines(tmp_path / "plain.csv", "id,x,y", lines)
    bundle = bundle_from(tmp_path, "plain", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "cast", "columns": ["y"], "to": "float"},
            *dropping("id"), {"op": "drop_duplicates"}
        ]
    }, [[2.0]])
    assert set_aside_rows(bundle, source, tmp_path / "to")["reason"] is None
    write_lines(source, "id,x,y", [*lines[:-1], f"{lines[-1]}円くらい"])
    result = set_aside_rows(bundle, source, tmp_path / "edited")
    assert "重複した行を落とす前の前処理をかけられない" in result["reason"]


def test_edited_data_is_refused(tmp_path: Path) -> None:
    """
    学習に使った行の中身が後から変わったデータは, 学習に使った行を見分け
    られないので取り分けず, 行を足しただけなら取り分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = [f"{number},{'東 ' if place % 3 else '西'},"
             f"2026-01-{place % 28 + 1:02d},{x},{2 * x}"
             for place, (number, x) in enumerate(signed_rows())]
    header = "id,area,day,x,y"
    source = write_lines(tmp_path / "data.csv", header, lines)
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression",
        "steps": dropping("id", "area", "day")
    }, [[2.0]], {"kind": "table"})
    chosen = ids_in(set_aside_rows(bundle, source, tmp_path / "plain")[
        "evaluation"
    ])
    used = next(line for line in lines if line[:3] not in chosen)
    edits = {
        "spaces": [line.replace("東 ", "東") for line in lines],
        "days": [line.replace("2026-01-", "2026/1/") for line in lines],
        "digits": [",".join([*line.split(",")[:3],
                             str(round(float(line.split(",")[3]), 2)),
                             line.split(",")[4]]) for line in lines],
        "one": [line.replace(",2026", "町,2026") if line == used else line
                for line in lines],
        "fewer": [line for line in lines if line != used],
    }
    for name, changed in edits.items():
        path = write_lines(tmp_path / f"{name}.csv", header, changed)
        result = set_aside_rows(bundle, path, tmp_path / f"{name}_aside")
        assert "データの中身が変わっているので" in result["reason"]
    grown = write_lines(tmp_path / "grown.csv", header,
                        [*lines, "900,南,2026-02-01,0.5,1.0"])
    result = set_aside_rows(bundle, grown, tmp_path / "grown_aside")
    assert ids_in(result["evaluation"]) == [*chosen, "900"]

    # 文の表は, 前処理をかけた文の記録と照らす
    words = [f'{place:03d},"文 {place:03d}",{"ab"[place % 2]}'
             for place in range(60)]
    source = write_lines(tmp_path / "words.csv", "id,text,label", words)
    bundle = text_bundle(tmp_path, "texts", source)
    chosen = ids_in(set_aside_rows(bundle, source, tmp_path / "words")[
        "evaluation"
    ])
    used = next(line for line in words if line[:3] not in chosen)
    changed = write_lines(tmp_path / "changed.csv", "id,text,label", [
        line.replace("文 ", "本 ") if line == used else line for line in words
    ])
    result = set_aside_rows(bundle, changed, tmp_path / "changed")
    assert "データの中身が変わっているので" in result["reason"]


def test_groups_keep_undecided_labels(tmp_path: Path) -> None:
    """
    評価に入るまとまりの中の, クラスを決められない正解は空で書かれ, 測ると
    正解の無い行として外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 12 人の 5 行ずつ. 最後の行の量はまだ分からない
    lines = [
        f"{number},m{place // 5},{x},"
        f"{'不明' if place % 5 == 4 else 150 if x > 0 else 50}"
        for place, (number, x) in enumerate(signed_rows())
    ]
    source = write_lines(tmp_path / "data.csv", "id,member,x,amount", lines)
    bundle = bundle_from(tmp_path, "sizes", source, {
        "target": "big", "task": "classification",
        "split": {**SPLIT, "method": "group", "column": "member"},
        "steps": dropping("id", "member", "amount")
    }, SIGN, {"derive": [
        {"name": "big", "column": "amount", "compare": "in",
         "value": [150, "150"], "positive": "大", "negative": "小"}
    ]})
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    count = result["evaluation"]["rows"]
    assert count >= 15 and count % 5 == 0
    text = Path(result["evaluation"]["path"]).read_text(encoding="utf-8")
    for line in text.splitlines()[1:]:
        _, _, x, amount, big = line.split(",")
        assert big == ("" if amount == "不明" else
                       "大" if float(x) > 0 else "小")
    measured = measure_bundle(bundle, result["evaluation"]["path"],
                              "accuracy",
                              options=result["evaluation"]["options"])
    assert measured["left_out"] == {"failed": 0, "unlabeled": count // 5,
                                    "learned": 0}


def test_words_read_as_numbers_are_refused(tmp_path: Path) -> None:
    """
    1 行だけの「不明」が評価に入り, 残りの行では数の列になる場合と, 使わ
    ない列でも評価の行の値が変わって読まれる場合は, 取り分けないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rows = signed_rows()
    recipe = {"target": "y", "task": "regression",
              "steps": dropping("id", "kind")}
    plain = write_lines(tmp_path / "plain.csv", "id,kind,x,y", [
        f"{number},A,{x},{2 * x}" for number, x in rows
    ])
    bundle = bundle_from(tmp_path, "plain", plain, recipe, [[2.0]])
    aside = set_aside_rows(bundle, plain, tmp_path / "plain_aside")
    held, kept = (ids_in(aside[side]) for side in ("evaluation", "rest"))
    for name, odd, kinds, reason in (
        ("rest", held[0], "12", "読まれていた列 (kind) が、取り分けた CSV"),
        ("held", kept[0], ("01", "2"), "読まれていた列 (kind) が、取り分け"),
        ("same", kept[0], "12", None),
    ):
        source = write_lines(tmp_path / f"{name}.csv", "id,kind,x,y", [
            f"{number},{'不明' if number == odd else kinds[place % 2]},{x},"
            f"{2 * x}" for place, (number, x) in enumerate(rows)
        ])
        bundle = bundle_from(tmp_path, name, source, recipe, [[2.0]])
        result = set_aside_rows(bundle, source, tmp_path / f"{name}_aside")
        if reason is None:
            assert ids_in(result["evaluation"]) == held
            continue
        assert reason in result["reason"]


@pytest.mark.parametrize("stem, start", [
    ("解約 v1.2", "解約 v1.2"), ("顧" * 80, "顧" * 80),
    ("a" + "顧" * 83, "a" + "顧" * 79), ("解約_rest", "解約"),
    ("_rest", "_rest")
])
def test_files_are_named_after_the_source(
    tmp_path: Path, stem: str, start: str
) -> None:
    """
    取り分けた CSV の名前は元のファイルの名前で始まり, 長すぎれば元の名前の
    側だけを縮め, 残りの CSV からもう一度取り分けても _rest を重ねないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    stem: str
        元のファイルの拡張子を除いた名前
    start: str
        書いた CSV の名前の始まり

    Returns
    ----------
    None
    """
    source = write_lines(tmp_path / f"{stem}.csv", "id,x,y", [
        f"{number},{x},{2 * x}" for number, x in signed_rows()
    ])
    bundle = bundle_from(tmp_path, "line", source, {
        "target": "y", "task": "regression", "steps": dropping("id")
    }, [[2.0]])
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    for side in ("evaluation", "rest"):
        name = f"{start}_{side}.csv"
        assert result[side]["path"] == str(tmp_path / "aside" / name)
        assert len(name.encode("utf-8")) <= 255
        assert len(ids_in(result[side])) == result[side]["rows"]


def test_groups_stay_whole(tmp_path: Path) -> None:
    """
    まとまりで分けた推論パッケージでは, 評価の側にあるまとまりが残りの側に
    1 行も無く, 正解の無い行があってもまとまりごと評価に入ることを確かめる
    関数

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

        # 評価に入った店の一部の行の正解を消しても, 評価の行は変わらず, 測る
        # ときに外れるだけ. 全ての行の正解を消した店は残りに移る
        chosen = ids_in(result["evaluation"])
        shop = shops[int(chosen[0]) % 12].strip().upper().replace("Ａ", "A")
        same = [number for number in chosen
                if shops[int(number) % 12].strip().upper().replace("Ａ", "A")
                == shop]
        for part, gone in (("some", chosen[:7]), ("all", same)):
            changed = write_lines(
                tmp_path / f"{part}{seed}.csv", "id,shop,x,y",
                [line.rsplit(",", 1)[0] + "," if line[:3] in gone else line
                 for line in lines]
            )
            fewer = set_aside_rows(bundle, changed,
                                   tmp_path / f"{part}_aside{seed}")
            if part == "all":
                assert ids_in(fewer["evaluation"]) == [
                    number for number in chosen if number not in same
                ]
                continue
            assert ids_in(fewer["evaluation"]) == chosen
            measured = measure_bundle(bundle, fewer["evaluation"]["path"],
                                      "mae", id_column="id")
            assert measured["left_out"] == {"failed": 0, "unlabeled": 7,
                                            "learned": 0}
    assert {"", "A店"} <= seen


def test_same_content_moves_whole_group(tmp_path: Path) -> None:
    """
    評価のまとまりの中の 1 行が学習に使った行と同じ中身なら, まとまりごと残りに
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

    # 学習に使った行 → 1 人目 → 2 人目 の順に同じ文でつながる
    first, second = users[:2]
    used = next(line.split(",")[1] for line in lines if line[0] not in users)
    chained = [
        *lines, f"{first}, {used} ,a",
        f"{first},つながり２,a", f"{second},つながり2,b"
    ]
    linked = write_lines(tmp_path / "linked.csv", "user,text,label", chained)
    result = set_aside_rows(bundle, linked, tmp_path / "aside")
    assert list(dict.fromkeys(ids_in(result["evaluation"]))) == users[2:]
    assert {first, second} <= set(ids_in(result["rest"]))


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
    文の表も取り分けられ, 書き方だけが違う文は同じ側に入ることを確かめる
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

    # 全角と半角や空白だけが違う文と, 前処理は先頭の 8 文字だけを使うので,
    # 後ろだけが違う文. 評価の文と同じ行は正解が無くても評価に, 学習に使った
    # 文と同じ行は正解があっても残りに入る
    used = next(f"{place:03d}" for place in range(60)
                if f"{place:03d}" not in chosen and place != 7)
    for order, number in enumerate((chosen[0], used)):
        wide = "".join(chr(ord(digit) + 0xFEE0) for digit in number)
        label = "a" if order else ""
        twins = write_lines(tmp_path / f"twins{order}.csv", "id,text,label", [
            *lines, f'100,"文　{wide} 次,  行目",{label}',
            f'101,"文 {number}\n次, 行目の後ろ",{label}'
        ])
        again = set_aside_rows(bundle, twins, tmp_path / f"again{order}")
        assert ids_in(again["evaluation"]) == [
            *chosen, *([] if order else ["100", "101"])
        ]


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
    CSV でない表は, CSV に書いても値が変わらなければ取り分け, 空の値に変わる
    「NA」や, 数に変わる「001」の文字があれば理由を返すことを確かめる関数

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
        "id": [f"n{number}" for number, _ in rows],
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
        "data_evaluation.csv", "data_rest.csv"
    ]
    assert sorted(
        ids_in(result["evaluation"]) + ids_in(result["rest"])
    ) == frame["id"].tolist()
    measured = measure_bundle(bundle, result["evaluation"]["path"], "mae",
                              options=result["evaluation"]["options"])
    assert len(measured["items"]) == 18 and measured["learned_checked"]
    assert all(top == pytest.approx(0, abs=1e-5)
               for top, _ in values_of(measured, "mae").values())

    # CSV の「NA」は空の値, 「001」は数の 1, 日付の文字は日時として読まれる
    # (Excel の文字は元からそう読まれている)
    for name, words, reason in (
        ("areas", ["NA", "EU"], "CSV に書くと値が変わる列 (memo)"),
        ("codes", ["001", "002"], "読まれていた列 (memo) が、取り分けた CSV"),
        ("digits", ["1", "2"], None),
    ):
        writers[suffix](frame.assign(memo=words * 30), source)
        bundle = bundle_from(tmp_path, name, source, recipe, [[2.0]])
        refused = set_aside_rows(bundle, source, tmp_path / f"{name}_aside")
        if suffix == "xlsx" or reason is None:
            assert refused["reason"] is None
            continue
        assert reason in refused["reason"]
        assert refused["evaluation"] is None and refused["rest"] is None
        assert not (tmp_path / f"{name}_aside").exists()


@pytest.mark.parametrize("split, steps, reason", [
    ({"method": "time"}, [], "時間の順で分けて学習した"),
    ({"method": "group_time", "column": "user"}, [],
     "時間の順で分けて学習した"),
    ({"method": "none"}, [], "全ての行を学習か検証に使っている"),
    ({"test": 0.0}, [], "全ての行を学習か検証に使っている"),
    ({}, [{"op": "lag", "columns": ["x"], "lags": [1]},
          {"op": "drop_missing"}], "前後の行の値も使って予測します"),
    ({}, [{"op": "neighbor_rows", "columns": ["x"], "offsets": [-1]},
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
    lagged = any(step["op"] in ("lag", "neighbor_rows") for step in steps)
    bundle = bundle_from(tmp_path, "days", source, {
        "target": "y", "task": "regression", "split": {**SPLIT, **split},
        "steps": [*steps, *dropping("day", "user")]
    }, [[2.0, 0.0]] if lagged else [[2.0]], {"time_column": "day"})
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    assert reason in result["reason"]
    assert result == {"evaluation": None, "rest": None, "excluded": 0,
                      "unit": "行", "reason": result["reason"]}
    assert not list(tmp_path.glob("*aside*"))


def test_reasons_from_the_data(tmp_path: Path) -> None:
    """
    記録の無い推論パッケージ, 1 つの表でないデータ, 評価の行が無いデータ
    では, 理由の文を返すことを確かめる関数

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

    # 見出しだけのデータ, 学習のときにあった列の無いデータ, 評価の候補の正解
    # が全て空のデータ
    head = write_lines(tmp_path / "head.csv", "id,x,y", [])
    assert "行が 1 つも無い" in reason_of(head, "a")
    narrow = write_lines(tmp_path / "narrow.csv", "x,y",
                         [line.split(",", 1)[1] for line in lines])
    assert "学習のときにあった列 (id) が無い" in reason_of(narrow, "h")
    kept = set_aside_rows(bundle, source, tmp_path / "kept")
    chosen = set(ids_in(kept["evaluation"]))
    empty = write_lines(tmp_path / "empty.csv", "id,x,y", [
        line.rsplit(",", 1)[0] + "," if line[:3] in chosen else line
        for line in lines
    ])
    assert reason_of(empty, "b") == (
        "学習にも検証にも使っていない行は 18 行ありますが、評価に使える行が"
        "ありません。正解が無いか、予測できないか、同じ中身の行が残りの側に"
        "あるためです。"
    )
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


def test_changed_reading_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    行を抜き出すと列の読まれ方が変わり, 予測に使う値が元の表と違ってしまう
    場合は取り分けないことを確かめる関数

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
        assert ("列 (kind) が、取り分けた" in (result["reason"] or "")) == (
            refused
        )
        assert (result["evaluation"] is None) == refused

    # 列の値を見比べて見つからなくても, 予測に使う値で見つける (型を変える手順
    # の後に覚えた値からは, 元の列が文字だったかが分からない)
    bundle = bundle_from(tmp_path, "cast", source, {
        "target": "y", "task": "regression", "steps": [
            {"op": "cast", "columns": ["kind"], "to": "str"},
            {"op": "label_encode", "columns": ["kind"]}, *dropping("id")
        ]
    }, [[0.0, 2.0]])
    monkeypatch.setattr(set_aside, "changed_words", lambda *given: [])
    result = set_aside_rows(bundle, source, tmp_path / "again")
    assert "違う値として読まれる列がある" in result["reason"]


def test_written_files_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いた CSV の文字が元の表と違うか, 学習に使った行が評価に混ざるか, 予測
    できない行が増えれば, 取り分けたことにしないのを確かめる関数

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
        patch.setattr(set_aside, "side_places", lambda *given: {
            "evaluation": np.arange(59), "rest": np.array([59])
        })
        result = set_aside_rows(bundle, source, tmp_path / "rows")
    assert "学習に使った行が評価に混ざりうる" in result["reason"]

    # 予測できた行が, 読み直すと予測できなくなる
    read_table = set_aside.read_table

    def unready(*given: Any) -> Any:
        table = read_table(*given)
        if given[1] != source:
            table.ready[0] = False
        return table

    with monkeypatch.context() as patch:
        patch.setattr(set_aside, "read_table", unready)
        result = set_aside_rows(bundle, source, tmp_path / "ready")
    assert "違う値として読まれる列がある" in result["reason"]
    assert not any((tmp_path / name).exists()
                   for name in ("words", "rows", "ready"))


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
