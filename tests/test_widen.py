"""
評価に使う行に, 足した列の値を入れる widen_evaluation のテスト
"""
import csv
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from ml_eda import load_dataset
from test_measure import values_of
from test_set_aside import (
    SIGN, SPLIT, bundle_from, dropping, ids_in, signed_rows, text_bundle,
    write_lines
)

from ml_inference import (
    load_bundle, measure_bundle, set_aside_rows, widen, widen_evaluation
)
from ml_inference.csv_rows import read_rows, with_added
from ml_inference.evaluation import table_rows

HEADER = "id,x,plan,active"

# x が 0 より大きければ正解になるレシピ (番号と契約は使わない)
RECIPE = {"target": "active", "task": "classification",
          "steps": dropping("id", "plan")}


def table_lines(count: int = 200) -> list[str]:
    """
    番号, x, 契約, 正解の行を返す関数

    Parameters
    ----------
    count: int = 200
        行の数

    Returns
    ----------
    lines: list[str]
        CSV の行
    """
    lines = [f"{number},{x},{'AB'[place % 2]},{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows(count))]

    return lines


def calls_of(place: int) -> int:
    """
    足す列 (問い合わせの回数) の値を返す関数

    Parameters
    ----------
    place: int
        行の番号

    Returns
    ----------
    calls: int
        値
    """
    calls = place * 7 % 20

    return calls


def set_aside(root: Path, lines: list[str], header: str = HEADER,
              recipe: Optional[dict] = None) -> tuple[Path, dict]:
    """
    前の問題の推論パッケージを作り, 評価の行を取り分ける関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    lines: list[str]
        問題のデータの行
    header: str = HEADER
        列の名前の行
    recipe: Optional[dict] = None
        レシピ

    Returns
    ----------
    made: tuple[Path, dict]
        推論パッケージと, 評価の行 (set_aside_rows の evaluation)
    """
    source = write_lines(root / "data.csv", header, lines)
    previous = bundle_from(root, "previous", source, recipe or RECIPE, SIGN)
    result = set_aside_rows(previous, source, root / "aside")
    assert result["reason"] is None

    return previous, result["evaluation"]


def next_bundle(root: Path, name: str, source: Path, seed: int = 1,
                recipe: Optional[dict] = None,
                load: Optional[dict] = None,
                test: float = SPLIT["test"]) -> Path:
    """
    x と足した列で学習した, 次の問題の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    source: Path
        学習のデータ
    seed: int = 1
        行の分け方の種
    recipe: Optional[dict] = None
        レシピ
    load: Optional[dict] = None
        読み込みの設定
    test: float = SPLIT["test"]
        テスト用に分ける行の割合 (多くすると, 学習と検証に使う行が減る)

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    split = {**SPLIT, "seed": seed, "test": test,
             "valid": min(SPLIT["valid"], (1 - test) / 2)}
    path = bundle_from(root, name, source, {
        **(recipe or RECIPE), "split": split
    }, [[0.0, 0.0], [-5.0, 0.0]], load)

    return path


def widened(root: Path, name: str, previous: Path, evaluation: dict,
            source: Path, bundle: Optional[Path] = None,
            options: Optional[dict] = None) -> dict:
    """
    評価の行に列の値を入れる関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        書くディレクトリの名前
    previous: Path
        前の問題の推論パッケージ
    evaluation: dict
        評価の行
    source: Path
        列を足したデータ
    bundle: Optional[Path] = None
        次の問題の推論パッケージ
    options: Optional[dict] = None
        列を足したデータの読み込みの設定

    Returns
    ----------
    result: dict
        widen_evaluation の値
    """
    result = widen_evaluation(
        previous, evaluation["path"], source, root / name, bundle,
        evaluation["options"], options
    )
    assert (root / name).exists() == (result["reason"] is None)
    assert not list(root.glob(".*"))

    return result


def measured(bundle: Path, side: dict) -> dict:
    """
    評価の行で正解率を測る関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    side: dict
        評価の行

    Returns
    ----------
    result: dict
        measure_bundle の値
    """
    result = measure_bundle(bundle, side["path"], "accuracy", id_column="id",
                            options=side["options"])

    return result


def used_ids(root: Path, name: str) -> set[str]:
    """
    学習と検証に使った行の番号を, 書き出したデータセットから返す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前

    Returns
    ----------
    ids: set[str]
        番号 (x は行ごとに違うので, x から番号を引く. 列を足すときに増や
        した行は, x が 5.5 なら 300, 6.5 なら 301)
    """
    number = {np.float32(x): key for key, x in signed_rows(200)}
    number.update((np.float32(place + 5.5), str(300 + place))
                  for place in range(8))
    dataset = load_dataset(root / f"{name}_dataset")
    ids = {number[np.float32(row[0])] for split in ("train", "valid")
           for row in dataset.arrays(split)[0]}

    return ids


@pytest.mark.parametrize("shuffled", [False, True])
def test_new_column_is_measured_on_the_same_rows(
    tmp_path: Path, shuffled: bool
) -> None:
    """
    足した列の値が同じ番号の行から入り, 次のモデルが学習に使った行だけが
    外れ, 前のモデルの値が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shuffled: bool
        列を足した表の行の並びを変えるか

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    order = np.random.default_rng(5).permutation(200) if shuffled else (
        np.arange(200)
    )
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{lines[place]},{calls_of(place)}" for place in order
    ])
    bundle = next_bundle(tmp_path, "next", source,
                         test=0.75 if shuffled else SPLIT["test"])
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    side = result["evaluation"]
    assert Path(side["path"]).name == "calls_evaluation.csv"
    assert result["rest"] is None and result["total"] == 60

    # 並びが同じなら同じ行がテスト用になり, 違えば学習に使った行が外れる
    before = ids_in(evaluation)
    used = used_ids(tmp_path, "next")
    kept = [number for number in before if number not in used]
    assert (len(kept) < 60) == shuffled
    assert ids_in(side) == kept
    assert result["left_out"] == {"learned": 60 - len(kept), "undecided": 0,
                                  "missing": 0}

    # 元の行は書いてある文字のまま
    text = Path(side["path"]).read_text(encoding="utf-8").splitlines()
    assert text == [f"{HEADER},calls", *(
        f"{lines[int(number)]},{calls_of(int(number))}" for number in kept
    )]

    # 前のモデルは全て当たり, 向きが逆の次のモデルは全て外れる
    for path, top in ((previous, 1), (bundle, 0)):
        found = measured(path, side)
        assert found["learned_checked"] and found["left_out"]["learned"] == 0
        values = values_of(found, "accuracy")
        assert sorted(values) == kept
        assert {value for value, _ in values.values()} == {top}


def test_rest_never_has_evaluation_rows(tmp_path: Path) -> None:
    """
    学習の前に渡すと残りの行も書き, どう分けて学習しても, 評価の行が 1 件も
    学習に使った行にならないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    order = np.random.default_rng(5).permutation(200)
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{lines[place]},{calls_of(place)}" for place in order
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    side, rest = result["evaluation"], result["rest"]
    assert result["columns"] == ["calls"]
    assert ids_in(side) == ids_in(evaluation)
    chosen = set(ids_in(side))
    assert ids_in(rest) == [f"{place:03d}" for place in order
                            if f"{place:03d}" not in chosen]
    for seed in range(3):
        bundle = next_bundle(tmp_path, f"next{seed}", Path(rest["path"]),
                             seed, load=rest["options"])
        found = measured(bundle, side)
        assert found["learned_checked"]
        assert found["left_out"]["learned"] == 0
        assert len(found["items"]) == 60


def test_rest_without_added_columns(tmp_path: Path) -> None:
    """
    評価の行も入った元の表をそのまま選んだときも, 学習の前なら残りの行を書き,
    評価の行は変えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    source = write_lines(tmp_path / "again.csv", HEADER, lines[::-1])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    side, rest = result["evaluation"], result["rest"]
    assert result["columns"] == []
    assert Path(side["path"]).read_bytes() == (
        Path(evaluation["path"]).read_bytes()
    )
    assert rest["rows"] == 140
    assert not set(ids_in(rest)) & set(ids_in(side))


@pytest.mark.parametrize("trained", [False, True])
def test_rows_that_cannot_be_decided_are_left_out(
    tmp_path: Path, trained: bool
) -> None:
    """
    前からある列の中身が同じで足した列の値が違う行, 値か正解が変わった行,
    消えた行を理由ごとに数えて外し, 足した列の値まで同じ行は外さないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    trained: bool
        次のモデルを学習した後か

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    chosen = [int(number) for number in ids_in(evaluation)]
    twice, same, changed, answered, lost = chosen[:5]
    rows = {place: f"{line},{calls_of(place)}"
            for place, line in enumerate(lines)}
    more = [f"{lines[twice]},99", rows[same]]
    number, x, plan, active = lines[changed].split(",")
    rows[changed] = f"{number},{x},C,{active},0"
    number, x, plan, active = lines[answered].split(",")
    rows[answered] = f"{number},{x},{plan},{1 - int(active)},0"
    del rows[lost]

    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        *rows.values(), *more
    ])

    # 残りの行だけで学習すると, 評価の行は 1 つも学習に使われない
    bundle = None
    if trained:
        rest = widened(tmp_path, "first", previous, evaluation, source)
        bundle = next_bundle(tmp_path, "next", Path(rest["rest"]["path"]),
                             load=rest["rest"]["options"])
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    assert result["left_out"] == {"learned": 0, "undecided": 1, "missing": 3}
    assert result["evaluation"]["rows"] == 56
    assert [int(number) for number in ids_in(result["evaluation"])] == [
        same, *chosen[5:]
    ]
    if trained:
        return

    # 決められない行と 2 つある行は, 残りにも入れない. 値の変わった行は別の
    # 行として残りに入る
    left = [int(number) for number in ids_in(result["rest"])]
    assert twice not in left and same not in left
    assert changed in left


@pytest.mark.parametrize("calls, wide", [(5, False), (6, False), (6, True)])
def test_copy_of_a_learned_row_is_left_out(
    tmp_path: Path, calls: int, wide: bool
) -> None:
    """
    前からある列の中身が同じ行のうち 1 つでも学習に使われていれば, 足した列
    の値が同じでも違っても, 学習に使った行として外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    calls: int
        2 つ目の行の, 足した列の値 (1 つ目は 5)
    wide: bool
        2 つ目の行の契約を全角で書くか (同じ行とはみなさないが, 書き方だけ
        が違う行を学習に使っている)

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    chosen = ids_in(evaluation)
    copied = chosen[:5]
    rows = [f"{line},{5 if line[:3] in copied else calls_of(place)}"
            for place, line in enumerate(lines)]
    copies = [f"{line},{calls}" for line in lines if line[:3] in copied]
    if wide:
        copies = [line.replace("A", "Ａ").replace("B", "Ｂ")
                  for line in copies]
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls",
                         [*rows, *copies])
    bundle = next_bundle(tmp_path, "next", source, seed=1)

    # どちらかの行が学習か検証に入った番号と, どちらも入っていない番号
    used = used_ids(tmp_path, "next")
    clean = [number for number in chosen if number not in used]
    both = [number for number in copied if number in clean]
    assert both and set(copied) & used
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    undecided = both if calls == 6 and not wide else []
    assert result["left_out"] == {"learned": 60 - len(clean), "missing": 0,
                                  "undecided": len(undecided)}
    assert ids_in(result["evaluation"]) == [
        number for number in clean if number not in undecided
    ]

    # 学習の前なら, 2 つ目の行も残りに入れない
    before = widened(tmp_path, "before", previous, evaluation, source)
    assert len(ids_in(before["rest"])) == 140
    assert not set(ids_in(before["rest"])) & set(chosen)


@pytest.mark.parametrize("derived", [False, True])
def test_split_target_is_compared_by_its_class(
    tmp_path: Path, derived: bool
) -> None:
    """
    条件で分けた正解は, 評価の CSV では分けた後の値なので, 新しいデータの元
    の値を同じ条件で分けて比べることを確かめる関数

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
    rule = {"column": "days", "compare": ">", "value": 30, "positive": "多い",
            "negative": "少ない"}
    lines = [f"{number},{x},{60 if x > 0 else 10 + place % 5}"
             for place, (number, x) in enumerate(signed_rows(200))]
    target = "many" if derived else "days"
    recipe = {
        "target": target, "task": "classification",
        "steps": dropping("id", *(["days"] if derived else [])) if derived
        else [{"op": "condition", **rule}, *dropping("id")]
    }
    load = {"derive": [{"name": "many", **rule}]} if derived else None
    source = write_lines(tmp_path / "data.csv", "id,x,days", lines)
    previous = bundle_from(tmp_path, "previous", source, recipe, SIGN[::-1],
                           load)
    evaluation = set_aside_rows(previous, source, tmp_path / "aside")[
        "evaluation"
    ]

    # 1 行だけ正解が変わる. 足した列を作るときに, 条件の値を変えてもよい
    # (評価の正解は, 前の条件で分けたまま)
    chosen = ids_in(evaluation)
    moved = next(line for line in lines
                 if line[:3] in chosen and line.endswith(",60"))
    source = write_lines(tmp_path / "calls.csv", "id,x,days,calls", [
        f"{line[:-3] if line == moved else line[:-3]}"
        f"{',10' if line == moved else line[-3:]},{calls_of(place)}"
        for place, line in enumerate(lines)
    ])
    moved_load = {"derive": [{"name": "many", **rule, "value": 12}]} if (
        derived
    ) else None
    bundle = next_bundle(tmp_path, "next", source, recipe=recipe,
                         load=moved_load)
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    side = result["evaluation"]
    assert result["left_out"]["missing"] == 1
    assert ids_in(side) == [
        number for number in chosen
        if number != moved[:3] and number not in used_ids(tmp_path, "next")
    ]
    frame = pd.read_csv(side["path"])
    assert set(frame[target]) == {"多い", "少ない"}
    found = measured(previous, side)
    assert {top for top, _ in values_of(found, "accuracy").values()} == {1}
    assert measured(bundle, side)["left_out"]["unlabeled"] == 0


@pytest.mark.parametrize("changes", [
    [("label_encode", {}), ("cast", {"to": "float"})],
    [("minmax", {}), ("cast", {"to": "int"}), ("label_encode", {})]
])
def test_changed_classes_are_read_as_written(
    tmp_path: Path, changes: list[tuple[str, dict]]
) -> None:
    """
    正解を番号や別の目盛りに変えて学習した前のモデルでも, 列を足した評価の行の
    正解と陽性を, データに書いてある値で読むことを確かめる関数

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
    lines = [f"{number},{x},{2 if x > 0 else 1}"
             for number, x in signed_rows(200)]
    recipe = {"target": "label", "task": "classification", "steps": [
        *({"op": op, "columns": ["label"], **params}
          for op, params in changes), *dropping("id")
    ]}
    header = "id,x,label"
    source = write_lines(tmp_path / "data.csv", header, lines)
    previous = bundle_from(tmp_path, "previous", source, recipe, SIGN)
    evaluation = set_aside_rows(previous, source, tmp_path / "aside")[
        "evaluation"
    ]
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    side = result["evaluation"]
    assert ids_in(side) == ids_in(evaluation)
    found = [measure_bundle(
        previous, rows["path"], ["accuracy", "precision"],
        options=rows["options"], positive=2
    ) for rows in (evaluation, side)]
    for name in ("accuracy", "precision"):
        before, after = (values_of(item, name) for item in found)
        assert before == after and sum(
            total for _, total in after.values()
        ) == (len(ids_in(side)) if name == "accuracy" else sum(
            line.split(",")[2] == "2" for line in lines
            if line.split(",")[0] in ids_in(side)
        ))
        assert all(top == total for top, total in after.values())


def test_groups_are_left_out_together(tmp_path: Path) -> None:
    """
    まとまりで分けた推論パッケージでは, 同じまとまりの別の行が学習に使われて
    いれば外し, 1 行でも決められないまとまりは全て外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,shop,active"
    lines = [f"{number},{x},s{place // 4:02d},{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows(200))]
    recipe = {"target": "active", "task": "classification",
              "steps": dropping("id", "shop"),
              "split": {**SPLIT, "method": "group", "column": "shop"}}
    previous, evaluation = set_aside(tmp_path, lines, header, recipe)
    chosen = [int(number) for number in ids_in(evaluation)]
    lost = chosen[1]
    shops = {place // 4 for place in chosen}
    grown = chosen[-1] // 4
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        *(f"{line},{calls_of(place)}" for place, line in enumerate(lines)
          if place != lost),
        *(f"3{place:02d},{place + 5}.5,s{grown:02d},1,0"
          for place in range(8))
    ])

    # 学習の前. 行の消えた店の残りの 3 行と, 評価の店に増えた行は, 残りの側
    # にも入れない
    result = widened(tmp_path, "wide", previous, evaluation, source)
    assert result["left_out"] == {"learned": 0, "undecided": 0, "missing": 4}
    left = {int(number) for number in ids_in(result["rest"])}
    assert max(left) < 200 and not shops & {place // 4 for place in left}

    # 行ごとに分けて学習すると, 多くの店のどれかの行が学習に入る. 増えた行
    # だけが学習に入った店も外す
    bundle = next_bundle(tmp_path, "next", source, 7, {
        **RECIPE, "steps": dropping("id", "shop")
    }, test=0.9)
    learned = {int(number) for number in used_ids(tmp_path, "next")}
    used = {number // 4 for number in learned}
    assert grown not in used and max(learned) >= 300
    used.add(grown)
    result = widened(tmp_path, "after", previous, evaluation, source, bundle)
    clean = [place for place in chosen
             if place // 4 not in used and place // 4 != lost // 4]
    kept = [int(number) for number in ids_in(result["evaluation"])]
    assert kept == clean and len(clean) < 56
    assert sum(result["left_out"].values()) == 60 - len(clean)


@pytest.mark.parametrize("suffix", ["parquet", "xlsx"])
@pytest.mark.parametrize("trained", [False, True])
def test_other_formats_are_matched(
    tmp_path: Path, suffix: str, trained: bool
) -> None:
    """
    CSV でない新しいデータでも, 日付や小数の書き方の違いを除いて同じ行を見付
    け, 足した列の値を CSV に書けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        新しいデータの拡張子
    trained: bool
        次のモデルを学習した後か

    Returns
    ----------
    None
    """
    if suffix == "xlsx":
        pytest.importorskip("openpyxl")
    header = "id,x,joined,active"
    days = pd.date_range("2024-01-01", periods=200)
    lines = [f"{number},{x},{day:%Y/%m/%d},{int(x > 0)}" for (number, x), day
             in zip(signed_rows(200), days)]
    recipe = {**RECIPE, "steps": dropping("id", "joined")}
    previous, evaluation = set_aside(tmp_path, lines, header, recipe)
    frame = pd.DataFrame({
        "id": [number for number, _ in signed_rows(200)],
        "x": [x for _, x in signed_rows(200)], "joined": days,
        "active": [int(x > 0) for _, x in signed_rows(200)],
        "calls": [calls_of(place) / 10 for place in range(200)]
    })
    source = tmp_path / f"calls.{suffix}"
    if suffix == "xlsx":
        frame.to_excel(source, index=False)
    else:
        frame.astype({"x": "float32", "calls": "float32"}).to_parquet(source)
    bundle = next_bundle(tmp_path, "next", source, recipe=recipe) if (
        trained
    ) else None
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    assert result["reason"] is None
    assert result["left_out"]["missing"] == 0
    side = result["evaluation"]
    with Path(side["path"]).open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert rows
    for row in rows:
        assert float(row["calls"]) == calls_of(int(row["id"])) / 10
        assert row["joined"] == f"{days[int(row['id'])]:%Y/%m/%d}"


def test_placed_columns_are_read_from_the_new_table(tmp_path: Path) -> None:
    """
    列の位置と名前を決めて読んだ問題でも, 新しいデータはその位置で読まず,
    前に使わなかった列と足した列の両方を評価の行に入れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    source = write_lines(tmp_path / "data.csv", "a,b,c,d", lines)
    previous = bundle_from(tmp_path, "previous", source, {
        **RECIPE, "steps": dropping("id")
    }, SIGN, {"header_row": 0, "columns": [0, 1, 3],
              "names": ["id", "x", "active"]})
    evaluation = set_aside_rows(previous, source, tmp_path / "aside")[
        "evaluation"
    ]
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    side = result["evaluation"]
    assert side["rows"] == evaluation["rows"] == 60
    frame = table_rows(Path(side["path"]), side["options"]).frame
    assert list(frame.columns) == ["id", "x", "active", "plan", "calls"]
    for row in frame.to_dict("records"):
        place = int(row["id"])
        assert row["plan"] == "AB"[place % 2]
        assert int(row["calls"]) == calls_of(place)
    assert len(measured(previous, side)["items"]) == 60


def test_title_row_is_not_looked_for_in_the_new_table(tmp_path: Path) -> None:
    """
    列の名前が 2 行目にあった問題でも, 新しいデータは 1 行目を列の名前として
    読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    source = write_lines(tmp_path / "data.csv", "会員の一覧,,,",
                         [HEADER, *lines])
    previous = bundle_from(tmp_path, "previous", source, RECIPE, SIGN,
                           {"header": 1})
    evaluation = set_aside_rows(previous, source, tmp_path / "aside")[
        "evaluation"
    ]
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    assert result["evaluation"]["rows"] == evaluation["rows"] == 60
    assert result["rest"]["rows"] == 140


def test_retrained_previous_model_does_not_leave_rows_out(
    tmp_path: Path
) -> None:
    """
    学習の前に列を入れるときは, 前の問題を別の分け方で学習し直していても,
    前のモデルが学習に使った行を理由に評価の行を減らさないことを確かめる関数
    (前のモデルを測るときに, その行だけが前のモデルの値から外れる)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    _, evaluation = set_aside(tmp_path, lines)
    again = bundle_from(tmp_path, "again", tmp_path / "data.csv", {
        **RECIPE, "split": {**SPLIT, "seed": 7}
    }, SIGN)
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", again, evaluation, source)
    assert sum(result["left_out"].values()) == 0
    side = result["evaluation"]
    assert side["rows"] == 60 and result["rest"]["rows"] == 140
    assert measured(again, side)["left_out"]["learned"] > 0


def test_dropped_duplicates_are_kept_apart(tmp_path: Path) -> None:
    """
    前処理が重複とみなす行は, 片方が評価の行なら残りに入れず, 片方を学習に
    使っていれば評価から外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,member,active"
    lines = [f"{number},{x},m{place},{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows(200))]
    once = [{"op": "drop_duplicates", "columns": ["member"]},
            *dropping("id", "member")]
    plain = {**RECIPE, "steps": dropping("id", "member")}

    # 列を足したデータでは, 評価の 3 行と同じ会員の行が先頭に増えている
    for name, first, second in (("old", {**RECIPE, "steps": once}, plain),
                                ("new", plain, {**RECIPE, "steps": once})):
        root = tmp_path / name
        root.mkdir()
        previous, evaluation = set_aside(root, lines, header, first)
        chosen = ids_in(evaluation)
        source = write_lines(root / "calls.csv", f"{header},calls", [
            *(f"30{order},{order + 5.5},m{int(number)},1,0"
              for order, number in enumerate(chosen[:3])),
            *(f"{line},{calls_of(place)}" for place, line in enumerate(lines))
        ])
        if name == "old":
            rest = widened(root, "wide", previous, evaluation, source)["rest"]
            assert not set(ids_in(rest)) & {"300", "301", "302"}
            assert rest["rows"] == 140
            continue

        # 会員ごとに初めの行だけを学習に使うので, 評価の 3 行は使っていない
        # が, 同じ会員の増えた行を使っていれば外す
        owners = {number: f"30{order}"
                  for order, number in enumerate(chosen[:3])}
        for seed, count in ((2, 2), (0, 1)):
            bundle = next_bundle(root, f"next{seed}", source, seed, second,
                                 test=0.6)
            used = used_ids(root, f"next{seed}")
            assert not used & set(owners)
            assert len(used & set(owners.values())) == count
            result = widened(root, f"wide{seed}", previous, evaluation,
                             source, bundle)
            assert ids_in(result["evaluation"]) == [
                number for number in chosen
                if owners.get(number, number) not in used
            ]


@pytest.mark.parametrize("early", [
    {"op": "drop_missing", "columns": ["z"]},
    {"op": "filter_rows", "column": "z", "compare": ">=", "value": 0}
])
def test_rows_dropped_early_are_kept_apart(
    tmp_path: Path, early: dict
) -> None:
    """
    前のモデルが欠損や条件の手順で先に落とす行も, 評価の会員の行なら残りに
    入れず, 次のモデルが学習に使っていれば評価から外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    early: dict
        会員ごとに 1 行だけ残す前の手順

    Returns
    ----------
    None
    """
    # 1 人 2 行で, 2 行目は先に落ちる. 行を足した会員の 3 行目も落ちる
    header = "id,x,member,z,active"
    gone = "" if early["op"] == "drop_missing" else "-1"
    lines = [
        f"{number},{x},m{place // 2},{gone if place % 2 else 1},{int(x > 0)}"
        for place, (number, x) in enumerate(signed_rows(200))
    ]
    plain = dropping("id", "member", "z")
    previous, evaluation = set_aside(tmp_path, lines, header, {
        **RECIPE, "steps": [
            early, {"op": "drop_duplicates", "columns": ["member"]}, *plain
        ]
    })
    chosen = [int(number) for number in ids_in(evaluation)]
    people = {place // 2 for place in chosen}
    assert len(chosen) > 20 and all(place % 2 == 0 for place in chosen)
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        *(f"{line},{calls_of(place)}" for place, line in enumerate(lines)),
        f"300,5.5,m{chosen[0] // 2},{gone},1,0"
    ])

    # 学習の前. 残りに入れないのは, 評価の会員の行だけ
    result = widened(tmp_path, "wide", previous, evaluation, source)
    assert [int(number) for number in ids_in(result["evaluation"])] == chosen
    rest = {int(number) for number in ids_in(result["rest"])}
    assert rest == {place for place in range(200) if place // 2 not in people}

    # 学習の後. 前の手順を外したモデルが, 会員の別の行を学習に使っている
    bundle = next_bundle(tmp_path, "next", source, 1,
                         {**RECIPE, "steps": plain}, test=0.75)
    used = {int(number) for number in used_ids(tmp_path, "next")}
    owners = {chosen[0] // 2 if place == 300 else place // 2
              for place in used}
    kept = [place for place in chosen if place // 2 not in owners]
    result = widened(tmp_path, "after", previous, evaluation, source, bundle)
    assert [int(number) for number in ids_in(result["evaluation"])] == kept
    assert set(chosen) - used > set(kept)


@pytest.mark.parametrize("names", [["member"], ["member", "shop"]])
def test_rows_without_number_stay_in_the_rest(
    tmp_path: Path, names: list[str]
) -> None:
    """
    会員の番号が空の行は別の人のことがあるので, 先に落ちた行なら残りに入れ,
    番号のある会員の行は, 評価の会員なら 1 行も残りに入れないことを確かめる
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
    header = "id,member,shop,x,z,active"
    lines, early, empty = [], set(), set()
    for place, (number, x) in enumerate(signed_rows(200)):
        person = place // 3
        member, z = f"m{person}", "1"
        if person % 2:
            empty.add(place)
            member = ""
        if place % 3 == 1:
            early.add(place)
            z = ""
        lines.append(f"{number},{member},s{person % 3},{x},{z},{int(x > 0)}")
    plain = dropping("id", "member", "shop", "z")
    previous, evaluation = set_aside(tmp_path, lines, header, {
        **RECIPE, "steps": [
            {"op": "drop_missing", "columns": ["z"]},
            {"op": "drop_duplicates", "columns": names}, *plain
        ], "split": {**SPLIT, "seed": 2}
    })
    chosen = {int(number) for number in ids_in(evaluation)}
    people = {place // 3 for place in chosen - empty}
    assert people and chosen & empty

    # 列を足しただけの表では, 取り分けたときの残りと 1 行も変わらない
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    rest = {int(number) for number in ids_in(result["rest"])}
    aside = set_aside_rows(previous, tmp_path / "data.csv", tmp_path / "again")
    assert rest == {int(number) for number in ids_in(aside["rest"])}
    assert early & empty <= rest
    assert not people & {place // 3 for place in rest}

    # 学習の後. 前の手順を外したモデルが, 先に落ちた番号の空の行を学習に使って
    # も, 評価の番号の空の行とは別の人のことがあるので外さない
    data = write_lines(tmp_path / "rest.csv", f"{header},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
        if place in (early & empty) | chosen
    ])
    bundle = next_bundle(tmp_path, "next", data, 1,
                         {**RECIPE, "steps": plain}, test=0.75)
    used = {int(number) for number in used_ids(tmp_path, "next")}
    result = widened(tmp_path, "after", previous, evaluation, data, bundle)
    kept = {int(number) for number in ids_in(result["evaluation"])}
    assert used & early & empty and kept & empty == (chosen & empty) - used


def test_model_that_keeps_one_row_a_member(tmp_path: Path) -> None:
    """
    会員ごとに初めの 1 行だけを残して学習するモデルでも, 学習に使っていない
    会員の行は全て評価に残り, 行ごとに自分の値で測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,member,active"
    owners = {number: f"m{place % 100}"
              for place, (number, _) in enumerate(signed_rows(200))}
    lines = [f"{number},{x},{owners[number]},{int(x > 0)}"
             for number, x in signed_rows(200)]
    plain = {**RECIPE, "steps": dropping("id", "member")}
    once = {**RECIPE, "steps": [
        {"op": "drop_duplicates", "columns": ["member"]}, *plain["steps"]
    ]}
    previous, evaluation = set_aside(tmp_path, lines, header, plain)

    # 新しいデータは逆の順なので, 会員ごとに残す行は, 元のデータと書いた評価
    # の表とで違う
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ][::-1])
    bundle = next_bundle(tmp_path, "next", source, recipe=once, test=0.75)
    learned = {owners[number] for number in used_ids(tmp_path, "next")}
    side = widened(tmp_path, "wide", previous, evaluation, source, bundle)[
        "evaluation"
    ]
    kept = ids_in(side)
    assert kept == [number for number in ids_in(evaluation)
                    if owners[number] not in learned]
    assert len({owners[number] for number in kept}) < len(kept)
    values = values_of(measured(bundle, side), "accuracy")
    assert set(values) == set(kept)
    # next_bundle の重みは正解と逆を答えるので, 自分の値なら全て外れる
    assert all(top == 0 for top, _ in values.values())


def test_copies_in_the_evaluation(tmp_path: Path) -> None:
    """
    評価の行に同じ中身の行が 2 つあり, 次のモデルの前処理が重複した行を落と
    しても, 列を入れて測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "x,plan,active"
    lines = [line.split(",", 1)[1] for line in table_lines()]
    recipe = {**RECIPE, "steps": dropping("plan")}
    previous, evaluation = set_aside(tmp_path, lines, header, recipe)
    found = Path(evaluation["path"]).read_text(encoding="utf-8").split()[1:]

    # 評価の 5 行と同じ中身の行を足したデータから, もう一度取り分ける
    lines += found[:5]
    source = write_lines(tmp_path / "copies.csv", header, lines)
    evaluation = set_aside_rows(previous, source, tmp_path / "again")[
        "evaluation"
    ]
    assert evaluation["rows"] == 65
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line},{calls_of(lines.index(line))}" for line in lines
    ])
    rest = widened(tmp_path, "first", previous, evaluation, source)["rest"]
    bundle = next_bundle(tmp_path, "next", Path(rest["path"]), recipe={
        **RECIPE, "steps": [{"op": "drop_duplicates", "columns": ["x"]},
                            *dropping("plan")]
    }, load=rest["options"])
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    side = result["evaluation"]
    assert side["rows"] == 65
    items = measure_bundle(bundle, side["path"], "accuracy",
                           options=side["options"])["items"]
    assert len(items) == 65


def test_words_in_an_old_column(tmp_path: Path) -> None:
    """
    前からある列が, 増えた行の「不明」のために文字の列として読まれるように
    なっても, 書かれている文字で同じ行を見付けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,rate,active"
    lines = [f"{number},{x},{place % 5}.50,{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows(200))]
    recipe = {**RECIPE, "steps": dropping("id", "rate")}
    previous, evaluation = set_aside(tmp_path, lines, header, recipe)
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        *(f"{line},{calls_of(place)}" for place, line in enumerate(lines)),
        "300,5.5,不明,1,0"
    ])
    bundle = next_bundle(tmp_path, "next", source, recipe=recipe)
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    assert result["left_out"]["missing"] == 0
    assert ids_in(result["evaluation"]) == [
        number for number in ids_in(evaluation)
        if number not in used_ids(tmp_path, "next")
    ]


def test_words_in_a_new_column_stay_words(tmp_path: Path) -> None:
    """
    足した列の「不明」が評価の行に無くても, 番号の先頭の 0, 引用符と区切り
    文字のある文字, 空の値が, 新しいデータと同じ値で読まれることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    chosen = ids_in(evaluation)
    cells = ['"A, ""B"""', "", "007", "12"]
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},note,code", [
        f"{line},{cells[place % 4]},"
        f"{'不明' if line[:3] not in chosen else place + 1000}"
        for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    text = Path(result["evaluation"]["path"]).read_text(encoding="utf-8")
    assert text.splitlines()[1:] == [
        f"{lines[int(number)]},{cells[int(number) % 4]},{int(number) + 1000}"
        for number in chosen
    ]

    # 評価の行だけでは数になり, 先頭の 0 が消える番号は断る
    text = source.read_text(encoding="utf-8")
    source.write_text(text.replace(",10", ",010"), encoding="utf-8")
    result = widened(tmp_path, "zeros", previous, evaluation, source)
    assert "(code)" in result["reason"]


def coded_lines(count: int = 200) -> list[str]:
    """
    番号, x, 店の番号, 正解の行を返す関数

    正解は店の番号が 02 なら 1. 20 行に 1 行だけ「本部」が入るので, 店の番号は
    文字の列として読まれる

    Parameters
    ----------
    count: int = 200
        行の数

    Returns
    ----------
    lines: list[str]
        CSV の行
    """
    shops = ["本部" if place % 20 == 7 else f"0{place % 2 + 1}"
             for place in range(count)]
    lines = [f"{number},{x},{shop},{int(shop == '02')}"
             for shop, (number, x) in zip(shops, signed_rows(count))]

    return lines


@pytest.mark.parametrize("cast", [False, True])
def test_codes_stay_words_for_both_models(tmp_path: Path, cast: bool) -> None:
    """
    「本部」の行が全て外れて「01」が数として読まれる評価の行でも, 2 つのモデル
    が学習のときと同じ文字で受け取ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    cast: bool
        前のモデルを, 学習のときに文字の列だったかが分からないレシピにするか

    Returns
    ----------
    None
    """
    header = "id,x,shop,active"
    lines = coded_lines()
    encode = {"op": "one_hot", "columns": ["shop"]}
    before = {"op": "cast", "columns": ["shop"], "to": "str"}
    weight = [[0.0, 0.0, 0.0], [-1.0, 5.0, -1.0]]
    data = write_lines(tmp_path / "data.csv", header, lines)
    previous = bundle_from(tmp_path, "previous", data, {
        **RECIPE, "steps": [*dropping("id", "x"), *([before] if cast else []),
                            encode]
    }, weight)
    evaluation = set_aside_rows(previous, data, tmp_path / "aside")[
        "evaluation"
    ]
    chosen = ids_in(evaluation)
    head = [number for number in chosen if "本部" in lines[int(number)]]
    assert head

    # 評価の「本部」の行だけ, 新しいデータで x を直した
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line.replace(',', ',9', 1).replace(',9-', ',-9')},1"
        if line[:3] in head else f"{line},{calls_of(place)}"
        for place, line in enumerate(lines)
    ])
    bundle = bundle_from(tmp_path, "next", source, {
        **RECIPE, "steps": [*dropping("id", "x", "calls"), encode]
    }, weight)
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    if cast:
        # 新しいデータに「本部」の行が 1 つも無くても, 元の評価の行と比べて
        # 見つける
        plain = write_lines(tmp_path / "plain.csv", f"{header},calls", [
            f"{line},{calls_of(place)}" for place, line in enumerate(lines)
            if "本部" not in line
        ])
        for one in (result, widened(tmp_path, "plain", previous, evaluation,
                                    plain)):
            assert "前のモデルが元のデータと違う値として読む列" in one["reason"]
        return
    side = result["evaluation"]
    kept = [number for number in chosen if number not in head]
    assert ids_in(side) == kept
    assert result["left_out"]["missing"] == len(head)
    text = Path(side["path"]).read_text(encoding="utf-8")
    assert "本部" not in text and ",01," in text
    before = values_of(measured(previous, evaluation), "accuracy")
    assert all(top == 1 for top, _ in before.values())
    for path in (previous, bundle):
        assert values_of(measured(path, side), "accuracy") == {
            number: before[number] for number in kept
        }


def test_previous_model_is_checked_with_a_table_it_reads(
    tmp_path: Path
) -> None:
    """
    前のモデルの使う列が元の評価の行に無ければ, その列のある新しいデータと
    比べて, 読む値が変わらないかを確かめることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header, lines = "id,x,shop,active", coded_lines()
    source = write_lines(tmp_path / "data.csv", header, lines)
    previous = load_bundle(bundle_from(tmp_path, "previous", source, {
        **RECIPE, "steps": [
            *dropping("id", "x"),
            {"op": "cast", "columns": ["shop"], "to": "str"},
            {"op": "one_hot", "columns": ["shop"]}
        ]
    }, [[0.0, 0.0, 0.0], [-1.0, 5.0, -1.0]]))
    short = write_lines(tmp_path / "short.csv", "id,x,active", [
        ",".join(line.split(",")[place] for place in (0, 1, 3))
        for line in lines
    ])
    kept = write_lines(tmp_path / "kept.csv", header, lines[:5])
    first, every = np.arange(5), np.arange(len(lines))
    with pytest.raises(widen.NotSetAside, match="前のモデルが"):
        widen.check_previous(previous, [
            (short, {}, first), (source, {}, first)
        ], kept, {})
    widen.check_previous(previous, [
        (short, {}, every), (source, {}, every)
    ], source, {})

    # どれも読めなければ, 測るときに理由が出るので, ここでは断らない
    widen.check_previous(previous, [(short, {}, first)], kept, {})


def test_reasons_when_few_rows_are_left(tmp_path: Path) -> None:
    """
    外した行が半分を超えたら, 理由ごとの行の数と, そのとおりにすれば測れるよう
    になることを返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    chosen = ids_in(evaluation)
    rows = [f"{line},{calls_of(place)}" for place, line in enumerate(lines)]

    def left_with(name: str, given: list[str]) -> dict:
        source = write_lines(tmp_path / f"{name}.csv", f"{HEADER},calls",
                             given)
        result = widened(tmp_path, name, previous, evaluation, source)

        return result

    # 評価の行が多く入ったデータで学習した後. 残りの行に替えて学習し直すと測れる
    order = np.random.default_rng(5).permutation(200)
    shuffled = [rows[place] for place in order]
    source = write_lines(tmp_path / "again.csv", f"{HEADER},calls", shuffled)
    bundle = next_bundle(tmp_path, "next", source)
    result = widened(tmp_path, "used", previous, evaluation, source, bundle)
    learned = result["left_out"]["learned"]
    assert learned > 30 and result["evaluation"] is None
    assert result["reason"] == (
        f"評価に使う 60 行のうち、測れるのは {60 - learned} 行だけです "
        f"(新しいモデルが学習に使った行が {learned} 行)。残った行が偏って"
        "いるかもしれないので、前のモデルとは比べません。新しいデータから評価に"
        "使う行を除き、残りの行で学習し直すと測れます。"
    )
    rest = widened(tmp_path, "rest", previous, evaluation, source)["rest"]
    again = next_bundle(tmp_path, "retrained", Path(rest["path"]),
                        load=rest["options"])
    result = widened(tmp_path, "after", previous, evaluation, source, again)
    assert result["evaluation"]["rows"] == 60

    # ちょうど半分までは測り, 1 行でも超えたら測らない
    for count, few in ((30, False), (31, True)):
        gone = set(chosen[:count])
        result = left_with(f"gone{count}", [
            row for row in rows if row[:3] not in gone
        ])
        assert result["left_out"]["missing"] == count
        assert (result["reason"] is not None) == few
    assert "見つからない行が 31 行" in result["reason"]
    assert "前からある列の値と書き方を変えずに列を足す" in result["reason"]

    # 書き方の違う列が 1 つだけなら, その名前を伝える
    result = left_with("plan", [
        row.replace(",A,", ",a,").replace(",B,", ",b,") for row in rows
    ])
    assert "評価に使う 60 行は、どれも測れません" in result["reason"]
    assert "列「plan」の値か書き方が前のデータと違います" in result["reason"]
    result = left_with("both", [
        row.replace(",A,", ",a,").replace(",B,", ",b,").replace(",", ",9", 1)
        .replace(",9-", ",-9") for row in rows
    ])
    assert "列「" not in result["reason"]

    # 前からある列の値が同じ行が, 足した列の値だけ違って 2 つずつある
    result = left_with("twice", [
        *rows, *(f"{line},{calls_of(place) + 1}"
                 for place, line in enumerate(lines))
    ])
    assert result["left_out"]["undecided"] == 60
    assert "見分けられる番号などの列" in result["reason"]


def test_corrected_answers_are_counted(tmp_path: Path) -> None:
    """
    正解を直した行は見つからない行に数え, そのうち正解だけが違う行の数を返す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    chosen = ids_in(evaluation)
    fixed, moved = chosen[:4], chosen[4:6]
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line[:-1]}{1 - int(line[-1])},1" if line[:3] in fixed
        else f"{line.replace(',A,', ',C,').replace(',B,', ',C,')},1"
        if line[:3] in moved else f"{line},{calls_of(place)}"
        for place, line in enumerate(lines)
    ])
    result = widened(tmp_path, "wide", previous, evaluation, source)
    assert result["left_out"] == {"learned": 0, "undecided": 0, "missing": 6}
    assert result["corrected"] == 4
    assert ids_in(result["evaluation"]) == chosen[6:]


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_long_numbers_are_not_rounded(tmp_path: Path, suffix: str) -> None:
    """
    番号の列に空の行があって小数で読まれ, 18 桁の番号の下の桁が落ちても, 別の
    行の値を入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        新しいデータの形式

    Returns
    ----------
    None
    """
    # 2 行ずつ, 小数にすると同じ値になる番号
    header = "id,plan,active"
    numbers = [str(10 ** 17 + place // 2 * 64 + place % 2)
               for place in range(200)]
    lines = [f"{number},{'AB'[place // 2 % 2]},{place // 4 % 2}"
             for place, number in enumerate(numbers)]
    recipe = {**RECIPE, "steps": [*dropping("id"),
                                  {"op": "one_hot", "columns": ["plan"]}]}
    data = write_lines(tmp_path / "data.csv", header, lines)
    previous = bundle_from(tmp_path, "previous", data, recipe,
                           [[0.0, 0.0], [1.0, -1.0]])
    evaluation = set_aside_rows(previous, data, tmp_path / "aside")[
        "evaluation"
    ]

    # 評価の行を 10 行抜き, 番号の無い行を 1 行足す. 足した列の会員の番号も
    # 18 桁で, 空の行がある
    chosen = ids_in(evaluation)
    gone = chosen[::6]
    rows = {number: f"{line},{10 ** 17 + place}"
            for place, (number, line) in enumerate(zip(numbers, lines))
            if number not in gone}
    source = write_lines(tmp_path / "calls.csv", f"{header},member",
                         [*rows.values(), ",A,1,"])
    if suffix == "parquet":
        frame = pd.read_csv(source)
        assert pd.api.types.is_float_dtype(frame["id"])
        source = tmp_path / "calls.parquet"
        frame.to_parquet(source)
    result = widened(tmp_path, "wide", previous, evaluation, source)

    # 書いてある文字の残っていない表では, 誰の行かを決められない
    if suffix == "parquet":
        assert result["evaluation"] is None
        assert result["left_out"] == {"learned": 0, "undecided": len(chosen),
                                      "missing": 0}
        return
    assert result["left_out"] == {"learned": 0, "undecided": 0,
                                  "missing": len(gone)}
    text = Path(result["evaluation"]["path"]).read_text(encoding="utf-8")
    kept = [number for number in chosen if number not in gone]
    assert text.splitlines()[1:] == [rows[number] for number in kept]

    # 会員の番号の下の桁だけが違う行が 2 つあれば, どちらの値かを決めない
    twin = rows[kept[0]]
    source = write_lines(tmp_path / "twins.csv", f"{header},member", [
        *rows.values(), ",A,1,", f"{twin[:-1]}{(int(twin[-1]) + 1) % 10}"
    ])
    result = widened(tmp_path, "twins", previous, evaluation, source)
    assert result["left_out"]["undecided"] == 1
    assert ids_in(result["evaluation"]) == kept[1:]


def test_long_numbers_keep_the_rest(tmp_path: Path) -> None:
    """
    新しいデータの 18 桁の番号に空の行が 1 つあって小数で読まれても, 評価の行と
    違う番号の行を残りから除かないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小数にすると同じ値になる, 続き番号
    header = "id,plan,active"
    lines = [f"{10 ** 17 + place},{'AB'[place % 2]},{place // 2 % 2}"
             for place in range(200)]
    recipe = {**RECIPE, "steps": [*dropping("id"),
                                  {"op": "one_hot", "columns": ["plan"]}]}
    data = write_lines(tmp_path / "data.csv", header, lines)
    previous = bundle_from(tmp_path, "previous", data, recipe,
                           [[0.0, 0.0], [1.0, -1.0]])
    made = set_aside_rows(previous, data, tmp_path / "aside")
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line},{place % 7}" for place, line in enumerate([*lines, ",A,1"])
    ])
    result = widened(tmp_path, "wide", previous, made["evaluation"], source)
    chosen = ids_in(made["evaluation"])
    assert ids_in(result["evaluation"]) == chosen
    assert result["rest"]["rows"] == 201 - len(chosen)


def test_long_member_numbers_are_told_apart(tmp_path: Path) -> None:
    """
    会員ごとに分けた推論パッケージで, 18 桁の会員の番号に空の行があって小数で読
    まれても, 番号の近い別の会員を同じまとまりとみなさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小数にすると, 隣の会員と同じ値になる番号. 8 人目は番号が無い
    header = "id,x,member,active"
    members = ["" if place == 7 else str(10 ** 17 + place * 8)
               for place in range(50)]
    lines = [f"{number},{x},{members[place // 4]},{int(x > 0)}"
             for place, (number, x) in enumerate(signed_rows(200))]
    data = write_lines(tmp_path / "data.csv", header, lines)
    previous = bundle_from(tmp_path, "previous", data, {
        "target": "active", "task": "classification",
        "steps": dropping("id", "member"),
        "split": {**SPLIT, "method": "group", "column": "member"}
    }, SIGN)
    learned = next(line.split(",")[2] for line in lines
                   if line.split(",")[0] in used_ids(tmp_path, "previous"))

    # 学習に使った会員と番号の近い, 新しい会員の行も評価に入る
    lines.append(f"900,0.5,{int(learned) + 1},1")
    grown = write_lines(tmp_path / "grown.csv", header, lines)
    made = set_aside_rows(previous, grown, tmp_path / "aside")
    chosen = ids_in(made["evaluation"])
    kept = [line for line in lines if line.split(",")[0] in chosen]
    assert chosen[-1] == "900" and any(",," in line for line in kept)

    # 評価の行が 1 つ消えても, その会員の 4 行だけを外す
    source = write_lines(tmp_path / "calls.csv", f"{header},calls", [
        f"{line},{place % 7}" for place, line in enumerate(lines)
        if line != kept[0]
    ])
    result = widened(tmp_path, "wide", previous, made["evaluation"], source)
    assert result["left_out"] == {"learned": 0, "undecided": 0, "missing": 4}


def test_added_words_that_the_old_encoding_lacks(tmp_path: Path) -> None:
    """
    Shift_JIS の評価の行に, Shift_JIS では書けない文字の列を足すと, 文字を
    変えずに UTF-8 で書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    header = "id,x,店,active"
    lines = [line.replace(",A,", ",東京,").replace(",B,", ",大阪,")
             for line in table_lines()]
    data = tmp_path / "data.csv"
    data.write_text("\n".join([header, *lines, ""]), encoding="cp932")
    recipe = {**RECIPE, "steps": dropping("id", "店")}
    previous = bundle_from(tmp_path, "previous", data, recipe, SIGN)
    evaluation = set_aside_rows(previous, data, tmp_path / "aside")[
        "evaluation"
    ]
    faces = ["😀", "普通"]
    source = write_lines(tmp_path / "faces.csv", f"{header},顔", [
        f"{line},{faces[place % 2]}" for place, line in enumerate(lines)
    ])
    side = widened(tmp_path, "wide", previous, evaluation, source)[
        "evaluation"
    ]
    assert Path(side["path"]).read_text(encoding="utf-8").splitlines() == [
        f"{header},顔", *(f"{lines[int(number)]},{faces[int(number) % 2]}"
                         for number in ids_in(side))
    ]
    assert len(measured(previous, side)["items"]) == 60


def test_texts_are_widened(tmp_path: Path) -> None:
    """
    文を分けるモデルでも, 引用符の中に改行のある文を同じ行として見付け, 前の
    モデルの値が変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = [f'{place:03d},"文 {place:03d}\n次, 行目",{"ab"[place % 2]}'
             for place in range(100)]
    data = write_lines(tmp_path / "data.csv", "id,text,label", lines)
    previous = text_bundle(tmp_path, "previous", data)
    evaluation = set_aside_rows(previous, data, tmp_path / "aside")[
        "evaluation"
    ]
    order = np.random.default_rng(5).permutation(100)
    source = write_lines(tmp_path / "calls.csv", "id,text,label,calls", [
        f"{lines[place]},{calls_of(place)}" for place in order
    ])

    # 学習の前に残りの行を書き, その行で学習したモデルを同じ行で測る
    result = widened(tmp_path, "wide", previous, evaluation, source)
    side, rest = result["evaluation"], result["rest"]
    chosen = ids_in(evaluation)
    assert ids_in(side) == chosen and not set(ids_in(rest)) & set(chosen)
    bundle = text_bundle(tmp_path, "next", Path(rest["path"]))
    result = widened(tmp_path, "after", previous, evaluation, source, bundle)
    assert result["left_out"] == {"learned": 0, "undecided": 0, "missing": 0}
    before = values_of(measured(previous, evaluation), "accuracy")
    assert values_of(measured(previous, result["evaluation"]),
                     "accuracy") == before
    assert set(values_of(measured(bundle, side), "accuracy")) == set(before)


def test_column_made_by_a_condition(tmp_path: Path) -> None:
    """
    次の問題の読み込みの設定で作る列は, 値を書かず, 作り方を評価の行の設定に
    足すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    made = {"name": "on_a", "column": "plan", "compare": "==", "value": "A",
            "positive": 1, "negative": 0}
    source = write_lines(tmp_path / "again.csv", HEADER, lines)
    bundle = next_bundle(tmp_path, "next", source, load={"derive": [made]})
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    side = result["evaluation"]
    assert result["columns"] == ["on_a"]
    assert side["options"]["derive"] == [made]
    assert Path(side["path"]).read_text(encoding="utf-8").startswith(
        f"{HEADER}\n"
    )
    assert len(measured(bundle, side)["items"]) == side["rows"] == 60


def test_reasons_not_to_widen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ行を決められないか, 学習に使った行を見分けられなければ, 理由を返して
    何も書かないことを確かめる関数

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
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    chosen = ids_in(evaluation)
    rows = [f"{line},{calls_of(place)}" for place, line in enumerate(lines)]
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", rows)
    bundle = next_bundle(tmp_path, "next", source)

    def reason_of(name: str, path: Path, trained: bool = False) -> str:
        result = widened(tmp_path, name, previous, evaluation, path,
                         bundle if trained else None)
        assert result["evaluation"] is None and result["rest"] is None
        assert "取り分け" not in result["reason"]
        return result["reason"]

    # 列が足されていない表で学習したときと, 前からある列を消した表
    plain = write_lines(tmp_path / "plain.csv", HEADER, lines)
    same = bundle_from(tmp_path, "same", plain, RECIPE, SIGN)
    result = widened(tmp_path, "a", previous, evaluation, plain, same)
    assert "評価に使う行に無い列がない" in result["reason"]
    assert result["evaluation"] is None and result["columns"] == []
    short = write_lines(tmp_path / "short.csv", "id,x,active,calls", [
        ",".join([*row.split(",")[:2], *row.split(",")[3:]]) for row in rows
    ])
    assert "(plan)" in reason_of("b", short)

    # 評価の行が 1 つも無い表と, 評価の行だけの表
    rest = write_lines(tmp_path / "rest.csv", f"{HEADER},calls", [
        row for row in rows if row[:3] not in chosen
    ])
    assert "どれも測れません" in reason_of("c", rest)
    only = write_lines(tmp_path / "only.csv", f"{HEADER},calls", [
        row for row in rows if row[:3] in chosen
    ])
    assert "学習に使う行が残らない" in reason_of("d", only)

    # 学習の後に足した列の値が変わった表 (前の値で学習した行を見分けられ
    # ない) と, フォルダ
    edited = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line},{calls_of(place) + 1}" for place, line in enumerate(lines)
    ])
    assert "中身が変わっています" in reason_of("e", edited, True)
    write_lines(source, f"{HEADER},calls", rows)

    # 学習に使った行の記録を照らし合わせられないか, 記録の無い推論パッケージ
    with monkeypatch.context() as patch:
        read = widen.read_table
        patch.setattr(widen, "read_table",
                      lambda *given: replace(read(*given), sure=False))
        assert "使ったかを見分けられません" in reason_of("g", source, True)
    (bundle / "dataset" / "learned.npz").unlink()
    assert "使ったかを見分けられません" in reason_of("h", source, True)
    folder = tmp_path / "folder"
    folder.mkdir()
    assert "1 つの表のファイルではない" in reason_of("f", folder)


def test_written_file_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    新しいデータに書かれている文字を読めないか, 書いた評価の行を読み直した
    値が, 元の行か足した列と違えば断り, 書きかけのフォルダが残っていても書け
    ることを確かめる関数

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
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line},{calls_of(place)}5" for place, line in enumerate(lines)
    ])
    read, joined = widen.read_new, widen.joined

    def unwritten(*given: Any) -> Any:
        table, options = read(*given)
        rows = replace(table.rows, texts=pd.DataFrame())
        return replace(table, rows=rows), options

    with monkeypatch.context() as patch:
        patch.setattr(widen, "read_new", unwritten)
        result = widened(tmp_path, "none", previous, evaluation, source)
    assert "書いてある文字のまま行を取り出せない" in result["reason"]
    for name, old, new, reason in (
        ("words", b"\n0", b"\n", "書いてある文字のまま行を取り出せない"),
        ("added", b"5\n", b"6\n", "違う値として読む列がある"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(widen, "joined", lambda *given: joined(
                *given
            ).replace(old, new))
            result = widened(tmp_path, name, previous, evaluation, source)
        assert result["evaluation"] is None and reason in result["reason"]

    # 値は同じでも, 書いた評価の行だけが予測できなくなるなら断る
    bundle, first = next_bundle(tmp_path, "next", source), widen.read_table

    def unready(*given: Any) -> Any:
        table = first(*given)
        return table if given[1] == source else (
            replace(table, ready=np.zeros_like(table.ready))
        )

    with monkeypatch.context() as patch:
        patch.setattr(widen, "read_table", unready)
        result = widened(tmp_path, "unready", previous, evaluation, source,
                         bundle)
    assert "新しいモデルが元のデータと違う値" in result["reason"]

    left = tmp_path / ".wide.writing"
    left.mkdir()
    (left / "calls_evaluation.csv").write_text("途中", encoding="utf-8")
    result = widened(tmp_path, "wide", previous, evaluation, source)
    assert result["evaluation"]["rows"] == 60


def test_model_that_reads_earlier_rows(tmp_path: Path) -> None:
    """
    前の行の値を使う次のモデルは, 評価の行だけを並べると違う値で予測するので
    測らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    source = write_lines(tmp_path / "calls.csv", f"{HEADER},calls", [
        f"{line},{calls_of(place)}" for place, line in enumerate(lines)
    ])
    bundle = bundle_from(tmp_path, "next", source, {
        **RECIPE, "steps": [
            {"op": "lag", "columns": ["x"], "lags": [1]},
            *dropping("id", "plan")
        ]
    }, [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    result = widened(tmp_path, "wide", previous, evaluation, source, bundle)
    assert "前後の行の値も使って予測します" in result["reason"]


def test_evaluation_is_widened_again(tmp_path: Path) -> None:
    """
    列を入れた評価の行に, その次の問題でも列を足せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    for name in ("calls", "visits"):
        lines = [f"{line},{calls_of(place) + len(name)}"
                 for place, line in enumerate(lines)]
        header = f"{HEADER},calls" + (",visits" if name == "visits" else "")
        source = write_lines(tmp_path / f"{name}.csv", header, lines)
        result = widened(tmp_path, f"wide_{name}", previous, evaluation,
                         source)
        evaluation = result["evaluation"]
        assert evaluation["rows"] == 60
        previous = next_bundle(
            tmp_path, name, Path(result["rest"]["path"]),
            load=result["rest"]["options"],
            recipe={**RECIPE, "steps": dropping(
                "id", "plan", *(["calls"] if name == "visits" else [])
            )}
        )
    assert ids_in(evaluation) == [
        line.split(",")[0] for line in Path(evaluation["path"]).read_text(
            encoding="utf-8").splitlines()[1:]
    ]
    assert len(measured(previous, evaluation)["items"]) == 60


def test_existing_directory_and_missing_files(tmp_path: Path) -> None:
    """
    既にあるディレクトリと, 無いファイルを断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lines = table_lines()
    previous, evaluation = set_aside(tmp_path, lines)
    given: dict[str, Any] = {"evaluation_options": evaluation["options"]}
    with pytest.raises(FileExistsError, match="既にあります"):
        widen_evaluation(previous, evaluation["path"], tmp_path / "data.csv",
                         tmp_path / "aside", **given)
    with pytest.raises(ValueError, match="none.csv がありません"):
        widen_evaluation(previous, evaluation["path"], tmp_path / "none.csv",
                         tmp_path / "wide", **given)


def test_cells_are_added_before_the_line_end() -> None:
    """
    欄を足しても元の欄と行の終わりの文字が変わらず, 足りない欄は空で埋め,
    書けない値は断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    raw = 'a,b\r\n"1\r\n2",3\r\n4\r\n5,6'.encode("cp932")
    rows = read_rows(raw, "cp932", ",", {})
    added = [with_added(rows, row, ["表", "x,y"]).raw for row in rows.rows]
    assert added == [text.encode("cp932") for text in (
        '"1\r\n2",3,表,"x,y"\r\n', '4,,表,"x,y"\r\n', '5,6,表,"x,y"'
    )]
    with pytest.raises(ValueError):
        with_added(rows, rows.rows[0], ["\U0001f600"])
    spaced = read_rows(b"a b\n1 2\n", "utf-8", " ", {})
    assert with_added(spaced, spaced.rows[0], ["3"]).raw == b"1 2 3\n"
    with pytest.raises(ValueError):
        with_added(spaced, spaced.rows[0], [""])
