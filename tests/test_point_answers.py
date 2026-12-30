"""
点群の 1 点ずつの値 (面の圧力や温度など) を求める式の推論パッケージに, 点の数の違う新し
い点群を渡し, 全ての点の答えが, 渡した点の順に返ることを確認するテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import export_dataset, load_data, load_dataset
from test_formulas import formula_spec, layer, save_formula

from ml_inference import (
    infer, make_bundle, predict, read_result, write_result
)
from ml_inference.point_answers import filled_rows, is_same

pytest.importorskip("ml_eda.pointvalues")

# 学習に使う形の数と, 1 件の点の数と, 学習でそろえる点の数
ITEMS, POINTS, EVEN = 12, 40, 16

# 点の数をそろえる手順と, 位置と大きさをそろえる手順
SAMPLE = {"op": "sample_points", "points": EVEN}
CENTER = {"op": "normalize_cloud"}

# 点ごとの値の名前から, 1 点の値の数
WIDTHS = {"pressure": 1, "force": 3}


def write_shapes(
    root: Path, counts: list[int], names: tuple[str, ...] = tuple(WIDTHS),
    seed: int = 0, speeds: bool = False
) -> list[np.ndarray]:
    """
    点群と, 点と同じ順の値の配列を, 種類ごとのフォルダに置く関数

    Parameters
    ----------
    root: Path
        置くフォルダ
    counts: list[int]
        件ごとの点の数
    names: tuple[str, ...] = tuple(WIDTHS)
        置く値 (WIDTHS のキー)
    seed: int = 0
        乱数の種
    speeds: bool = False
        1 件に 1 つの値の列のある表も置くか

    Returns
    ----------
    joined: list[np.ndarray]
        件ごとの, 点の位置と置いた値を横に並べた (点の数, 値の数) の配列
    """
    rng, joined = np.random.default_rng(seed), []
    for folder in ("shape", *names):
        (root / folder).mkdir(parents=True)
    for index, count in enumerate(counts):
        points = rng.uniform(-1, 1, (count, 3)).round(4)
        np.savetxt(root / f"shape/{index:02}.xyz", points)
        values = [rng.uniform(-1, 1, (count, WIDTHS[name])).astype("float32")
                  for name in names]
        for name, value in zip(names, values):
            np.save(root / f"{name}/{index:02}.npy", value)
        joined.append(np.concatenate([points, *values], axis=1))
    if speeds:
        pd.DataFrame({
            "file_name": [f"shape/{index:02}.xyz"
                          for index in range(len(counts))],
            "speed": np.arange(len(counts)) / 4
        }).to_csv(root / "metadata.csv", index=False)

    return joined


def pointed(width: int, count: int = EVEN, made: int = 1) -> dict:
    """
    どの点にも同じ計算をして, 点ごとの値を出すモデルの定義を返す関数

    Parameters
    ----------
    width: int
        1 点の入力の数
    count: int = EVEN
        1 件の点の数
    made: int = 1
        1 点に出す値の数

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 (入力の名前は x)
    """
    spec = {
        "format_version": 1, "inputs": {"x": {"shape": [2, count, width]}},
        "nodes": {"line": {"unit": "nn.Linear", "inputs": "x", "params": {
            "in_features": width, "out_features": made
        }}}, "outputs": {"out": "line"}
    }

    return spec


def shape_bundle(
    root: Path, formula: str = "S(points)", steps: Optional[list] = None,
    model: Optional[dict] = None, made: int = 1, given: tuple = (),
    speeds: bool = False, dtype: str = "float32"
) -> tuple[Path, torch.nn.Module]:
    """
    点群と点ごとの値の組から, 点ごとの値を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    formula: str = "S(points)"
        式 (S はモデル)
    steps: Optional[list] = None
        点群にかける手順 (省くと, 点の数をそろえる手順だけ)
    model: Optional[dict] = None
        モデルの定義 (省くと, 位置から made 個の値を出すもの)
    made: int = 1
        1 点に求める値の数
    given: tuple = ()
        式の入力に使う点ごとの値の名前
    speeds: bool = False
        1 件に 1 つの値の列 speed も入力にするか
    dtype: str = "float32"
        求める値の型

    Returns
    ----------
    bundle: Path
        推論パッケージ
    trained: torch.nn.Module
        同じ重みの式
    """
    write_shapes(root / "data", [POINTS] * ITEMS, speeds=speeds)
    data = load_data(root / "data", loader="pointcloud")
    steps = [SAMPLE] if steps is None else steps
    count = EVEN if SAMPLE in steps else POINTS
    columns = {"name": "columns", "kind": "table", "columns": ["speed"]}
    export_dataset(data, {
        "format_version": 1, "task": "none", "item_steps": steps,
        "steps": [{"op": "cast", "columns": ["speed"], "to": "float"}
                  ] if speeds else [],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
        "materials": [*(
            {"name": item["name"], "kind": "array", "column": item["column"]}
            for item in data.source["paired_arrays"]
        ), *([columns] if speeds else [])]
    }, root / "dataset")
    inputs = {"points": {"shape": [2, count, 3], "dtype": "float32",
                         "source": "x"}}
    for name in given:
        inputs[name] = {"shape": [2, count, WIDTHS[name]],
                        "dtype": "float32", "source": name}
    if speeds:
        inputs["speed"] = {"shape": [2, 1], "dtype": "float32",
                           "source": "columns"}
    models = {"S": {"spec": model or pointed(3, count, made)}}
    spec = formula_spec(formula, [2, count, made], inputs, models, dtype)
    trained = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", trained


def whole_answer(
    trained: torch.nn.Module, joined: np.ndarray, *more: np.ndarray
) -> np.ndarray:
    """
    1 件の点の全てを, 同じ重みの線形の層に直接渡した答えを返す関数

    Parameters
    ----------
    trained: torch.nn.Module
        shape_bundle の返した式
    joined: np.ndarray
        (点の数, 値の数) の入力
    *more: np.ndarray
        答えに足す値

    Returns
    ----------
    answer: np.ndarray
        (点の数, 1 点の値の数) の答え
    """
    weights = trained.state_dict()
    [weight] = [value for name, value in weights.items()
                if name.endswith("weight")]
    [bias] = [value for name, value in weights.items()
              if name.endswith("bias")]
    answer = joined @ weight.numpy().T + bias.numpy() + sum(more)

    return answer


@pytest.mark.parametrize("steps", [[SAMPLE], []])
def test_every_point_is_answered(tmp_path: Path, steps: list) -> None:
    """
    学習でそろえた数より点が多くても, 少なくても, 同じでも, 全ての点の答えが, 渡した
    点の順に返る. 点を選ばずに学習したものも同じ. 結果は書いて読み戻せる
    """
    bundle, trained = shape_bundle(tmp_path, steps=steps)
    counts = [EVEN, POINTS, 5, 97, 1]
    fresh = write_shapes(tmp_path / "fresh", counts, (), seed=3)
    result = infer(bundle, tmp_path / "fresh")
    rows, same = result["frame"], EVEN if steps else POINTS
    assert (f"学習の 1 件は {same} 点なので、点の数の違う 4 件は {same} 点ずつに分けて"
            "計算し、答えを、渡した点の順に並べました。") in result["sentences"]
    assert {*rows["status"]} == {"ok"} and {*rows["reason"]} == {""}
    assert [np.shape(value) for value in rows["output"]] == [
        (count, 1) for count in counts
    ]
    for value, points in zip(rows["output"], fresh):
        assert np.allclose(value, whole_answer(trained, points), atol=1e-5)

    write_result(result, tmp_path / "result")
    again = read_result(tmp_path / "result")["frame"]
    for value, place in zip(rows["output"], again["artifact"]):
        assert np.allclose(value, np.load(tmp_path / "result" / place))


def test_given_values_follow_the_points(tmp_path: Path) -> None:
    """
    点ごとの値と表の列も入力に使う式では, 値は位置と同じ点のものを渡し, 列は, その件
    のどの組にも同じ値を渡す
    """
    bundle, trained = shape_bundle(
        tmp_path, "S(cat(points, force, dim=2)) + stack(speed, dim=2)",
        model=pointed(6), given=("force",), speeds=True
    )
    fresh = write_shapes(tmp_path / "fresh", [EVEN, 50, 7], ("force",),
                         seed=3, speeds=True)
    rows = predict(bundle, tmp_path / "fresh")
    assert {*rows["status"]} == {"ok"}
    for index, (value, joined) in enumerate(zip(rows["output"], fresh)):
        expected = whole_answer(trained, joined, np.asarray(index / 4))
        assert np.allclose(value, expected, atol=1e-5)


@pytest.mark.parametrize("columns", [None, ["fx", "fy", "fz"]])
def test_lacking_values_are_told(
    tmp_path: Path, columns: Optional[list[str]]
) -> None:
    """
    入力に使う点ごとの値が無いデータでは, 何をどこに入れるかを, 学習の置き方に合わせ
    て伝える
    """
    bundle, _ = shape_bundle(
        tmp_path, "S(cat(points, force, dim=2))", model=pointed(6),
        given=("force",)
    )
    if columns is not None:
        file = bundle / "dataset/dataset.yaml"
        info = yaml.safe_load(file.read_text(encoding="utf-8"))
        [item] = [item for item in info["source"]["paired_arrays"]
                  if item["name"] == "force"]
        item["columns_inside"] = columns
        file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    write_shapes(tmp_path / "fresh", [20], (), seed=3)
    way = "点の数, 3" if columns is None else (
        "点群のファイルに、学習と同じ fx、fy、fz の列を入れてください。"
    )
    with pytest.raises(ValueError, match=f"点ごとの値「force」も使.*{way}"):
        predict(bundle, tmp_path / "fresh")


def test_kinds_are_whole_numbers(tmp_path: Path) -> None:
    """
    点ごとに種類を 1 つ選ぶ式でも, 全ての点に番号が付く
    """
    bundle, trained = shape_bundle(
        tmp_path, "stack(argmax(S(points), dim=2), dim=2)",
        model=pointed(3, made=4), dtype="int64"
    )
    [points] = write_shapes(tmp_path / "fresh", [70], (), seed=3)
    [value] = predict(bundle, tmp_path / "fresh")["output"]
    expected = whole_answer(trained, points).argmax(axis=1)
    assert np.array_equal(np.asarray(value)[:, 0], expected)


def test_three_values_are_not_places(tmp_path: Path) -> None:
    """
    点ごとに 3 つの値を求める式の答えは, 点の位置でなく, 数値の配列として返す. 点の位
    置と書いてある, 前に作った推論パッケージも読める
    """
    bundle, trained = shape_bundle(tmp_path, made=3)
    file = bundle / "inference.yaml"
    assert "form: array" in file.read_text(encoding="utf-8")
    [points] = write_shapes(tmp_path / "fresh", [50], (), seed=3)
    [value] = predict(bundle, tmp_path / "fresh")["output"]
    assert np.allclose(value, whole_answer(trained, points), atol=1e-5)

    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    info["output"] = {"form": "point_cloud", "shape": [EVEN, 3]}
    file.write_text(yaml.safe_dump(info, allow_unicode=True),
                    encoding="utf-8")
    [kept] = predict(bundle, tmp_path / "fresh")["output"]
    assert np.allclose(kept, value)


def test_each_group_is_prepared_alone(tmp_path: Path) -> None:
    """
    位置と大きさをそろえる手順は, 学習と同じように, 分けた組ごとにかける. 点の数が学習
    と同じなら, 点の並びは渡したまま
    """
    bundle, trained = shape_bundle(tmp_path, steps=[SAMPLE, CENTER])
    dataset = load_dataset(tmp_path / "dataset")
    [points] = write_shapes(tmp_path / "fresh", [EVEN], (), seed=3)
    [value] = predict(bundle, tmp_path / "fresh")["output"]
    prepared = dataset.transform_item({"points": points})
    order = [int(np.abs(whole_answer(trained, row[None]) - value).sum(axis=1)
                 .argmin()) for row in prepared]
    assert sorted(order) == [*range(EVEN)]
    assert np.allclose(whole_answer(trained, prepared),
                       np.asarray(value)[order], atol=1e-4)


@pytest.mark.parametrize("steps", [[SAMPLE], []])
def test_missing_places_are_told(tmp_path: Path, steps: list) -> None:
    """
    位置が数でない点は, 計算に入れず, 答えを空にして数を伝える. 使える点の無い件は,
    理由を付けて飛ばす
    """
    bundle, trained = shape_bundle(tmp_path, steps=steps)
    root = tmp_path / "fresh"
    fresh = write_shapes(root, [30, 30, 30], (), seed=3)
    fresh[1][[4, 9], 1] = np.nan
    fresh[2][:, 1] = np.nan
    for index, points in enumerate(fresh):
        np.savetxt(root / f"shape/{index:02}.xyz", points)
    result = infer(bundle, root)
    rows = result["frame"]
    assert [*rows["status"]][:2] == ["ok", "ok"]
    assert rows["status"][2] != "ok" and rows["reason"][2]
    value = np.asarray(rows["output"][1])
    assert np.flatnonzero(np.isnan(value[:, 0])).tolist() == [4, 9]
    kept = [row for row in range(30) if row not in (4, 9)]
    assert np.allclose(value[kept], whole_answer(trained, fresh[1][kept]),
                       atol=1e-5)
    assert rows["reason"][0] == ""
    assert "位置が数でない 2 点の答えは、空 (NaN) です。" in rows["reason"][1]
    assert ("1 件の点群には、位置が数でない点があります。その点の答えは、空 (NaN) に"
            "してあります。") in result["sentences"]

    # 空の答えのある件も, 残りの点の値は範囲に入る
    answers = np.concatenate([*rows["output"][:2]])
    [ranges] = result["summary"]["ranges"]
    assert ranges["min"] == pytest.approx(np.nanmin(answers))
    assert ranges["max"] == pytest.approx(np.nanmax(answers))
    assert not any("nan" in text for text in result["sentences"])


def test_other_orders_are_kept(tmp_path: Path) -> None:
    """
    答えが渡した点の順に並ばない式では, 点に戻せないので, 今までどおり, 学習と同じ数
    の点を選んだ答えだけを返す
    """
    bundle, _ = shape_bundle(tmp_path, model=layer((EVEN, 3), (EVEN, 1)))
    write_shapes(tmp_path / "fresh", [50, 20], (), seed=3)
    rows = predict(bundle, tmp_path / "fresh")
    assert [np.shape(value) for value in rows["output"]] == [(EVEN, 1)] * 2


def test_groups_hold_the_same_number() -> None:
    """
    足りない所には, 先頭から順に点を重ねて入れる. 同じかどうかは, 答えの大きさに対する
    差で見る
    """
    assert filled_rows(np.arange(5), 3).tolist() == [[0, 1, 2], [3, 4, 0]]
    assert filled_rows(np.arange(2), 5).tolist() == [[0, 1, 0, 1, 0]]
    assert filled_rows(np.arange(4), 2).tolist() == [[0, 1], [2, 3]]
    answer = np.linspace(-1000, 1000, 100)[:, None]
    assert is_same(answer, answer + 1) and not is_same(answer, answer[::-1])
    assert is_same(np.zeros((3, 1)), np.zeros((3, 1)))
