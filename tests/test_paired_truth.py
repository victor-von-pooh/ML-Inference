"""
学習で, 件と組にした配列 (点群の点ごとの圧力や, 写真ごとの深さの地図など) とそのまま比
べた値を, 推論で渡したデータの同じ配列と比べ, 誤差を出すことを確認するテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import yaml
from ml_eda import load_data
from test_formula_partners import partner_bundle, write_side
from test_formulas import layer
from test_point_answers import (
    CENTER, EVEN, POINTS, SAMPLE, WIDTHS, shape_bundle, write_shapes
)

from ml_inference import describe_bundle, infer, predict, truth_metric
from ml_inference.result import TRUTH_KEY


def tell(bundle: Path, source: str, **more: Any) -> Path:
    """
    学習で比べた配列の記録を, 推論パッケージの中の式の定義に足す関数

    Parameters
    ----------
    bundle: Path
        推論パッケージ
    source: str
        配列の, データの中の名前
    **more: Any
        定義の ui に足す, ほかの記録

    Returns
    ----------
    bundle: Path
        同じ推論パッケージ
    """
    path = bundle / "model_spec.yaml"
    spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec["ui"] = {"paired_truth": {
        "data": "値", "compared": "差", "source": source
    }, **more}
    path.write_text(yaml.safe_dump(spec, allow_unicode=True), "utf-8")

    return bundle


def gaps_of(rows: Any, truths: list[np.ndarray]) -> list[np.ndarray]:
    """
    件ごとの, 答えと正解の差を返す関数

    Parameters
    ----------
    rows: Any
        予測の表
    truths: list[np.ndarray]
        件ごとの正解

    Returns
    ----------
    gaps: list[np.ndarray]
        件ごとの差
    """
    gaps = [np.asarray(value) - truth
            for value, truth in zip(rows["output"], truths)]

    return gaps


def root_mean(gap: np.ndarray) -> float:
    """
    差の 2 乗の平均の平方根を返す関数

    Parameters
    ----------
    gap: np.ndarray
        差

    Returns
    ----------
    value: float
        平方根
    """
    value = float(np.sqrt((gap ** 2).mean()))

    return value


@pytest.mark.parametrize("name", WIDTHS)
@pytest.mark.parametrize("steps", [[SAMPLE], [], [SAMPLE, CENTER]],
                         ids=["sampled", "whole", "centered"])
def test_every_point_is_compared(
    tmp_path: Path, name: str, steps: list
) -> None:
    """
    点の数が学習と違っても, 渡した全ての点の値と, 点の順に比べる. 1 点に 3 つの値な
    ら, 値ごとの誤差も出す
    """
    width = WIDTHS[name]
    bundle, _ = shape_bundle(tmp_path, steps=steps, made=width)
    tell(bundle, name)
    counts = [EVEN, POINTS, 5, 97]
    fresh = write_shapes(tmp_path / "fresh", counts, (name,), seed=3)
    result = infer(bundle, tmp_path / "fresh")
    gaps = gaps_of(result["frame"], [joined[:, 3:] for joined in fresh])
    each = [root_mean(gap) for gap in gaps]
    metric = result[TRUTH_KEY]
    assert metric["reason"] is None and metric["note"] is None
    assert (metric["metric"], metric["column"]) == ("rmse", name)
    assert (metric["rows"], metric["missing"]) == (4, 0)
    assert metric["value"] == pytest.approx(
        np.sqrt(np.square(each).mean()), rel=1e-4
    )
    assert result["frame"]["rmse"].tolist() == pytest.approx(each, rel=1e-4)
    if width == 1:
        assert metric["channels"] is None
    else:
        assert [item["name"] for item in metric["channels"]] == [
            "値 1", "値 2", "値 3"
        ]
        assert result["frame"]["rmse:値 2"].tolist() == pytest.approx(
            [root_mean(gap[:, 1]) for gap in gaps], rel=1e-4
        )
    told = describe_bundle(bundle)["formula"]
    assert told["paired_truth"] == {
        "data": "値", "compared": "差", "source": name, "column": name
    }
    assert "truth" not in told


def test_points_without_answers_are_left_out(tmp_path: Path) -> None:
    """
    位置が数でない点には答えが無いので, 残りの点だけを比べる
    """
    bundle, _ = shape_bundle(tmp_path)
    tell(bundle, "pressure")
    root = tmp_path / "fresh"
    [joined] = write_shapes(root, [30], ("pressure",), seed=3)
    points = joined[:, :3].copy()
    points[[4, 9], 1] = np.nan
    np.savetxt(root / "shape/00.xyz", points)
    result = infer(bundle, root)
    [gap] = gaps_of(result["frame"], [joined[:, 3:]])
    assert np.isnan(gap).sum() == 2
    assert result[TRUTH_KEY]["value"] == pytest.approx(
        root_mean(gap[np.isfinite(gap)]), rel=1e-4
    )


def test_data_without_truths_is_told(tmp_path: Path) -> None:
    """
    正解の値の無いデータでは, 答えだけを出し, 比べない理由と置き方を伝える. 値の無い
    件と, 学習に使った件は数えて外す
    """
    bundle, _ = shape_bundle(tmp_path)
    tell(bundle, "pressure")
    write_shapes(tmp_path / "fresh", [20, 30], (), seed=3)
    result = infer(bundle, tmp_path / "fresh")
    assert [*result["frame"]["status"]] == ["ok"] * 2
    assert "rmse" not in result["frame"]
    assert result[TRUTH_KEY]["value"] is None
    assert "正解の値「pressure」が無いので" in result[TRUTH_KEY]["reason"]

    write_shapes(tmp_path / "part", [20, 30, 25], ("pressure",), seed=3)
    (tmp_path / "part/pressure/01.npy").unlink()
    result = infer(bundle, tmp_path / "part")
    metric = result[TRUTH_KEY]
    assert (metric["rows"], metric["missing"]) == (2, 1)
    assert np.isnan(result["frame"]["rmse"]).tolist() == [False, True, False]
    assert infer(bundle, tmp_path / "data")[TRUTH_KEY]["learned"] > 0


def test_sampled_answers_follow_the_sample(tmp_path: Path) -> None:
    """
    渡した点の順に並ばない式では, 学習と同じ手順が選んだ点の値と比べる. 点の数が学習
    と同じでも, 選ぶときに並びが変わる
    """
    bundle, _ = shape_bundle(tmp_path, model=layer((EVEN, 3), (EVEN, 1)))
    tell(bundle, "pressure")
    fresh = write_shapes(tmp_path / "fresh", [EVEN, 50], ("pressure",),
                         seed=3)
    result = infer(bundle, tmp_path / "fresh")
    picked = [np.random.default_rng(0).choice(len(joined), EVEN, False)
              for joined in fresh]
    gaps = gaps_of(result["frame"], [
        joined[rows, 3:] for joined, rows in zip(fresh, picked)
    ])
    assert result["frame"]["rmse"].tolist() == pytest.approx(
        [root_mean(gap) for gap in gaps], rel=1e-4
    )


@pytest.mark.parametrize("told", [
    None, {"source": "force"}, {"source": "speed"}, {"source": None}
], ids=["none", "width", "absent", "broken"])
def test_other_values_are_not_compared(
    tmp_path: Path, told: Optional[dict]
) -> None:
    """
    学習でそのまま比べた記録が無い値と, 記録の配列と形の違う値は比べない
    """
    bundle, _ = shape_bundle(tmp_path)
    if told is not None:
        tell(bundle, told["source"])
    write_shapes(tmp_path / "fresh", [20], seed=3)
    result = infer(bundle, tmp_path / "fresh")
    assert TRUTH_KEY not in result
    assert "paired_truth" not in result["formula"]
    with pytest.raises(ValueError, match="記録が無いので、正解と比べられ"):
        truth_metric(bundle, result["frame"], tmp_path / "fresh")


def test_changed_values_are_not_compared(tmp_path: Path) -> None:
    """
    配列の値を変える手順をかけて学習していれば, 渡した値とは比べない
    """
    bundle, _ = shape_bundle(tmp_path)
    tell(bundle, "pressure")
    [recipe] = bundle.rglob("recipe.yaml")
    held = yaml.safe_load(recipe.read_text("utf-8"))
    [item] = [item for item in held["materials"]
              if item["name"] == "pressure"]
    item["item_steps"] = [{"op": "standardize_array",
                           "state": {"center": [0.0], "scale": [2.0]}}]
    recipe.write_text(yaml.safe_dump(held, allow_unicode=True), "utf-8")
    write_shapes(tmp_path / "fresh", [20], ("pressure",), seed=3)
    assert TRUTH_KEY not in infer(bundle, tmp_path / "fresh")


def test_wrong_truths_are_told(tmp_path: Path) -> None:
    """
    数の合わない値と, 推論の後に変わったデータでは, 答えを残して, 比べない理由を伝え
    る. 場所の無いデータを渡したときも同じ
    """
    bundle, _ = shape_bundle(tmp_path)
    tell(bundle, "pressure")
    root = tmp_path / "fresh"
    write_shapes(root, [20, 30], ("pressure",), seed=3)
    rows = predict(bundle, root)
    assert truth_metric(bundle, rows, root)["value"] is not None
    reasons = [truth_metric(bundle, rows, source)["reason"]
               for source in (None, rows)]
    assert "推論に渡したデータが要るので" in reasons[0]
    assert "正解の値も入れたフォルダではないデータ" in reasons[1]
    np.save(root / "pressure/01.npy", np.full((30, 1), np.nan, "float32"))
    assert "01.npy を読めないので" in truth_metric(bundle, rows, root)["reason"]
    np.save(root / "pressure/01.npy", np.zeros((7, 1), "float32"))
    assert "01.npy を読めないので" in truth_metric(bundle, rows, root)["reason"]
    (root / "shape/00.xyz").unlink()
    assert "推論したときと違うので" in truth_metric(bundle, rows, root)["reason"]


def test_maps_beside_photos_are_compared(tmp_path: Path) -> None:
    """
    写真と組にした数値の配列 (深さの地図など) を求める値も, 同じ形の配列と比べる
    """
    for side, what in (("view", "photo"), ("depth", "grid")):
        write_side(tmp_path / "data", side, what=what)
        write_side(tmp_path / "fresh", side, what=what, count=3, seed=5)
    data = load_data(tmp_path / "data", loader="image_folder")
    bundle, _ = partner_bundle(tmp_path, data, names=("main",), made=(8, 8),
                               formula="E(main)")
    tell(bundle, "depth")
    result = infer(bundle, tmp_path / "fresh")
    truths = [np.load(path)
              for path in sorted((tmp_path / "fresh/depth").iterdir())]
    gaps = gaps_of(result["frame"], truths)
    assert result["frame"]["rmse"].tolist() == pytest.approx(
        [root_mean(gap) for gap in gaps], rel=1e-4
    )
