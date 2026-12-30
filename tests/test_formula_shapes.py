"""
1 件の答えから立体や図面のファイルを作るときの書き方を, 推論パッケージの説明と結果に
残すことのテスト
"""
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml

from ml_inference import describe_bundle, infer, write_result
from ml_inference.formulas import shape_hint
from test_formula_points import TABLE, heat_bundle
from test_formulas import formula_spec, layer

# 立体と平面の形の書き方
SOLID = {"form": "surface", "relation": ">=", "cell": [1, 1, 2.5]}
PLATE = {"form": "outline", "relation": "<=", "cell": [2, 2]}

# 座標の範囲全体の図から取り出す, 平面の形の書き方
AXES = [{"name": "幅", "low": 0, "high": 5},
        {"name": "y", "low": -1, "high": 1}]
RANGED = {"form": "outline", "relation": ">=", "axes": AXES}


@pytest.mark.parametrize("shape, hint, kept", [
    ([4, 5, 6], SOLID, True), ([1, 4, 5, 6], SOLID, True),
    ([4, 5], PLATE, True), ([1, 4, 5], {**PLATE, "more": 1}, True),
    ([1, 4, 5], RANGED, True),
    # 答えの形と合わない書き方
    ([4, 5], SOLID, False), ([2, 4, 5], PLATE, False), ([1], PLATE, False),
    ([4, 5, 6], RANGED, False), ([4], {**RANGED, "axes": AXES[:1]}, False),
    # 読めない書き方
    ([4, 5], {**PLATE, "form": "line"}, False),
    ([4, 5], {**PLATE, "form": ["outline"]}, False),
    ([4, 5], {**PLATE, "relation": "!="}, False),
    ([4, 5], {**PLATE, "cell": [2]}, False),
    ([4, 5], {**PLATE, "cell": [2, 0]}, False),
    ([4, 5], {**PLATE, "cell": 2}, False),
    ([4, 5], {**PLATE, "cell": [2, float("nan")]}, False),
    ([4, 5], {**RANGED, "axes": [2, 2]}, False),
    ([4, 5], {**RANGED, "axes": [AXES[0], {**AXES[1], "low": 1}]}, False),
    ([4, 5], {**RANGED, "axes": [AXES[0], {"low": 0, "high": 1}]}, False),
    ([4, 5], {**RANGED, "axes": [AXES[0], {**AXES[1], "high": None}]}, False),
    ([4, 5], "outline", False), ([4, 5], None, False)
])
def test_shape_is_read(shape: list[int], hint: Any, kept: bool) -> None:
    """
    答えの形に合う書き方だけを読むことを確かめる関数

    Parameters
    ----------
    shape: list[int]
        1 件の答えの形
    hint: Any
        定義に残った書き方
    kept: bool
        読めるか

    Returns
    ----------
    None
    """
    spec = formula_spec("u(x)", [2, *shape], ui={"shape": hint})
    assert shape_hint(spec) == (
        {name: hint[name] for name in ("form", "relation", "cell", "axes")
         if name in hint} if kept else None
    )


@pytest.mark.parametrize("ui", [{"shape": PLATE}, {"shape": RANGED}, None])
def test_shape_is_left_in_the_result(
    tmp_path: Path, ui: Optional[dict]
) -> None:
    """
    書き方が, 推論パッケージの説明と保存した結果の両方に残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    ui: Optional[dict]
        定義の, 画面のための項目

    Returns
    ----------
    None
    """
    models = {"g": {"spec": layer((1,), (4, 5)), "inputs": ["t"]}}
    places = {"t": {"shape": [2, 1], "dtype": "float32", "low": 0.0,
                    "high": 2.0}}
    bundle, _ = heat_bundle(tmp_path, "0.5 - g(t)", [2, 4, 5], places, models,
                            **({"ui": ui} if ui else {}))
    expected = (ui or {}).get("shape")
    assert describe_bundle(bundle)["formula"].get("shape") == expected
    write_result(infer(bundle, TABLE[["t"]]), tmp_path / "result")
    left = yaml.safe_load(
        (tmp_path / "result/result.yaml").read_text("utf-8")
    )
    assert left["formula"].get("shape") == expected
