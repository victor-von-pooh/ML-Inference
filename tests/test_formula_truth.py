"""
式でつないだモデルの値を, 学習で正解の配列とそのまま比べていれば, 新しいデータの正
解とも比べ, それ以外の値は比べないことのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import yaml

from ml_inference import describe_bundle, infer, make_bundle, truth_metric
from ml_inference.result import TRUTH_KEY
from test_array_output import field_dataset, make_fields, save_fields
from test_formulas import formula_spec, layer, save_formula

# 1 件の空間の形と, ML-Found が定義に残す記録
SPACE = (6, 5)
TOLD = {"truth": {"data": "target", "compared": "差"}}


def answers_of(fields: np.ndarray) -> np.ndarray:
    """
    入力の配列から, 正解の配列を作る関数

    Parameters
    ----------
    fields: np.ndarray
        入力の配列

    Returns
    ----------
    answers: np.ndarray
        入力の 3 倍に 1 を足した配列
    """
    answers = 3 * fields + 1

    return answers


def field_bundle(
    root: Path, axis: Optional[int] = 0, formula: str = "G(field)",
    shape: Optional[tuple] = None, waves: bool = False, **more: Any
) -> Path:
    """
    場から場を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (learned.npz に学習の件を書く)
    axis: Optional[int] = 0
        元の配列でのチャンネルの軸 (無ければ None)
    formula: str = "G(field)"
        値の式
    shape: Optional[tuple] = None
        値の 1 件の形 (省くと正解と同じ)
    waves: bool = False
        正解を複素数にするか
    **more: Any
        式の定義に足す項目

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    count = 1 if axis is None else 2
    fields = make_fields(8, 0, SPACE, count)
    answers = answers_of(fields) * (1 + 2j if waves else 1)
    save_fields(root / "learned.npz", fields, answers, axis)
    # 前処理で値を変えない (学習に使った件を, 丸めの違い無しで見分けるため)
    dataset = field_dataset(root, fields, answers, axis, {
        "center": [0.0] * count, "scale": [1.0] * count
    })
    whole = (count, *SPACE)
    spec = formula_spec(
        formula, [2, *(shape or whole)],
        {"field": {"shape": [2, *whole], "dtype": "float32", "source": "x"}},
        {"G": {"spec": layer(whole, whole), "inputs": ["field"]}},
        "complex64" if waves else "float32", **more
    )
    save_formula(root, spec)
    make_bundle(root / "bundle", spec, dataset, root / "w.pt")

    return root / "bundle"


@pytest.mark.parametrize(("axis", "waves"), [
    (None, False), (0, False), (-1, False), (0, True)
])
def test_told_value_is_compared(
    tmp_path: Path, axis: Optional[int], waves: bool
) -> None:
    """
    学習で正解と比べた値は, 元の単位の誤差を, 渡した件の全体と 1 件ごとに求める
    """
    formula = "complex(G(field), 2 * G(field))" if waves else "G(field)"
    bundle = field_bundle(tmp_path, axis, formula, waves=waves, ui=TOLD)
    fresh = make_fields(4, 5, SPACE, 1 if axis is None else 2)
    answers = answers_of(fresh) * (1 + 2j if waves else 1)
    path = save_fields(tmp_path / "fresh.npz", fresh, answers, axis)
    result = infer(bundle, path)
    values = np.stack(list(result["frame"]["output"]))
    gaps = np.abs(values - np.load(path)["y"]) ** 2
    each = np.sqrt(gaps.reshape(4, -1).mean(axis=1))
    metric = result[TRUTH_KEY]
    assert metric["metric"] == "rmse" and metric["reason"] is None
    assert metric["rows"] == 4 and metric["column"] == "target"
    assert metric["value"] == pytest.approx(np.sqrt(gaps.mean()), rel=1e-5)
    assert result["frame"]["rmse"].tolist() == pytest.approx(each, rel=1e-5)
    assert describe_bundle(bundle)["formula"]["truth"] == TOLD["truth"]


def test_learned_items_are_left_out(tmp_path: Path) -> None:
    """
    「予測する」と同じく, 学習に使った件は誤差に入れない. 正解の無いデータでは, 比
    べない理由を伝える
    """
    bundle = field_bundle(tmp_path, ui=TOLD)
    fields = np.concatenate([
        make_fields(8, 0, SPACE, 2), make_fields(2, 5, SPACE, 2)
    ])
    mixed = save_fields(tmp_path / "mixed.npz", fields, answers_of(fields))
    metric = infer(bundle, mixed)[TRUTH_KEY]
    assert (metric["learned"], metric["rows"]) == (8, 2)
    fresh = save_fields(tmp_path / "fresh.npz", make_fields(3, 5, SPACE, 2))
    result = infer(bundle, fresh)
    assert result["frame"]["status"].tolist() == ["ok"] * 3
    metric = result[TRUTH_KEY]
    assert metric["value"] is None and "正解の配列" in metric["reason"]


@pytest.mark.parametrize("more", [
    {}, {"ui": {"formula": "G(field)"}}, {"ui": {"truth": "target"}},
    {"ui": TOLD, "formula": "mean(G(field), dim=1)", "shape": SPACE}
], ids=["none", "other", "broken", "shape"])
def test_other_values_are_not_compared(tmp_path: Path, more: dict) -> None:
    """
    学習で正解とそのまま比べた記録が無い値と, 正解と形の違う値は比べない
    """
    bundle = field_bundle(tmp_path, **more)
    fresh = make_fields(4, 5, SPACE, 2)
    path = save_fields(tmp_path / "fresh.npz", fresh, answers_of(fresh))
    result = infer(bundle, path)
    assert TRUTH_KEY not in result and "rmse" not in result["frame"]
    assert "truth" not in result["formula"]
    with pytest.raises(ValueError, match="記録が無いので、正解と比べられ"):
        truth_metric(bundle, result["frame"], path)


def test_changed_answers_are_not_compared(tmp_path: Path) -> None:
    """
    正解の値を変えて学習していれば, 元の単位の正解とは比べない
    """
    bundle = field_bundle(tmp_path, ui=TOLD)
    [recipe] = bundle.rglob("recipe.yaml")
    held = yaml.safe_load(recipe.read_text("utf-8"))
    held["target_steps"].append({"op": "standardize_target"})
    recipe.write_text(yaml.safe_dump(held, allow_unicode=True), "utf-8")
    fresh = make_fields(4, 5, SPACE, 2)
    path = save_fields(tmp_path / "fresh.npz", fresh, answers_of(fresh))
    assert TRUTH_KEY not in infer(bundle, path)
