from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model

from ml_inference import (
    backtest, decide, describe_bundle, infer, load_bundle, make_bundle,
    predict
)


def two_targets(tmp_path: Path) -> Path:
    """
    1 つの列 x から 2 つの正解の列 (a = x, b = 2x + 1) を予測する推論
    パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    bundle: Path
        推論パッケージの場所 (目的の値の標準化は学習用から求めた列ごと)
    """
    # 正解の列が 2 つのデータセット
    x = np.linspace(0.0, 10.0, 50)
    frame = pd.DataFrame({"x": x, "a": x, "b": 2 * x + 1})
    source = tmp_path / "t.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "targets": ["a", "b"], "task": "regression",
        "steps": [], "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")

    # 標準化した正解をそのまま当てる重み (学習用の平均と標準偏差で)
    from ml_eda import load_dataset
    _, y = load_dataset(tmp_path / "ds").tensors("train")
    center, scale = y.float().mean(dim=0), y.float().std(dim=0)
    spec = linear_spec(1, 2)
    model = build_model(spec)
    with torch.no_grad():
        # 正解 = 標準化を戻した値なので, 重みは (傾き / scale, (切片 - center) / scale)
        slope = torch.tensor([1.0, 2.0])
        intercept = torch.tensor([0.0, 1.0])
        model.nodes["head"].weight.copy_((slope / scale).reshape(2, 1))
        model.nodes["head"].bias.copy_((intercept - center) / scale)
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds", tmp_path / "w.pt",
                target_scale="train")

    return tmp_path / "bundle"


def test_multi_target_predict(tmp_path: Path) -> None:
    """
    正解の列が複数の推論パッケージが, 列ごとの予測を元の単位で返し,
    記録との比べに全ての列の誤差を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 列ごとの予測と, prediction は最初の列
    path = two_targets(tmp_path)
    bundle = load_bundle(path)
    assert bundle.targets == ["a", "b"]
    scale = bundle.info["model"]["target_scale"]
    assert len(scale["center"]) == 2 and len(scale["scale"]) == 2
    result = predict(path, pd.DataFrame({"x": [1.0, 4.0]}))
    assert np.allclose(result["prediction:a"], [1.0, 4.0], atol=1e-4)
    assert np.allclose(result["prediction:b"], [3.0, 9.0], atol=1e-4)
    assert np.allclose(result["prediction"], result["prediction:a"])
    assert bundle.info["check"]["value"] == pytest.approx(0.0, abs=1e-4)
    assert bundle.info["uncertainty"] is None

    # 結論は最初の列で出す
    concluded = infer(path, pd.DataFrame({"x": [1.0, 4.0]}))
    assert concluded["sentences"][0] == "2 件のうち 2 件を予測。"
    described = describe_bundle(path)
    assert described["forecastable"] is False
    assert described["targets"] == ["a", "b"]


def test_multi_target_errors(tmp_path: Path) -> None:
    """
    正解の列が複数の推論パッケージで, 意思決定などが理由付きで止まり,
    出力の形が違えば止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 意思決定とバックテスト
    path = two_targets(tmp_path)
    frame = pd.DataFrame({"x": [1.0], "a": [1.0], "b": [3.0]})
    decision = {"type": "quantity", "under_cost": 1, "over_cost": 1}
    with pytest.raises(ValueError, match="正解の列が複数"):
        infer(path, frame, decision=decision)
    with pytest.raises(ValueError, match="正解の列が複数"):
        decide(load_bundle(path), predict(path, frame), decision)
    with pytest.raises(ValueError, match="正解の列が複数"):
        backtest(path, frame, decision)
    with pytest.raises(ValueError, match="正解の列が複数"):
        make_bundle(tmp_path / "other", linear_spec(1, 2), tmp_path / "ds",
                    tmp_path / "w.pt", decision=decision)

    # 出力が正解の列の数と違う
    spec = linear_spec(1, 1)
    torch.save(build_model(spec).state_dict(), tmp_path / "one.pt")
    with pytest.raises(ValueError, match=r"\(件数, 2\)"):
        make_bundle(tmp_path / "one", spec, tmp_path / "ds",
                    tmp_path / "one.pt")
