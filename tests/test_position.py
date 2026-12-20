from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model

from ml_inference import (
    FORM_NAMES, describe_bundle, infer, load_bundle, make_bundle, predict,
    read_result, write_result
)
from ml_inference.bundle import COLUMN_FORMS, FORMS
from ml_inference.names import NAME_ONLY_FORMS


def position_dataset(
    tmp_path: Path, targets: list[str], task: str = "regression"
) -> Path:
    """
    1 つの列 x から, 置く場所の座標の列 (px = x, py = 2x + 1) を正解に
    するデータセットを書き出す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    targets: list[str]
        正解の列 (px, py のどちらか, または両方)
    task: str = "regression"
        データセットのタスク

    Returns
    ----------
    dataset: Path
        データセットの場所
    """
    # 正解の列が座標の成分のデータセット (分類は x を 2 つに分けた列)
    x = np.linspace(0.0, 10.0, 50)
    columns = {"px": x, "py": 2 * x + 1}
    frame = pd.DataFrame(
        {"x": x, **{name: columns[name] for name in targets}}
        if task == "regression"
        else {"x": x, "side": np.where(x < 5.0, "left", "right")}
    )
    source = tmp_path / "p.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "task": task,
        "steps": [], "split": {"method": "random", "valid": 0.2, "seed": 0},
        **({"targets": targets} if len(targets) > 1
           else {"target": targets[0]}),
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")

    return tmp_path / "ds"


def position_bundle(
    tmp_path: Path, targets: list[str], bias: float = 0.0
) -> Path:
    """
    座標の正解をそのまま当てる重みで, 出力の形が座標の推論パッケージを作る
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    targets: list[str]
        正解の列
    bias: float = 0.0
        最後の成分の切片に足す値 (数でない値で予測しない行を作る)

    Returns
    ----------
    bundle: Path
        推論パッケージの場所
    """
    # 標準化した正解を当てる重み (学習用の平均と標準偏差で)
    dataset = position_dataset(tmp_path, targets)
    _, y = load_dataset(dataset).tensors("train")
    y = y.float().reshape(len(y), -1)
    center, scale = y.mean(dim=0), y.std(dim=0)
    slopes = {"px": (1.0, 0.0), "py": (2.0, 1.0)}
    slope = torch.tensor([slopes[name][0] for name in targets])
    intercept = torch.tensor([slopes[name][1] for name in targets])
    intercept[-1] += bias
    spec = linear_spec(1, len(targets))
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.copy_(
            (slope / scale).reshape(len(targets), 1)
        )
        model.nodes["head"].bias.copy_((intercept - center) / scale)
    torch.save(model.state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt",
                target_scale="train", form="position")

    return tmp_path / "bundle"


def test_position_form_names() -> None:
    """
    座標が読める出力の形になり, 名前だけの形から外れたことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert "position" in FORMS and "position" in COLUMN_FORMS
    assert "position" not in NAME_ONLY_FORMS
    assert FORM_NAMES["position"] == "座標"


def test_position_bundle(tmp_path: Path) -> None:
    """
    座標の列が 2 つの推論パッケージを作って読み, 成分ごとの予測を元の単位で
    返し, 書き出した結果も読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 出力の形と正解の列, 記録との比べ
    path = position_bundle(tmp_path, ["px", "py"])
    bundle = load_bundle(path)
    assert bundle.form == "position" and bundle.column_output
    assert bundle.targets == ["px", "py"]
    assert bundle.info["check"]["value"] == pytest.approx(0.0, abs=1e-4)
    described = describe_bundle(path)
    assert described["output"]["form"] == "position"
    assert described["targets"] == ["px", "py"]

    # 1 件は成分の組 (prediction は最初の成分)
    frame = pd.DataFrame({"x": [1.0, 4.0]})
    result = predict(path, frame)
    assert np.allclose(result["prediction:px"], [1.0, 4.0], atol=1e-4)
    assert np.allclose(result["prediction:py"], [3.0, 9.0], atol=1e-4)
    assert np.allclose(result["prediction"], result["prediction:px"])
    assert list(result["status"]) == ["ok", "ok"]

    # 結論の文と, 書き出した結果
    concluded = infer(path, frame)
    assert concluded["sentences"][0] == "2 件のうち 2 件を予測。"
    written = write_result(concluded, tmp_path / "result")
    read = read_result(written)
    assert np.allclose(
        read["frame"]["prediction:py"], [3.0, 9.0], atol=1e-4
    )

    # 予測する行が無くても, 成分の数の列で返す
    empty = predict(path, frame.iloc[:0])
    assert len(empty) == 0
    assert {"prediction:px", "prediction:py"} <= set(empty.columns)


def test_position_one_column(tmp_path: Path) -> None:
    """
    座標の列が 1 つの推論パッケージも作れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = position_bundle(tmp_path, ["py"])
    result = predict(path, pd.DataFrame({"x": [2.0]}))
    assert np.allclose(result["prediction"], [5.0], atol=1e-4)


def test_position_partial_output_skipped(tmp_path: Path) -> None:
    """
    座標の成分が 1 つでも数でない行は, 予測しなかった行になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つ目の成分だけが数でない重み (作るときの確認で止まるので,
    # 作った後に重みを差し替える)
    path = position_bundle(tmp_path, ["px", "py"])
    bundle = load_bundle(path)
    state = torch.load(bundle.weights_path, weights_only=True)
    state["nodes.head.bias"][1] = float("nan")
    torch.save(state, bundle.weights_path)
    result = predict(path, pd.DataFrame({"x": [1.0]}))
    assert list(result["status"]) == ["skipped"]


def test_position_needs_regression(tmp_path: Path) -> None:
    """
    座標の推論パッケージは回帰のデータセットだけに作れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = position_dataset(tmp_path, ["side"], task="classification")
    spec = linear_spec(1, 2)
    torch.save(build_model(spec).state_dict(), tmp_path / "w.pt")
    with pytest.raises(ValueError, match="出力の形 position"):
        make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt",
                    form="position")
    assert not (tmp_path / "bundle").exists()
