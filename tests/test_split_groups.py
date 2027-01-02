"""
書き出したデータセットの分割で測った種類ごとの予測誤差を, 前処理の前の値を
持つ新しい表に当てられることのテスト
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model

from ml_inference import (
    decide, load_bundle, make_bundle, predict, remeasure
)

QUANTITY = {"type": "quantity", "under_cost": 9, "over_cost": 1}


def weather_bundle(tmp_path: Path, steps: list[dict[str, Any]]) -> Path:
    """
    天気の番号が大きいほど予測誤差の広い台数の推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        前処理の手順

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ (データセットは隣の ds)
    """
    rng = np.random.default_rng(0)
    count = 600
    weather = np.tile([1, 2, 3], count // 3)
    x = rng.uniform(1, 10, count)
    spread = weather * 0.15
    frame = pd.DataFrame({
        "x": x, "weather": weather,
        "sky": np.array(["晴れ", "くもり", "雨"])[weather - 1],
        "y": 10 * x * rng.uniform(1 - spread, 1 + spread)
    })
    source = tmp_path / "d.csv"
    frame.to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "y", "task": "regression",
        "steps": steps,
        "split": {"method": "random", "valid": 0.2, "test": 0.5, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "ds")
    dataset = load_dataset(tmp_path / "ds")
    width = len(dataset.features)
    spec = linear_spec(width, 1)
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.zero_()
        model.nodes["head"].weight[0, dataset.features.index("x")] = 10.0
        model.nodes["head"].bias.zero_()
    torch.save(model.state_dict(), tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, tmp_path / "ds", tmp_path / "w.pt")

    return path


@pytest.mark.parametrize(("column", "names", "steps"), [
    ("weather", ["1", "2", "3"], []),
    ("weather", ["1", "2", "3"],
     [{"op": "standardize", "columns": ["weather"]}]),
    ("weather", ["1", "2", "3"], [{"op": "minmax", "columns": ["weather"]}]),
    ("weather", ["1", "2", "3"],
     [{"op": "log", "columns": ["weather"]},
      {"op": "standardize", "columns": ["weather"]}]),
    ("sky", ["晴れ", "くもり", "雨"], []),
    ("sky", ["晴れ", "くもり", "雨"],
     [{"op": "standardize", "columns": ["sky"]}]),
])
def test_split_groups_match_new_tables(
    tmp_path: Path, column: str, names: list[str],
    steps: list[dict[str, Any]]
) -> None:
    """
    分割で種類ごとに測った予測誤差が, 元の値の名前で残り, 新しい表にも
    分割にも当たることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    column: str
        分ける列
    names: list[str]
        元の値の名前 (予測誤差の狭い順)
    steps: list[dict[str, Any]]
        分ける列にかける手順

    Returns
    ----------
    None
    """
    path = weather_bundle(tmp_path, [
        {"op": "label_encode", "columns": ["sky"]}, *steps
    ])
    split = {"dataset": str(tmp_path / "ds"), "split": "test"}
    groups = remeasure(path, split, groups=column)["uncertainty"]["groups"]
    assert set(groups["values"]) == set(names)

    # 新しい表: 予測が同じでも, 予測誤差の広い種類ほど多く置く
    bundle = load_bundle(path)
    fresh = pd.DataFrame({
        "x": [5.0] * 3, "weather": [1, 2, 3], "sky": ["晴れ", "くもり", "雨"]
    })
    made = decide(bundle, predict(bundle, fresh), QUANTITY)
    level = made["frame"]["level"].tolist()
    assert level == sorted(level) and len(set(level)) == 3
    assert any(f"{column} ごとに測ったものを当てた (3 行" in note
               for note in made["notes"])

    # 分割: 前処理の後の値でも, 全ての行に種類ごとの予測誤差が当たる
    again = predict(bundle, split)
    notes = decide(bundle, again, QUANTITY)["notes"]
    assert any(
        f"{column} ごとに測ったものを当てた ({len(again)} 行" in note
        for note in notes
    )


@pytest.mark.parametrize(("column", "step", "grouped"), [
    ("weather", {"op": "clip", "columns": ["weather"]}, False),
    ("weather", {"op": "condition", "column": "weather", "compare": ">",
                 "value": 1}, False),
    # 過去の値の列を作るだけなら, 元の列の値は変わらない
    ("weather_lag1", {"op": "lag", "columns": ["weather"], "lags": [1]},
     True),
])
def test_split_groups_need_original_values(
    tmp_path: Path, column: str, step: dict[str, Any], grouped: bool
) -> None:
    """
    前処理の前の値が分からない列では, 分割で種類ごとに測らずに断り, 元の表
    なら測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    column: str
        分ける列
    step: dict[str, Any]
        値をまとめるか, 新しい列を作る手順
    grouped: bool
        手順の後でも weather の元の値が分かるか

    Returns
    ----------
    None
    """
    path = weather_bundle(tmp_path, [
        {"op": "drop_columns", "columns": ["sky"]}, step
    ])
    split = {"dataset": str(tmp_path / "ds"), "split": "test"}
    before = load_bundle(path).info["uncertainty"]
    with pytest.raises(ValueError, match="前処理の前の表を渡して"):
        remeasure(path, split, groups=column)
    assert load_bundle(path).info["uncertainty"] == before

    # 元の表で測った種類は, 前の値の分かる分割の行にだけ当てる
    table = pd.read_csv(tmp_path / "d.csv")
    remeasure(path, table, groups="weather")
    bundle = load_bundle(path)
    again = predict(bundle, split)
    count = len(again) if grouped else 0
    notes = decide(bundle, again, QUANTITY)["notes"]
    assert any(f"weather ごとに測ったものを当てた ({count} 行" in note
               for note in notes)
