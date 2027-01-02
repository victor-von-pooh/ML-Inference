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
from ml_eda.pipeline import run_step
from ml_modelcontrol import build_model

from ml_inference import (
    decide, load_bundle, make_bundle, predict, remeasure
)
from ml_inference.target_unit import original_values
from ml_inference.written import group_key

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
    ("sky", ["晴れ", "くもり", "雨"],
     [{"op": "label_encode", "columns": ["sky"]}]),
    # 切り詰めは値の単位を変えないので, 値をそのまま名前にする
    ("weather", ["1", "2", "3"], [{"op": "clip", "columns": ["weather"]}]),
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


@pytest.mark.parametrize("numbers", [
    [0.1, 0.2, 0.3], [1e-10, 2e-10, 5e-10], [0.01, 0.05, 100000.0],
    [1000000000.25, 1000000000.5, 1000000000.75],
    [-3.0, 0.333333, np.nan],
    [1234567890123451.0, 1234567890123452.0, 1234567890123459.0],
])
@pytest.mark.parametrize("ops", [
    [], ["standardize"], ["minmax", "standardize"], ["label_encode"],
    ["standardize", "label_encode", "standardize"],
])
def test_numbers_come_back_exactly(
    numbers: list[float], ops: list[str]
) -> None:
    """
    前処理をかけた数が, 元の数とちょうど同じ名前に戻ることを確かめる関数

    Parameters
    ----------
    numbers: list[float]
        元の数
    ops: list[str]
        かける手順

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({"g": numbers * 3})
    after = frame
    steps = [{"op": op, "columns": ["g"]} for op in ops]
    for place, step in enumerate(steps, start=1):
        after = run_step(after, step, {}, place, None)
    before = original_values({"steps": steps}, after["g"], "g")
    assert before is not None
    assert [group_key(value) for value in before] == [
        group_key(value) for value in frame["g"]
    ]


@pytest.mark.parametrize("side", [-np.inf, np.inf])
def test_last_digit_of_another_computer(side: float) -> None:
    """
    対数の最後の桁が違う計算機で書き出した分割でも, 元の数の名前に戻ることを
    確かめる関数

    Parameters
    ----------
    side: float
        最後の桁をずらす向き

    Returns
    ----------
    None
    """
    numbers = np.array([1.0, 7.0, 12.0, 0.3, 2500.0])
    after = pd.Series(np.nextafter(np.log1p(numbers), side))
    steps = [{"op": "log", "columns": ["g"], "state": {"columns": ["g"]}}]
    before = original_values({"steps": steps}, after, "g")
    assert before is not None and before.tolist() == numbers.tolist()


def test_rebuilt_columns_need_the_source_table(tmp_path: Path) -> None:
    """
    前処理が値を作り直した列では, 分割で種類ごとに測らずに断り, 元の表なら
    測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = weather_bundle(tmp_path, [
        {"op": "drop_columns", "columns": ["sky"]},
        {"op": "condition", "column": "weather", "compare": ">", "value": 1}
    ])
    split = {"dataset": str(tmp_path / "ds"), "split": "test"}
    before = load_bundle(path).info["uncertainty"]
    with pytest.raises(ValueError, match="前処理の前の表を渡して"):
        remeasure(path, split, groups="weather")
    assert load_bundle(path).info["uncertainty"] == before

    # 元の表で測った種類は, 元の値の分からない分割の行には当てない
    remeasure(path, pd.read_csv(tmp_path / "d.csv"), groups="weather")
    bundle = load_bundle(path)
    notes = decide(bundle, predict(bundle, split), QUANTITY)["notes"]
    assert any("weather ごとに測ったものを当てた (0 行" in note
               for note in notes)


def test_old_records_are_read_as_before(tmp_path: Path) -> None:
    """
    前のバージョンが分割で測った, 前処理の後の値を名前に持つ記録は, 分割には
    前と同じように当たり, 新しい表では測り直すように伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = weather_bundle(tmp_path, [
        {"op": "label_encode", "columns": ["sky", "weather"]}
    ])
    split = {"dataset": str(tmp_path / "ds"), "split": "test"}
    remeasure(path, split, groups="weather")
    bundle = load_bundle(path)
    again = predict(bundle, split)
    level = decide(bundle, again, QUANTITY)["frame"]["level"]

    # 前のバージョンの記録: 名前は番号 0, 1, 2 で, 元の値という印が無い
    groups = bundle.info["uncertainty"]["groups"]
    del groups["source_values"]
    for key in ("values", "rows"):
        groups[key] = {
            str(int(name) - 1): value for name, value in groups[key].items()
        }
    made = decide(bundle, again, QUANTITY)
    assert made["frame"]["level"].equals(level)
    assert not any("前のバージョン" in note for note in made["notes"])
    fresh = pd.DataFrame({"x": [5.0], "weather": [1], "sky": ["晴れ"]})
    notes = decide(bundle, predict(bundle, fresh), QUANTITY)["notes"]
    assert any("weather ごとの予測誤差は前のバージョン" in note
               for note in notes)
