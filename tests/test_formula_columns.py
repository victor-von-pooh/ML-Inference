"""
表の列から値を求める式 (面積と駅からの距離から家賃を返すモデルなど) の推論
パッケージのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import export_dataset, load_data
from test_formula_points import HEAT
from test_formulas import formula_spec, save_formula

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, predict
)
from ml_inference.measure import measurable_metrics

# 学習の表の列の前処理 (無し, 値の大きさを変えるもの)
SPLIT = {"method": "random", "valid": 0.25, "seed": 0}
SCALED = [{"op": "standardize", "columns": ["area", "walk", "rent"]}]

# 面積と駅からの距離から家賃を返す式の入力
ROOM = {
    "x": {"shape": [2, 1], "dtype": "float32", "source": "area"},
    "t": {"shape": [2, 1], "dtype": "float32", "source": "walk"},
}

# 新しい部屋 (家賃はまだ分からない)
FRESH = pd.DataFrame({"name": [*"abc"], "walk": [3.0, 8.0, 12.0],
                      "area": [20.0, 35.5, 60.0]})


def room_dataset(
    root: Path, steps: Optional[list] = None, **more: Any
) -> Path:
    """
    部屋の表のデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    steps: Optional[list] = None
        前処理の手順 (省くと無し)
    **more: Any
        レシピに足す項目

    Returns
    ----------
    dataset: Path
        データセット
    """
    rng = np.random.default_rng(0)
    area, walk = rng.uniform(15, 80, 40), rng.uniform(1, 20, 40)
    frame = pd.DataFrame({
        "area": area, "walk": walk, "kind": rng.choice(["新築", "中古"], 40),
        "rent": 2.0 + 0.2 * area - 0.1 * walk,
    })
    frame.to_csv(root / "rooms.csv", index=False)
    recipe = {"format_version": 1, "split": SPLIT,
              "steps": [{"op": "drop_columns", "columns": ["kind"]},
                        *(steps or [])], **more}
    export_dataset(load_data(root / "rooms.csv"), recipe, root / "dataset")

    return root / "dataset"


def room_bundle(
    root: Path, formula: str = "u(x, t)", steps: Optional[list] = None,
    inputs: Optional[dict] = None, **more: Any
) -> tuple[Path, torch.nn.Module]:
    """
    部屋の表の式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    formula: str = "u(x, t)"
        式
    steps: Optional[list] = None
        前処理の手順
    inputs: Optional[dict] = None
        入力 (省くと面積と距離)
    **more: Any
        レシピに足す項目

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    dataset = room_dataset(root, steps, **more)
    spec = formula_spec(formula, [2, 1], inputs or ROOM, HEAT)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, dataset, root / "w.pt")

    return root / "bundle", model


def direct(
    model: torch.nn.Module, area: Any, walk: Any
) -> np.ndarray:
    """
    モデルを直接計算した値を返す関数

    Parameters
    ----------
    model: torch.nn.Module
        モデル
    area: Any
        面積の並び
    walk: Any
        距離の並び

    Returns
    ----------
    values: np.ndarray
        行ごとの値
    """
    values = model(*[
        torch.tensor(np.asarray(column, dtype=np.float32)[:, None])
        for column in (area, walk)
    ]).detach().numpy()[:, 0]

    return values


def test_columns(tmp_path: Path) -> None:
    """
    知りたい家賃の列が無い新しい表でも, 式が使う列だけで計算し, 答えが列に
    足されることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = room_bundle(tmp_path)
    rows = predict(bundle, FRESH)
    assert set(rows["status"]) == {"ok"}, list(rows["reason"])
    expected = direct(model, FRESH["area"], FRESH["walk"])
    assert np.ptp(expected) > 0
    assert np.allclose(rows["求めた値"], expected, atol=1e-5)
    assert [*rows.columns[:3]] == ["name", "walk", "area"]

    # ファイルでも同じ. 正解と比べず, 測る指標も無い
    FRESH.to_csv(tmp_path / "fresh.csv", index=False)
    result = infer(bundle, tmp_path / "fresh.csv")
    assert np.allclose(result["frame"]["求めた値"], expected, atol=1e-5)
    assert result["sentences"] == [
        "3 件のうち 3 件を推論。", "求めた値は「求めた値」で、式は「u(x, t)」です。"
    ]
    with pytest.raises(ValueError, match="まだ評価で測れません"):
        measurable_metrics(load_bundle(bundle))


def test_used_columns_required(tmp_path: Path) -> None:
    """
    式が使う列が無い表は止め, 空の行と数でない行だけを計算しないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = room_bundle(tmp_path)
    with pytest.raises(ValueError) as caught:
        predict(bundle, FRESH.drop(columns="walk"))
    assert "渡した表に、式で使う列 walk がありません" in str(caught.value)

    table = pd.DataFrame({"area": [20.0, None, 30.0], "walk": [3, 4, "遠い"],
                          "rent": [None, None, None]})
    rows = predict(bundle, table)
    assert [*rows["status"]] == ["ok", "skipped", "skipped"]
    assert "area" in rows["reason"][1]
    assert "「遠い」は、計算に使える数ではありません" in rows["reason"][2]
    assert rows["求めた値"][0] == pytest.approx(
        direct(model, [20.0], [3.0])[0], abs=1e-5
    )


def test_scaled_columns(tmp_path: Path) -> None:
    """
    学習と同じ前処理をかけてから計算し, 答えの大きさの注意を伝えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = room_bundle(tmp_path, steps=SCALED)
    frame = pd.read_csv(tmp_path / "rooms.csv")
    result = infer(bundle, FRESH)
    known = load_bundle(bundle).dataset.recipe["steps"][-1]["state"]["values"]
    area, walk = [
        (FRESH[name] - known[name][0]) / known[name][1]
        for name in ("area", "walk")
    ]
    assert np.allclose(result["frame"]["求めた値"], direct(model, area, walk),
                       atol=1e-5)
    assert "列 area、walk、rent の値は、前処理 (標準化) で変えてから" in (
        result["sentences"][-1]
    )

    # 使わない列があってもなくても同じ答え
    again = predict(bundle, FRESH.assign(rent=frame["rent"].head(3)))
    assert np.allclose(again["求めた値"], result["frame"]["求めた値"])


def test_made_columns(tmp_path: Path) -> None:
    """
    前処理が作った列を使う式は, 元の列が無い表を黙って計算しないことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    inputs = {**ROOM, "t": {**ROOM["t"], "source": "near"}}
    bundle, model = room_bundle(tmp_path, inputs=inputs, steps=[
        {"op": "condition", "column": "walk", "compare": "<", "value": 5,
         "name": "near"},
    ])
    rows = predict(bundle, FRESH)
    assert np.allclose(rows["求めた値"], direct(model, FRESH["area"], [1, 0, 0]),
                       atol=1e-5)
    with pytest.raises(ValueError) as caught:
        predict(bundle, FRESH.drop(columns="walk"))
    assert "式で使う列 walk がありません" in str(caught.value)


def test_past_columns(tmp_path: Path) -> None:
    """
    過去の値の列を使う式は, 前の行の値で計算し, 前の行が無い行は理由を付けて
    計算しないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    inputs = {**ROOM, "t": {**ROOM["t"], "source": "walk_lag1"}}
    bundle, model = room_bundle(tmp_path, inputs=inputs, steps=[
        {"op": "lag", "columns": ["walk"], "lags": [1]},
        {"op": "drop_missing"},
    ])
    rows = predict(bundle, FRESH.assign(rent=1.0))
    assert [*rows["status"]] == ["skipped", "ok", "ok"]
    assert "1 行も一緒に渡してください" in rows["reason"][0]
    assert np.allclose(
        rows["求めた値"][1:], direct(model, FRESH["area"][1:], [3.0, 8.0]),
        atol=1e-5
    )


def test_filter_not_checked(tmp_path: Path) -> None:
    """
    学習で行を絞った列が新しい表に無いときは, 計算し, 確かめていないことを
    伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = room_bundle(tmp_path, steps=[
        {"op": "filter_rows", "column": "rent", "compare": ">", "value": 6},
        {"op": "drop_missing", "columns": ["area", "walk", "rent"]},
    ])
    result = infer(bundle, FRESH)
    assert set(result["frame"]["status"]) == {"ok"}
    assert "学習では列 rent で行を絞りましたが" in result["sentences"][-1]

    # 列があれば, 条件に合わない行と空の行を, 理由を付けて除く
    result = infer(bundle, FRESH.assign(rent=[None, 9.0, 12.0]))
    assert "条件に合わない行" in result["frame"]["reason"][0]
    result = infer(bundle, FRESH.assign(rent=[1.0, 9.0, 12.0]))
    assert [*result["frame"]["status"]] == ["skipped", "ok", "ok"]
    assert "確かめていません" not in "".join(result["sentences"])


def test_columns_refused(tmp_path: Path) -> None:
    """
    正解の列を使う式と, データセットに無い列を使う式を断ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="正解の列 \\(rent\\) も使って"):
        room_bundle(tmp_path, target="rent", task="regression", inputs={
            **ROOM, "t": {**ROOM["t"], "source": "rent"}
        })
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="入力 t \\(floor\\) の列が"):
        room_bundle(other, inputs={
            **ROOM, "t": {**ROOM["t"], "source": "floor"}
        })


def test_target_not_needed(tmp_path: Path) -> None:
    """
    家賃を正解に選んだデータセットでも, 家賃の列が無いか空の新しい表で計算でき
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = room_bundle(tmp_path, target="rent", task="regression",
                                steps=[{"op": "drop_missing"}])
    for fresh in (FRESH, FRESH.assign(rent=np.nan)):
        assert np.allclose(
            predict(bundle, fresh)["求めた値"],
            direct(model, FRESH["area"], FRESH["walk"]), atol=1e-5
        )
    assert describe_bundle(bundle)["formula"]["formula"] == "u(x, t)"
    assert "points" not in describe_bundle(bundle)["formula"]
