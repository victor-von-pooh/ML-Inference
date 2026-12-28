"""
続けて記録した表 (台車の動きの記録など) から学習した式を, 新しい行で計算する
テスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import export_dataset, load_data
from test_formula_columns import direct
from test_formula_points import HEAT
from test_formulas import formula_spec, save_formula

from ml_inference import infer, make_bundle, predict

# 今の位置と速さから力を決める式の入力
NOW = {
    "x": {"shape": [2, 1], "dtype": "float32", "source": "位置"},
    "t": {"shape": [2, 1], "dtype": "float32", "source": "速さ"},
}


def drive_bundle(
    root: Path, offsets: list, sources: Optional[dict] = None,
    split: str = "回"
) -> tuple[Path, torch.nn.Module]:
    """
    台車の動きの記録から学習した式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    offsets: list
        位置と速さを並べる, 前後の行のずれ
    sources: Optional[dict] = None
        入力の名前から, 使う列 (省くと今の位置と速さ)
    split: str = "回"
        行のつながりを見分ける列 (回か時刻)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    numbers = np.random.default_rng(0)
    pd.DataFrame([
        (f"run_{run}", step * 0.1, *numbers.uniform(-1, 1, 3))
        for run in range(4) for step in range(10)
    ], columns=["回", "時刻", "位置", "速さ", "力"]).to_csv(
        root / "drives.csv", index=False
    )
    made = [f"{name}_{'next' if offset > 0 else 'prev'}{abs(offset)}"
            for name in ("位置", "速さ") for offset in offsets]
    keys = {"by": ["回"]} if split == "回" else {"time": "時刻",
                                                 "run": "番号"}
    recipe = {
        "format_version": 1, "steps": [
            {"op": "neighbor_rows", "columns": ["位置", "速さ"],
             "offsets": offsets, **keys},
            {"op": "drop_missing", "columns": made},
            {"op": "drop_columns", "columns": ["回", "時刻"]},
        ],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "drives.csv"), recipe, root / "dataset")
    spec = formula_spec("u(x, t)", [2, 1], {
        name: {**item, "source": (sources or {}).get(name, item["source"])}
        for name, item in NOW.items()
    }, HEAT)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


@pytest.mark.parametrize("split", ["回", "時刻"])
def test_current_row(tmp_path: Path, split: str) -> None:
    """
    次の行の値を正解にして学習した後, 今の 1 行だけを渡して計算できることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    split: str
        行のつながりを見分ける列

    Returns
    ----------
    None
    """
    bundle, model = drive_bundle(tmp_path, [1, 2], split=split)
    row = pd.DataFrame({"位置": [0.4], "速さ": [-0.2]})
    result = infer(bundle, row)
    assert [*result["frame"]["status"]] == ["ok"]
    assert np.allclose(result["frame"]["求めた値"],
                       direct(model, [0.4], [-0.2]), atol=1e-6)
    assert "確かめていません" not in "".join(result["sentences"])

    # 学習と同じ形の表なら, 次の行の無い最後の行も計算する
    rows = predict(bundle, tmp_path / "drives.csv")
    assert set(rows["status"]) == {"ok"} and len(rows) == 40


@pytest.mark.parametrize("split", ["回", "時刻"])
def test_rows_before(tmp_path: Path, split: str) -> None:
    """
    前の行の値を使う式は, 同じ回の前の行から計算し, 足りない行には要る行の数を伝
    えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    split: str
        行のつながりを見分ける列

    Returns
    ----------
    None
    """
    bundle, model = drive_bundle(tmp_path, [-2, 1], {"t": "位置_prev2"},
                                 split)
    fresh = pd.DataFrame({
        "回": [*"aaaabb"], "時刻": [0.0, 0.1, 0.2, 0.3, 0.0, 0.1],
        "位置": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    rows = predict(bundle, fresh)
    assert [*rows["status"]] == [*["skipped"] * 2, *["ok"] * 2,
                                 *["skipped"] * 2]
    assert np.allclose(rows["求めた値"][2:4],
                       direct(model, [0.3, 0.4], [0.1, 0.2]), atol=1e-6)
    for row in (0, 1, 4, 5):
        assert rows["reason"][row] == (
            "続けて記録した行が足りません。この行の前の 2 行も一緒に渡してくだ"
            "さい。"
        )

    # 値が欠けた行の後は, 行が足りないとは言わない
    fresh.loc[1, "位置"] = np.nan
    assert "行も一緒に渡して" not in predict(bundle, fresh)["reason"][3]

    # どの行が続いているかが分からない表は断る
    with pytest.raises(ValueError, match=f"見分ける列 {split} も、渡す表に"):
        predict(bundle, fresh[["位置"]])


def test_rows_on_both_sides(tmp_path: Path) -> None:
    """
    前と後の行の値を使う式は, 両側の要る行の数を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = drive_bundle(tmp_path, [-1, 2], {
        "x": "位置_prev1", "t": "速さ_next2"
    })
    fresh = pd.DataFrame({"回": ["a"] * 4, "位置": [0.1, 0.2, 0.3, 0.4],
                          "速さ": [0.5, 0.6, 0.7, 0.8]})
    rows = predict(bundle, fresh)
    assert [*rows["status"]] == ["skipped", "ok", "skipped", "skipped"]
    assert np.allclose(rows["求めた値"][1], direct(model, [0.1], [0.8]),
                       atol=1e-6)
    assert "この行の前の 1 行も一緒に" in rows["reason"][0]
    assert "この行の後の 2 行も一緒に" in rows["reason"][2]
    rows = predict(bundle, fresh[:1])
    assert "この行の前の 1 行と、後の 2 行も一緒に" in rows["reason"][0]
