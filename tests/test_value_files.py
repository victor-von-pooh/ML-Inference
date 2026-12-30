"""
条件の値から場を求める推論パッケージに, 場の無い新しい条件だけを .npy か .npz で渡せる
ことのテスト
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import export_dataset, load_data
from test_formulas import close, formula_spec, layer, save_formula

from ml_inference import describe_bundle, make_bundle, predict

# 場の形と, 式の入力 (件数は仮の 2)
FIELD = (4, 4)
INPUTS = {name: {"shape": [2, 1], "dtype": "float32",
                 "source": f"columns.{name}"} for name in ("speed", "angle")}
MODELS = {
    "F": {"spec": layer((1,), FIELD), "inputs": ["speed"]},
    "G": {"spec": layer((1,), FIELD), "inputs": ["angle"]},
}

# 学習と新しいデータの置き方
WAYS = ["packed", "stacked", "folders", "runs", "packs"]


def make_values(count: int, seed: int) -> dict[str, np.ndarray]:
    """
    1 件に 1 つの条件の値を作る関数

    Parameters
    ----------
    count: int
        件の数
    seed: int
        乱数の種

    Returns
    ----------
    values: dict[str, np.ndarray]
        条件の名前ごとの値
    """
    random = np.random.default_rng(seed)
    values = {name: random.random(count).astype("float32")
              for name in ("angle", "speed")}

    return values


def save(root: Path, way: str, values: dict[str, np.ndarray]) -> Path:
    """
    配列を, 決めた置き方で書く関数

    Parameters
    ----------
    root: Path
        書く場所 (packed では .npz を付ける)
    way: str
        WAYS のどれか
    values: dict[str, np.ndarray]
        名前ごとの, 先頭の軸が件の配列

    Returns
    ----------
    root: Path
        書いた場所
    """
    if way == "packed":
        root = root.with_suffix(".npz")
        np.savez(root, **values)
        return root
    root.mkdir()
    for name, items in values.items():
        if way == "stacked":
            np.save(root / f"{name}.npy", items)
            continue
        for index, item in enumerate(items):
            place = root / (f"{name}/{index}.npy" if way == "folders"
                            else f"run_{index}/{name}.npy")
            if way != "packs":
                place.parent.mkdir(exist_ok=True)
                np.save(place, item)
    if way == "packs":
        for index in range(len(items)):
            np.savez(root / f"run_{index}.npz", **{
                name: held[index] for name, held in values.items()
            })

    return root


def field_bundle(
    root: Path, way: str = "stacked", formula: str = "F(speed) + G(angle)",
    texts: Optional[dict] = None
) -> tuple[Path, torch.nn.Module]:
    """
    条件の値から場を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    way: str = "stacked"
        学習のデータの置き方
    formula: str = "F(speed) + G(angle)"
        式
    texts: Optional[dict] = None
        条件と一緒に置く, ほかの値 (省くと無し)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    fields = np.random.default_rng(1).random((24, *FIELD), dtype="float32")
    options = {"extra_arrays": True} if way == "packed" else {
        "folders": "stacked" if way == "stacked" else "pair"
    }
    data = load_data(save(root / "learned", way, {
        **make_values(24, 0), **(texts or {}), "heat": fields
    }), input="heat", **options)
    export_dataset(data, {
        "format_version": 1, "task": "none",
        "materials": [{"name": "columns", "kind": "table",
                       "columns": ["speed", "angle"]}],
        "steps": [], "item_steps": [],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, root / "dataset")
    inputs = {name: item for name, item in INPUTS.items() if name in formula}
    spec = formula_spec(formula, [2, *FIELD], inputs, MODELS)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


def told_fields(rows: pd.DataFrame) -> np.ndarray:
    """
    予測の表の場を, 1 つの配列に並べる関数

    Parameters
    ----------
    rows: pd.DataFrame
        予測の表

    Returns
    ----------
    fields: np.ndarray
        件の順の場
    """
    fields = np.stack([*rows["output"]])

    return fields


@pytest.mark.parametrize("learned", WAYS)
def test_values_alone_are_read(tmp_path: Path, learned: str) -> None:
    """
    どの置き方で学習しても, 新しい条件だけを, どの置き方の .npy と .npz でも渡せる.
    答えは表で渡したときと同じで, 1 件ずつのファイルなら, どの件かも分かる
    """
    bundle, _ = field_bundle(tmp_path, learned)
    assert {*describe_bundle(bundle)["features"]} == {"speed", "angle"}
    fresh = make_values(12, 5)
    table = tmp_path / "fresh.csv"
    pd.DataFrame(fresh).to_csv(table, index=False)
    expected = told_fields(predict(bundle, table))
    assert expected.shape == (12, *FIELD)
    for way in WAYS:
        rows = predict(bundle, save(tmp_path / way, way, fresh))
        assert np.allclose(told_fields(rows), expected, atol=1e-6)
        assert np.allclose(rows["speed"], fresh["speed"])

        # 10 は 2 の後に並ぶ
        names = [f"{'' if way == 'folders' else 'run_'}{index}"
                 for index in range(12)]
        assert ("件" in rows) == (way not in ("packed", "stacked"))
        assert "件" not in rows or [*rows["件"]] == names

    # 全ての件を入れた 1 つの .npz は, フォルダごと渡してもよい
    (tmp_path / "one").mkdir()
    rows = predict(bundle, save(tmp_path / "one/all", "packed", fresh).parent)
    assert np.allclose(told_fields(rows), expected, atol=1e-6)
    assert "件" not in rows


def test_only_used_values_are_needed(tmp_path: Path) -> None:
    """
    式が使わない値と, 学習に使った場は, あっても無くてもよい. 値の無い件は, 理由を付け
    て飛ばす
    """
    bundle, model = field_bundle(tmp_path, "folders", "F(speed)")
    assert describe_bundle(bundle)["features"] == ["speed"]
    fresh = make_values(4, 5)
    speed = {"speed": fresh["speed"]}
    inputs = torch.from_numpy(fresh["speed"][:, None])
    for name, values in (
        ("alone", speed), ("both", fresh),
        ("field", {**speed, "heat": np.zeros((4, *FIELD))}),
    ):
        rows = predict(bundle, save(tmp_path / name, "folders", values))
        assert close(told_fields(rows), model, inputs)

    (tmp_path / "two").mkdir()
    bundle, _ = field_bundle(tmp_path / "two")
    place = save(tmp_path / "lost", "runs", fresh)
    (place / "run_2/angle.npy").unlink()
    rows = predict(bundle, place)
    assert [*rows["status"]] == ["ok", "ok", "skipped", "ok"]
    assert "欠損: angle" in rows["reason"][2]


def test_column_missing_in_a_table_is_told(tmp_path: Path) -> None:
    """
    配列の値で学習しても, 表で渡したときに, 式が使う列が無いことを名前で伝える
    """
    bundle, _ = field_bundle(tmp_path)
    with pytest.raises(ValueError, match="式で使う列 angle がありません"):
        predict(bundle, pd.DataFrame({"speed": [0.5]}))


def test_unfit_values_are_told(tmp_path: Path) -> None:
    """
    名前の違う値, 件の数の違う値, 1 件に 2 つ以上の値, 数でない配列は, どれをどう直す
    かを伝えて止まる. 何も無いフォルダは, 今までどおり表を求める
    """
    bundle, _ = field_bundle(tmp_path)
    fresh = make_values(4, 5)
    for name, values, message in (
        ("other", {"speed": fresh["speed"], "wind": fresh["angle"]},
         "この式が使う値 angle がありません。学習に使ったデータと同じ名前"),
        ("upper", {"speed": fresh["speed"], "Angle": fresh["angle"]},
         "Angle ならあります。angle という名前にしてください。"),
        ("count", {"speed": fresh["speed"], "angle": fresh["angle"][:3]},
         "angle.npy は 3 件.*件の数がそろっていません。"),
        ("wide", {"speed": np.zeros((4, 3)), "angle": fresh["angle"]},
         r"speed.npy は、形が \(4, 3\) の float64 の配列で"),
        ("complex", {**fresh, "speed": fresh["speed"] * 1j},
         "speed.npy は、形が .* complex64 の配列で"),
        ("objects", {**fresh, "speed": np.array([{}] * 4)},
         "speed.npy を読めません。"),
    ):
        place = save(tmp_path / name, "stacked", values)
        with pytest.raises(ValueError, match=message):
            predict(bundle, place)

    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="metadata.csv の無いフォルダです。"):
        predict(bundle, tmp_path / "empty")
