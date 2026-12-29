"""
番号の列で, 表の行や種類を選ぶ式の推論パッケージのテスト
"""
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import export_dataset, load_data
from test_formula_points import HEAT
from test_formulas import formula_spec, save_formula

from ml_inference import load_bundle, make_bundle, predict
from ml_inference.formulas import whole_items

# 部屋の広さと階の列を受け取る入力
ROOM = {
    "x": {"shape": [2, 1], "dtype": "float32", "source": "area"},
    "k": {"shape": [2, 1], "dtype": "float32", "source": "floor"},
}


def floor_bundle(
    root: Path, formula: str, floors: Optional[np.ndarray] = None,
    steps: Sequence[dict] = (), **more: Any
) -> tuple[Path, torch.nn.Module]:
    """
    部屋の広さと階から値を求める式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    formula: str
        式
    floors: Optional[np.ndarray] = None
        40 部屋の階 (省くと 3 から 7)
    steps: Sequence[dict] = ()
        前処理の手順
    **more: Any
        定義に足す項目 (途中の量や繰り返しなど)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    rng = np.random.default_rng(0)
    pd.DataFrame({
        "area": rng.uniform(1, 3, 40),
        "floor": 3 + np.arange(40) % 5 if floors is None else floors,
        "rent": rng.uniform(1, 3, 40),
    }).to_csv(root / "rooms.csv", index=False)
    export_dataset(load_data(root / "rooms.csv"), {
        "format_version": 1, "steps": [*steps],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }, root / "dataset")
    spec = formula_spec(formula, [2, 1], ROOM, HEAT, **more)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


@pytest.mark.parametrize("formula", [
    "u(x, k) * arange(5)[k - 3]",
    "u(x, k) + sum(one_hot(k[:, 0], 8) * arange(8), dim=1, keepdim=True)"
], ids=["row", "kind"])
def test_number_column(tmp_path: Path, formula: str) -> None:
    """
    番号の列で表の行や種類を選ぶ式も, 推論パッケージになり, 新しい行の答えがモデ
    ルを直接計算した値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    formula: str
        式

    Returns
    ----------
    None
    """
    place, model = floor_bundle(tmp_path, formula)
    assert load_bundle(place).info["model"]["whole"] is False
    fresh = pd.DataFrame({"area": [1.5, 2.5, 2.0], "floor": [7, 3, 5]})
    result = predict(place, fresh)
    expected = model(*[
        torch.tensor(fresh[[name]].to_numpy(dtype=np.float32))
        for name in fresh
    ]).detach().numpy()[:, 0]
    assert result.iloc[:, -1].to_numpy(dtype=float) == pytest.approx(
        expected, rel=1e-5
    )


@pytest.mark.parametrize("formula, floors", [
    ("x / max(k)", np.full(40, 5)),
    ("x * arange(8)[k] / max(k)", None)
], ids=["same", "number"])
def test_mixed_numbers(
    tmp_path: Path, formula: str, floors: Optional[np.ndarray]
) -> None:
    """
    整数の列でも, 一緒に渡した行で答えが変わる式を見落とさないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    formula: str
        全ての行の最大値で割る式
    floors: Optional[np.ndarray]
        40 部屋の階 (None なら 3 から 7)

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(tmp_path, formula, floors)
    assert load_bundle(place).info["model"]["whole"] is True


def test_whole_items() -> None:
    """
    大きさを変えた後も, 整数だけの列は列ごとの範囲の中の整数になり, 小数のある列
    は変わらないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = torch.tensor([[7.0, 100.0, 0.5], [3.0, 300.0, 2.0],
                           [5.0, 200.0, 4.0]])
    resized = values * torch.tensor([[0.25], [0.6], [1.0]])
    numbers = whole_items(resized, values)
    assert numbers.tolist() == [
        [3.0, 100.0, 0.125], [3.0, 180.0, pytest.approx(1.2)],
        [5.0, 200.0, 4.0]
    ]


@pytest.mark.parametrize("formula, checks, message", [
    ("u(x, k) * arange(8)[k]", [("k", 8)],
     "列「floor」の番号は、0 から 7 までの整数にしてください。"),
    ("x * arange(5)[k - 3]", [("k - 3", 5)],
     "式の中の番号「k - 3」が、0 から 4 までの整数になりません。"),
    ("x + sum(one_hot(k[:, 0], 8), dim=1, keepdim=True)", [("k[:, 0]", 8)],
     "列「floor」の番号は、0 から 7 までの整数にしてください。"),
    ("x * arange(8)[arange(8)[k]]", [("k", 8), ("arange(8)[k]", 8)],
     "列「floor」の番号は、0 から 7 までの整数にしてください。")
], ids=["row", "made", "kind", "twice"])
def test_skipped_numbers(
    tmp_path: Path, formula: str, checks: list, message: str
) -> None:
    """
    負の番号, 範囲の外の番号, 小数の番号の行だけを理由付きで飛ばし, ほかの行の答
    えは変わらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    formula: str
        番号の列を使う式
    checks: list
        番号の式と, 選べる数
    message: str
        飛ばした行の理由

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(tmp_path, formula)
    assert load_bundle(place).info["model"]["numbers"] == [
        {"formula": text, "size": size} for text, size in checks
    ]
    fresh = pd.DataFrame({
        "area": [1.5, 1.6, 1.7, 1.8, 1.9, None],
        "floor": [4.0, -1.0, 8.0, 3.5, 7.0, 5.0]
    })
    result = predict(place, fresh)
    assert result["status"].tolist() == [
        "ok", "skipped", "skipped", "skipped", "ok", "skipped"
    ]
    assert result["reason"].tolist()[1:4] == [message] * 3
    assert "area" in result["reason"][5]
    alone = predict(place, fresh.iloc[[0, 4]].reset_index(drop=True))
    answer = result.columns[-1]
    assert result[answer].to_numpy(dtype=float)[[0, 4]] == pytest.approx(
        alone[answer].to_numpy(dtype=float)
    )


@pytest.mark.parametrize("columns", [
    {"columns": ["floor"]}, {"columns": "auto"}, {}
], ids=["named", "auto", "omitted"])
def test_unknown_kinds(tmp_path: Path, columns: dict) -> None:
    """
    種類の名前を番号に直した列では, 学習に無い種類と空の行を飛ばし, 表に無い番号で
    なく, 値のどこが悪いかを理由に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    columns: dict
        番号に直す列の書き方

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(
        tmp_path, "x * (1 + arange(3)[k])",
        np.array(["red", "blue", "green", "blue"] * 10),
        [{"op": "label_encode", **columns}]
    )
    result = predict(place, pd.DataFrame({
        "area": [2.0] * 5, "floor": ["blue", "purple", None, "green", "red"]
    }))
    assert result["status"].tolist() == [
        "ok", "skipped", "skipped", "ok", "ok"
    ]
    assert result["reason"].tolist()[1:3] == [
        "列「floor」の値が、学習のデータに無い種類か、空です。"
    ] * 2
    assert result.iloc[[0, 3, 4], -1].tolist() == pytest.approx([2, 4, 6])


@pytest.mark.parametrize("start, following, values", [
    ("x * arange(3)[k]", "r + x", {}),
    ("x * 0", "r + x * 種類 / 3", {"種類": "arange(3)[k]"}),
], ids=["start", "next"])
def test_unknown_kinds_in_steps(
    tmp_path: Path, start: str, following: str, values: dict
) -> None:
    """
    種類の名前の列が繰り返しの中だけに出てくる式でも, 学習に無い種類と空の行だけを
    理由付きで飛ばし, ほかの行を計算することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    start: str
        繰り返しの始めの値の式
    following: str
        繰り返しの次の値の式
    values: dict
        途中の量の式

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(
        tmp_path, "r[-1]", np.array(["red", "blue", "green", "blue"] * 10),
        [{"op": "label_encode", "columns": ["floor"]}], values=values,
        loops={"3 回": {"steps": 3, "state": {
            "r": {"start": start, "next": following}
        }}}
    )
    assert load_bundle(place).info["model"]["numbers"] == [
        {"formula": "k", "size": 3}
    ]
    result = predict(place, pd.DataFrame({
        "area": [2.0] * 5, "floor": ["blue", "purple", None, "green", "red"]
    }))
    assert result["reason"].tolist() == [
        "", *["列「floor」の値が、学習のデータに無い種類か、空です。"] * 2, "", ""
    ]
    added = 0 if values else 6
    assert result.iloc[[0, 3, 4], -1].tolist() == pytest.approx(
        [added, added + 2, added + 4]
    )


def test_numbers_of_moving_values(tmp_path: Path) -> None:
    """
    繰り返しの中で, 進める途中の値から番号で選ぶ所は調べず, 選べる番号の行を飛ばさ
    ないことを確かめる関数. 外から見ると先頭に回数の軸が付き, 選べる数が違う

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ

    Returns
    ----------
    None
    """
    # 表は 12 個で, 外から見ると先頭は 8 (始めと 7 回). 学習の階は 7 まで
    place, _ = floor_bundle(
        tmp_path, "r[-1]", loops={"7 回": {"steps": 7, "state": {
            "table": {"start": "arange(12) * 1.0", "next": "table"},
            "r": {"start": "x * 0", "next": "r + x * table[k]"}
        }}}
    )
    assert "numbers" not in load_bundle(place).info["model"]
    result = predict(place, pd.DataFrame({"area": [1.0, 2.0],
                                          "floor": [3.0, 9.0]}))
    assert result["status"].tolist() == ["ok", "ok"]
    assert result.iloc[:, -1].tolist() == pytest.approx([21, 126])


@pytest.mark.parametrize("formula", [
    "x * arange(8)[k - 4]",
    "x * arange(8)[argmax(u(x, k), dim=1, keepdim=True)]",
    "x / max(k) * arange(8)[k]"
], ids=["learned", "model", "whole"])
def test_unchecked_numbers(tmp_path: Path, formula: str) -> None:
    """
    学習の行でも範囲を外れていた番号, モデルの出力から決まる番号, 全ての行を一度に
    計算する式の番号は調べず, 今までどおり計算することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    formula: str
        番号の列を使う式

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(tmp_path, formula)
    assert "numbers" not in load_bundle(place).info["model"]
    result = predict(place, pd.DataFrame({"area": [1.5, 2.0],
                                          "floor": [3.0, 5.0]}))
    assert result["status"].tolist() == ["ok", "ok"]


def test_chosen_axis(tmp_path: Path) -> None:
    """
    表の 2 つの軸を番号で選ぶ式で, 軸ごとに選べる数を調べ, 理由に当たる列の名前が
    出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(
        tmp_path, "x * reshape(arange(40), 5, 8)[int(x), k]"
    )
    assert load_bundle(place).info["model"]["numbers"] == [
        {"formula": "int(x)", "size": 5}, {"formula": "k", "size": 8}
    ]
    result = predict(place, pd.DataFrame({
        "area": [1.5, 5.5, 1.5], "floor": [3.0, 3.0, 8.0]
    }))
    assert result["reason"].tolist() == [
        "", "式の中の番号「int(x)」が、0 から 4 までの整数になりません。",
        "列「floor」の番号は、0 から 7 までの整数にしてください。"
    ]


@pytest.mark.parametrize("numbers", [
    {"formula": "k", "size": 8}, [{"formula": "k"}],
    [{"formula": "k", "size": 0}], [{"formula": "k", "size": True}]
])
def test_broken_numbers(tmp_path: Path, numbers: Any) -> None:
    """
    番号の項目を書き間違えた推論パッケージを, 読むときに断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ
    numbers: Any
        番号の項目

    Returns
    ----------
    None
    """
    place, _ = floor_bundle(tmp_path, "x * arange(8)[k]")
    info = yaml.safe_load((place / "inference.yaml").read_text("utf-8"))
    info["model"]["numbers"] = numbers
    (place / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True), "utf-8"
    )
    with pytest.raises(ValueError, match="model.numbers"):
        load_bundle(place)
