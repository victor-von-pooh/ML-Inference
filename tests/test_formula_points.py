"""
座標から値を求める式 (場所と時刻から温度を返すモデルなど) の推論パッケージのテスト
"""
import copy
import shutil
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_modelcontrol import build_model
from test_formula_bundles import write_run
from test_formulas import formula_spec, layer, picture_dataset, save_formula

from ml_inference import (
    describe_bundle, formulas, infer, load_bundle, make_bundle,
    make_formula_bundles, predict, read_result, write_result
)
from ml_inference.formula_points import free_places

# 場所と時刻 (0〜1 と 0〜2 から引いて学習したもの)
PLACES = {
    "x": {"shape": [2, 1], "dtype": "float32", "low": 0.0, "high": 1.0},
    "t": {"shape": [2, 1], "dtype": "float32", "low": 0.0, "high": 2.0},
}

# 場所と時刻から温度を返すモデル
HEAT = {"u": {"spec": {
    "format_version": 1,
    "inputs": {name: {"shape": [2, 1], "dtype": "float32"}
               for name in ("x", "t")},
    "nodes": {
        "both": {"unit": "op.Concat", "inputs": {"xs": ["x", "t"]},
                 "params": {"dim": -1}},
        "first": {"unit": "nn.Linear", "inputs": "both",
                  "params": {"in_features": 2, "out_features": 8}},
        "bend": {"unit": "nn.Tanh", "inputs": "first"},
        "last": {"unit": "nn.Linear", "inputs": "bend",
                 "params": {"in_features": 8, "out_features": 1}},
    },
    "outputs": {"out": "last"},
}, "inputs": ["x", "t"]}}

# 渡す座標の表 (4 行目は場所が, 5 行目は両方が範囲の外)
TABLE = pd.DataFrame({
    "x": [0.0, 0.25, 1.0, 1.5, -2.0], "t": [0.0, 0.5, 2.0, 1.0, 3.0],
    "メモ": [*"あいうえお"],
})


def heat_bundle(
    root: Path, formula: str = "u(x, t)", shape: Optional[list] = None,
    inputs: Optional[dict] = None, models: Optional[dict] = None,
    dtype: str = "float32", **more: Any
) -> tuple[Path, torch.nn.Module]:
    """
    座標の式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    formula: str = "u(x, t)"
        式
    shape: Optional[list] = None
        式の値の形 (省くと 1 点に 1 つの数)
    inputs: Optional[dict] = None
        座標 (省くと場所と時刻)
    models: Optional[dict] = None
        使えるモデル (省くと HEAT)
    dtype: str = "float32"
        式の値の型
    **more: Any
        定義に足す項目

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    spec = {**formula_spec(formula, shape or [2, 1], inputs or PLACES,
                           models or HEAT, dtype, **more),
            "models": models or HEAT}
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, None, root / "w.pt")

    return root / "bundle", model


def columns_of(frame: pd.DataFrame, *names: str) -> list[torch.Tensor]:
    """
    表の列を, 式に渡す (件数, 1) のテンソルにする関数

    Parameters
    ----------
    frame: pd.DataFrame
        表
    *names: str
        列の名前

    Returns
    ----------
    tensors: list[torch.Tensor]
        列ごとのテンソル
    """
    tensors = [
        torch.tensor(frame[name].to_numpy(dtype=np.float32)[:, None])
        for name in names
    ]

    return tensors


@pytest.mark.parametrize("formula", ["u(x, t)", "d(u(x, t), x)"])
def test_points(tmp_path: Path, formula: str) -> None:
    """
    座標の表の行ごとに, 学習したモデルの値と傾きが列に足され, 直接の計算と
    同じであることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式

    Returns
    ----------
    None
    """
    bundle, model = heat_bundle(tmp_path, formula)
    rows = predict(bundle, TABLE)
    assert [*rows.columns] == ["x", "t", "メモ", "status", "reason", "求めた値",
                               "outside"]
    assert set(rows["status"]) == {"ok"}
    expected = model(*columns_of(TABLE, "x", "t")).detach().numpy()[:, 0]
    assert np.ptp(expected) > 0
    assert np.allclose(rows["求めた値"], expected, atol=1e-6)

    # ファイルで渡しても同じ
    TABLE.to_csv(tmp_path / "points.csv", index=False)
    again = predict(bundle, tmp_path / "points.csv")
    assert np.allclose(again["求めた値"], expected, atol=1e-6)


def test_outside_told(tmp_path: Path) -> None:
    """
    学習した範囲の外の座標も計算し, どの座標が外かを行と文で伝えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = heat_bundle(tmp_path)
    result = infer(bundle, TABLE)
    assert [*result["frame"]["outside"]] == ["", "", "", "x", "x、t"]
    assert result["summary"]["outside"] == 2
    assert "計算した座標のうち 2 行は、学習した範囲 (x は 0〜1、t は 0〜2) の外" in (
        result["sentences"][-1]
    )
    assert result["outside_sentences"] == result["sentences"][-1:]
    inner = infer(bundle, TABLE.head(3))
    assert inner["summary"]["outside"] == 0
    assert inner["outside_sentences"] == []
    assert inner["sentences"][-1] == (
        "計算した座標は、全て学習した範囲 (x は 0〜1、t は 0〜2) の中です。"
    )

    # 書き出して読み直しても残る
    write_result(result, tmp_path / "result")
    read = read_result(tmp_path / "result")
    assert [*read["frame"]["outside"].fillna("")] == ["", "", "", "x", "x、t"]
    assert read["summary"]["outside"] == 2
    assert read["outside_sentences"] == result["outside_sentences"]

    # 0.1 を足していった端は, 外にしない
    edge = pd.DataFrame({"x": [sum([0.1] * 10)], "t": [2.0000001]})
    assert [*predict(bundle, edge)["outside"]] == [""]


def test_rows_not_numbers(tmp_path: Path) -> None:
    """
    座標が空の行と数でない行だけを, 理由を付けて計算しないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = heat_bundle(tmp_path)
    table = pd.DataFrame({"x": [0.5, None, 0.25, 9.0],
                          "t": ["1", "1", "昼", ""]})
    rows = predict(bundle, table)
    assert [*rows["status"]] == ["ok", "skipped", "skipped", "skipped"]
    assert rows["reason"][1] == "座標 x の列「x」が空です。"
    assert "座標 t の列「t」の値「昼」は、計算に使える数ではありません" in (
        rows["reason"][2]
    )

    # 計算しなかった行は, 範囲の外にも数えない
    assert [*rows["outside"]] == [""] * 4
    expected = model(torch.tensor([[0.5]]), torch.tensor([[1.0]])).item()
    assert rows["求めた値"][0] == pytest.approx(expected, abs=1e-6)
    assert rows["求めた値"].isna().tolist() == [False, True, True, True]

    # 日時は, 学習した座標と同じ数え方か分からないので数にしない
    days = pd.DataFrame({"x": [0.5], "t": pd.to_datetime(["2026-12-28"])})
    assert [*predict(bundle, days)["status"]] == ["skipped"]


def test_columns_chosen(tmp_path: Path) -> None:
    """
    座標と名前の違う列を選べて, 選ばなければ足りない座標と表の列を伝える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = heat_bundle(tmp_path)
    expected = predict(bundle, TABLE)["求めた値"]
    table = TABLE.rename(columns={"x": "位置", "t": "時刻"})
    with pytest.raises(ValueError) as caught:
        predict(bundle, table)
    assert "座標 x (x)、t (t) の列がありません" in str(caught.value)
    assert "表の列は 位置、時刻、メモ です" in str(caught.value)

    # 列を選ぶと, 同じ答え
    chosen = {"points": {"x": "位置", "t": "時刻"}}
    assert np.allclose(predict(bundle, table, chosen)["求めた値"], expected)
    half = TABLE.rename(columns={"x": "位置"})
    assert np.allclose(
        infer(bundle, half, options={"points": {"x": "位置"}})["frame"][
            "求めた値"], expected
    )

    # 知らない座標と, 多すぎる列
    with pytest.raises(ValueError, match="y は、この式に渡す座標ではありません"):
        predict(bundle, table, {"points": {"y": "位置"}})
    with pytest.raises(ValueError, match="座標 x は 1 個の数なので"):
        predict(bundle, table, {"points": {"x": ["位置", "時刻"]}})


def test_wide_points(tmp_path: Path) -> None:
    """
    2 つの数の座標と, 点ごとに 3 つの数の答えが, 番号の付いた列になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spot = {"p": {"shape": [2, 2], "dtype": "float32", "low": -1.0,
                  "high": 1.0}}
    bundle, model = heat_bundle(
        tmp_path, "c(p)", [2, 3], spot,
        {"c": {"spec": layer((2,), (3,)), "inputs": ["p"]}}
    )
    table = pd.DataFrame({"p 1": [0.0, 0.5], "p 2": [1.0, -0.5]})
    rows = predict(bundle, table)
    values = rows[["求めた値 1", "求めた値 2", "求めた値 3"]].to_numpy()
    expected = model(torch.tensor([[0.0, 1.0], [0.5, -0.5]])).detach().numpy()
    assert np.allclose(values, expected, atol=1e-6)

    # 列を選ぶときは, 座標の数の順
    swapped = table.rename(columns={"p 1": "右", "p 2": "上"})
    chosen = predict(bundle, swapped, {"points": {"p": ["右", "上"]}})
    assert np.allclose(chosen["求めた値 3"], expected[:, 2], atol=1e-6)


def test_complex_points(tmp_path: Path) -> None:
    """
    複素数の答えが, 実部と虚部の列になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = heat_bundle(tmp_path, "exp(1j * u(x, t))",
                                dtype="complex64")
    rows = predict(bundle, TABLE)
    expected = model(*columns_of(TABLE, "x", "t")).detach().numpy()[:, 0]
    assert np.allclose(rows["求めた値 実部"], expected.real, atol=1e-6)
    assert np.allclose(rows["求めた値 虚部"], expected.imag, atol=1e-6)
    assert np.abs(expected.imag).max() > 0


def test_picture_of_point(tmp_path: Path) -> None:
    """
    点ごとに縦横のある答えは, 表の列でなく配列になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = heat_bundle(
        tmp_path, "g(t)", [2, 4, 5], {"t": PLACES["t"]},
        {"g": {"spec": layer((1,), (4, 5)), "inputs": ["t"]}}
    )
    assert load_bundle(bundle).form == "array"
    result = infer(bundle, TABLE[["t"]])
    expected = model(*columns_of(TABLE, "t")).detach().numpy()
    assert np.allclose(np.stack(list(result["frame"]["output"])), expected,
                       atol=1e-6)
    assert result["summary"]["outside"] == 1


@pytest.mark.parametrize("formula, values, kept", [
    ("at(d(u, x), x=0)", {}, ["t"]),
    ("at(u, x=0) - at(u, x=1)", {}, ["t"]),
    ("at(rise, x=0.5)", {"rise": "d(u, x)"}, ["t"]),
    ("u(0 * t, t)", {}, ["t"]),
    ("at(u, x=0) + x", {}, ["x", "t"]),
    ("at(u, x=t)", {}, ["t"]),
    ("at(u, x=0, t=1)", {}, []),
])
def test_place_decided(
    tmp_path: Path, formula: str, values: dict, kept: list[str]
) -> None:
    """
    式が値を決めている座標は, 列を求めず, 範囲の外にも数えないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    values: dict
        途中の量
    kept: list[str]
        渡す座標

    Returns
    ----------
    None
    """
    bundle, model = heat_bundle(tmp_path, formula, values=values)
    described = describe_bundle(bundle)["formula"]["points"]
    assert [item["name"] for item in described] == kept

    # 要らない座標に何を渡しても, 直接の計算は変わらない
    table = TABLE[[*kept, "メモ"]]
    result = infer(bundle, table)
    rows = result["frame"]
    for far in (0.0, 0.7):
        given = TABLE.assign(**{name: far for name in PLACES
                                if name not in kept})
        expected = model(*columns_of(given, "x", "t")).detach().numpy()
        assert np.allclose(rows["求めた値"], expected[:, 0], atol=1e-6)
    assert [*rows["outside"]] == [
        "、".join(name for name in given.split("、") if name in kept)
        for given in ("", "", "", "x", "x、t")
    ]
    if not kept:
        assert "どの行も同じ値になります" in result["sentences"][-1]


def named_heat(outputs: bool) -> dict:
    """
    HEAT の温度のモデルを, 別の書き方にして返す関数

    Parameters
    ----------
    outputs: bool
        True なら 2 つの出力に名前を付け, False なら引数の名前を書いて座標を渡
        す

    Returns
    ----------
    models: dict
        定義の models
    """
    models = copy.deepcopy(HEAT)
    model, spec = models["u"], models["u"]["spec"]
    if outputs:
        spec["nodes"]["side"] = {"unit": "nn.Linear", "inputs": "bend",
                                 "params": {"in_features": 8,
                                            "out_features": 1}}
        spec["outputs"] = {"w": "last", "v": "side"}
        model["outputs"] = ["w", "v"]
    else:
        spec["inputs"] = {"pos": spec["inputs"]["x"],
                          "time": spec["inputs"]["t"]}
        spec["nodes"]["both"]["inputs"] = {"xs": ["pos", "time"]}
        model["inputs"] = {"pos": "x", "time": "t"}

    return models


@pytest.mark.parametrize("missed", [False, True])
@pytest.mark.parametrize("outputs, formula", [
    (True, "w"), (True, "d(w, x)"), (False, "u"), (False, "d(u, x)"),
])
def test_named_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outputs: bool,
    formula: str, missed: bool
) -> None:
    """
    モデルの出力の名前だけを書いた式でも, 引数の名前を書いて座標を渡すモデル
    でも, 効く座標を全て使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    outputs: bool
        出力に名前を付けたモデルか
    formula: str
        式
    missed: bool
        式の書き方からの見分けが, 効く座標を全て見落とす場合か

    Returns
    ----------
    None
    """
    models = named_heat(outputs)
    spec = {**formula_spec(formula, [2, 1], PLACES, models), "models": models}
    assert free_places(build_model(spec), PLACES) == {"x", "t"}

    # 見落としても, 座標を替えて計算し直すので, 同じ答えになる
    if missed:
        monkeypatch.setattr("ml_inference.formulas.free_places",
                            lambda *_: set())
    bundle, model = heat_bundle(tmp_path, formula, models=models)
    described = describe_bundle(bundle)["formula"]["points"]
    assert [item["name"] for item in described] == ["x", "t"]
    expected = model(*columns_of(TABLE, "x", "t")).detach().numpy()[:, 0]
    assert np.ptp(expected) > 0
    assert np.allclose(predict(bundle, TABLE)["求めた値"], expected,
                       atol=1e-6)


@pytest.mark.parametrize("formula, needed", [
    ("at(u, x=0)", ["t"]), ("(x - t) * (x > 0.5)", ["x", "t"]),
    ("x - x", []),
])
def test_missed_places_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, formula: str,
    needed: list[str]
) -> None:
    """
    式の書き方から何も見分けられなくても, 計算し直して効く座標だけを選ぶこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    formula: str
        式
    needed: list[str]
        効く座標

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_inference.formulas.free_places", lambda *_: set())
    bundle, _ = heat_bundle(tmp_path, formula)
    inputs = load_bundle(bundle).info["inputs"]
    assert [name for name, item in inputs.items() if item["columns"]] == (
        needed
    )


@pytest.mark.parametrize("side, whole, most", [
    (4, True, 32), (256, True, 16), (600, True, 4),
    # 答えは数 1 つで, 途中で画像を作る
    (4, False, 32), (600, False, 4)
])
def test_large_values_are_checked_with_few_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: int, whole: bool,
    most: int
) -> None:
    """
    点ごとに画像などを作る式では, メモリが足りるように少ない点で計算し, それでも効
    く座標だけを選ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    side: int
        画像の 1 辺の長さ
    whole: bool
        画像を答えにするか (しなければ, 明るさの平均)
    most: int
        一度に計算する点の数の一番大きい値

    Returns
    ----------
    None
    """
    counts, value_of = [], formulas.formula_value

    def counted(model: Any, tensors: list, count: int, *rest: Any) -> Any:
        """
        計算した点の数を残して, 式の値を返す関数
        """
        counts.append(count)
        return value_of(model, tensors, count, *rest)

    monkeypatch.setattr(formulas, "formula_value", counted)
    monkeypatch.setattr(formulas, "free_places", lambda *_: set())
    bundle, _ = heat_bundle(
        tmp_path, "g(t) * exp(0 * reshape(x, -1, 1, 1))" if whole else
        f"mean(reshape(g(t), -1, {side * side}), dim=1) * exp(0 * x[:, 0])",
        [2, side, side] if whole else [2], None,
        {"g": {"spec": layer((1,), (side, side)), "inputs": ["t"]}}
    )
    assert max(counts) == most
    inputs = load_bundle(bundle).info["inputs"]
    assert [name for name, item in inputs.items() if item["columns"]] == ["t"]


def test_places_checked(tmp_path: Path) -> None:
    """
    推論パッケージの座標の列を書き替えると, 読むときに断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = heat_bundle(tmp_path)
    path = bundle / "inference.yaml"
    info = yaml.safe_load(path.read_text("utf-8"))
    info["inputs"]["x"]["columns"] = ["別の列"]
    path.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match="inputs が、式の定義と合いません"):
        load_bundle(bundle)


def test_names_kept(tmp_path: Path) -> None:
    """
    渡した表に結果と同じ名前の列があっても, 渡した値が残ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = heat_bundle(tmp_path)
    table = TABLE.assign(outside=[*"abcde"], 求めた値=range(5),
                         status=[*"vwxyz"])
    rows = predict(bundle, table)
    assert [*rows["outside (入力)"]] == [*"abcde"]
    assert [*rows["求めた値 (入力)"]] == [*range(5)]
    assert [*rows["status (入力)"]] == [*"vwxyz"]
    assert [*rows["outside"]] == ["", "", "", "x", "x、t"]

    # 値の名前が, 結果の表の決まった列と同じ場合
    other = tmp_path / "other"
    other.mkdir()
    named, _ = heat_bundle(other, name="status")
    assert "求めた値 (status)" in predict(named, TABLE)


def test_points_described(tmp_path: Path) -> None:
    """
    座標の名前と範囲を画面に渡し, 学習に使ったデータセットを渡しても持たない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec("u(x, t)", [2, 1], PLACES, HEAT)
    save_formula(tmp_path, spec)
    dataset = picture_dataset(tmp_path)
    make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")
    bundle = load_bundle(tmp_path / "bundle")
    assert bundle.kind == "points" and bundle.info["dataset"] is None
    assert not (tmp_path / "bundle" / "dataset").exists()
    described = describe_bundle(bundle)
    assert described["formula"]["points"] == [
        {"name": "x", "columns": ["x"], "low": 0.0, "high": 1.0},
        {"name": "t", "columns": ["t"], "low": 0.0, "high": 2.0},
    ]


def test_not_points(tmp_path: Path) -> None:
    """
    表でないものを渡すと, 何を渡すかを伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = heat_bundle(tmp_path)
    for source, message in (
        ({"count": 3}, "座標の列がある表 (CSV など) を渡してください"),
        (tmp_path, "はファイルではありません"),
        (tmp_path / "無い.csv", "はファイルではありません"),
        ({"dataset": str(tmp_path), "split": "test"}, "だけに渡せます"),
    ):
        with pytest.raises(ValueError) as caught:
            predict(bundle, source)
        assert message in str(caught.value)


@pytest.mark.parametrize("change, message", [
    ({"inputs": {}}, "inputs が、式の定義と合いません"),
    ({"inputs": {"x": {"source": "image"},
                 "t": {"source": "column", "columns": ["t"]}}},
     "座標だけから計算する式"),
    ({"inputs": {"x": {"source": "column", "columns": ["t"]},
                 "t": {"source": "column", "columns": ["x"]}}},
     "inputs が、式の定義と合いません"),
    ({"dataset": "dataset"}, "dataset が、式の定義と合いません"),
])
def test_points_checked(tmp_path: Path, change: dict, message: str) -> None:
    """
    書き換えた inference.yaml を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        書き換える項目
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = heat_bundle(tmp_path)
    if "dataset" in change:
        shutil.copytree(picture_dataset(tmp_path), bundle / "dataset")
    path = bundle / "inference.yaml"
    info = {**yaml.safe_load(path.read_text("utf-8")), **change}
    path.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError) as caught:
        load_bundle(bundle)
    assert message in str(caught.value)


def test_points_of_run(tmp_path: Path) -> None:
    """
    データセットの無い実験から, 座標の式の推論パッケージをまとめて作れる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec("u(x, t)", [2, 1], PLACES, HEAT)
    model = save_formula(tmp_path, spec)
    rows = make_formula_bundles(tmp_path / "made",
                                write_run(tmp_path, [spec, None]))
    assert [row["bundle"] for row in rows] == ["1", None]
    values = predict(tmp_path / "made" / "1", TABLE)["求めた値"]
    expected = model(*columns_of(TABLE, "x", "t")).detach().numpy()[:, 0]
    assert np.allclose(values, expected, atol=1e-6)
