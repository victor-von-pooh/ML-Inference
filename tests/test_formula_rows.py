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

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, predict
)

# 今の位置と速さから力を決める式の, 入力ごとの列
NOW = {"x": "位置", "t": "速さ"}


def drive_bundle(
    root: Path, offsets: list, sources: Optional[dict] = None,
    split: str = "回", formula: str = "u(x, t)", width: int = 1,
    held: Optional[list] = None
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
        入力の名前から, 使う列か, 何行かの値の列の並び (省くと今の位置と速さ)
    split: str = "回"
        行のつながりを見分ける列 (回か時刻)
    formula: str = "u(x, t)"
        式
    width: int = 1
        1 行の答えの数
    held: Optional[list] = None
        足りない行に, 同じ回の端の行の値を使う行のずれ (省くと無し)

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
            for name in ("位置", "速さ")
            for offset in (*offsets, *(held or []))]
    keys = {"by": ["回"]} if split == "回" else {"time": "時刻",
                                                 "run": "番号"}
    recipe = {
        "format_version": 1, "steps": [
            *({"op": "neighbor_rows", "columns": ["位置", "速さ"],
               "offsets": listed, **keys, **edge}
              for listed, edge in ((offsets, {}), (held, {"edge": "repeat"}))
              if listed),
            {"op": "drop_missing",
             "columns": [*made, "位置", "速さ", "力"]},
            {"op": "drop_columns", "columns": ["回", "時刻"]},
        ],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "drives.csv"), recipe, root / "dataset")
    spec = formula_spec(formula, [2, width], {
        name: {
            "shape": [2, len(source) if isinstance(source, list) else 1],
            "dtype": "float32", "source": source
        } for name, source in {**NOW, **(sources or {})}.items()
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


@pytest.mark.parametrize("force", [[np.nan] * 3, [1.0, np.nan, 1.0]])
def test_blank_action(tmp_path: Path, force: list) -> None:
    """
    学習では欠損のある行を除くのに使った力の列が空でも, 力を使わない式は, その列
    が無い表と同じに計算することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    force: list
        新しい表の力

    Returns
    ----------
    None
    """
    bundle, _ = drive_bundle(tmp_path, [-1, 1], {"t": "位置_prev1"})
    fresh = pd.DataFrame({"回": ["a"] * 3, "位置": [0.1, 0.2, 0.3]})
    wanted = predict(bundle, fresh)
    assert [*wanted["status"]] == ["skipped", "ok", "ok"]
    rows = predict(bundle, fresh.assign(力=force))
    pd.testing.assert_frame_equal(rows[wanted.columns], wanted)

    # 使う列が空の行は, 今までどおり計算しない
    fresh.loc[1, "位置"] = np.nan
    rows = predict(bundle, fresh.assign(力=force))
    assert set(rows["status"]) == {"skipped"}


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


def test_past_rows_to_actions(tmp_path: Path) -> None:
    """
    直前の何行かの値を 1 つの入力に並べ, 先の何回分かの行動をまとめて求められる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 並びの順を取り違えると違う値になる式
    bundle, model = drive_bundle(
        tmp_path, [-2, -1, 1], {"x": ["位置_prev2", "位置_prev1", "位置"]},
        formula="u(x[:, :1] - 2 * x[:, 2:], t) * (x + 1)", width=3
    )
    fresh = pd.DataFrame({"回": ["a"] * 4, "位置": [0.1, 0.2, 0.4, 0.8],
                          "速さ": [0.5, 0.6, 0.7, 0.9]})
    rows = predict(bundle, fresh)
    assert [*rows["status"]] == [*["skipped"] * 2, *["ok"] * 2]
    assert "この行の前の 2 行も一緒に" in rows["reason"][0]
    for row, past in ((2, [0.1, 0.2, 0.4]), (3, [0.2, 0.4, 0.8])):
        past = torch.tensor([past])
        with torch.no_grad():
            wanted = model(past, torch.tensor([[fresh["速さ"][row]]],
                                              dtype=torch.float32))
        got = rows.loc[row, [f"求めた値 {n}" for n in (1, 2, 3)]]
        assert np.allclose(got.to_numpy(float), wanted[0], atol=1e-6)


@pytest.mark.parametrize("ahead", [[], [1]])
def test_ends_are_repeated(ahead: list, tmp_path: Path) -> None:
    """
    端の行の値を繰り返して学習した式は, 回の始めの 1 行だけでも, 学習と同じ値で計
    算することを確かめる関数. 使い方の文では, 足りない行にどの値を使うかを伝える

    Parameters
    ----------
    ahead: list
        動きのモデルの正解に使う, 繰り返さない先の行
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = drive_bundle(
        tmp_path, ahead, {"x": ["位置_prev2", "位置_prev1", "位置"]},
        formula="u(x[:, :1] - 2 * x[:, 2:], t) * (x + 1)", width=3,
        held=[-2, -1, 2]
    )
    fresh = pd.DataFrame({"回": ["a", "a", "a", "b"],
                          "位置": [0.1, 0.2, 0.4, 0.8],
                          "速さ": [0.5, 0.6, 0.7, 0.9]})
    seen = torch.tensor([[0.1, 0.1, 0.1], [0.1, 0.1, 0.2],
                         [0.1, 0.2, 0.4], [0.8, 0.8, 0.8]])
    speed = torch.tensor(fresh[["速さ"]].to_numpy(), dtype=torch.float32)
    with torch.no_grad():
        wanted = model(seen, speed).numpy()
    names = [f"求めた値 {n}" for n in (1, 2, 3)]
    for rows, at in ((fresh, slice(None)), (fresh[:1], slice(1)),
                     (fresh[3:], slice(3, None))):
        rows = predict(bundle, rows)
        assert set(rows["status"]) == {"ok"}
        assert np.allclose(rows[names].to_numpy(float), wanted[at],
                           atol=1e-6)
    assert describe_bundle(bundle)["formula"]["sentences"][-1] == (
        "1 件の計算に、続けて記録した 3 行を使います (その行と、前の 2 行)。同じ"
        "回の行を一緒に渡してください。前後の行が足りない所には、渡した行のうち"
        "、同じ回の端の行の値を使います。回の途中の行だけを渡すと、学習したとき"
        "と違う値になります。"
    )


def test_only_needed_rows_are_asked(tmp_path: Path) -> None:
    """
    繰り返す行と繰り返さない行のどちらも使う式では, 繰り返さない行が足りないときだ
    け計算しないことと, それを使い方の文で伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = drive_bundle(
        tmp_path, [1], {"x": ["位置_prev1", "位置", "位置_next1"]},
        formula="u(x[:, :1] - 2 * x[:, 2:], t) * (x + 1)", width=3, held=[-1]
    )
    fresh = pd.DataFrame({"回": ["a"] * 3, "位置": [0.1, 0.2, 0.4],
                          "速さ": [0.5, 0.6, 0.7]})
    rows = predict(bundle, fresh)
    assert [*rows["status"]] == ["ok", "ok", "skipped"]
    assert "この行の後の 1 行も一緒に" in rows["reason"][2]
    told = "".join(describe_bundle(bundle)["formula"]["sentences"])
    assert "後の 1 行が足りない行は計算しません。ほかの行が足りない所には" in told


def test_columns_fit_input(tmp_path: Path) -> None:
    """
    入力が受け取る数と列の数が合わない定義と, 並びの中に無い列がある定義を断る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = drive_bundle(tmp_path, [-1], {"x": ["位置_prev1", "位置"]},
                             formula="u(mean(x, dim=1, keepdim=True), t)")
    spec = load_bundle(bundle).spec
    for source, message in (
        (["位置"], "入力 x (1 行に 2 つの数、列は 1 本) は"),
        (["位置_prev9", "位置"], "入力 x (位置_prev9) の列が"),
        (None, "入力 x (列の名前が無い) の列が")
    ):
        inputs = {**spec["inputs"], "x": {**spec["inputs"]["x"],
                                          "source": source}}
        with pytest.raises(ValueError) as caught:
            make_bundle(tmp_path / "other", {**spec, "inputs": inputs},
                        tmp_path / "dataset", tmp_path / "w.pt")
        assert message in str(caught.value)


# 前の行から作る列の手順, 使う列の名前, 3 行目に入る値
MADE_FROM_BEFORE = {
    "one_hot": ([
        {"op": "neighbor_rows", "columns": ["路面", "位置"], "offsets": [-1],
         "by": ["回"]},
        {"op": "drop_missing", "columns": ["位置_prev1"]},
        {"op": "one_hot", "columns": ["路面_prev1", "路面"]},
    ], "路面_prev1=濡れた", 1.0),
    "datetime_parts": ([
        {"op": "neighbor_rows", "columns": ["日時"], "offsets": [-1, 1],
         "by": ["回"]},
        {"op": "drop_missing", "columns": "日時_next1"},
        {"op": "datetime_parts", "columns": ["日時_prev1", "日時_next1"],
         "parts": ["day"]},
        {"op": "drop_missing"},
    ], "日時_prev1_day", 6.0),
    "impute": ([
        {"op": "neighbor_rows", "columns": ["位置"], "offsets": [-1, 1],
         "by": ["回"]},
        {"op": "impute", "columns": ["位置_prev1", "位置_next1"],
         "strategy": "mean", "indicator": True},
        {"op": "standardize", "columns": ["位置_next1_missing"]},
    ], "位置_prev1_missing", 0.0),
    "condition": ([
        {"op": "neighbor_rows", "columns": ["路面", "位置"], "offsets": [-1],
         "by": ["回"]},
        {"op": "drop_missing", "columns": ["位置_prev1"]},
        {"op": "condition", "column": "路面_prev1", "compare": "==",
         "value": "濡れた", "name": "濡れた所から"},
    ], "濡れた所から", 1.0),
    "neighbor_rows": ([
        {"op": "neighbor_rows", "columns": ["位置"], "offsets": [-1],
         "by": ["回"]},
        {"op": "neighbor_rows", "columns": ["位置_prev1"], "offsets": [-1],
         "by": ["回"]},
        {"op": "drop_missing", "columns": ["位置_prev1_prev1"]},
    ], "位置_prev1_prev1", 0.25),
}


def before_bundle(root: Path, case: str) -> tuple[Path, torch.nn.Module]:
    """
    前の行の値から作った列を使う式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    case: str
        前の行の値から列を作る手順

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    numbers = np.random.default_rng(0)
    pd.DataFrame({
        "回": np.repeat([*"abcd"], 10),
        "日時": pd.date_range("2026-01-01", periods=40),
        "路面": numbers.choice(["乾いた", "濡れた"], 40),
        "位置": numbers.uniform(-1, 1, 40), "速さ": numbers.uniform(-1, 1, 40),
    }).to_csv(root / "drives.csv", index=False)
    steps, source, _ = MADE_FROM_BEFORE[case]
    recipe = {
        "format_version": 1,
        "steps": [*steps, {"op": "drop_columns", "columns": ["回"]}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "drives.csv"), recipe, root / "dataset")
    spec = formula_spec("u(x, t)", [2, 1], {
        name: {"shape": [2, 1], "dtype": "float32", "source": column}
        for name, column in {"x": "速さ", "t": source}.items()
    }, HEAT)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt")

    return root / "bundle", model


@pytest.mark.parametrize("case", MADE_FROM_BEFORE)
def test_made_from_before(tmp_path: Path, case: str) -> None:
    """
    前の行の値から別の名前の列を作って使う式を, 学習と同じ値から計算することを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        前の行の値から列を作る手順

    Returns
    ----------
    None
    """
    bundle, model = before_bundle(tmp_path, case)
    rows = predict(bundle, pd.DataFrame({
        "回": [*"aaa"], "速さ": [0.1, 0.2, 0.3],
        "日時": pd.date_range("2026-03-05", periods=3),
        "路面": ["乾いた", "濡れた", "乾いた"], "位置": [0.25, 0.5, 0.75],
    }))
    assert rows["status"][2] == "ok"
    assert np.allclose(
        rows["求めた値"][2], direct(model, [0.3], [MADE_FROM_BEFORE[case][2]]),
        atol=1e-6
    )

    # 前の行の無い 1 行目は, 学習で除いていれば計算しない. 値を埋めて学習してい
    # れば, 同じ値で埋めて計算する
    if case == "impute":
        assert np.allclose(rows["求めた値"][0], direct(model, [0.1], [1.0]),
                           atol=1e-6)
    else:
        assert "行も一緒に渡してください" in rows["reason"][0]


@pytest.mark.parametrize("case", ["one_hot", "condition"])
def test_first_row_is_skipped(tmp_path: Path, case: str) -> None:
    """
    式が使わない列を渡さなくても, 前の行が無い行を計算しないことを確かめる関数

    学習では, 前の行が無い行を位置の欠損で見分けて除いた. 路面だけを渡すと, その
    行の 0 と 1 の列は全て 0 になり, 学習に無い値から計算されてしまう

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        前の行の値から列を作る手順

    Returns
    ----------
    None
    """
    bundle, model = before_bundle(tmp_path, case)
    fresh = pd.DataFrame({"回": [*"aa"], "速さ": [0.1, 0.2],
                          "路面": ["濡れた", "乾いた"]})
    rows = predict(bundle, fresh)
    assert [*rows["status"]] == ["skipped", "ok"]
    assert "この行の前の 1 行も一緒に" in rows["reason"][0]
    assert np.allclose(rows["求めた値"][1], direct(model, [0.2], [1.0]),
                       atol=1e-6)
    with pytest.raises(ValueError, match="式で使う列 路面 がありません"):
        predict(bundle, fresh[["回", "速さ"]])
