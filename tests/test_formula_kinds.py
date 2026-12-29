"""
測ったデータを表で渡す式に, 種類の番号の代わりに名前を渡すテスト. 学習では, 材質の
ような文字の列を, 種類に付けた番号で計算する
"""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from ml_eda import export_dataset, load_data
from test_formula_bundles import write_run
from test_formula_takes import seen_item
from test_formulas import formula_spec, layer, save_formula

from ml_inference import describe_bundle, make_formula_bundles, predict
from ml_inference.formula_kinds import encoded_kinds

# 番号の順の材質の名前
METALS = ["木", "鉄", "銅"]

# 場所から値を求めるモデルと, 材質ごとの数を掛ける式
PLACED = {"u": {"spec": layer((1,), (1,)), "inputs": ["x"]}}
FORMULA = "u(x) + 10 * 材質"


def metal_bundle(
    root: Path, metals: Optional[list[str]] = None, told: bool = True,
    steps: tuple[dict, ...] = ()
) -> Path:
    """
    場所と材質を表で渡す式の推論パッケージを, 実験から作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    metals: Optional[list[str]] = None
        材質の名前 (省くと METALS)
    told: bool = True
        定義に, データセットの列の名前があるか
    steps: tuple[dict, ...] = ()
        番号に直した後の前処理の手順

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    rows = np.arange(30)
    pd.DataFrame({
        "metal": np.array(metals or METALS)[rows % 3], "place": rows / 30,
        "heat": rows / 10
    }).to_csv(root / "bars.csv", index=False)
    export_dataset(load_data(root / "bars.csv"), {
        "format_version": 1,
        "steps": [{"op": "label_encode", "columns": ["metal"]}, *steps],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, root / "dataset")
    spec = formula_spec(FORMULA, [2, 1], {
        "x": seen_item((rows[:, None] / 30).astype(np.float32)),
        "材質": seen_item((rows[:, None] % 3).astype(np.float32))
    }, PLACED, **({"ui": {"columns": {"材質": "metal"}}} if told else {}))
    save_formula(root, spec)
    rows = make_formula_bundles(root / "made", write_run(root, [spec]),
                                root / "dataset")
    assert rows[0]["bundle"] == "1", rows[0]["reason"]

    return root / "made" / "1"


def test_kinds_are_taken_by_name(tmp_path: Path) -> None:
    """
    種類の名前を書いた表の答えが, 番号を書いた表と同じになり, 学習に無い種類と空の
    行だけを, 渡せる名前を並べた理由で飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ

    Returns
    ----------
    None
    """
    bundle = metal_bundle(tmp_path)
    named = pd.DataFrame({"x": [0.5] * 5,
                          "材質": ["銅", "木", "金", None, "鉄"]})
    result = predict(bundle, named)
    assert result["status"].tolist() == ["ok", "ok", "skipped", "skipped",
                                         "ok"]
    assert result["reason"].tolist()[2:4] == [
        "材質 の列「材質」の値「金」は、学習に使ったデータに無い種類です。渡せる"
        "のは、木、鉄、銅 のどれかか、番号の 0 から 2 です。",
        "材質 の列「材質」が空です。"
    ]
    numbers = predict(bundle, pd.DataFrame({"x": [0.5] * 3,
                                            "材質": [2, 0, 1]}))
    answers = numbers["求めた値"].to_numpy(dtype=float)
    assert result["求めた値"][[0, 1, 4]].tolist() == pytest.approx(answers)
    assert answers[0] - answers[1] == pytest.approx(20)

    # 表に書いた名前は, 結果の表にもそのまま残る
    assert result["材質"].tolist()[:2] == ["銅", "木"]
    takes = describe_bundle(bundle)["formula"]["takes"]
    assert [take.get("kinds") for take in takes] == [None, METALS]


def test_file_and_other_columns_are_read(tmp_path: Path) -> None:
    """
    名前の違う列を選んだときと, CSV のファイルで渡したときも, 種類の名前を読むこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ

    Returns
    ----------
    None
    """
    bundle = metal_bundle(tmp_path)
    file = tmp_path / "new.csv"
    pd.DataFrame({"x": [0.5, 0.5], "metal": ["鉄", "1"]}).to_csv(
        file, index=False
    )
    result = predict(bundle, file, {"takes": {"材質": "metal"}})
    assert result["status"].tolist() == ["ok", "ok"]
    first, second = result["求めた値"]
    assert first == pytest.approx(second)


def test_names_in_numbers_are_names(tmp_path: Path) -> None:
    """
    種類の名前が数の列では, 書いた数を名前とみなすことを確かめる関数. 番号とみなす
    と, 1 が 2 番目の種類になる

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ

    Returns
    ----------
    None
    """
    bundle = metal_bundle(tmp_path, ["1", "2", "3"])
    result = predict(bundle, pd.DataFrame({"x": [0.5] * 4,
                                           "材質": [1, 3, 0, None]}))
    assert result["status"].tolist() == ["ok", "ok", "skipped", "skipped"]
    assert "渡せるのは、1、2、3 のどれかです。" in result["reason"].iloc[2]
    first, second = result["求めた値"][:2]
    assert second - first == pytest.approx(20)


def test_numbers_are_needed_without_names(tmp_path: Path) -> None:
    """
    列の名前が定義に無い, 前に作った実験では, 今までどおり番号だけを受け取ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        作業のディレクトリ

    Returns
    ----------
    None
    """
    bundle = metal_bundle(tmp_path, told=False)
    result = predict(bundle, pd.DataFrame({"x": [0.5] * 2,
                                           "材質": ["銅", 2]}))
    assert result["status"].tolist() == ["skipped", "ok"]
    assert "計算に使える数ではありません。" in result["reason"].iloc[0]


@pytest.mark.parametrize("later, kept", [
    ({"op": "cast", "columns": ["place"], "to": "float"}, True),
    ({"op": "cast", "columns": ["metal"], "to": "float"}, False),
    ({"op": "standardize", "state": {"mean": {"metal": 1.0}}}, False)
])
def test_changed_numbers_have_no_names(later: dict, kept: bool) -> None:
    """
    番号に直した後の手順で値が変わる列は, 番号の順の名前と合わなくなるので, 名前で
    渡せるようにしないことを確かめる関数

    Parameters
    ----------
    later: dict
        番号に直した後の手順
    kept: bool
        名前が残るか

    Returns
    ----------
    None
    """
    steps = [{"op": "label_encode",
              "state": {"categories": {"metal": METALS}}}, later]
    assert encoded_kinds(steps) == ({"metal": METALS} if kept else {})
