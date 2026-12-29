"""
渡した表の列が, 学習に使った行の値の範囲の外かを伝えるテスト
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import linear_spec, save_weights
from ml_eda import export_dataset, load_data
from ml_modelcontrol.formula import seen
from test_formula_beside import ANGLE, IMAGE, shots_bundle, write_shots
from test_formula_columns import FRESH, SCALED, room_bundle

from ml_inference import infer, load_bundle, make_bundle, predict
from ml_inference.table_ranges import (
    END_MARGIN, SPREAD_MARGIN, column_ranges, compare_columns, joined_names,
    number_range
)


@pytest.mark.parametrize("steps", [None, SCALED])
def test_far_rows_of_a_formula_are_told(
    tmp_path: Path, steps: list
) -> None:
    """
    表の列を渡す式で, 学習の範囲から大きく外れた行に列の名前が付き, 文でも伝える
    ことを確かめる関数

    前処理で値の大きさを変えていても, 渡した表のままの値で比べる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list
        前処理の手順

    Returns
    ----------
    None
    """
    bundle, _ = room_bundle(tmp_path, steps=steps)
    assert "outside" not in predict(bundle, FRESH)
    result = infer(bundle, FRESH)
    assert result["summary"]["outside"] == 0
    assert result["outside_sentences"] == []

    # 面積は 80 まで, 距離は 20 分までで学習した. 値の無い行は計算しない
    far = pd.DataFrame({"area": [30.0, 3000.0, 3000.0, np.nan],
                        "walk": [5.0, 5.0, 60.0, 60.0]})
    result = infer(bundle, far)
    assert list(result["frame"]["outside"]) == ["", "area", "area、walk", ""]
    assert result["summary"]["outside"] == 2
    told, = result["outside_sentences"]
    assert result["sentences"][0] == told
    assert told.startswith("計算した行のうち 2 行に、学習した値の範囲の外の列が")
    assert "area (学習では " in told and "外れた値は 3,000)" in told
    assert told.index("area (") < told.index("walk (")

    # 正解の列は渡さなくてよいので, 比べない
    assert set(column_ranges(load_bundle(bundle))) == {"area", "walk"}


def test_range_comes_from_the_rows_used_to_train(tmp_path: Path) -> None:
    """
    範囲は学習用の分割の行だけから取り, 予測の列と目的の列の前処理に依らないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)

    # 学習に使った行を「量」で見分ける. 小数は CSV から読み直すと最後の桁が変わる
    # ことがあるので, 重ならない整数にする
    frame = pd.DataFrame({
        "熱": 300 + 10 * rng.normal(size=80), "印": rng.integers(0, 2, 80),
        "種類": rng.integers(0, 5, 80), "店": rng.choice(["東", "西"], 80),
        "日": pd.date_range("2026-01-01", periods=80).astype(str),
        "量": rng.permutation(80) + 100
    })
    frame.to_csv(tmp_path / "rows.csv", index=False)
    recipe = {
        "format_version": 1, "target": "量", "task": "regression",
        "steps": [{"op": "datetime_parts", "columns": ["日"],
                   "parts": ["month"]},
                  {"op": "one_hot", "columns": ["店"]},
                  {"op": "standardize", "columns": ["熱"]}],
        "split": {"method": "random", "valid": 0.3, "seed": 0}
    }
    export_dataset(load_data(tmp_path / "rows.csv"), recipe,
                   tmp_path / "dataset")
    train = pd.read_parquet(tmp_path / "dataset/train.parquet")
    spec = linear_spec(len(train.columns) - 1, 1)
    make_bundle(tmp_path / "bundle", spec, tmp_path / "dataset",
                save_weights(spec, tmp_path / "w.pt"))
    bundle = load_bundle(tmp_path / "bundle")

    # 種類の番号, 0 と 1 の印, 文字, 日時では比べない
    ranges = column_ranges(bundle)
    used = frame["熱"][frame["量"].isin(train["量"])]
    assert len(used) == len(train) < len(frame)
    assert ranges == {"熱": pytest.approx((used.min(), used.max()))}

    fresh = frame.head(3).assign(熱=[300.0, 30.0, 300.0], 種類=[1, 1, 99])
    result = infer(bundle, fresh)
    assert list(result["frame"]["outside"]) == ["", "熱", ""]
    assert result["summary"]["outside"] == 1
    assert result["sentences"][1:2] == result["outside_sentences"]

    # 前処理を済ませた分割の値は, 前処理の前の範囲と比べない
    split = {"dataset": str(tmp_path / "dataset"), "split": "valid"}
    assert "outside" not in predict(bundle, split)


def test_column_beside_photos_has_a_range(tmp_path: Path) -> None:
    """
    写真と一緒に置いた表の列は文字のまま読まれるが, 前処理で数にする列なら, 種類が
    少なくても範囲と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = shots_bundle(
        tmp_path, "E(image) * F(angle / 100)", [2], {**IMAGE, **ANGLE}
    )
    entry = load_bundle(bundle).dataset.info["written"]["columns"]["角度"]
    assert entry["type"] == "text" and number_range(entry) is None
    values = [float(value) for value in entry["values"]]
    assert column_ranges(load_bundle(bundle)) == {
        "角度": (min(values), max(values))
    }

    fresh = write_shots(tmp_path / "fresh", 3, 7)
    table = pd.read_csv(fresh / "metadata.csv")
    table["角度"] = [90.0, 9000.0, 90.0]
    table.to_csv(fresh / "metadata.csv", index=False)
    assert [*predict(bundle, fresh)["outside"]] == ["", "角度", ""]


@pytest.mark.parametrize("entry, ends", [
    ({"type": "integer", "kinds": 63, "min": 18, "max": 80}, (18, 80)),
    ({"type": "float", "kinds": 3, "values": [0.5, 1.0, 2.0]}, (0.5, 2)),
    # 文字で読んだ列も, 数に直す前処理があれば範囲がある
    ({"type": "text", "kinds": 90, "min": 1.5, "max": 9.0}, (1.5, 9)),
    # 種類の番号と印
    ({"type": "integer", "kinds": 3, "values": [0, 1, 2]}, None),
    ({"type": "float", "missing": True, "kinds": 2, "values": [0.0, 1.0]},
     None),
    ({"type": "text", "kinds": 2, "values": ["0.5", "1.5"]}, None),
    ({"type": "boolean", "kinds": 2, "values": [False, True]}, None),
    # 日時と, 値の書いていない列
    ({"type": "datetime", "kinds": 90, "min": "2026-01-01 00:00:00",
      "max": "2026-03-01 00:00:00"}, None),
    ({"type": "text", "kinds": 90, "min": "2026-01-01 00:00:00",
      "max": "2026-03-01 00:00:00"}, None),
    ({"type": "integer", "kinds": 90}, None), ({"type": "float"}, None)
])
def test_only_measured_amounts_have_a_range(entry: dict, ends: tuple) -> None:
    """
    大きさを比べる数の列だけに範囲があることを確かめる関数

    Parameters
    ----------
    entry: dict
        列の記録
    ends: tuple
        範囲. 比べない列なら None

    Returns
    ----------
    None
    """
    assert number_range(entry) == ends


def test_farthest_columns_are_named_first() -> None:
    """
    外れた列が多いときは, 外れ方の大きい順に 3 本まで名前を出し, 残りは数だけを
    伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = [f"列{number}" for number in range(40)]
    ranges = {name: (0.0, 1.0) for name in names}
    frame = pd.DataFrame([[10.0 + place for place in range(40)],
                          [0.5] * 40, [1.2] * 40, [99.0] * 40],
                         columns=names)
    keep = np.array([True, True, True, False])
    outside, (told,) = compare_columns(ranges, frame, keep)
    assert outside[0] == names[::-1]
    assert outside[1:] == [[], [], []]
    assert joined_names(outside)[0] == "列39、列38、列37、ほか 37 列"
    assert "列39 (学習では 0〜1、外れた値は 49)、" in told
    assert " と、ほかの 37 列です。" in told and "列36" not in told
    assert len(told) < 250


def test_column_of_one_value_and_words() -> None:
    """
    学習で 1 つの値しか無かった列は値の大きさで比べ, 数でない値と, 渡した表に無い
    列は比べないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    ranges = {"圧": (101.3, 101.3), "零": (0.0, 0.0), "無い列": (0.0, 1.0)}
    frame = pd.DataFrame({"圧": ["101.3", "105", "150", "不明"],
                          "零": [0.0, 0.0, 0.0, 0.1]})
    outside, _ = compare_columns(ranges, frame, np.ones(4, dtype=bool))
    assert outside == [[], [], ["圧"], ["零"]]
    assert compare_columns({}, frame, np.ones(4, dtype=bool)) == (
        [[], [], [], []], []
    )


def test_margins_match_the_values_of_a_formula() -> None:
    """
    外れたとみなす境目が, 式のモデルの途中の値を比べるときと同じことを確かめる関数

    同じ値を表の列で渡しても, 途中の名前で渡しても, 伝わり方を同じにするため

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert SPREAD_MARGIN == seen.SPREAD_MARGIN
    assert END_MARGIN == seen.END_MARGIN
