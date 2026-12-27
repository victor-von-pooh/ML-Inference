"""
重複とみなされ, 自分と違う行の値で予測した行の数 (copied_rows) と, 重複とみな
した行を自分の値で返さない古い ML-EDA で止めることのテスト
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import test_anomaly_bundle
import test_demand_bundle
import test_price_bundle
import test_uplift_bundle
import torch
import yaml
from conftest import linear_spec
from ml_eda import Dataset, export_dataset, load_data

from ml_inference import (
    forecast, infer, load_bundle, make_anomaly_bundle, make_bundle,
    make_price_bundle, make_uplift_bundle, measure_answers, measure_bundle,
    predict, set_aside_rows, write_result
)

# 日ごとに 1 行だけを残す手順
ONE_A_DAY = {"op": "drop_duplicates", "columns": ["day"]}


def visits(count: int = 30) -> pd.DataFrame:
    """
    日の番号, 気温, 客の数の, 日の順の表を作る関数

    Parameters
    ----------
    count: int = 30
        日の数

    Returns
    ----------
    frame: pd.DataFrame
        day, date (日付), temp, guests の表
    """
    day = np.arange(count)
    frame = pd.DataFrame({
        "day": day, "date": pd.date_range("2026-01-01", periods=count)
        .strftime("%Y-%m-%d"),
        "temp": day + 10.0, "guests": day + 100.0
    })

    return frame


def lagged_bundle(
    tmp_path: Path, steps: list[dict], weight: list[float], bias: float = 0
) -> Path:
    """
    visits の表から, 重みを決めた全結合の 1 層の推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict]
        レシピの手順
    weight: list[float]
        学習に使う列ごとの重み
    bias: float = 0
        足す値

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    source = tmp_path / "train.csv"
    visits().to_csv(source, index=False)
    export_dataset(load_data(source), {
        "format_version": 1, "target": "guests", "task": "forecasting",
        "steps": steps,
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, tmp_path / "ds")
    torch.save({
        "nodes.head.weight": torch.tensor([weight], dtype=torch.float32),
        "nodes.head.bias": torch.tensor([float(bias)]),
    }, tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", linear_spec(len(weight), 1),
                tmp_path / "ds", tmp_path / "w.pt")

    return tmp_path / "bundle"


@pytest.mark.parametrize("lagged", [True, False])
def test_copied_rows_are_counted(tmp_path: Path, lagged: bool) -> None:
    """
    重複を除いてから過去の値の列を作る推論パッケージでは, 残した行の値で予測
    した行の数を返し, 過去の値の列が無ければ自分の値で予測して数も返さない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    lagged: bool
        過去の値の列を作るか

    Returns
    ----------
    None
    """
    # 気温をそのまま答えるモデル
    lag = [{"op": "lag", "columns": ["temp"], "lags": [1]}] * lagged
    bundle = lagged_bundle(tmp_path, [
        ONE_A_DAY, *lag, {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0] + [0.0] * lagged)

    # 3 行目は同じ日で気温が違い, 5 行目は同じ日で気温も同じ
    given = visits(8)
    given.loc[3, ["day", "temp"]] = [2, 50.0]
    given.loc[5, ["day", "temp"]] = [4, 14.0]
    result = infer(bundle, given)
    values = result["frame"]["prediction"]
    assert values[3] == pytest.approx(12 if lagged else 50)
    assert values[5] == pytest.approx(14)
    assert result.get("copied_rows") == (1 if lagged else None)
    assert predict(bundle, given).attrs.get("copied_rows") == (
        1 if lagged else None
    )
    root = write_result(result, tmp_path / "result")
    meta = yaml.safe_load((root / "result.yaml").read_text(encoding="utf-8"))
    assert meta.get("copied_rows") == (1 if lagged else None)

    # 重複の無い表では返さない
    assert "copied_rows" not in infer(bundle, visits(8))


def test_split_rows_are_not_counted(tmp_path: Path) -> None:
    """
    前処理を済ませた分割では, 前処理の後の値がたまたま同じ行も重複とみなさ
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 気温を狭い範囲に切り詰めるので, 多くの行が同じ値になる
    bundle = lagged_bundle(tmp_path, [
        {"op": "drop_duplicates", "columns": ["temp"]},
        {"op": "lag", "columns": ["temp"], "lags": [1]},
        {"op": "drop_missing"},
        {"op": "clip", "columns": ["temp"], "factor": 0},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0, 1.0])
    result = infer(bundle, {"dataset": str(tmp_path / "ds"),
                            "split": "train"})
    assert result["frame"]["temp"].duplicated().any()
    assert (result["frame"]["status"] == "ok").all()
    assert "copied_rows" not in result


def test_skipped_rows_are_not_counted(tmp_path: Path) -> None:
    """
    重複とみなした行でも, 残した行が予測できなければ数えないことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = lagged_bundle(tmp_path, [
        ONE_A_DAY, {"op": "lag", "columns": ["temp"], "lags": [1]},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0, 0.0])

    # 1 行目は前の日が無いので予測できない
    given = visits(8)
    given.loc[1, "day"] = 0
    given.loc[4, "day"] = 3
    result = infer(bundle, given)
    assert result["frame"]["status"].tolist() == ["skipped"] * 2 + ["ok"] * 6
    assert result["copied_rows"] == 1


@pytest.mark.parametrize("column, plain", [("guests", 2), ("temp", 3)])
def test_forecast_counts_only_ahead_rows(
    tmp_path: Path, column: str, plain: int
) -> None:
    """
    何期も先の予測では, 先の行のうち残した行の値で予測した行だけを数える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    column: str
        過去の値を使う列 (客の数なら, 予測した値を次の行の入力に使う)
    plain: int
        順に予測しない推論で数える行の数

    Returns
    ----------
    None
    """
    # 前の日の値 + 1 を答えるモデル
    bundle = lagged_bundle(tmp_path, [
        ONE_A_DAY, {"op": "lag", "columns": [column], "lags": [1]},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [0.0, 1.0], 1)

    # 過去の 2 行と, 先の 5 行のうち 1 行が同じ日で気温が違う
    given = visits(12)
    given.loc[7:, "guests"] = np.nan
    given.loc[[2, 5, 9], "day"] = [1, 4, 8]
    result = infer(bundle, given, forecast=True)
    assert len(result["frame"]) == 5
    assert (result["frame"]["status"] == "ok").all()
    assert result["copied_rows"] == 1
    assert forecast(bundle, given).attrs["copied_rows"] == 1

    # 順に予測しなければ, 前の日の客の数が無い先の行は予測できない
    assert infer(bundle, given)["copied_rows"] == plain

    # 先の行に重複が無ければ返さない
    given.loc[9, "day"] = 9
    assert "copied_rows" not in infer(bundle, given, forecast=True)


def test_filled_rows_are_not_taken_as_copies(tmp_path: Path) -> None:
    """
    予測した値を埋めた後に過去の行と重複しても, 自分の値で予測した先の行は
    数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 客の数の重複を除き, どの行にも 6 行目の客の数と同じ 105 を答えるモデル
    bundle = lagged_bundle(tmp_path, [
        {"op": "drop_duplicates", "columns": ["guests"]},
        {"op": "lag", "columns": ["guests"], "lags": [1]},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [0.0, 0.0], 105)
    given = visits(12)
    given.loc[7:, "guests"] = np.nan
    result = infer(bundle, given, forecast=True)
    assert result["frame"]["prediction"].tolist() == [105] * 5
    assert (result["frame"]["status"] == "ok").all()
    assert "copied_rows" not in result


def test_extended_rows_are_counted(tmp_path: Path) -> None:
    """
    先の行を足す推論でも, 渡した行のうち残した行の値で予測した行を数える
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = lagged_bundle(tmp_path, [
        {"op": "drop_duplicates", "columns": ["date"]},
        {"op": "lag", "columns": ["temp"], "lags": [1], "time": "date",
         "freq": "1D"},
        {"op": "drop_columns", "columns": ["day", "date", "temp"]}
    ], [1.0])
    given = visits(9)
    given.loc[8, ["date", "temp"]] = [given.loc[7, "date"], 60.0]
    result = infer(bundle, given, extend=True)
    assert result["added_rows"] == 1
    assert result["copied_rows"] == 1


def ranked_case(
    tmp_path: Path, kind: str
) -> tuple[Path, pd.DataFrame, str, str]:
    """
    異常の度合い, 効果, 値段, 需要の推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        推論パッケージの種類

    Returns
    ----------
    case: tuple[Path, pd.DataFrame, str, str]
        推論パッケージのディレクトリ, 推論する表, 行ごとに違う列の名前, 値を
        変えてよい列の名前
    """
    path = tmp_path / "bundle"
    if kind == "anomaly":
        frame, key, column = (
            test_anomaly_bundle.sensor_rows().drop(columns=["is_anomaly"]),
            "reading_id", "temp"
        )
        raw = tmp_path / "readings.csv"
        test_anomaly_bundle.sensor_rows().to_csv(raw, index=False)
        make_anomaly_bundle(path, test_anomaly_bundle.write_anomaly_run(
            tmp_path / "work", raw, "distance"
        ))
    elif kind == "uplift":
        frame = test_uplift_bundle.coupon_rows("binary")
        key, column = "customer_id", "visits"
        make_uplift_bundle(path, test_uplift_bundle.write_uplift_run(
            tmp_path / "work",
            test_uplift_bundle.raw_table(tmp_path, "binary"), "binary"
        ))
    elif kind == "price":
        frame = test_price_bundle.sales_rows(False)
        key, column = "record_id", "weekday"
        make_price_bundle(path, test_price_bundle.write_price_run(
            tmp_path / "work", test_price_bundle.raw_table(tmp_path, False),
            False
        ))
    else:
        frame = test_demand_bundle.daily_rows(False)
        key, column = "record_id", "category"
        test_demand_bundle.made_bundle(tmp_path, False)
    case = (path, frame, key, column)

    return case


@pytest.mark.parametrize("kind", ["anomaly", "uplift", "price", "demand"])
def test_ranked_bundles_count_copied_rows(tmp_path: Path, kind: str) -> None:
    """
    異常の度合い, 効果, 値段, 需要の推論パッケージでも, 残した行の値で予測
    した行の数を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        推論パッケージの種類

    Returns
    ----------
    None
    """
    # 前処理の先頭に, id の重複を除く手順と過去の値の手順を足す
    path, frame, key, column = ranked_case(tmp_path, kind)
    bundle = load_bundle(path)
    recipe = bundle.cache[f"{kind}_dataset"].recipe
    recipe["steps"] = [
        {"op": "drop_duplicates", "columns": [key]},
        {"op": "lag", "columns": [column], "lags": [1],
         "state": {"columns": [column]}},
        *recipe["steps"]
    ]
    assert "copied_rows" not in infer(bundle, frame)

    # 需要は商品ごとの最後の日の行だけを予測する
    last = test_demand_bundle.DAYS - 1 if kind == "demand" else 7
    rows = np.array([1, 3, last])
    frame.loc[rows, key] = frame.loc[rows - 1, key].tolist()
    frame.loc[rows, column] += 1
    result = infer(bundle, frame)
    assert result["copied_rows"] == (1 if kind == "demand" else 3)


@pytest.mark.parametrize("written", [False, True])
def test_measured_copies_are_counted(tmp_path: Path, written: bool) -> None:
    """
    評価のデータを測ると, 別の行の値で予測した行もその予測のまま測り, 測った
    件のうちの数を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    written: bool
        表ではなくファイルの場所を渡すか

    Returns
    ----------
    None
    """
    # 気温をそのまま答えるモデル. 学習に使った日 (0 から 29) は 1 行目だけ
    bundle = lagged_bundle(tmp_path, [
        ONE_A_DAY, {"op": "lag", "columns": ["temp"], "lags": [1]},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0, 0.0])
    given = visits(48).iloc[[28, *range(38, 48)]].reset_index(drop=True)

    # 2 行目と 3 行目は 1 つ前の行と同じ日で気温が違い, 5 行目は気温も同じ.
    # 9 行目も同じ日だが正解が無い
    for row, temp in ((2, 70.0), (3, 80.0), (5, 51.0), (9, 90.0)):
        given.loc[row, ["day", "temp"]] = [given.loc[row - 1, "day"], temp]
    given.loc[9, "guests"] = np.nan
    source: Any = given
    if written:
        # ファイルは日付の新しい順に書く (読むと日付の順に並ぶ)
        source = tmp_path / "given.csv"
        given[::-1].to_csv(source, index=False)
    result = measure_bundle(bundle, source, "mae")
    assert result["copied_rows"] == 2
    assert result["left_out"] == {"failed": 1, "unlabeled": 1, "learned": 0}
    errors = {item["id"]: item["values"]["mae"][0]
              for item in result["items"]}
    temps = given["temp"].tolist()
    assert errors == {str(10 - row if written else row): pytest.approx(abs(
        temps[1 if row in (2, 3) else row] - given.loc[row, "guests"]
    )) for row in (1, 2, 3, 4, 5, 6, 7, 8, 10)}

    # 重複の無い表と, 答えを測った結果には入れない
    plain = visits(48).iloc[38:].reset_index(drop=True)
    assert "copied_rows" not in measure_bundle(bundle, plain, "mae")
    assert "copied_rows" not in measure_answers(
        given, "temp", "mae", target="guests"
    )


def test_learned_copies_are_not_counted(tmp_path: Path) -> None:
    """
    学習に使った件は測らないので, 別の行の値で予測しても数えないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = lagged_bundle(tmp_path, [
        ONE_A_DAY, {"op": "lag", "columns": ["temp"], "lags": [1]},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0, 0.0])

    # 学習に使った行の前に, 同じ日で気温の違う行を足す
    given = visits(30)
    added = given.assign(temp=given["temp"] + 50, guests=given["guests"] + 1)
    given = pd.concat([added, given]).sort_values("day", kind="stable")
    given = given.reset_index(drop=True)
    assert infer(bundle, given)["copied_rows"] == 29
    result = measure_bundle(bundle, given, "mae")
    learned = result["left_out"]["learned"]
    assert learned > 20
    assert result.get("copied_rows", 0) == 29 - learned


@pytest.fixture
def old_ml_eda(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    前処理の結果に copied を付けない, 古い ML-EDA にする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替える道具

    Returns
    ----------
    None
    """
    original = Dataset.transform

    def transform(
        self: Dataset, frame: pd.DataFrame, **options: Any
    ) -> pd.DataFrame:
        result = original(self, frame, **options)
        result.attrs.pop("copied", None)

        return result

    monkeypatch.setattr(Dataset, "transform", transform)


@pytest.mark.usefixtures("old_ml_eda")
@pytest.mark.parametrize("lagged", [True, False])
def test_old_ml_eda_is_refused(tmp_path: Path, lagged: bool) -> None:
    """
    重複とみなした行が別の行の値で予測される推論パッケージでは, ML-EDA が
    古いと, 起きることと直し方の分かる文で止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    lagged: bool
        過去の値の列を作り, その前と後ろで重複を除くか

    Returns
    ----------
    None
    """
    lag = [
        ONE_A_DAY, {"op": "lag", "columns": ["temp"], "lags": [1]}
    ] * lagged
    steps = [
        {"op": "cast", "columns": ["temp"], "to": "float"}, *lag, ONE_A_DAY,
        {"op": "drop_columns", "columns": ["day", "date"]}
    ]
    bundle = lagged_bundle(tmp_path, steps, [1.0] + [0.0] * lagged)
    refused = "別の行の値で予測されて.*ML-EDA を新しくしてから"
    given = visits(8)
    for run in (
        lambda: predict(bundle, given), lambda: infer(bundle, given),
        lambda: measure_bundle(bundle, given, "mae")
    ):
        with pytest.raises(ValueError, match=refused):
            run()

    # 1 行の値のせいで 1 行ずつかけ直すときも, 行ごとの理由には替えない
    if lagged:
        return
    words = given.assign(temp=[*given["temp"][:-1], "不明"])
    with pytest.raises(ValueError, match=refused):
        predict(bundle, words)

    # 取り分けも, 評価に使える行が無いという理由には替えない
    with pytest.raises(ValueError, match=refused):
        set_aside_rows(bundle, tmp_path / "train.csv", tmp_path / "to")
    assert not (tmp_path / "to").exists()


@pytest.mark.usefixtures("old_ml_eda")
def test_old_ml_eda_is_enough_before_lag(tmp_path: Path) -> None:
    """
    過去の値の列を作る前に重複を除く推論パッケージは, ML-EDA が新しくても
    残した行の値で予測するので, 古くても止めないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = lagged_bundle(tmp_path, [
        ONE_A_DAY, {"op": "lag", "columns": ["temp"], "lags": [1]},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0, 0.0])

    # 4 行目は 3 行目と同じ日で気温が違う. 1 行目は過去の値が無い
    given = visits(38).iloc[30:].reset_index(drop=True)
    given.loc[4, ["day", "temp"]] = [given.loc[3, "day"], 90.0]
    result = infer(bundle, given)
    temps = [*given["temp"][1:4], given.loc[3, "temp"], *given["temp"][5:]]
    assert result["frame"]["prediction"][1:].tolist() == pytest.approx(temps)
    assert measure_bundle(bundle, given, "mae")["left_out"]["failed"] == 1

    # 残した行の値で予測した行の数は, 古い ML-EDA では分からない
    assert "copied_rows" not in result


@pytest.mark.usefixtures("old_ml_eda")
def test_old_ml_eda_is_enough_without_duplicates(tmp_path: Path) -> None:
    """
    重複を除く手順の無い推論パッケージは, ML-EDA が古くても, これまでどおり
    予測し, 測り, 取り分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = lagged_bundle(tmp_path, [
        {"op": "filter_rows", "column": "temp", "compare": "<", "value": 47},
        {"op": "drop_columns", "columns": ["day", "date"]}
    ], [1.0])
    given = visits(40)
    result = infer(bundle, given)
    assert result["frame"]["status"].tolist() == ["ok"] * 37 + ["skipped"] * 3
    assert result["frame"]["prediction"][:37].tolist() == pytest.approx(
        given["temp"][:37].tolist()
    )
    assert measure_bundle(bundle, given[30:], "mae")["left_out"] == {
        "failed": 3, "unlabeled": 0, "learned": 0
    }
    result = set_aside_rows(bundle, tmp_path / "train.csv", tmp_path / "to")
    assert "全ての行を学習か検証に使っている" in result["reason"]


@pytest.mark.usefixtures("old_ml_eda")
@pytest.mark.parametrize("kind", ["anomaly", "uplift", "price", "demand"])
def test_ranked_bundles_refuse_old_ml_eda(tmp_path: Path, kind: str) -> None:
    """
    異常の度合い, 効果, 値段, 需要の推論パッケージも, 重複を除く手順がある
    ときだけ, 古い ML-EDA で止めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        推論パッケージの種類

    Returns
    ----------
    None
    """
    path, frame, key, _ = ranked_case(tmp_path, kind)
    bundle = load_bundle(path)
    assert infer(bundle, frame)["summary"]
    recipe = bundle.cache[f"{kind}_dataset"].recipe
    steps = recipe["steps"]

    # 需要のレシピには過去の値の手順があるので, その後ろで重複を除く
    place = max((index + 1 for index, spec in enumerate(steps)
                 if spec["op"] == "lag"), default=0)
    recipe["steps"] = [
        *steps[:place], {"op": "drop_duplicates", "columns": [key]},
        *steps[place:]
    ]
    with pytest.raises(ValueError, match="ML-EDA を新しくしてから"):
        infer(bundle, frame)
