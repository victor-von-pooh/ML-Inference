from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import linear_spec, save_weights
from ml_eda import Data, export_dataset, load_data
from ml_modelcontrol import build_model
from test_demand_bundle import daily_rows, write_demand_run

from ml_inference import (
    explain_rows, forecast, infer, load_bundle, make_bundle,
    make_demand_bundle, predict, read_source, remeasure
)
from ml_inference.shaped import SHAPED, check_row_marks, shaped_sentence

# 需要の記録の表を整える手順 (同じ商品の同じ日の行をまとめ, 記録の無い日を
# 0 で埋める)
DEMAND_SHAPE = [
    {"op": "aggregate_rows", "by": ["product_id", "date"],
     "columns": ["units"], "time": "date"},
    {"op": "fill_dates", "by": ["product_id"], "time": "date",
     "columns": ["units"]},
]

# 店ごとの日ごとの売上の表を整える手順
SALES_SHAPE = [
    {"op": "aggregate_rows", "by": ["shop", "date"],
     "columns": ["visitors", "sales"], "time": "date"},
    {"op": "fill_dates", "by": ["shop"], "time": "date",
     "columns": ["visitors", "sales"]},
]


def demand_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    外で整えた需要の記録と, 同じ記録を整える前の形にした表を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    tables: tuple[pd.DataFrame, pd.DataFrame]
        外で整えた表 (1 日 1 行, 記録の無い日の販売数は 0) と, 整える前の
        表 (同じ日を 2 行に分けた行と, 販売数 0 の日を抜いた表)
    """
    # 途中の日の販売数を 0 にした記録 (最初と最後の日は残す)
    clean = daily_rows(False).drop(columns=["record_id"])
    day = clean.groupby("product_id").cumcount()
    zero = (day % 9 == 4) & (day < day.max() - 1)
    clean.loc[zero, "units"] = 0.0

    # 販売数 0 の日を抜き, 販売数が 2 以上の行の 3 つに 1 つを 2 行に分ける
    raw = clean[~zero].copy()
    split = (raw["units"] >= 2) & (np.arange(len(raw)) % 3 == 0)
    first = raw[split].copy()
    first["units"] = 1.0
    raw.loc[split, "units"] -= 1.0
    raw = pd.concat([raw, first]).sort_index(kind="stable")
    tables = (clean.reset_index(drop=True), raw.reset_index(drop=True))

    return tables


def sales_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    外で整えた店ごとの日ごとの売上と, 整える前の取引の表を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    tables: tuple[pd.DataFrame, pd.DataFrame]
        外で整えた表と, 1 日を時刻のある 2 行に分け, 売上の無い日を
        抜いた表
    """
    # 2 店の 30 日の売上 (途中の日を 0 に)
    rng = np.random.default_rng(3)
    rows = []
    for shop in ("東", "西"):
        for number, day in enumerate(pd.date_range("2026-03-01",
                                                   periods=30)):
            empty = number % 7 == 3
            rows.append({
                "shop": shop, "date": day.strftime("%Y-%m-%d"),
                "visitors": 0.0 if empty else float(rng.integers(4, 40)),
                "sales": 0.0 if empty else float(rng.integers(100, 900)),
            })
    clean = pd.DataFrame(rows)

    # 取引の表 (時刻のある 2 行に分け, 売上の無い日は記録が無い)
    kept = clean[clean["sales"] > 0]
    morning = kept.assign(
        date=kept["date"] + " 09:30", visitors=kept["visitors"] - 1,
        sales=kept["sales"] - 50
    )
    evening = kept.assign(date=kept["date"] + " 18:10", visitors=1.0,
                          sales=50.0)
    raw = pd.concat([morning, evening]).sort_index(kind="stable")
    tables = (clean, raw.reset_index(drop=True))

    return tables


def sales_bundle(tmp_path: Path, shape: bool, log: bool = False) -> Path:
    """
    店ごとの日ごとの売上を回帰する推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shape: bool
        整える前の取引の表から, 表を整える手順のあるレシピで学ぶか (偽なら
        外で整えた表から, 手順の無いレシピで学ぶ)
    log: bool = False
        来店数に対数をかけるか

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    # 日付と店を落として来店数から売上を当てる
    clean, raw = sales_tables()
    source = tmp_path / ("raw.csv" if shape else "clean.csv")
    (raw if shape else clean).to_csv(source, index=False)
    recipe = {
        "format_version": 1, "target": "sales", "task": "regression",
        "steps": [
            *(SALES_SHAPE if shape else []),
            {"op": "drop_columns", "columns": ["shop", "date"]},
            *([{"op": "log", "columns": ["visitors"]}] if log else []),
            {"op": "standardize", "columns": ["visitors", "sales"]},
        ],
        "split": {"method": "random", "valid": 0.2, "test": 0.1, "seed": 0},
    }
    dataset = tmp_path / f"dataset_{int(shape)}"
    export_dataset(load_data(source), recipe, dataset)
    spec = linear_spec(1, 1)
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / f"bundle_{int(shape)}"
    make_bundle(path, spec, dataset, weights)

    return path


def test_table_rows_follow_shaped_table(tmp_path: Path) -> None:
    """
    表を整える手順のある推論パッケージで, 整える前の表の予測が外で整えた表
    の予測と同じ行と値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 整える前の表と外で整えた表の予測
    clean, raw = sales_tables()
    path = sales_bundle(tmp_path, True)
    shaped = predict(path, raw)
    outside = predict(path, clean)
    assert len(raw) != len(clean)
    assert len(shaped) == len(clean)
    assert (shaped["status"] == "ok").all()
    assert shaped["shop"].tolist() == clean["shop"].tolist()
    assert np.allclose(shaped["sales"], clean["sales"])
    assert np.allclose(shaped["prediction"], outside["prediction"])
    assert shaped.attrs[SHAPED] == {
        "steps": ["aggregate_rows", "fill_dates"], "input": len(raw),
        "rows": len(clean),
    }

    # 予測は整えた表に 1 度だけ前処理をかけた値 (整えた記録付きの Data
    # で渡し, もう一度は整えない)
    bundle = load_bundle(path)
    frame = bundle.dataset.shape(raw)
    expected = predict(path, Data(kind="table", frame=frame,
                                  source={SHAPED: shaped.attrs[SHAPED]}))
    assert np.allclose(shaped["prediction"], expected["prediction"])

    # 結果の文と記録, 行ごとの理由も整えた後の行
    result = infer(path, raw)
    assert result[SHAPED]["rows"] == len(clean)
    assert any(
        f"渡した {len(raw):,} 行を {len(clean):,} 行に整えてから" in s
        for s in result["sentences"]
    )
    reasons = explain_rows(path, raw, repeats=2)
    assert len(reasons["frame"]) == len(clean)

    # 行ごとの目印は整えた後の行の数で渡す
    with pytest.raises(
        ValueError,
        match="数える行の目印 count の数 .*。数える行の目印 count を、"
    ):
        remeasure(path, raw, count=[True] * len(raw), write=False)
    shaped_rows = read_source(load_bundle(path), raw).frame
    assert len(shaped_rows) == len(clean)
    measured = remeasure(path, raw, count=[True] * len(clean), write=False)
    assert measured["rows"] > 0


def test_shaped_sentence() -> None:
    """
    整えた記録の文が, 行の集計の有無で元の列の値の言い方を変えることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 集計と 0 埋め, 0 埋めだけ, 整えていない記録
    both = shaped_sentence({"steps": ["aggregate_rows", "fill_dates"],
                            "input": 1000, "rows": 320})
    assert both == (
        "前処理の「行の集計」と「記録の無い日の 0 埋め」で、渡した 1,000 "
        "行を 320 行に整えてから予測しました。結果の表の行は整えた後の行"
        "で、元の列の値も集計した値です。"
    )
    filled = shaped_sentence({"steps": ["fill_dates"], "input": 90,
                              "rows": 100})
    assert filled is not None and filled.endswith(
        "記録の無い日の行も入っています。"
    )
    assert shaped_sentence(None) is None


def test_table_rows_skip_bad_shaped_rows(tmp_path: Path) -> None:
    """
    整えた後の 1 行の値で前処理の全体が失敗したときは, 整えた後の行ごとに
    かけ直し, その行だけを理由付きで飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 日の来店数の合計が負になる取引 (その日だけ対数を取れない)
    clean, raw = sales_tables()
    path = sales_bundle(tmp_path, True, log=True)
    raw.loc[0, "visitors"] = -1000.0
    result = predict(path, raw)
    outside = predict(path, clean)
    assert len(result) == len(clean)
    assert result.loc[0, "status"] == "skipped"
    assert "前処理できません" in result.loc[0, "reason"]
    ok = result["status"] == "ok"
    assert ok.sum() == len(clean) - 1
    assert np.allclose(result.loc[ok, "prediction"],
                       outside.loc[ok, "prediction"])


def test_shape_error_names_the_step(tmp_path: Path) -> None:
    """
    表を整える手順が失敗したときは, 整えずに進まず, 手順の名前を挙げた
    エラーで止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 来店数が数でない取引の行 (その日の来店数の集計が失敗する)
    clean, raw = sales_tables()
    path = sales_bundle(tmp_path, True)
    raw = raw.astype({"visitors": object})
    raw.loc[0, "visitors"] = "不明"
    with pytest.raises(ValueError, match="行の集計"):
        predict(path, raw)


def test_table_without_shape_steps_is_unchanged(tmp_path: Path) -> None:
    """
    表を整える手順の無い推論パッケージは, 渡した表の行のまま予測し,
    整えた記録を持たないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 行の数と並び, 前処理を 1 度かけた値
    clean, raw = sales_tables()
    path = sales_bundle(tmp_path, False)
    result = predict(path, clean)
    assert len(result) == len(clean)
    assert SHAPED not in result.attrs
    bundle = load_bundle(path)
    frame = bundle.dataset.transform(clean)
    assert frame.index.tolist() == list(range(len(clean)))
    inferred = infer(path, clean)
    assert SHAPED not in inferred
    assert not any("整えてから" in s for s in inferred["sentences"])


def test_demand_orders_follow_shaped_table(tmp_path: Path) -> None:
    """
    同じ日の行が重なり記録の無い日もある需要の記録で学んだ推論パッケージ
    で, 整える前の記録の発注の数が外で整えた記録の発注の数と同じになる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 整える前の記録で学んだ実験と, 元の表で照合した推論パッケージ
    clean, raw = demand_tables()
    source = tmp_path / "raw.csv"
    raw.to_csv(source, index=False)
    run = write_demand_run(tmp_path / "work", source, False,
                           shape=DEMAND_SHAPE)
    info = make_demand_bundle(tmp_path / "bundle", run, data=raw)
    assert info["demand"]["check"]["agreement"] == 1.0
    path = tmp_path / "bundle"

    # 整える前の記録と外で整えた記録の予測と発注の数
    shaped = predict(path, raw)
    outside = predict(path, clean)
    assert len(raw) != len(clean)
    assert shaped["product_id"].tolist() == outside["product_id"].tolist()
    assert shaped["order_date"].tolist() == outside["order_date"].tolist()
    assert (shaped["status"] == "ok").all()
    levels = [c for c in shaped.columns if c.startswith("q:")]
    assert np.allclose(shaped[levels], outside[levels])
    assert np.allclose(shaped["previous_demand"], outside["previous_demand"])
    assert shaped.attrs[SHAPED]["input"] == len(raw)
    assert shaped.attrs[SHAPED]["rows"] == len(clean)
    ordered = infer(path, raw)
    expected = infer(path, clean)
    assert ordered["frame"]["order"].tolist() == (
        expected["frame"]["order"].tolist()
    )
    assert any("整えてから" in s for s in ordered["sentences"])


def count_bundle(tmp_path: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """
    取引の表を日ごとの件数にし, 1 日前の件数で当てる推論パッケージを作る
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    found: tuple[Path, pd.DataFrame, pd.DataFrame]
        推論パッケージのディレクトリ, 取引の表, 外で数えた日ごとの件数の
        表 (shop, date, n. 取引の無い日は 0)
    """
    # 2 店の 60 日の取引 (1 日 0 件の日もある)
    rng = np.random.default_rng(0)
    rows, counts = [], []
    for shop in ("a", "b"):
        for day in pd.date_range("2026-01-01", periods=60):
            number = int(rng.poisson(3))
            counts.append({"shop": shop, "date": day, "n": number})
            rows.extend({"shop": shop, "n": 1,
                         "date": f"{day:%Y-%m-%d} {9 + hour % 10:02d}:00"}
                        for hour in range(number))
    raw = pd.DataFrame(rows)
    counted = pd.DataFrame(counts)
    source = tmp_path / "raw.csv"
    raw.to_csv(source, index=False)

    # 件数の集計と 0 埋め, 1 日前の件数 (重み 1 で, 予測は 1 日前の件数)
    recipe = {
        "format_version": 1, "target": "n", "task": "forecasting",
        "steps": [
            {"op": "aggregate_rows", "by": ["shop", "date"],
             "columns": ["n"], "how": "count", "time": "date"},
            {"op": "fill_dates", "by": ["shop"], "time": "date",
             "columns": ["n"]},
            {"op": "lag", "columns": ["n"], "lags": [1], "by": ["shop"],
             "time": "date"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["shop", "date"]},
        ],
        "split": {"method": "random", "valid": 0.3, "seed": 0},
    }
    export_dataset(load_data(source), recipe, tmp_path / "count_dataset")
    spec = linear_spec(1, 1)
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.fill_(1.0)
        model.nodes["head"].bias.zero_()
    torch.save(model.state_dict(), tmp_path / "count.pt")
    path = tmp_path / "count_bundle"
    make_bundle(path, spec, tmp_path / "count_dataset",
                tmp_path / "count.pt")
    found = (path, raw, counted)

    return found


def test_count_recipe_is_shaped_once(tmp_path: Path) -> None:
    """
    個数の集計 (how: count) のレシピで, 推論, 何期も先の予測, 行ごとの
    理由, 何期も先の予測誤差の測り直しが, 表を 1 度だけ整えることを
    確かめる関数 (2 度整えると件数が全て 1 になる)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 件数の列は外で数えた件数, 予測は同じ店の 1 日前の件数
    path, raw, counted = count_bundle(tmp_path)
    result = predict(path, raw)
    assert len(result) == len(counted)
    assert result["n"].tolist() == counted["n"].tolist()
    previous = counted.groupby("shop")["n"].shift(1)
    ok = (result["status"] == "ok").to_numpy()
    assert ok.sum() == len(counted) - 2
    assert np.allclose(result.loc[ok, "prediction"], previous[ok])

    # 何期も先の予測と行ごとの理由も件数を変えない
    ahead = forecast(path, raw)
    assert ahead["n"].tolist() == counted["n"].tolist()
    reasons = explain_rows(path, raw, repeats=2)
    assert reasons["frame"]["n"].tolist() == counted["n"].tolist()

    # 期ごとの予測誤差が空にならない
    measured = remeasure(path, raw, horizon=3, write=False)
    assert measured["uncertainty"]["steps"]["rows"]


def test_shaped_sentence_same_rows() -> None:
    """
    整えても行の数が変わらなかったときの文を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 行の集計の有無
    both = shaped_sentence({"steps": ["aggregate_rows", "fill_dates"],
                            "input": 320, "rows": 320})
    assert both == (
        "前処理の「行の集計」と「記録の無い日の 0 埋め」で表を整えてから"
        "予測しました。行の数は 320 行のままです。元の列の値は集計した値"
        "です。"
    )
    filled = shaped_sentence({"steps": ["fill_dates"], "input": 5,
                              "rows": 5})
    assert filled == (
        "前処理の「記録の無い日の 0 埋め」で表を整えてから予測しました。"
        "行の数は 5 行のままです。"
    )


def test_row_marks_message() -> None:
    """
    行ごとの並びの数が合わないときのエラーの文で, 英数字で終わる名前の
    後ろだけを空けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # count の目印とまとまりの並び
    record = {"steps": ["aggregate_rows"], "input": 104, "rows": 60}
    with pytest.raises(ValueError) as found:
        check_row_marks(record, [True] * 104, 60, "数える行の目印 count")
    assert str(found.value) == (
        "数える行の目印 count の数 (104) が、整えた後の行の数 (60) と違い"
        "ます。渡した 104 行は前処理で 60 行に整えられます。数える行の目印 "
        "count を、整えた後の 60 行に合わせて渡してください。整えた後の表"
        "は read_source で読めます。"
    )
    with pytest.raises(ValueError) as found:
        check_row_marks(record, [1] * 104, 60, "まとまりの並び")
    assert str(found.value) == (
        "まとまりの並びの数 (104) が、整えた後の行の数 (60) と違います。"
        "渡した 104 行は前処理で 60 行に整えられます。まとまりの並びを、"
        "整えた後の 60 行に合わせて渡してください。整えた後の表は "
        "read_source で読めます。"
    )
