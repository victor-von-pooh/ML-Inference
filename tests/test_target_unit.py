import json
from pathlib import Path
import shutil
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import linear_spec
from ml_eda import STEPS, Step, export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model

from ml_inference import (
    backtest, describe_bundle, infer, load_bundle, make_bundle,
    make_price_bundle, make_uplift_bundle, measure_bundle, predict,
    remeasure, set_aside_rows, widen_evaluation
)
from ml_inference.predict import decode
from test_uplift_bundle import coupon_rows, write_uplift_run

# 日ごとの表の行の数
DAYS = 120

# 値段の実験の成果物
PRICE_RUN = Path(__file__).parent / "price_skeleton_rows"


def daily_frame() -> pd.DataFrame:
    """
    日ごとの 2 つの値と, 行の番号の表を作る関数

    Returns
    ----------
    frame: pd.DataFrame
        date, row (行の番号), y, h (どちらも正の値) の表
    """
    days = np.arange(DAYS)
    noise = np.random.default_rng(0).random((DAYS, 2))
    frame = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=DAYS).strftime(
            "%Y-%m-%d"
        ),
        "row": days.astype(float),
        "y": np.round(5 + 3 * np.sin(days / 5) + noise[:, 0], 3),
        "h": np.round(20 + 7 * np.cos(days / 7) + noise[:, 1], 3),
    })

    return frame


def written_dataset(
    root: Path, steps: list[dict], targets: tuple[str, ...] = ("y",),
    task: str = "forecasting", frame: Optional[pd.DataFrame] = None
) -> Path:
    """
    日ごとの表に手順をかけたデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    steps: list[dict]
        前処理の手順 (欠損を除く手順と, 日付を落とす手順は後ろに足す)
    targets: tuple[str, ...] = ("y",)
        正解の列
    task: str = "forecasting"
        タスク
    frame: Optional[pd.DataFrame] = None
        元の表 (省くと daily_frame)

    Returns
    ----------
    path: Path
        データセットのディレクトリ
    """
    frame = daily_frame() if frame is None else frame
    frame.to_csv(root / "t.csv", index=False)
    recipe: dict[str, Any] = {
        "format_version": 1, "target": targets[0], "task": task,
        "steps": [*steps, {"op": "drop_missing"},
                  {"op": "drop_columns", "columns": ["date"]}],
        "split": {"method": "random", "valid": 0.3, "test": 0.2, "seed": 0},
    }
    if len(targets) > 1:
        recipe["targets"] = list(targets)
    export_dataset(load_data(root / "t.csv"), recipe, root / "ds")

    return root / "ds"


def lead_steps(
    before: list[str], lead: Optional[tuple[str, int]], after: list[str],
    targets: tuple[str, ...] = ("y",)
) -> list[dict]:
    """
    正解の列を変える手順と, 先へずらす手順を並べる関数

    Parameters
    ----------
    before: list[str]
        先へずらす手順より前の手順の名前
    lead: Optional[tuple[str, int]]
        先へずらす手順の mode と期の数 (None ならずらさない)
    after: list[str]
        後の手順の名前
    targets: tuple[str, ...] = ("y",)
        正解の列

    Returns
    ----------
    steps: list[dict]
        手順
    """
    names = list(targets)
    steps = [{"op": op, "columns": names} for op in before]
    if lead is not None:
        mode, horizon = lead
        steps.append({"op": "lead", "mode": mode, "horizon": horizon,
                      "time": "date", "freq": "1D"})
        if mode == "range":
            names = [f"y_lead{step}" for step in range(1, horizon + 1)]
    steps += [{"op": op, "columns": names} for op in after]

    return steps


def constant_bundle(
    root: Path, dataset: Path, value: float,
    recorded: Optional[float] = None, name: str = "bundle"
) -> Path:
    """
    いつも同じ値を出すモデルの推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    dataset: Path
        データセット
    value: float
        モデルが出す値 (前処理の後の単位)
    recorded: Optional[float] = None
        実験の記録の検証用の MAE (省くと記録の無い重みだけ)
    name: str = "bundle"
        推論パッケージの名前

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    loaded = load_dataset(dataset)
    x, y = loaded.arrays("train")
    spec = linear_spec(x.shape[1], 1 if y.ndim == 1 else y.shape[1])
    model = build_model(spec)
    with torch.no_grad():
        model.nodes["head"].weight.fill_(0.0)
        model.nodes["head"].bias.fill_(value)
    run = root / f"{name}_run"
    run.mkdir()
    torch.save(model.state_dict(), run / "final_model.pt")
    if recorded is not None:
        (run / "run.json").write_text(json.dumps({
            "format_version": 1, "status": "completed",
            "monitor": "valid/mae", "best_value": recorded,
            "final_weights": "best",
        }), encoding="utf-8")
    make_bundle(
        root / name, spec, dataset,
        run / "final_model.pt" if recorded is None else run
    )

    return root / name


def add_halved(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    値を半分にする自作の手順を, 手順の登録簿に足す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        テストの後に登録簿を戻すための差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setitem(STEPS, "halved", Step(
        name="halved", description="半分にする", params={"columns": "列"},
        fit=None, apply=lambda frame, params, state: frame.assign(**{
            name: frame[name] / 2 for name in params["columns"]
        })
    ))


def make_old(path: Path) -> dict:
    """
    推論パッケージを, 予測を今と違う単位で出していたバージョンで作ったものの
    形にする関数

    Parameters
    ----------
    path: Path
        推論パッケージのディレクトリ (inference.yaml を書き換える)

    Returns
    ----------
    info: dict
        書き換えた inference.yaml の中身
    """
    # 記録に戻す決まりの番号が無く, 単位の違う記録と比べた注意が残る
    file = path / "inference.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    for key in ("check", "uncertainty"):
        info[key].pop("unit_rule", None)
    info["check"].pop("scaled", None)
    info["check"].update(recorded=0.5, matches=False)
    info["notes"] = ["前からある注意。", (
        "valid の分割を推論パッケージで推論した mae 9.9 が、実験の記録 0.5 と"
        "合いません。"
    )]
    file.write_text(yaml.safe_dump(info, allow_unicode=True, sort_keys=False),
                    encoding="utf-8")

    return info


@pytest.mark.parametrize("before, lead, after, targets", [
    (["log"], None, [], ("y",)),
    ([], None, ["log", "standardize"], ("y",)),
    (["log"], None, ["minmax"], ("y", "h")),
    (["log"], ("point", 1), [], ("y",)),
    (["log"], ("point", 2), ["standardize"], ("y",)),
    (["log"], ("point", 2), ["standardize"], ("y", "h")),
    ([], ("range", 3), ["log", "standardize"], ("y",)),
    (["log"], ("range", 1), [], ("y",)),
    (["log"], ("range", 3), [], ("y",)),
    (["log"], ("range", 3), ["standardize"], ("y",)),
    (["log"], ("range", 3), ["minmax"], ("y",)),
    (["log"], ("range", 3), ["log", "standardize", "minmax"], ("y",)),
])
def test_outputs_in_original_unit(
    tmp_path: Path, before: list[str], lead: Optional[tuple[str, int]],
    after: list[str], targets: tuple[str, ...]
) -> None:
    """
    前処理の後の正解をモデルの出力とみなして戻すと, 元の表の値になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    before: list[str]
        先へずらす手順より前の手順
    lead: Optional[tuple[str, int]]
        先へずらす手順
    after: list[str]
        後の手順
    targets: tuple[str, ...]
        正解の列

    Returns
    ----------
    None
    """
    dataset = written_dataset(
        tmp_path, lead_steps(before, lead, after, targets), targets
    )
    bundle = load_bundle(constant_bundle(tmp_path, dataset, 0.5))
    loaded = load_dataset(dataset)
    _, y = loaded.arrays("valid")
    outputs = y.reshape(len(y), -1).astype(float)
    columns = decode(bundle, outputs)

    # 行の番号から, 元の表の (先の) 行の値を引く
    rows = loaded.frames["valid"]["row"].to_numpy().astype(int)
    raw = daily_frame()
    mode, horizon = lead or ("point", 0)
    for place, name in enumerate(bundle.targets):
        source, ahead = ("y", place + 1) if mode == "range" else (
            name, horizon
        )
        found = columns["prediction" if len(bundle.targets) == 1
                        else f"prediction:{name}"]
        assert np.allclose(found, raw[source].to_numpy()[rows + ahead],
                           atol=1e-4)


def test_range_after_log(tmp_path: Path) -> None:
    """
    対数にした目的変数を 3 期先まで当てる推論パッケージが, 予測, 予測の
    まとめ, 書き出した分割の誤差を元の単位で返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # いつも 7 (対数では 2.08) を予測するモデル
    dataset = written_dataset(
        tmp_path, lead_steps(["log"], ("range", 3), [])
    )
    path = constant_bundle(tmp_path, dataset, float(np.log1p(7.0)))
    result = infer(path, daily_frame())
    for name in ("prediction", "prediction:y_lead1", "prediction:y_lead3"):
        assert np.allclose(result["frame"][name], 7.0, atol=1e-4)

    # 分割の正解も元の単位で, 誤差も元の単位
    split = {"dataset": str(dataset), "split": "test"}
    table = predict(path, split)
    rows = load_dataset(dataset).frames["test"]["row"].to_numpy().astype(int)
    truth = daily_frame()["y"].to_numpy()
    assert np.allclose(table["y_lead2"], truth[rows + 2], atol=1e-4)
    items = measure_bundle(path, split, ["mae"])["items"]
    gaps = np.mean([np.abs(truth[rows + step] - 7.0) for step in (1, 2, 3)],
                   axis=0)
    measured = [item["values"]["mae"] for item in items]
    assert np.allclose([top / bottom for top, bottom in measured], gaps,
                       atol=1e-4)


@pytest.mark.parametrize("lead", [None, ("point", 1), ("range", 2)])
def test_check_in_recorded_unit(
    tmp_path: Path, lead: Optional[tuple[str, int]]
) -> None:
    """
    前処理の後の単位で書かれた実験の記録とも比べられ, 合わないときだけ注意
    が出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    lead: Optional[tuple[str, int]]
        先へずらす手順

    Returns
    ----------
    None
    """
    # 学習のスクリプトは, 対数のままの誤差を記録する
    dataset = written_dataset(tmp_path, lead_steps(["log"], lead, []))
    _, y = load_dataset(dataset).arrays("valid")
    scaled = float(np.abs(y - np.log1p(7.0)).mean())
    original = float(np.abs(np.expm1(y.astype(float)) - 7.0).mean())
    model = float(np.log1p(7.0))
    path = constant_bundle(tmp_path, dataset, model, scaled)
    described = describe_bundle(path)
    check = described["check"]
    assert check["value"] == pytest.approx(original, rel=1e-4)
    assert check["matches"] is True and check["recorded"] is None
    assert check["scaled"]["value"] == pytest.approx(scaled, rel=1e-4)
    assert check["scaled"]["recorded"] == scaled
    assert described["notes"] == []

    # 元の単位の記録とは, これまでどおり並べて比べる
    path = constant_bundle(tmp_path, dataset, model, original, "original")
    check = describe_bundle(path)["check"]
    assert check["matches"] is True and "scaled" not in check
    assert check["recorded"] == original

    # どちらの単位でも合わなければ, 同じ単位の 2 つの値で知らせる
    path = constant_bundle(tmp_path, dataset, model, scaled * 3, "wrong")
    described = describe_bundle(path)
    assert described["check"]["matches"] is False
    assert len(described["notes"]) == 1
    assert (f"mae {scaled:.4g} (前処理の後の単位) が、実験の記録 "
            f"{scaled * 3:.4g} と合いません") in described["notes"][0]


def test_old_records_not_used(tmp_path: Path) -> None:
    """
    前のバージョンが対数のままの単位で測った予測誤差と記録との比べを, 読む
    ときに外して理由を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = written_dataset(
        tmp_path, lead_steps(["log"], ("range", 1), [])
    )
    path = constant_bundle(tmp_path, dataset, float(np.log1p(7.0)), 0.5)
    file = path / "inference.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    assert load_bundle(path).info["uncertainty"] == info["uncertainty"]
    assert load_bundle(path).info["check"] == info["check"]

    # 前のバージョンで作った推論パッケージ (ファイルは書き換えない)
    make_old(path)
    text = file.read_text(encoding="utf-8")
    described = describe_bundle(path)
    assert described["check"] is None and described["uncertainty"] is None
    first, told = described["notes"]
    assert first == "前からある注意。"
    assert "今のバージョンの予測は元の単位の値なので" in told
    assert "予測誤差と実験の記録との比較は使いません" in told
    assert file.read_text(encoding="utf-8") == text
    assert np.allclose(predict(path, daily_frame())["prediction"], 7.0,
                       atol=1e-4)

    # 量の判断は, 予測誤差を使えない理由と, 次にすることを言って止まる
    split = {"dataset": str(dataset), "split": "test"}
    decision = {"type": "quantity", "under_cost": 1, "over_cost": 1}
    with pytest.raises(ValueError, match="作り直すか、新しい実績で"):
        backtest(path, split, decision)

    # 書き出した分割で測り直した予測誤差は, 元の単位なので使う
    bundle = load_bundle(path)
    remeasure(bundle, split)
    for again in (bundle.info, load_bundle(path).info):
        assert again["uncertainty"]["split"] == "recent"
        assert again["check"] is None
        first, told = again["notes"]
        assert "測った実験の記録との比較は使いません" in told
    assert backtest(path, split, decision)


@pytest.mark.parametrize("steps, value, unit", [
    (["log", "label_encode"], 4.81, "「ラベルエンコード」の手順をかけた後"),
    (["standardize", "condition"], 0.54, "「条件で列を作る」の手順をかけた後"),
    (["log", "halved"], 1.17, "「halved」の手順をかけた後"),
])
def test_old_rebuilt_records_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: list[str],
    value: float, unit: str
) -> None:
    """
    前の値に戻せない手順の前の対数まで戻していた推論パッケージの予測誤差を,
    読むときに外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        手順の登録簿に自作の手順を足すための差し替え
    steps: list[str]
        目的変数にかける手順
    value: float
        モデルが出す値
    unit: str
        注意に出る, 今の予測の単位

    Returns
    ----------
    None
    """
    add_halved(monkeypatch)
    frame = daily_frame()
    frame["y"] = frame["y"].round()
    dataset = written_dataset(tmp_path, [
        {"op": op, "column": "y", "compare": ">", "value": 0}
        if op == "condition" else {"op": op, "columns": ["y"]}
        for op in steps
    ], task="regression", frame=frame)
    path = constant_bundle(tmp_path, dataset, value)
    kept = load_bundle(path).info
    assert kept["uncertainty"] and kept["check"]
    make_old(path)
    bundle = load_bundle(path)
    assert bundle.info["check"] is None
    assert bundle.info["uncertainty"] is None
    assert len(bundle.info["notes"]) == 2
    assert unit in bundle.info["notes"][1]
    prediction = predict(bundle, daily_frame())["prediction"]
    assert np.allclose(prediction, value, atol=1e-6)


def test_old_records_still_used(tmp_path: Path) -> None:
    """
    前のバージョンから予測の単位が変わらない推論パッケージは, 予測誤差を
    そのまま使い, 違う単位で比べた注意だけを外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 対数にした目的変数 (記録だけが対数のままの単位)
    dataset = written_dataset(tmp_path, lead_steps(["log"], ("point", 1), []))
    path = constant_bundle(tmp_path, dataset, 2.0, 0.5)
    info = load_bundle(path).info
    assert "unit_rule" not in info["check"]
    old = make_old(path)
    described = describe_bundle(path)
    assert load_bundle(path).info["uncertainty"] == old["uncertainty"]
    assert described["check"] == {
        **old["check"], "recorded": None, "matches": None
    }
    first, told = described["notes"]
    assert first == "前からある注意。"
    assert "単位をそろえて比べ直します" in told

    # 単位を変えていなければ, 合わない記録の注意も残す
    root = tmp_path / "plain"
    root.mkdir()
    dataset = written_dataset(root, [], task="regression")
    path = constant_bundle(root, dataset, 2.0, 0.5)
    old = make_old(path)
    info = load_bundle(path).info
    assert info["check"] == old["check"] and info["notes"] == old["notes"]


def test_old_class_records_still_used(tmp_path: Path) -> None:
    """
    対数にしてから条件で分けた分類は, 前から値を戻していないので, 記録を
    そのまま使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = written_dataset(tmp_path, [
        {"op": "log", "columns": ["y"]},
        {"op": "condition", "column": "y", "compare": ">", "value": 1.8},
    ], task="classification")
    x, _ = load_dataset(dataset).arrays("train")
    spec = linear_spec(x.shape[1], 2)
    weights = tmp_path / "final_model.pt"
    torch.save(build_model(spec).state_dict(), weights)
    make_bundle(tmp_path / "bundle", spec, dataset, weights)
    info = load_bundle(tmp_path / "bundle").info
    for key in ("check", "uncertainty"):
        assert info[key] and "unit_rule" not in info[key]


@pytest.mark.parametrize("steps", [
    [{"op": "halved", "columns": ["y"]}],
    [{"op": "log", "columns": ["y"]}, {"op": "halved", "columns": ["y"]}],
    [{"op": "halved", "columns": ["y"]}, {"op": "log", "columns": ["y"]}],
    [{"op": "log", "columns": ["y"]}, {"op": "halved", "columns": ["y"]},
     *lead_steps([], ("range", 2), [])],
])
def test_unknown_step_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steps: list[dict]
) -> None:
    """
    自作の手順をかけた目的変数は, いつもその手順の後の値で予測し, 理由と
    次にすることを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        手順の登録簿に自作の手順を足すための差し替え
    steps: list[dict]
        目的変数にかける手順

    Returns
    ----------
    None
    """
    # 前処理の後の正解をモデルの出力とみなして戻す
    add_halved(monkeypatch)
    dataset = written_dataset(tmp_path, steps)
    path = constant_bundle(tmp_path, dataset, 0.5)
    bundle, loaded = load_bundle(path), load_dataset(dataset)
    _, y = loaded.arrays("valid")
    columns = decode(bundle, y.reshape(len(y), -1).astype(float))
    truth = daily_frame()["y"].to_numpy()
    if steps[0]["op"] == "log":
        truth = np.log1p(truth)
    rows = loaded.frames["valid"]["row"].to_numpy().astype(int)
    ranged = len(bundle.targets) == 2
    for place, name in enumerate(bundle.targets):
        found = columns[f"prediction:{name}" if ranged else "prediction"]
        assert np.allclose(found, truth[rows + ranged * (place + 1)] / 2,
                           atol=1e-4)

    # 注意と結論の文と, 元の値の表とは比べないこと
    told = "予測はこの手順をかけた後の値です。元の値を予測するには"
    assert any(told in text for text in describe_bundle(path)["notes"])
    assert any(told in text for text in infer(
        path, daily_frame()
    )["sentences"])
    with pytest.raises(ValueError, match="「halved」の手順をかけた後の値"):
        measure_bundle(path, daily_frame(), ["mae"])
    split = {"dataset": str(dataset), "split": "test"}
    assert measure_bundle(path, split, ["mae"])["items"]


def test_rebuilt_target_told(tmp_path: Path) -> None:
    """
    条件で作り直した目的変数の回帰が, 作り直した後の値を理由と一緒に返し,
    元の値とは比べないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 対数にした値を 0 と 1 にしてから標準化した目的変数
    dataset = written_dataset(tmp_path, [
        {"op": "log", "columns": ["y"]},
        {"op": "condition", "column": "y", "compare": ">", "value": 1.8},
        {"op": "standardize", "columns": ["y"]},
    ], task="regression")
    path = constant_bundle(tmp_path, dataset, 0.0)
    result = infer(path, daily_frame())
    _, y = load_dataset(dataset).arrays("train")
    recipe = load_dataset(dataset).recipe["steps"]
    share = next(spec["state"]["values"]["y"][0] for spec in recipe
                 if spec["op"] == "standardize")
    assert 0.0 < share < 1.0
    assert np.allclose(result["frame"]["prediction"], share)
    reason = "作り直した後の値です"
    assert any(reason in text for text in result["sentences"])
    assert any(reason in text for text in describe_bundle(path)["notes"])

    # 元の値の表とは比べず, 書き出した分割とは比べる
    decision = {"type": "quantity", "under_cost": 1, "over_cost": 1}
    split = {"dataset": str(dataset), "split": "test"}
    for run in (
        lambda source: measure_bundle(path, source, ["mae"]),
        lambda source: backtest(path, source, decision),
        lambda source: remeasure(path, source, write=False),
    ):
        with pytest.raises(ValueError, match="手順をかけた後の値を予測する"):
            run(daily_frame())
        assert run(split)


def test_unrestorable_steps_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    番号に変えた目的変数, 切り詰めた正解の列, 後から登録した手順の理由が
    推論パッケージの注意に出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        手順の登録簿に自作の手順を足すための差し替え

    Returns
    ----------
    None
    """
    add_halved(monkeypatch)
    for number, (steps, told) in enumerate([
        ([{"op": "label_encode", "columns": ["y"]}], "作り直した後の値です"),
        ([{"op": "halved", "columns": ["y"]}], "「halved」"),
        (lead_steps([], ("range", 2), ["clip"]),
         "y_lead1、y_lead2 を外れ値で切り詰めている"),
        (lead_steps(["log"], ("range", 2), []), None),
        # 前の行の値は別の列に入るので, 目的変数の単位は変わらない
        ([{"op": "neighbor_rows", "columns": ["y"], "offsets": [-1]}], None),
    ]):
        root = tmp_path / str(number)
        root.mkdir()
        frame = daily_frame()
        frame["y"] = frame["y"].round()
        dataset = written_dataset(root, steps, frame=frame)
        path = constant_bundle(root, dataset, 0.0)
        notes = describe_bundle(path)["notes"]
        assert [told in note for note in notes] == (
            [] if told is None else [True]
        )


def test_scaled_outcomes_told(tmp_path: Path) -> None:
    """
    販売数や結果の額の単位を変えて学習した値段と効果の推論パッケージが,
    元の単位でないことを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 値段の実験と効果の実験 (前処理のレシピに目的変数の対数を足す)
    price = tmp_path / "price_run"
    shutil.copytree(PRICE_RUN, price)
    raw = tmp_path / "coupon.csv"
    coupon_rows("amount").to_csv(raw, index=False)
    uplift = write_uplift_run(tmp_path, raw, "amount")
    for make, run, name, source, told in (
        (make_price_bundle, price, "price_recipe.yaml",
         price / "sales.csv", "選ぶ値段も正しくなりません"),
        (make_uplift_bundle, uplift, "uplift_recipe.yaml", raw,
         "見積もる効果は元の単位ではありません"),
    ):
        path = tmp_path / f"{name}_plain"
        make(path, run)
        assert not any(told in note for note in load_bundle(path).info[
            "notes"
        ])
        assert not any(told in text for text in infer(path, source)[
            "sentences"
        ])
        recipe = yaml.safe_load((run / name).read_text(encoding="utf-8"))
        target = recipe["target"]
        recipe["steps"].append({"op": "log", "columns": [target],
                                "state": {"columns": [target]}})
        (run / name).write_text(
            yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8"
        )
        path = tmp_path / f"{name}_log"
        make(path, run)
        assert any(told in note for note in load_bundle(path).info["notes"])
        assert any(told in text for text in infer(path, source)["sentences"])


def test_evaluation_rows_in_original_unit(tmp_path: Path) -> None:
    """
    対数と標準化をかけた目的変数でも, 取り分けた評価の行と, 列を足した評価
    の行で, 誤差が元の単位になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # いつも 7 を予測するモデル
    dataset = written_dataset(
        tmp_path, lead_steps(["log"], None, ["standardize"]),
        task="regression"
    )
    center, scale = next(
        spec["state"]["values"]["y"]
        for spec in load_dataset(dataset).recipe["steps"]
        if spec["op"] == "standardize"
    )
    path = constant_bundle(
        tmp_path, dataset, float((np.log1p(7.0) - center) / scale)
    )
    aside = set_aside_rows(path, tmp_path / "t.csv", tmp_path / "aside")

    # 列を足した新しいデータから, 評価の行にも列を足す
    wider = tmp_path / "wider.csv"
    daily_frame().assign(more=1.5).to_csv(wider, index=False)
    widened = widen_evaluation(
        path, aside["evaluation"]["path"], wider, tmp_path / "widened",
        evaluation_options=aside["evaluation"]["options"]
    )
    for part in (aside["evaluation"], widened["evaluation"]):
        written = pd.read_csv(part["path"])
        rows = written["row"].to_numpy().astype(int)
        truth = daily_frame()["y"].to_numpy()[rows]
        assert np.allclose(written["y"], truth)
        items = measure_bundle(path, part["path"], ["mae"],
                               options=part["options"])["items"]
        assert len(items) == len(rows) > 0
        assert np.allclose([item["values"]["mae"][0] for item in items],
                           np.abs(truth - 7.0), atol=1e-4)
