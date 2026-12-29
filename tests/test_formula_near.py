"""
前後の行の写真や状態も受け取る式の, 推論パッケージのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import export_dataset, load_data, load_dataset
from test_actions import write_records
from test_formula_beside import (
    ANGLE, IMAGE, PICTURE, column_of, pixels_of, write_photos
)
from test_formulas import RESIZE, close, formula_spec, layer, save_formula

from ml_inference import describe_bundle, load_bundle, make_bundle, predict
from ml_inference.bundle import split_sources
from ml_inference.formula_files import check_filed
from ml_inference.formula_rows import NearRows, plain_source

# 続けて撮った回の数と, 1 回の枚数
RUNS, LENGTH = 6, 5

# 写真 1 枚か, 続いた 3 枚から数を求めるモデル
MODELS = {
    "E": {"spec": layer(PICTURE, (2,)), "inputs": ["image"]},
    "F": {"spec": layer((1,), (2,)), "inputs": ["angle"]},
    "R": {"spec": layer((9, *PICTURE[1:]), (2,)), "inputs": ["recent"]},
}

# 次の写真, 直近の 3 枚, 次の角度を受け取る入力
AFTER = {"after": {"shape": [2, *PICTURE], "dtype": "float32",
                   "source": {"of": "x", "rows": ["path_next1"]}}}
RECENT = {"recent": {"shape": [2, 9, *PICTURE[1:]], "dtype": "float32",
                     "source": {"of": "x", "rows": [
                         "path_prev2", "path_prev1", "path"
                     ]}}}
LATER = {"later": {"shape": [2, 1], "dtype": "float32", "source": {
    "of": "columns.角度", "rows": ["path_next1"]
}}}


def write_runs(folder: Path, runs: int = RUNS, seed: int = 0) -> Path:
    """
    続けて撮った写真と, 回の番号と時刻と角度の表をフォルダに置く関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    runs: int = RUNS
        回の数
    seed: int = 0
        乱数の種

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    count = runs * LENGTH
    write_photos(folder, count, seed)
    pd.DataFrame({
        "file_name": [f"{index:02}.png" for index in range(count)],
        "回": [index // LENGTH for index in range(count)],
        "時刻": [index % LENGTH for index in range(count)],
        "角度": np.random.default_rng(seed).uniform(0, 180, count).round(2),
    }).to_csv(folder / "metadata.csv", index=False)

    return folder


def runs_dataset(
    root: Path, split: Optional[dict] = None, beside: bool = True,
    clock: bool = False, edge: str = "missing"
) -> Path:
    """
    続けて撮った写真のデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (写真は shots に置く)
    split: Optional[dict] = None
        分け方 (省くと回ごと)
    beside: bool = True
        角度の列も使うか
    clock: bool = False
        時刻が続いていない所でも回を区切るか (表の時刻は文字のまま読む)
    edge: str = "missing"
        同じ回に無い行の扱い (repeat なら端の行を使う)

    Returns
    ----------
    dataset: Path
        データセット
    """
    data = load_data(write_runs(root / "shots"), loader="image_folder")
    columns = {"name": "columns", "kind": "table", "columns": ["角度"]}
    cast = {"op": "cast", "columns": ["時刻"], "to": "float"}
    export_dataset(data, {
        "format_version": 1, "task": "none",
        **({"materials": [columns]} if beside else {}),
        "steps": [*([cast] if clock else []), {
            "op": "neighbor_rows", "columns": ["path"], "by": ["回"],
            "offsets": [-2, -1, 1], **({"time": "時刻"} if clock else {}),
            "edge": edge
        }],
        "item_steps": [RESIZE],
        "split": split or {"method": "group", "column": "回", "valid": 0.2,
                           "seed": 0},
    }, root / "dataset")

    return root / "dataset"


def runs_bundle(
    root: Path, formula: str, inputs: dict, beside: bool = True,
    edge: str = "missing"
) -> tuple[Path, torch.nn.Module]:
    """
    続けて撮った写真から, 式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (bundle に作る)
    formula: str
        式 (答えは 2 つの数)
    inputs: dict
        式の入力
    beside: bool = True
        角度の列も使うデータセットにするか
    edge: str = "missing"
        同じ回に無い行の扱い (runs_dataset に渡すもの)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    dataset = runs_dataset(root, beside=beside, edge=edge)
    spec = formula_spec(formula, [2, 2], inputs, MODELS)
    model = save_formula(root, spec)
    make_bundle(root / "bundle", spec, dataset, root / "w.pt")

    return root / "bundle", model


def answers(rows: pd.DataFrame) -> np.ndarray:
    """
    計算した行の答えを並べる関数

    Parameters
    ----------
    rows: pd.DataFrame
        予測の表

    Returns
    ----------
    values: np.ndarray
        (計算した行の数, 答えの数)
    """
    values = np.stack([*rows.loc[rows["status"] == "ok", "output"]])

    return values


def test_next_photo_and_angle(tmp_path: Path) -> None:
    """
    次の行の写真と角度を使う式に, 同じ回の次の行の値が渡る. 次の行が無い行は,
    何行を一緒に渡せばよいかを伝えて飛ばす

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = runs_bundle(
        tmp_path, "E(image) - E(after) * F(later / 100)",
        {**IMAGE, **AFTER, **LATER}
    )
    told = describe_bundle(bundle)
    assert told["format_version"] == 29 and told["kind"] == "image"
    assert told["features"] == ["角度", "回"]
    assert told["model"]["inputs"]["after"]["rows"] == ["path_next1"]
    assert told["formula"]["sentences"][-1] == (
        "1 件の計算に、続けて記録した 2 行を使います (その行と、後の 1 行)。写真"
        "は、続けて撮った 2 枚が要ります。同じ回の行を一緒に渡してください。足り"
        "ない行は計算しません。フォルダのファイルは名前の順に読むので、2 の前に "
        "10 が来ないように、名前の数字の桁をそろえてください (0002、0010)。"
    )

    # 渡す回の数は, 学習のときと違ってよい
    fresh = write_runs(tmp_path / "fresh", 2, 7)
    rows = predict(bundle, fresh)
    last = np.arange(len(rows)) % LENGTH == LENGTH - 1
    assert (rows["status"] == "ok").tolist() == (~last).tolist()
    assert set(rows["reason"][last]) == {
        "続けて記録した行が足りません。この行の後の 1 行も一緒に渡してください。"
    }
    pixels = pixels_of(fresh, tmp_path / "dataset")
    angles, now = column_of(fresh, "角度"), np.flatnonzero(~last)
    assert close(answers(rows), model, pixels[now], pixels[now + 1],
                 angles[now + 1])

    # 学習に使った件には印が付く
    assert set(rows["learned"][~last]) == {""}
    seen = predict(bundle, tmp_path / "shots")
    seen = seen["learned"][seen["status"] == "ok"].value_counts()
    assert sum(seen.get(name, 0) for name in ("train", "valid")) == (
        RUNS * (LENGTH - 1)
    )

    # 次の行の角度が空の行と, 次の写真を読めない行だけを飛ばす
    table = pd.read_csv(fresh / "metadata.csv")
    table.loc[1, "角度"] = None
    table.to_csv(fresh / "metadata.csv", index=False)
    (fresh / "08.png").write_bytes(b"broken")
    rows = predict(bundle, fresh)
    assert np.flatnonzero(rows["status"] == "ok").tolist() == [1, 2, 3, 5, 6]
    head = "一緒に使う前後の行に、計算に使えない値があります。"
    assert rows["reason"][0] == (
        f"{head}列「角度」の値が、空か、計算に使える数ではありません。"
    )
    assert rows["reason"][7].startswith(head)

    # 回の列が無い表では, 続いた行かが分からない
    table.drop(columns="回").to_csv(fresh / "metadata.csv", index=False)
    with pytest.raises(ValueError, match="式で使う列 回 がありません"):
        predict(bundle, fresh)


def test_time_gaps_are_split(tmp_path: Path) -> None:
    """
    時刻でも区切る式では, 時刻が続いていない行を, 次の時刻の写真とみなさない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = runs_dataset(tmp_path, clock=True)
    spec = formula_spec("E(after)", [2, 2], AFTER, MODELS)
    model = save_formula(tmp_path, spec)
    bundle = tmp_path / "bundle"
    make_bundle(bundle, spec, dataset, tmp_path / "w.pt")
    assert describe_bundle(bundle)["features"] == ["回", "時刻"]

    # 名前の順では, 時刻が 0, 3, 4, 1, 2 の順に並ぶ
    fresh = write_runs(tmp_path / "fresh", 1, 7)
    table = pd.read_csv(fresh / "metadata.csv").assign(時刻=[0, 3, 4, 1, 2])
    table.to_csv(fresh / "metadata.csv", index=False)
    rows = predict(bundle, fresh)
    assert np.flatnonzero(rows["status"] == "ok").tolist() == [1, 3]
    assert set(rows["reason"][[0, 2, 4]]) == {
        "続けて記録した行が足りません。この行の後の 1 行も一緒に渡してください。"
    }
    assert close(answers(rows), model, pixels_of(fresh, dataset)[[2, 4]])


def test_first_photo_is_repeated(tmp_path: Path) -> None:
    """
    端の写真を繰り返して学習した式は, 回の始めの 1 枚だけを渡しても計算できること
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = runs_bundle(tmp_path, "R(recent)", RECENT, edge="repeat")
    told = describe_bundle(bundle)["formula"]["sentences"][-1]
    assert "写真は、続けて撮った 3 枚を使います。" in told
    assert "同じ回の端の行の値を使います" in told
    assert "計算しません" not in told

    fresh = write_runs(tmp_path / "fresh", 2, 7)
    rows = predict(bundle, fresh)
    assert set(rows["status"]) == {"ok"}
    pixels = pixels_of(fresh, tmp_path / "dataset")
    now = np.arange(len(rows))
    first = now - now % LENGTH
    before, last = (np.maximum(now - shift, first) for shift in (2, 1))
    stacked = torch.cat([pixels[before], pixels[last], pixels[now]], 1)
    assert close(answers(rows), model, stacked)

    # 2 回目の始めの 1 枚だけ
    alone = tmp_path / "alone"
    alone.mkdir()
    name = f"{LENGTH:02}.png"
    (alone / name).write_bytes((fresh / name).read_bytes())
    table = pd.read_csv(fresh / "metadata.csv")
    table[LENGTH:LENGTH + 1].to_csv(alone / "metadata.csv", index=False)
    assert close(answers(predict(bundle, alone)), model,
                 stacked[LENGTH:LENGTH + 1])


def test_recent_photos_in_order(tmp_path: Path) -> None:
    """
    直近の何枚かを受け取る式には, 古い順に, 1 件の最初の軸でつないだ写真が渡る. 表
    の列を使わない式でも, 回の列だけは要る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = runs_bundle(tmp_path, "R(recent)", RECENT, False)
    told = describe_bundle(bundle)
    assert told["features"] == ["回"]
    assert "3 行を使います (その行と、前の 2 行)" in (
        told["formula"]["sentences"][-1]
    )
    fresh = write_runs(tmp_path / "fresh", 2, 7)
    rows = predict(bundle, fresh)
    now = np.flatnonzero(np.arange(len(rows)) % LENGTH > 1)
    assert np.flatnonzero(rows["status"] == "ok").tolist() == now.tolist()
    pixels = pixels_of(fresh, tmp_path / "dataset")
    stacked = torch.cat([pixels[now - 2], pixels[now - 1], pixels[now]], 1)
    assert close(answers(rows), model, stacked)
    seen = predict(bundle, tmp_path / "shots")
    assert set(seen["learned"][seen["status"] == "ok"]) == {"train", "valid"}
    assert "この行の前の 2 行も一緒に" in seen["reason"][0]

    # 1 件ずつ見比べる読み方でも, まとめて読んだ値と同じ
    near = NearRows(pixels.numpy(), np.stack([now - 2, now - 1, now], axis=1))
    np.testing.assert_array_equal(np.stack([*near]), stacked.numpy())
    np.testing.assert_array_equal(np.asarray(near[1:3]), stacked[1:3].numpy())

    (fresh / "metadata.csv").unlink()
    with pytest.raises(ValueError, match="表の列 回 も使います"):
        predict(bundle, fresh)


def test_single_photo_is_enough(tmp_path: Path) -> None:
    """
    前後の行の値を使わない式は, 学習のデータで次の写真を並べていても, 1 枚だけの写
    真で計算できる. 推論パッケージの形も今までと同じ

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = runs_bundle(tmp_path, "E(image)", IMAGE)
    alone = write_photos(tmp_path / "alone", 1, 7)
    rows = predict(bundle, alone)
    assert [*rows["status"]] == ["ok"]
    assert close(answers(rows), model, pixels_of(alone, tmp_path / "dataset"))

    # 角度も使う式には, 写真と, その写真の行の角度だけを渡せばよい
    spec = formula_spec("E(image) * F(angle / 100)", [2, 2],
                        {**IMAGE, **ANGLE}, MODELS)
    model = save_formula(tmp_path, spec)
    both = tmp_path / "both"
    make_bundle(both, spec, tmp_path / "dataset", tmp_path / "w.pt")
    pd.DataFrame({"file_name": ["00.png"], "角度": [30.0]}).to_csv(
        alone / "metadata.csv", index=False
    )
    rows = predict(both, alone)
    assert close(answers(rows), model, pixels_of(alone, tmp_path / "dataset"),
                 torch.tensor([[30.0]]))
    written = yaml.safe_load((both / "inference.yaml").read_text())
    assert written["format_version"] == 26 and written["inputs"] == {
        "image": {"source": "items"},
        "angle": {"source": "column", "columns": ["角度"]}
    }
    assert describe_bundle(both)["features"] == ["角度"]


def test_other_split_is_not_used(tmp_path: Path) -> None:
    """
    1 件ずつ分けたデータセットでは, 次の写真が別の分割にある件を, 学習のデータの
    見本に使わない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    place = runs_dataset(tmp_path, {
        "method": "random", "valid": 0.4, "seed": 0
    })
    spec = formula_spec("E(after)", [2, 2], AFTER, {
        "E": {"spec": layer(PICTURE, (2,)), "inputs": ["after"]}
    })
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, place, tmp_path / "w.pt")
    dataset, count = load_dataset(place), 0
    for split, frame in dataset.frames.items():
        inside = frame["path_next1"].isin(frame["path"]).to_numpy()
        near = split_sources(load_bundle(tmp_path / "bundle"), dataset,
                             split, 0, len(frame))["column.after"]
        assert len(near) == inside.sum() < len(frame)
        found = {name: row for row, name in enumerate(frame["path"])}
        np.testing.assert_array_equal(np.asarray(near), np.asarray(
            dataset.materials(split)["x"]
        )[[found[name] for name in frame["path_next1"][inside]]])
        count += len(near)
    seen = predict(tmp_path / "bundle", tmp_path / "shots")["learned"]
    assert (seen != "").sum() == count


def test_robot_states_from_table(tmp_path: Path) -> None:
    """
    カメラのある実演の記録で, 状態だけを使う式は, 記録のフォルダでも, カメラの列の
    無い表でも, 次の行の状態が渡る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    record = write_records(tmp_path / "robot", "top")
    data = load_data(record)
    state = ["state_x", "state_y"]
    export_dataset(data, {
        "format_version": 1, "task": "none", "steps": [{
            "op": "neighbor_rows", "columns": ["camera_top"],
            "offsets": [-1, 1], "by": ["episode"]
        }], "materials": [
            {"name": "columns", "kind": "table", "columns": state}
        ], "item_steps": [RESIZE],
        "split": {"method": "group", "column": "episode", "valid": 0.2,
                  "seed": 0}
    }, tmp_path / "dataset")
    of = [f"columns.{name}" for name in state]
    spec = formula_spec("around[:, 2:] - around[:, :2] + now", [2, 2], {
        "around": {"shape": [2, 4], "dtype": "float32", "source": {
            "of": of, "rows": ["camera_top_prev1", "camera_top_next1"]
        }},
        "now": {"shape": [2, 2], "dtype": "float32", "source": of},
    })
    save_formula(tmp_path, spec)
    bundle = tmp_path / "bundle"
    make_bundle(bundle, spec, tmp_path / "dataset", tmp_path / "w.pt")
    told = describe_bundle(bundle)
    assert told["kind"] == "table"
    assert told["features"] == [*state, "episode"]
    assert "写真" not in told["formula"]["sentences"][-1]

    # 1 回は 8 行で, 状態は (回の番号, 行の番号)
    table = pd.DataFrame({"episode": [0] * 4, "state_x": [5.0] * 4,
                          "state_y": [0.0, 1.0, 3.0, 7.0]})
    rows = predict(bundle, table)
    assert [*rows["status"]] == ["skipped", "ok", "ok", "skipped"]
    made = [name for name in rows if name.startswith("求めた値")]
    np.testing.assert_allclose(
        rows.loc[1:2, made].to_numpy(dtype=float), [[5, 4], [5, 9]]
    )
    assert (predict(bundle, data.frame[["episode", *state]])["status"]
            == "ok").sum() == 5 * 6


@pytest.mark.parametrize("change, told", [
    ({"format_version": 26}, "前後の行の値を渡す式の推論パッケージの"),
    ({"inputs": {"image": {"source": "items"}, "after": {
        "source": "items"
    }}}, "inputs"),
    ({"inputs": {"image": {"source": "items"}, "after": {
        "source": "items", "rows": "path_next1"
    }}}, "列の名前の並び"),
])
def test_changed_bundle_refused(
    tmp_path: Path, change: dict, told: str
) -> None:
    """
    並べる行を書き替えた推論パッケージは, 今の行の写真を渡さずに, 読むのを断る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        inference.yaml の書き替え
    told: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = runs_bundle(tmp_path, "E(image) - E(after)",
                            {**IMAGE, **AFTER})
    place = bundle / "inference.yaml"
    info = yaml.safe_load(place.read_text())
    place.write_text(yaml.safe_dump({**info, **change}, allow_unicode=True))
    with pytest.raises(ValueError, match=told):
        load_bundle(bundle)


@pytest.mark.parametrize("source, name, rows", [
    ("x", "x", []), (["columns.a", "columns.b"], ["columns.a", "columns.b"],
                     []),
    ({"of": "x", "rows": ["path_next1"]}, "x", ["path_next1"]),
    ({"of": "x"}, None, []), (None, None, []),
])
def test_source_is_read(source: Any, name: Any, rows: list) -> None:
    """
    名前, 列の並び, 前後の行の値の 3 つの書き方を読み分ける

    Parameters
    ----------
    source: Any
        定義の source
    name: Any
        元の値の名前
    rows: list
        並べる行の列

    Returns
    ----------
    None
    """
    assert plain_source(source) == (name, rows)


def test_wrong_source_refused(tmp_path: Path) -> None:
    """
    測った写真を渡す入力には, 前後の行の値を書けない. 1 件の形を行の数で分けられな
    い入力と, 読めない source も断る

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    taken = {**AFTER["after"], "seen": {"low": 0.0, "high": 1.0}}
    with pytest.raises(ValueError, match="after は、ファイルで渡せません"):
        check_filed({"formula": "E(after)", "inputs": {"after": taken}},
                    {"x": "image"})

    dataset = runs_dataset(tmp_path)
    for item, told in [
        ({"of": "x", "rows": ["path_prev1", "path"]}, "2 行に分けられません"),
        ({"of": "x"}, "どの値かが分かりません"),
        ({"of": "columns.無い列", "rows": ["path_next1"]}, "無い列"),
    ]:
        spec = formula_spec("E(image) + E(after)", [2, 2], {**IMAGE, "after": {
            **AFTER["after"], "source": item
        }}, MODELS)
        save_formula(tmp_path, spec)
        with pytest.raises(ValueError, match=told):
            make_bundle(tmp_path / "bundle", spec, dataset, tmp_path / "w.pt")

    # 表だけのデータセットでは, 前後の行の値も列になっている
    pd.DataFrame({"角度": np.arange(20.0)}).to_csv(tmp_path / "table.csv",
                                                 index=False)
    data = load_data(tmp_path / "table.csv")
    export_dataset(data, {"format_version": 1, "task": "none", "steps": [],
                          "split": {"method": "random", "valid": 0.2}},
                   tmp_path / "table")
    spec = formula_spec("later * 2", [2, 1], {"later": {
        **LATER["later"], "source": {"of": "角度", "rows": ["番号_next1"]}
    }}, MODELS)
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match="列の名前で書いてください"):
        make_bundle(tmp_path / "bundle", spec, tmp_path / "table",
                    tmp_path / "w.pt")
