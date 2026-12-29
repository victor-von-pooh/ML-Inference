import io
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import linear_spec
from ml_eda import describe_loaders, export_dataset, load_data, load_dataset
from ml_modelcontrol import build_model
from PIL import Image

from ml_inference import (
    actions_of, describe_bundle, load_bundle, make_bundle, predict
)
from ml_inference.predict import read_source

# 行動の名前と, 1 度に出す歩数. 歩数と行動の数を違う数にして, 並びの取り違えに
# 気付けるようにする
NAMES = ["dx", "dy", "grip"]
STEPS = 2
TARGETS = [f"action_{step}_{name}" for step in range(STEPS) for name in NAMES]
RECORD = {"names": NAMES, "steps": STEPS}


def action_bundle(
    root: Path, targets: list[str], record: Optional[dict]
) -> Path:
    """
    2 つの状態から何歩か先までの行動を出す推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    targets: list[str]
        正解にする行動の列
    record: Optional[dict]
        データセットの説明に残す, 実演の行動の名前と歩数 (None なら残さない)

    Returns
    ----------
    bundle: Path
        推論パッケージの場所
    """
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(40, 2)), columns=["x", "y"])
    for index, name in enumerate(targets):
        frame[name] = frame["x"] * (index + 1) - frame["y"]
    source = root / "records.csv"
    frame.to_csv(source, index=False)
    key = {"targets": targets} if len(targets) > 1 else {"target": targets[0]}
    export_dataset(load_data(source), {
        "format_version": 1, **key, "task": "regression",
        "steps": [], "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, root / "ds")
    if record is not None:
        # ML-EDA が実演の記録を読んだときに残す説明と同じ形
        place = root / "ds" / "dataset.yaml"
        info = yaml.safe_load(place.read_text(encoding="utf-8"))
        info["source"]["demonstrations"] = {"action": record}
        place.write_text(yaml.safe_dump(info, allow_unicode=True),
                         encoding="utf-8")
    spec = linear_spec(2, len(targets))
    torch.save(build_model(spec).state_dict(), root / "w.pt")
    make_bundle(root / "bundle", spec, root / "ds", root / "w.pt")

    return root / "bundle"


def test_actions_match_model(tmp_path: Path) -> None:
    """
    行動の配列の歩と行動の並びが, 学習したモデルの出力の並びと一致し, 予測
    しなかった行は NaN になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = action_bundle(tmp_path, TARGETS, RECORD)
    assert describe_bundle(path)["actions"] == RECORD
    rows = pd.DataFrame({"x": [0.5, None, -1.0], "y": [1.0, 2.0, 0.25]})
    actions = actions_of(path, predict(path, rows))
    assert actions.shape == (3, STEPS, len(NAMES))
    assert np.isnan(actions[1]).all()

    # モデルの出力の i 番目は, i を行動の数で割った商の歩の, 余りの番号の行動
    model = build_model(linear_spec(2, len(TARGETS)))
    model.load_state_dict(torch.load(tmp_path / "w.pt", weights_only=True))
    given = torch.tensor(rows.loc[[0, 2]].to_numpy(), dtype=torch.float32)
    with torch.no_grad():
        output = model(given).numpy()
    for index in range(len(TARGETS)):
        step, order = divmod(index, len(NAMES))
        assert np.allclose(actions[[0, 2], step, order], output[:, index],
                           atol=1e-5)


@pytest.mark.parametrize("names", [["dx", "dy"], ["dx"]])
def test_single_step(tmp_path: Path, names: list[str]) -> None:
    """
    1 歩先だけの行動を出すモデルでも, 歩の軸のある配列で返すことを確かめる
    関数 (行動が 1 つなら, 予測の列は prediction だけになる)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: list[str]
        行動の名前

    Returns
    ----------
    None
    """
    path = action_bundle(tmp_path, [f"action_{name}" for name in names],
                         {"names": names, "steps": 1})
    result = predict(path, pd.DataFrame({"x": [0.5, 1.0], "y": [1.0, 0.0]}))
    actions = actions_of(path, result)
    assert actions.shape == (2, 1, len(names))
    assert np.allclose(actions[:, 0, 0], result["prediction"])


@pytest.mark.parametrize("targets, record", [
    (TARGETS, None), (TARGETS[:3], RECORD), (TARGETS[::-1], RECORD),
])
def test_actions_refused(
    tmp_path: Path, targets: list[str], record: Optional[dict]
) -> None:
    """
    実演の記録が無いか, 正解の列を減らしたか並べ替えたデータセットでは, 違う
    並びの行動を返さずに止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    targets: list[str]
        正解にする行動の列
    record: Optional[dict]
        データセットの説明に残す, 実演の行動の名前と歩数 (None なら残さない)

    Returns
    ----------
    None
    """
    path = action_bundle(tmp_path, targets, record)
    assert "actions" not in describe_bundle(path)
    result = predict(path, pd.DataFrame({"x": [0.5], "y": [1.0]}))
    with pytest.raises(ValueError, match="行動の並びにできません"):
        actions_of(path, result)


def test_actions_need_prediction(tmp_path: Path) -> None:
    """
    predict の結果でない表を渡すと, 無い列の名前を伝えて止まることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = action_bundle(tmp_path, TARGETS, RECORD)
    with pytest.raises(ValueError, match="prediction:action_0_dx"):
        actions_of(path, pd.DataFrame({"x": [0.5], "y": [1.0]}))


def write_records(root: Path, camera: Optional[str] = None) -> Path:
    """
    小さな LeRobot の形のフォルダを作る関数

    Parameters
    ----------
    root: Path
        作る場所
    camera: Optional[str] = None
        カメラの名前 (無ければ, 数の列だけの記録)

    Returns
    ----------
    root: Path
        作った場所
    """
    rows = [{
        "observation.state": [float(episode), float(step)],
        "action": [float(step), float(-episode), 1.0],
        "timestamp": step / 10, "frame_index": step,
        "episode_index": episode, "task_index": 0,
    } for episode in range(5) for step in range(8)]
    view = {}
    if camera is not None:
        # 1 枚ずつ明るさの違う画像を, 表の中に入れる
        view = {f"observation.images.{camera}": {
            "dtype": "image", "shape": [8, 12, 3],
            "names": ["height", "width", "channels"]
        }}
        for number, row in enumerate(rows):
            stream = io.BytesIO()
            Image.new("RGB", (12, 8), (number * 6, 90, 200)).save(
                stream, "PNG"
            )
            row[next(iter(view))] = {"bytes": stream.getvalue(), "path": None}
    file = root / "data" / "chunk-000" / "file-000.parquet"
    file.parent.mkdir(parents=True)
    (root / "meta").mkdir()
    pd.DataFrame(rows).to_parquet(file, index=False)
    pd.DataFrame({"task_index": [0]}, index=["箱を押す"]).to_parquet(
        root / "meta" / "tasks.parquet"
    )
    numbers = {"dtype": "float32", "shape": [2], "names": ["x", "y"]}
    single = {"dtype": "int64", "shape": [1], "names": None}
    (root / "meta" / "info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "fps": 10, "total_episodes": 5,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}"
                     ".parquet",
        "features": {
            "observation.state": numbers,
            "action": {"dtype": "float32", "shape": [3], "names": NAMES},
            "timestamp": {**single, "dtype": "float32"},
            **{name: single for name in ("frame_index", "episode_index",
                                         "task_index")}, **view,
        },
    }), encoding="utf-8")

    return root


@pytest.mark.parametrize("options", [
    {}, {"every": 2, "episode_end": "drop"}
])
def test_actions_from_records(tmp_path: Path, options: dict) -> None:
    """
    カメラの無い実演の記録で学習した推論パッケージが, 別の実演の記録のフォルダ
    を直に読んで, 行動の配列を返すことを確かめる関数. 学習のときに行を間引くか
    実演の終わりを除いても, 予測では全ての時刻の行動を返す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        学習のときの読み込みの設定

    Returns
    ----------
    None
    """
    if "lerobot" not in [item["name"] for item in describe_loaders()]:
        pytest.skip("実演の記録を読める ML-EDA が要る")
    from ml_eda import demonstration_recipe

    data = load_data(write_records(tmp_path / "records"), chunk=STEPS,
                     **options)
    recipe = {"format_version": 1, **demonstration_recipe(data)}
    export_dataset(data, recipe, tmp_path / "ds")
    width = load_dataset(tmp_path / "ds").tensors("train")[0].shape[1]
    spec = linear_spec(width, STEPS * len(NAMES))
    torch.save(build_model(spec).state_dict(), tmp_path / "w.pt")
    make_bundle(tmp_path / "bundle", spec, tmp_path / "ds",
                tmp_path / "w.pt")
    bundle = load_bundle(tmp_path / "bundle")
    new = write_records(tmp_path / "new")
    result = predict(bundle, new)
    assert (result["status"] == "ok").all() and len(result) == 40
    actions = actions_of(bundle, result)
    assert actions.shape == (40, STEPS, len(NAMES))

    # 渡した設定が先. 予測誤差の測り直しは, 学習のときと同じ設定で読む
    assert len(predict(bundle, new, {"every": 4})) == 10
    again = read_source(bundle, new, whole=False)
    assert len(again.frame) == (20 if options else 40)

    # 記録の表のファイルだけでも読める
    table = tmp_path / "new.csv"
    load_data(new).frame.to_csv(table, index=False)
    assert np.allclose(actions_of(bundle, predict(bundle, table)), actions)

    # 実演の記録でない推論パッケージは, 今までどおりファイルを求める
    (tmp_path / "other").mkdir()
    path = action_bundle(tmp_path / "other", TARGETS, None)
    with pytest.raises(ValueError, match="ファイルを選んで"):
        predict(path, tmp_path / "new")
