"""
式で求めた音を WAV に書き, 学習と違う周波数の音を飛ばすテスト
"""
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest
from ml_eda import export_dataset, load_data
from test_audio_output import LENGTH, RATE, read_wave, tone
from test_formula_bundles import write_index, write_run
from test_formula_files import (
    make_sounds, seen_file, sound_bundle, sound_folder
)
from test_formulas import (
    PICTURE, SMALL, formula_spec, layer, picture_dataset, save_formula,
    write_pictures
)

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, make_formula_bundles,
    predict, read_result, write_result
)
from ml_inference.audio import write_wav
from ml_inference.formula_sounds import GAIN

# 式の入力になる 1 つの音
SOUND = {"audio": {"shape": [2, 1, LENGTH], "dtype": "float32",
                   "source": "x"}}

# 1 つの音として書く決まり
ONE = {"rate": RATE, "axis": 1, "apart": False}

# 学習と違う周波数の音を飛ばした理由
OTHER_RATE = (
    "サンプリング周波数が 16,000 Hz で、学習の 8,000 Hz と違います。8,000 Hz に"
    "変えた音を渡してください。"
)


def write_sounds(folder: Path, count: int, rate: int = RATE) -> Path:
    """
    件ごとに高さの違う音を書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    count: int
        件数
    rate: int = RATE
        ファイルに書くサンプリング周波数 (サンプルの並びは変えない)

    Returns
    ----------
    folder: Path
        書いたフォルダ
    """
    folder.mkdir()
    for index in range(count):
        write_wav(folder / f"{index}.wav", tone(index)[None], rate)

    return folder


def write_backed(folder: Path, count: int) -> Path:
    """
    音と, 表の列で足す伴奏の音を書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    count: int
        件数

    Returns
    ----------
    folder: Path
        書いたフォルダ
    """
    write_sounds(folder, count)
    names = [f"{index}.wav" for index in range(count)]
    for index, name in enumerate(names):
        write_wav(folder / f"backing_{name}", tone(index)[None], RATE)
    pd.DataFrame({
        "file_name": names, "伴奏": [f"backing_{name}" for name in names]
    }).to_csv(folder / "metadata.csv", index=False)

    return folder


def sound_dataset(root: Path, steps: Optional[list] = None) -> Path:
    """
    音声のデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    steps: Optional[list] = None
        1 件ごとの前処理 (省くと無し)

    Returns
    ----------
    dataset: Path
        データセットのディレクトリ
    """
    export_dataset(load_data(write_sounds(root / "sounds", 10)), {
        "format_version": 1, "task": "none", "target": None, "steps": [],
        "item_steps": steps or [],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
    }, root / "dataset")

    return root / "dataset"


@pytest.mark.parametrize("formula, shape, sound, wave", [
    ("audio * 0.5", [1, LENGTH], ONE, [[0.5]]),
    ("mean(audio, dim=1)", [LENGTH], {**ONE, "axis": 0}, [[1.0]]),
    ("transpose(cat(audio, audio * 0.5, dim=1))", [LENGTH, 2],
     {**ONE, "axis": 0}, [[1.0], [0.5]]),
    ("cat(audio, audio * 0.5, dim=1)", [2, LENGTH], {**ONE, "apart": True},
     [[1.0], [0.5]]),
    ("cat(audio * 8, audio, dim=1)", [2, LENGTH], {**ONE, "apart": True},
     [[1.0], [0.125]]),
])
def test_sound_written(
    tmp_path: Path, formula: str, shape: list, sound: dict, wave: list
) -> None:
    """
    式で求めた音を, 学習に使った音の周波数の WAV に書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    shape: list
        1 件の値の形
    sound: dict
        音として書く決まり
    wave: list
        もとの音に掛けた数 (チャンネルごと. 音の大きさは, 小さくする前に 1 を超
        えた件だけ変わる)

    Returns
    ----------
    None
    """
    spec = formula_spec(formula, [2, *shape], SOUND)
    model = save_formula(tmp_path, spec)
    assert not model.state_dict()
    made = make_bundle(
        tmp_path / "bundle", spec, sound_dataset(tmp_path),
        tmp_path / "w.pt", sound=sound, rates={"audio": RATE}
    )
    assert made["output"] == {"form": "audio", "shape": shape, **sound}
    assert made["inputs"] == {"audio": {"source": "items", "rate": RATE}}
    assert load_bundle(tmp_path / "bundle").audio_rate == RATE

    # 1 を超える値のある件だけ, 一番大きい値が 1 になるまで小さくする
    source = write_sounds(tmp_path / "new", 3)
    result = infer(tmp_path / "bundle", source)
    root = write_result(result, tmp_path / "result")
    loud = formula.startswith("cat(audio * 8")
    for index, row in enumerate(read_result(root)["frame"].itertuples()):
        made_wave, rate = read_wave(root / row.artifact)
        assert rate == RATE and row.seconds == LENGTH / RATE
        given = tone(index) / (0.5 if loud else 1.0)
        assert np.allclose(made_wave, np.array(wave) * given, atol=2e-3)
        assert row.gain == pytest.approx(0.25 if loud else 1.0, rel=1e-2)
    assert any("3 件の音を小さくして" in text
               for text in result["sentences"]) == loud

    # 別々の音の数は, 分けて聞けるように結果に残る
    saved = read_result(root)
    apart = 2 if sound["apart"] else None
    assert saved["artifacts"].get("tracks") == apart
    assert saved["artifacts"]["rate"] == RATE
    assert any("別々の音が 2 つ" in text
               for text in result["sentences"]) == bool(apart)
    again = write_result(saved, tmp_path / "copied")
    assert read_result(again)["artifacts"] == saved["artifacts"]


def test_sound_from_other_data(tmp_path: Path) -> None:
    """
    雑音や画像から作る音も, 学習の段階で決めた周波数の WAV に書くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    sound = {**ONE, "rate": 4000}
    models = {"S": {"spec": layer((SMALL,), (1, 400))},
              "P": {"spec": layer(PICTURE, (1, 400))}}
    drawn = formula_spec("S(normal(件数, 4))", [2, 1, 400], None, models)
    drawn["inputs"] = {}
    save_formula(tmp_path, drawn)
    make_bundle(tmp_path / "drawn", drawn, None, tmp_path / "w.pt",
                sound=sound)
    result = infer(tmp_path / "drawn", {"count": 2, "seed": 3})
    root = write_result(result, tmp_path / "result")
    for name in ("000000", "000001"):
        wave, rate = read_wave(root / "artifacts" / f"{name}.wav")
        assert wave.shape == (1, 400) and rate == 4000
        assert np.abs(wave).max() > 0

    seen = formula_spec("P(image)", [2, 1, 400], None, models)
    save_formula(tmp_path, seen)
    make_bundle(tmp_path / "seen", seen, picture_dataset(tmp_path),
                tmp_path / "w.pt", sound=sound)
    rows = predict(tmp_path / "seen", write_pictures(tmp_path / "new", 2, 5))
    assert list(rows["seconds"]) == [0.1, 0.1]
    assert load_bundle(tmp_path / "seen").form == "audio"


@pytest.mark.parametrize("steps, told", [
    ([], True), ([{"op": "resample", "rate": RATE},
                  {"op": "fix_length", "seconds": LENGTH / RATE}], False)
])
def test_other_rate_skipped(
    tmp_path: Path, steps: list, told: bool
) -> None:
    """
    学習と違う周波数の音を, 前処理がそろえないときだけ, 理由を付けて飛ばすことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    steps: list
        1 件ごとの前処理
    told: bool
        飛ばすか

    Returns
    ----------
    None
    """
    spec = formula_spec("audio * 0.5", [2, 1, LENGTH], SOUND)
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, sound_dataset(tmp_path, steps),
                tmp_path / "w.pt", sound=ONE, rates={"audio": RATE})
    folder = write_sounds(tmp_path / "new", 2)
    write_wav(folder / "1.wav", tone(1)[None], 16000)
    rows = predict(tmp_path / "bundle", folder)
    assert list(rows["reason"]) == ["", OTHER_RATE if told else ""]


def test_other_rate_of_taken_sound(tmp_path: Path) -> None:
    """
    途中の名前に渡す音のファイルも, 学習と違う周波数なら理由を付けて飛ばし, 渡す
    音の周波数が画面の説明に入ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前処理で周波数をそろえないデータセットで作り直す
    spec = load_bundle(sound_bundle(tmp_path)[0]).spec
    export_dataset(load_data(tmp_path / "sounds"), {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [],
        "split": {"method": "stratified", "valid": 0.34, "seed": 0},
    }, tmp_path / "plain")
    count = spec["inputs"]["混ざった音"]["shape"][-1]
    made = make_bundle(
        tmp_path / "taken", spec, tmp_path / "plain", tmp_path / "w.pt",
        sound={**ONE, "apart": True}, rates={"混ざった音": RATE}
    )
    assert made["output"]["shape"] == [2, count]
    takes = describe_bundle(tmp_path / "taken")["formula"]["takes"]
    assert [take["rate"] for take in takes] == [RATE]

    folder = sound_folder(tmp_path / "new", make_sounds(2, 1, seed=6))
    write_wav(folder / "1.wav", make_sounds(1, 1)[0], 16000)
    result = infer(tmp_path / "taken", folder)
    assert list(result["frame"]["reason"]) == ["", OTHER_RATE]
    root = write_result(result, tmp_path / "result")
    wave, rate = read_wave(root / read_result(root)["frame"]["artifact"][0])
    assert wave.shape == (2, count) and rate == RATE


@pytest.mark.parametrize("taken", [False, True])
def test_other_rate_of_added_sound(tmp_path: Path, taken: bool) -> None:
    """
    表の列で足した音も, 学習と違う周波数なら理由を付けて飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    taken: bool
        途中の名前に渡す音か

    Returns
    ----------
    None
    """
    export_dataset(load_data(write_backed(tmp_path / "sounds", 10)), {
        "format_version": 1, "task": "none", "target": None, "steps": [],
        "item_steps": [], "materials": [
            {"name": "backing", "kind": "audio", "column": "伴奏",
             "item_steps": []}
        ],
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
    }, tmp_path / "dataset")
    waves = np.stack([tone(index)[None] for index in range(10)])
    added = seen_file(waves.astype(np.float32), "backing") if taken else {
        **SOUND["audio"], "source": "backing"
    }
    spec = formula_spec("(audio + other) / 2", [2, 1, LENGTH],
                        {**SOUND, "other": added})
    save_formula(tmp_path, spec)
    make_bundle(tmp_path / "bundle", spec, tmp_path / "dataset",
                tmp_path / "w.pt", sound=ONE,
                rates={"audio": RATE, "other": RATE})

    fresh = write_backed(tmp_path / "new", 3)
    write_wav(fresh / "backing_1.wav", tone(1)[None], 16000)
    rows = predict(tmp_path / "bundle", fresh)
    assert list(rows["reason"]) == ["", OTHER_RATE, ""]


def test_sounds_of_run(tmp_path: Path) -> None:
    """
    実験の一覧に残った決まりが推論パッケージに入り, 決まりの無い一覧では, 今まで
    どおり数の並びになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec("audio * 0.5", [2, 1, LENGTH], SOUND)
    run = write_run(tmp_path, [spec, spec, spec], weights=False)
    index = json.loads((run / "formulas" / "index.json").read_text("utf-8"))
    first, second, third = index["formulas"]
    first.update(sound=ONE, rates={"audio": RATE})
    second.update(sound=None, rates=None)
    write_index(run, index)
    make_formula_bundles(tmp_path / "made", run, sound_dataset(tmp_path))
    found = [load_bundle(tmp_path / "made" / name) for name in "123"]
    assert [bundle.form for bundle in found] == ["audio", "array", "array"]
    rows = predict(found[1], write_sounds(tmp_path / "new", 1))
    assert GAIN not in rows.columns


@pytest.mark.parametrize("options, message", [
    ({"sound": {**ONE, "rate": 0}}, "値の形と合いません"),
    ({"sound": {**ONE, "axis": 2}}, "値の形と合いません"),
    ({"sound": {"rate": RATE, "axis": 1}}, "値の形と合いません"),
    ({"rates": {"noise": RATE}}, "式の入力の名前から"),
    ({"rates": {"audio": "8000"}}, "式の入力の名前から"),
])
def test_sound_checked(tmp_path: Path, options: dict, message: str) -> None:
    """
    値の形や入力の名前と合わない音の決まりを断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict
        音の決まり
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    spec = formula_spec("audio * 0.5", [2, 1, LENGTH], SOUND)
    save_formula(tmp_path, spec)
    with pytest.raises(ValueError, match=message):
        make_bundle(tmp_path / "bundle", spec, sound_dataset(tmp_path),
                    tmp_path / "w.pt", **options)


def test_sound_only_for_formulas(tmp_path: Path) -> None:
    """
    式でないモデルに, 音の決まりを渡せないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    with pytest.raises(ValueError, match="式でつないだモデルだけ"):
        make_bundle(tmp_path / "bundle", layer((4,), (1,)), None,
                    tmp_path, sound=ONE)
