"""
写真, 音, 数値の配列をそのまま渡すモデルで, 学習した件の値の範囲を推論パッケージに
残し, 範囲の外の件を伝えるテスト
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import flat_spec, save_weights
from ml_eda import export_dataset, load_data, load_dataset
from ml_modelcontrol import compare_seen
from PIL import Image
from test_array_reading import make_items, save_folder, train_bundle
from test_audio import RATE, SECONDS, tone, write_wave
from test_formula_beside import (
    ANGLE, IMAGE, MEMO, WORDS, shots_bundle, write_shots
)
from test_segments import (
    STEPS, level_dataset, level_spec, level_weights, write_level
)

from ml_inference import infer, load_bundle, make_bundle, predict
from ml_inference.formula_takes import seen_gap
from ml_inference.item_ranges import (
    CHUNK, MEASURED, RANGES_FILE, read_ranges, spread_starts
)


def sound_bundle(root: Path) -> Path:
    """
    大きさが 0.5 の音を高さで分ける推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    for index in range(4):
        for name, pitch in (("low", 200), ("high", 1500)):
            write_wave(root / "sounds" / name / f"{index}.wav",
                       tone(pitch, SECONDS, RATE), RATE)
    export_dataset(load_data(root / "sounds"), {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "fix_length", "seconds": SECONDS}],
        "split": {"method": "stratified", "valid": 0.25, "seed": 0},
    }, root / "ds")
    spec = flat_spec([1, int(RATE * SECONDS)], 2)
    make_bundle(root / "bundle", spec, root / "ds",
                save_weights(spec, root / "w.pt"))

    return root / "bundle"


def test_quiet_sounds_are_told(tmp_path: Path) -> None:
    """
    学習の 100 分の 1 の大きさの音に印と倍率が付き, 学習と同じ大きさの音では列も増
    えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = sound_bundle(tmp_path)
    item, = read_ranges(load_bundle(bundle)).values()
    train = load_dataset(tmp_path / "ds").frames["train"]
    assert item["name"] == "音声" and item["seen"]["count"] == len(train)
    assert item["seen"]["high"] == pytest.approx(0.5, abs=1e-3)

    write_wave(tmp_path / "same" / "a.wav", tone(300, SECONDS, RATE), RATE)
    result = infer(bundle, tmp_path / "same")
    assert "outside" not in result["frame"]
    assert result["summary"]["outside"] == 0
    assert result["outside_sentences"] == []

    write_wave(tmp_path / "mixed" / "a.wav", tone(300, SECONDS, RATE), RATE)
    write_wave(tmp_path / "mixed" / "b.wav",
               tone(300, SECONDS, RATE) / 100, RATE)
    result = infer(bundle, tmp_path / "mixed")
    marks = [*result["frame"]["outside"]]
    assert marks == ["", "音声 (大きさが学習の約 100 分の 1)"]
    assert result["summary"]["outside"] == 1
    told, = result["outside_sentences"]
    assert result["sentences"][1] == told
    assert told.startswith("渡した 音声 のうち 1 件は、学習で見た値の範囲の外")
    assert "学習で見た値 (読み込みと前処理の後) は -0.5〜0.5" in told


def test_whole_numbers_are_told(tmp_path: Path) -> None:
    """
    数値の配列では, 前処理を済ませた値で比べ, 全体の大きさのずれも伝えることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_folder(tmp_path / "train", make_items(40, 0),
                         make_items(40, 1))
    bundle = train_bundle(tmp_path, source)
    item, = read_ranges(load_bundle(bundle)).values()
    assert item["name"] == "配列" and item["seen"]["count"] == 30
    assert -6 < item["seen"]["low"] < -2 and 2 < item["seen"]["high"] < 6

    same = save_folder(tmp_path / "same", make_items(9, 2))
    assert "outside" not in predict(bundle, same)
    far = save_folder(tmp_path / "far", make_items(9, 2) * 1000)
    result = predict(bundle, far)
    assert result["outside"].str.startswith("配列 (大きさが学習の約 ").all()
    shift, beyond = result.attrs["outside_sentences"]
    assert "単位が違う可能性があります。" in shift
    assert beyond.startswith("渡した 配列 のうち 9 件は、")


def test_every_form_tells_in_the_result(tmp_path: Path) -> None:
    """
    数値の配列や時間の区間を答えるモデルでも, 範囲を外れたことを結論の件数の文のす
    ぐ後に書き, 外れた件の数を要約に入れる. 1 件を何行にも分ける時間の区間の表で
    も, 件で数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = save_folder(tmp_path / "train", make_items(8, 0),
                         make_items(8, 1))
    bundle = train_bundle(tmp_path, source)
    items = make_items(5, 2)
    items[[1, 3]] *= 1000
    result = infer(bundle, save_folder(tmp_path / "far", items))
    marks = [*result["frame"]["outside"]]
    assert [bool(mark) for mark in marks] == [False, True, False, True, False]
    assert result["form"] == "array" and result["summary"]["outside"] == 2
    told, = result["outside_sentences"]
    assert result["sentences"][:2] == ["5 件のうち 5 件を推論。", told]
    assert told.startswith("渡した 配列 のうち 2 件は、学習で見た値の範囲の外")
    result = infer(bundle, save_folder(tmp_path / "same", make_items(5, 2)))
    assert result["outside_sentences"] == []
    assert result["summary"]["outside"] == 0

    root = tmp_path / "level"
    make_bundle(root / "bundle", level_spec(), level_dataset(root),
                level_weights(root / "w.pt"), form="segments",
                output_options={"classes": ["loud", "quiet"], "step": 0.01,
                                "threshold": 0.9, "min_seconds": 0.02})
    write_level(root / "fresh/a.wav", [0.9] * 15 + [0.0] * (STEPS - 15))
    write_level(root / "fresh/b.wav", [0.5] * STEPS)
    result = infer(root / "bundle", root / "fresh")
    assert [*result["frame"]["item"]] == [0, 0, 1]
    marks = [bool(mark) for mark in result["frame"]["outside"]]
    assert marks == [True, True, False]
    assert result["summary"]["outside"] == 1
    told, = result["outside_sentences"]
    assert result["sentences"][1] == told
    assert told.startswith("渡した 音声 のうち 1 件は、")


def test_photos_and_columns_are_told_together(tmp_path: Path) -> None:
    """
    写真と表の列の両方を使う式では, どちらの外れも同じ列に並ぶことを確かめる関数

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
    assert [*read_ranges(load_bundle(bundle))] == ["items"]
    fresh = write_shots(tmp_path / "fresh", 3, 7)
    dark = np.zeros((10, 12, 3), dtype=np.uint8)
    for name in ("01.png", "02.png"):
        Image.fromarray(dark).save(fresh / name)
    table = (fresh / "metadata.csv").read_text(encoding="utf-8").splitlines()
    name, _, *rest = table[3].split(",")
    table[3] = ",".join([name, "9000", *rest])
    (fresh / "metadata.csv").write_text("\n".join(table), encoding="utf-8")
    result = predict(bundle, fresh)
    assert [*result["outside"]] == ["", "画像", "角度、画像"]
    assert len(result.attrs["outside_sentences"]) == 2


def test_bundles_without_the_file(tmp_path: Path) -> None:
    """
    範囲のファイルが無い前の推論パッケージと, 知らないバージョンのファイルでは, 何も
    伝えずに推論できることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = sound_bundle(tmp_path)
    write_wave(tmp_path / "quiet" / "a.wav",
               tone(300, SECONDS, RATE) / 100, RATE)
    assert "outside" in predict(bundle, tmp_path / "quiet")
    path = bundle / "dataset" / RANGES_FILE
    found = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**found, "version": 2}), encoding="utf-8")
    for _ in range(2):
        result = infer(bundle, tmp_path / "quiet")
        assert [*result["frame"]["status"]] == ["ok"]
        assert "outside" not in result["frame"]
        assert "outside_sentences" not in result
        path.unlink(missing_ok=True)


def test_words_have_no_range(tmp_path: Path) -> None:
    """
    文のトークンの番号と, 式が使わない写真では, 範囲を測らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, _ = shots_bundle(tmp_path, "W(memo)", [1], MEMO, texts=[WORDS])
    assert not (bundle / "dataset" / RANGES_FILE).exists()


def test_items_are_taken_from_the_whole() -> None:
    """
    件数が上限より多ければ, 全体から同じ間隔で, 上限の件数だけを測ることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert spread_starts(0) == []
    assert spread_starts(130) == [0, 64, 128]
    starts = spread_starts(50_000)
    assert len(starts) * CHUNK == MEASURED
    assert starts[0] == 0 and starts[-1] == 50_000 - CHUNK
    assert max(np.diff(starts)) - min(np.diff(starts)) <= 1


def test_parts_give_the_same_answer() -> None:
    """
    何件かずつ比べても, 一度に比べたときと同じ答えになることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    value = rng.normal(size=(150, 3, 4)) * rng.uniform(0.1, 60, (150, 1, 1))
    seen = {"low": -4.0, "high": 4.0, "size_low": 0.7, "size_high": 1.3,
            "size_mid": 1.0, "count": 100}
    kept = np.arange(1, 150)
    beyond, ratios, shift = seen_gap(seen, value, kept)
    whole = compare_seen(seen, torch.from_numpy(value[kept]))
    assert (beyond == whole.outside.numpy()).all() and beyond.any()
    assert np.allclose(ratios, whole.ratios.numpy())
    assert shift == pytest.approx(whole.shift)
