"""
学習でそろえた長さより長い音に, 音の一部だけから答えたことを伝えるテスト
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from ml_eda import export_dataset, load_data
from test_audio import RATE as LABEL_RATE, SECONDS as LABEL_SECONDS
from test_audio import tone as label_tone, write_wave
from test_audio_output import LENGTH, RATE, SECONDS, tone
from test_formula_columns import FRESH, room_bundle
from test_formula_files import make_sounds, sound_bundle, sound_folder
from test_formula_sounds import ONE, SOUND, write_backed, write_sounds
from test_formulas import formula_spec, save_formula
from test_item_ranges import sound_bundle as label_bundle

from ml_inference import infer, make_bundle, predict, read_result, write_result
from ml_inference.audio import write_wav
from ml_inference.heard import second_text

# 学習で音の長さをそろえる手順
FIXED = {"op": "fix_length", "seconds": SECONDS}


def cut_bundle(root: Path, steps: list[dict], added: bool = False) -> Path:
    """
    長さをそろえた音で学習した式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    steps: list[dict]
        1 件ごとの前処理
    added: bool = False
        伴奏の音も渡す式か (伴奏も同じ手順でそろえる)

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    source = write_backed(root / "sounds", 10) if added else (
        write_sounds(root / "sounds", 10)
    )
    beside = [{"name": "backing", "kind": "audio", "column": "伴奏",
               "item_steps": steps}] if added else []
    export_dataset(load_data(source), {
        "format_version": 1, "task": "none", "target": None, "steps": [],
        "item_steps": steps, "materials": beside,
        "split": {"method": "random", "valid": 0.2, "test": 0.2, "seed": 0},
    }, root / "dataset")
    other = {"other": {**SOUND["audio"], "source": "backing"}} if added else {}
    spec = formula_spec("(audio + other) / 2" if added else "audio * 0.5",
                        [2, 1, LENGTH], {**SOUND, **other})
    save_formula(root, spec)
    make_bundle(
        root / "bundle", spec, root / "dataset", root / "w.pt", sound=ONE,
        rates={"audio": RATE, **({"other": RATE} if added else {})}
    )

    return root / "bundle"


@pytest.mark.parametrize("align, place", [
    (None, "先頭"), ("start", "先頭"), ("center", "真ん中")
])
def test_answered_part_is_told(
    align: str, place: str, tmp_path: Path
) -> None:
    """
    長い音の一部だけから答えたことを, その件の理由と結果の文の両方で伝え, 長さの
    合う音と, 端が少しだけ違う音では何も言わないことを確かめる関数
    """
    steps = [{**FIXED, **({"align": align} if align else {})}]
    bundle, folder = cut_bundle(tmp_path, steps), tmp_path / "new"
    folder.mkdir()
    for name, seconds in (("a", 60), ("b", SECONDS), ("c", SECONDS + 0.01),
                          ("d", SECONDS / 2)):
        write_wav(folder / f"{name}.wav", tone(0, seconds)[None], RATE)
    result = infer(bundle, folder)
    frame = result["frame"]
    assert set(frame["status"]) == {"ok"} and list(frame["reason"]) == [
        f"この音は 60 秒ありますが、{place}の 0.25 秒だけから答えを出しています。",
        "", "", ""
    ]
    told = [text for text in result["sentences"] if "だけから" in text]
    assert result["sentences"][1:2] == told == [
        "1 件の音は、学習でそろえた長さの 0.25 秒より長いので、"
        f"{place}の 0.25 秒だけから答えを出しています。残りの部分は使っていないの"
        "で、全体の答えが要るときは、音を 0.25 秒ごとのファイルに分けて渡してくだ"
        "さい。"
    ]

    # 文を作り直すアプリのために, 分けても渡す. 結果のファイルにも残る
    assert result["heard_sentences"] == told
    saved = read_result(write_result(result, tmp_path / "result"))
    assert told[0] in saved["sentences"]
    assert saved["heard_sentences"] == told
    assert saved["frame"]["reason"][0] == frame["reason"][0]


def test_free_length_is_not_told(tmp_path: Path) -> None:
    """
    長さをそろえずに学習したモデルでは, 音を切らないので何も言わず, 長さの違う音は
    今までと同じ理由で飛ばすことを確かめる関数
    """
    bundle, folder = cut_bundle(tmp_path, []), tmp_path / "new"
    folder.mkdir()
    write_wav(folder / "a.wav", tone(0)[None], RATE)
    write_wav(folder / "b.wav", tone(0, 1)[None], RATE)
    result = infer(bundle, folder)
    assert list(result["frame"]["status"]) == ["ok", "skipped"]
    assert "サンプルの数が 8,000" in result["frame"]["reason"][1]
    assert not any("だけから" in text for text in result["sentences"])
    assert result["heard_sentences"] == []


def test_labels_of_long_sounds_are_told(tmp_path: Path) -> None:
    """
    音を分類するモデルでも, 長い音の一部だけから答えたことを, 結論の文とは分けても
    渡し, 音の全体から答えたときは空にすることを確かめる関数
    """
    bundle = label_bundle(tmp_path)
    wave = label_tone(300, LABEL_SECONDS, LABEL_RATE)
    write_wave(tmp_path / "same" / "a.wav", wave, LABEL_RATE)
    assert infer(bundle, tmp_path / "same")["heard_sentences"] == []

    write_wave(tmp_path / "long" / "a.wav", np.tile(wave, (9, 1)), LABEL_RATE)
    result = infer(bundle, tmp_path / "long")
    told, = result["heard_sentences"]
    assert result["sentences"][1] == told and result["outside_sentences"] == []
    assert told.startswith("1 件の音は、学習でそろえた長さの 0.1 秒より長いので")


def test_tables_have_nothing_to_hear(tmp_path: Path) -> None:
    """
    音を渡さないモデルでは, 空の並びになることを確かめる関数
    """
    assert infer(room_bundle(tmp_path)[0], FRESH)["heard_sentences"] == []


def test_added_sound_is_told_once(tmp_path: Path) -> None:
    """
    件の音と足した音の両方が長い件では 1 度だけ, 足した音だけが長い件では, その音の
    名前を付けて伝えることを確かめる関数
    """
    bundle, folder = cut_bundle(tmp_path, [FIXED], True), tmp_path / "new"
    folder.mkdir()
    for name, main, other in (("a", 2, 2), ("b", SECONDS, 3)):
        write_wav(folder / f"{name}.wav", tone(0, main)[None], RATE)
        write_wav(folder / f"backing_{name}.wav", tone(1, other)[None], RATE)
    pd.DataFrame({
        "file_name": ["a.wav", "b.wav"],
        "伴奏": ["backing_a.wav", "backing_b.wav"]
    }).to_csv(folder / "metadata.csv", index=False)
    frame = predict(bundle, folder)
    assert list(frame["reason"]) == [
        "この音は 2 秒ありますが、先頭の 0.25 秒だけから答えを出しています。",
        "「伴奏」の音は 3 秒ありますが、先頭の 0.25 秒だけから答えを出していま"
        "す。"
    ]
    assert [np.shape(value) for value in frame["output"]] == [(1, LENGTH)] * 2


def test_taken_sound_is_told(tmp_path: Path) -> None:
    """
    途中の名前に渡す音のファイルが長いときも, 理由と結果の文の両方で伝えることを確
    かめる関数
    """
    sounds = make_sounds(2, 1, seed=6)
    folder = sound_folder(tmp_path / "new", sounds[:1])
    sound_folder(folder / "long", np.tile(sounds[1:], 40))
    result = infer(sound_bundle(tmp_path)[0], folder)
    short, long = result["frame"].sort_values("duration")["reason"]
    assert short == "" and "先頭の" in long and "だけから" in long
    assert any("だけから答えを" in text for text in result["sentences"])


def test_seconds_are_short() -> None:
    """
    秒を, 小数第 2 位までの短い文字にすることを確かめる関数
    """
    seconds = (600, 1.0, 0.25, 61.2345, 5400)
    assert [second_text(value) for value in seconds] == [
        "600 秒", "1 秒", "0.25 秒", "61.23 秒", "5,400 秒"
    ]
