"""
録音を区間に分けて学習したモデルの推論で, 新しい録音も同じ秒数で分け, 答えを録音ごと
に 1 本の WAV につなげることのテスト
"""
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from ml_eda import ITEM_STEPS, export_dataset, load_data, read_audio
from test_audio_output import ITEM_STEPS as SOUND_STEPS
from test_audio_output import RATE, gain_spec, gain_weights
from test_formula_sounds import ONE
from test_formulas import formula_spec, save_formula

from ml_inference import (
    infer, make_bundle, read_result, write_result, write_run
)
from ml_inference.joined_sounds import Piece, sample_count, sound_pieces
from ml_inference.runs import RUNS_KEY

# 分ける秒数と, 1 件のサンプルの数
SECONDS = 0.25
LENGTH = int(RATE * SECONDS)


def make_noise(count: int, loud: float = 0.4, seed: int = 0) -> np.ndarray:
    """
    雑音の値を作る関数

    Parameters
    ----------
    count: int
        サンプルの数
    loud: float = 0.4
        いちばん大きい値
    seed: int = 0
        乱数の種

    Returns
    ----------
    values: np.ndarray
        16 bit の整数
    """
    noise = np.random.default_rng(seed).uniform(-loud, loud, count)
    values = np.round(noise * 32767).astype("<i2")

    return values


def save_sound(path: Path, values: np.ndarray, rate: int = RATE) -> None:
    """
    整数の値を, そのまま WAV に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    values: np.ndarray
        16 bit の整数
    rate: int = RATE
        サンプリング周波数

    Returns
    ----------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(values.tobytes())


def read_sound(path: Path) -> tuple[np.ndarray, int]:
    """
    WAV の値を整数のまま読む関数

    Parameters
    ----------
    path: Path
        読むファイル

    Returns
    ----------
    found: tuple[np.ndarray, int]
        (サンプル, チャンネル) の整数と, サンプリング周波数
    """
    with wave.open(str(path), "rb") as stream:
        raw = stream.readframes(stream.getnframes())
        shape = (-1, stream.getnchannels())
        rate = stream.getframerate()
    values = np.frombuffer(raw, dtype="<i2").reshape(shape)

    return values, rate


def split_bundle(
    root: Path, formula: str = "audio * 1", shape: tuple = (1, LENGTH),
    steps: Optional[list] = None, pair: bool = False
) -> Path:
    """
    録音を区間に分けて書き出したデータの, 式の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    formula: str = "audio * 1"
        答えの式
    shape: tuple = (1, LENGTH)
        1 件の答えの形
    steps: Optional[list] = None
        1 件ごとの前処理 (省くと無し)
    pair: bool = False
        組の音 (other) も渡すか

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    source, beside = root / "learned", []
    for index in range(4):
        noise = make_noise(3 * LENGTH, seed=index)
        save_sound(source / f"mix/{index}.wav", noise)
        if pair:
            save_sound(source / f"other/{index}.wav", noise // 2)
    if pair:
        beside = [{"name": "other", "kind": "audio", "column": "other",
                   "item_steps": steps or []}]
    options = {"folders": "pair"} if pair else {}
    export_dataset(load_data(
        source, loader="audio_folder", split_seconds=SECONDS, **options
    ), {
        "format_version": 1, "task": "none", "target": None, "steps": [],
        "item_steps": steps or [], "materials": beside,
        "split": {"method": "group", "column": "file", "valid": 0.25,
                  "test": 0.25, "seed": 0},
    }, root / "dataset")
    item = {"shape": [2, 1, shape[-1]], "dtype": "float32"}
    inputs = {"audio": {**item, "source": "x"}}
    if pair:
        inputs["other"] = {**item, "source": "other"}
    spec = formula_spec(formula, [2, *shape], inputs)
    save_formula(root, spec)
    make_bundle(root / "bundle", spec, root / "dataset", root / "w.pt",
                sound=ONE, rates=dict.fromkeys(inputs, RATE))

    return root / "bundle"


def test_each_recording_becomes_one_sound(tmp_path: Path) -> None:
    """
    どの長さの録音でも, つないだ音は, 渡した録音とサンプルの数も値も同じになる (答え
    が入力と同じ値の式)
    """
    bundle, new = split_bundle(tmp_path), tmp_path / "new"
    counts = [LENGTH, 4 * LENGTH, 4 * LENGTH + 1, 5 * LENGTH - 1, 300]
    given = {f"{index}.wav": make_noise(count, seed=index)
             for index, count in enumerate(counts)}
    for name, values in given.items():
        save_sound(new / name, values)
    result = infer(bundle, new)
    assert result[RUNS_KEY] == [
        {"name": f"{index}.wav", "steps": steps, "empty": 0,
         "seconds": count / RATE}
        for index, (count, steps) in enumerate(zip(counts, [1, 5, 5, 6, 1]))
    ]
    told = [
        "録音 5 本を、学習のときと同じ 0.25 秒の区間に分けて計算しました (全部で 18"
        " 件)。答えは、録音ごとに 1 本の音につなげて受け取れます。"
    ]
    assert result["heard_sentences"] == told
    assert result["summary"]["seconds"] == pytest.approx(sum(counts) / RATE)
    assert told[0] in result["sentences"]
    kept = read_result(write_result(result, tmp_path / "out"))
    assert kept[RUNS_KEY] == result[RUNS_KEY]
    assert kept["heard_sentences"] == told

    # 表の並びを変えても, 時刻の順につなぐ
    kept["frame"] = kept["frame"].iloc[::-1]
    for name, values in given.items():
        found, rate = read_sound(write_run(kept, name, tmp_path / "one.wav"))
        assert rate == RATE and np.array_equal(found[:, 0], values)
    with pytest.raises(ValueError, match="録音「9.wav」が、この結果に"):
        write_run(kept, "9.wav", tmp_path / "9.wav")


def test_one_file_is_split_too(tmp_path: Path) -> None:
    """
    WAV を 1 つだけ渡しても, 同じ秒数で分けて 1 本に戻す
    """
    given = make_noise(3 * LENGTH + 77)
    save_sound(tmp_path / "song.wav", given)
    result = infer(split_bundle(tmp_path), tmp_path / "song.wav")
    kept = read_result(write_result(result, tmp_path / "out"))
    assert [run["name"] for run in kept[RUNS_KEY]] == ["song.wav"]
    found = read_sound(write_run(kept, "song.wav", tmp_path / "one.wav"))[0]
    assert np.array_equal(found[:, 0], given)


@pytest.mark.parametrize("rate, count", [
    (11025, 33333), (11025, 22050), (16000, 40001), (44100, 100003)
])
def test_length_at_another_rate(rate: int, count: int, tmp_path: Path) -> None:
    """
    周波数をそろえて学習した答えの長さは, もとの秒数との差が 1 サンプルより小さい. 区
    間のつなぎ目でも, 音の位置がずれない
    """
    steps = [{"op": "resample", "rate": RATE},
             {"op": "fix_length", "seconds": SECONDS}]
    times = np.arange(count) / rate
    values = np.round(np.sin(2 * np.pi * 300 * times) * 9000).astype("<i2")
    save_sound(tmp_path / "new/a.wav", values, rate)
    result = infer(split_bundle(tmp_path, steps=steps), tmp_path / "new")
    # 録音の全体から答えるので, 一部だけから答えたとは言わない
    assert set(result["frame"]["reason"]) == {""}
    assert not any("だけから" in text for text in result["sentences"])
    kept = read_result(write_result(result, tmp_path / "out"))
    found, made = read_sound(write_run(kept, "a.wav", tmp_path / "one.wav"))
    assert made == RATE
    assert abs(len(found) / RATE - count / rate) < 1 / RATE
    wanted = np.sin(2 * np.pi * 300 * np.arange(len(found)) / RATE) * 9000
    gaps = np.abs(found[:, 0] - wanted)
    assert np.median(gaps) < 400 and gaps.max() < 5000


def test_loudness_is_the_same_in_a_recording(tmp_path: Path) -> None:
    """
    音が割れないように一部の区間だけを小さくしても, つないだ音では倍率がそろう
    """
    values = make_noise(2 * LENGTH, 0.1)
    values[LENGTH:] *= 5
    save_sound(tmp_path / "new/a.wav", values)
    result = infer(split_bundle(tmp_path, "audio * 4"), tmp_path / "new")
    gains = result["frame"]["gain"].tolist()
    assert gains[0] == 1 and gains[1] < 0.6
    kept = read_result(write_result(result, tmp_path / "out"))
    found = read_sound(write_run(kept, "a.wav", tmp_path / "one.wav"))[0]
    assert np.abs(found[:, 0] - values * 4.0 * gains[1]).max() < 2


def test_parts_without_answers_are_silent(tmp_path: Path) -> None:
    """
    答えの無い区間は, 隣の区間と重なる所を除いて無音にする. 答えが 1 つも無ければ, 理
    由を伝えて止まる
    """
    given = make_noise(3 * LENGTH)
    save_sound(tmp_path / "new/a.wav", given)
    save_sound(tmp_path / "new/b.wav", given[:LENGTH])
    result = infer(split_bundle(tmp_path), tmp_path / "new")
    assert result["frame"]["start"].tolist() == [0, 0.2, 0.4, 0.52, 0]
    result["frame"].at[1, "output"] = None
    result["frame"].at[4, "output"] = None
    kept = read_result(write_result(result, tmp_path / "out"))
    found = read_sound(write_run(kept, "a.wav", tmp_path / "one.wav"))[0]
    wanted = given.copy()
    wanted[LENGTH:round(0.4 * RATE)] = 0
    assert np.array_equal(found[:, 0], wanted)
    with pytest.raises(ValueError, match="答えのある区間がありません"):
        write_run(kept, "b.wav", tmp_path / "2.wav")


def test_uneven_pairs_end_in_silence(tmp_path: Path) -> None:
    """
    組の音が短い録音では, 短いほうが終わった後を無音にして, 文で伝える
    """
    bundle = split_bundle(tmp_path, "audio + other * 0", pair=True)
    given = make_noise(4 * LENGTH)
    save_sound(tmp_path / "new/mix/a.wav", given)
    save_sound(tmp_path / "new/other/a.wav", given[:2 * LENGTH])
    result = infer(bundle, tmp_path / "new")
    assert (
        "組の音の長さが違う録音が 1 本あります。短いほうが終わった後は計算していな"
        "いので、つないだ音では無音になります。"
    ) in result["sentences"]
    kept = read_result(write_result(result, tmp_path / "out"))
    name = kept[RUNS_KEY][0]["name"]
    found = read_sound(write_run(kept, name, tmp_path / "one.wav"))[0]
    assert np.array_equal(found[:2 * LENGTH, 0], given[:2 * LENGTH])
    assert len(found) == 4 * LENGTH

    # 区間の始まりをそろえるので, 終わりから 0.04 秒までは計算することがある
    assert not found[2 * LENGTH + round(0.04 * RATE):].any()


def test_answers_of_other_lengths_stay_apart(tmp_path: Path) -> None:
    """
    答えの音の長さが区間と違うモデルでは, 1 本につながないことを伝える
    """
    steps = [{"op": "fix_length", "seconds": SECONDS / 2}]
    bundle = split_bundle(tmp_path, shape=(1, LENGTH // 2), steps=steps)
    save_sound(tmp_path / "new/a.wav", make_noise(2 * LENGTH))
    result = infer(bundle, tmp_path / "new")
    assert RUNS_KEY not in result
    assert any("1 本の音につなぐことはできません" in text
               for text in result["sentences"])


def write_table(
    root: Path, counts: list[int], seed: int = 0, quiet: int = 0
) -> np.ndarray:
    """
    入力の録音と, 正解の録音を書いた表を作る関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    counts: list[int]
        録音ごとのサンプルの数
    seed: int = 0
        乱数の種
    quiet: int = 0
        初めの録音の始めに置く, 完全な無音のサンプルの数

    Returns
    ----------
    last: np.ndarray
        最後の録音の入力の値
    """
    rows = ["file_name,clean"]
    for index, count in enumerate(counts):
        clean = make_noise(count, seed=seed + index)
        last = clean + make_noise(count, 0.04, seed + index + 90)
        if index == 0:
            clean[:quiet] = last[:quiet] = 0
        save_sound(root / f"noisy/{index}.wav", last)
        save_sound(root / f"clean/{index}.wav", clean)
        rows.append(f"noisy/{index}.wav,clean/{index}.wav")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n", "utf-8")

    return last


def table_bundle(root: Path, counts: list[int], quiet: int = 0) -> Path:
    """
    正解の録音を表に書いたデータを区間に分けて, 音を返すモデルの推論パッケージを作る関
    数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    counts: list[int]
        録音ごとのサンプルの数
    quiet: int = 0
        初めの録音の始めに置く, 完全な無音のサンプルの数

    Returns
    ----------
    bundle: Path
        推論パッケージ
    """
    write_table(root / "learned", counts, quiet=quiet)
    export_dataset(load_data(
        root / "learned", loader="audio_folder", split_seconds=SECONDS
    ), {
        "target": "clean", "item_steps": [dict(s) for s in SOUND_STEPS],
        "target_steps": [{"op": "align_audio"}],
        "split": {"method": "group", "column": "file", "valid": 0.25,
                  "test": 0.0, "seed": 0},
    }, root / "dataset")
    make_bundle(root / "bundle", gain_spec(), root / "dataset",
                gain_weights(root / "w.pt"), form="audio",
                target={"kind": "audio"})

    return root / "bundle"


def test_parts_are_compared_with_the_truth(tmp_path: Path) -> None:
    """
    正解の音声を表に書いた録音も, 区間ごとに正解と比べ, 答えを 1 本につなげる
    """
    table_bundle(tmp_path, [3 * LENGTH] * 4)
    given = write_table(tmp_path / "new", [2 * LENGTH + 300], 50)
    result = infer(tmp_path / "bundle", tmp_path / "new")
    metric = result["truth_metric"]
    assert metric["reason"] is None and metric["rows"] == len(result["frame"])
    assert 15 < metric["value"] < 25
    kept = read_result(write_result(result, tmp_path / "out"))
    name = kept[RUNS_KEY][0]["name"]
    found = read_sound(write_run(kept, name, tmp_path / "one.wav"))[0]
    assert np.array_equal(found[:, 0], given)

    # 学習に使った録音をもう一度渡すと, 区間の始まりがずれても見分けて比べない
    result = infer(tmp_path / "bundle", tmp_path / "learned")
    frame = result["frame"]
    assert result["truth_metric"]["learned"] == len(frame)
    assert set(frame.groupby("file")["learned"].nunique()) == {1}
    assert sorted(frame.drop_duplicates("file")["learned"]) == (
        ["train"] * 3 + ["valid"]
    )
    assert frame["start"].nunique() > 3


def test_silence_does_not_mark_a_recording_as_learned(tmp_path: Path) -> None:
    """
    学習の録音と同じように完全な無音で始まる新しい録音は, 無音の区間だけを学習に使っ
    たものとし, 残りは正解と比べる. 無音で始まる学習の録音をもう一度渡すと, 無音でな
    い区間も一致するので, 録音の全体を学習に使ったものとする
    """
    # 重ねた区間と学習の区間の始まりは, 3 秒の所でもう一度そろう
    bundle = table_bundle(tmp_path, [14 * LENGTH] * 4, quiet=LENGTH)
    write_table(tmp_path / "new", [6 * LENGTH] * 2, 50, quiet=LENGTH)
    result = infer(bundle, tmp_path / "new")
    marks = {name: part["learned"].tolist()
             for name, part in result["frame"].groupby("file")}
    assert marks["noisy/0.wav"][0] == "train"
    assert set(marks["noisy/0.wav"][1:]) == set(marks["noisy/1.wav"]) == {""}
    assert result["truth_metric"]["learned"] == 1

    again = infer(bundle, tmp_path / "learned")["frame"]
    first = again[again["file"] == "noisy/0.wav"]
    assert set(first["learned"]) == {"train"}


@pytest.mark.parametrize("starts, total, wanted", [
    # 余りの無い録音
    ([0, 10, 20], 30, [(0, 0, 10), (1, 10, 20), (2, 20, 30)]),
    # 最後の区間が 6 つ重なる録音 (重なりの真ん中で切り替える)
    ([0, 10, 14], 24, [(0, 0, 10), (1, 10, 17), (2, 17, 24)]),
    # 真ん中の区間に答えの無い録音
    ([0, 20], 30, [(0, 0, 10), (1, 20, 30)]),
    # 区間より短い録音と, 四捨五入で 1 つ足りない録音
    ([0], 7, [(0, 0, 7)]), ([0, 11], 22, [(0, 0, 10), (1, 10, 22)])
])
def test_pieces_meet_in_the_middle(
    starts: list, total: int, wanted: list
) -> None:
    """
    つなぐ所を区間の始まりから決め, 重なる所は端から遠い区間が受け持つ
    """
    found = sound_pieces(starts, [10] * len(starts), total)
    assert found == [Piece(*item) for item in wanted]


@pytest.mark.parametrize("starts, total, fade, wanted", [
    # 重なりの真ん中の 4 つで混ぜる. 混ぜる所は 2 つの区間が受け持つ
    ([0, 12, 24], 44, 4, [(0, 0, 18, 0), (1, 14, 30, 4), (2, 26, 44, 4)]),
    # 混ぜる長さは, 重なりの半分まで
    ([0, 16], 36, 9, [(0, 0, 19, 0), (1, 17, 36, 2)]),
    # 最後の区間が 1 つ前とほとんど同じ所なら, 3 つの区間を同時に混ぜない
    ([0, 10, 11], 31, 9, [(0, 0, 18, 0), (1, 13, 23, 5), (2, 18, 31, 5)])
])
def test_lapped_pieces_fade(
    starts: list, total: int, fade: int, wanted: list
) -> None:
    """
    重なる所の真ん中で, 2 つの区間の答えを混ぜる
    """
    found = sound_pieces(starts, [20] * len(starts), total, fade)
    assert found == [Piece(*item) for item in wanted]
    for before, after in zip(found, found[1:]):
        assert before.last - after.first == after.fade


def test_ends_of_parts_are_not_used(tmp_path: Path) -> None:
    """
    周波数をそろえる計算で崩れる区間の端を使わないので, つなぎ目の値も, 録音の全体を
    1 度にそろえた値と合う
    """
    steps = [{"op": "resample", "rate": RATE},
             {"op": "fix_length", "seconds": SECONDS}]
    rate, count = 44100, 100003
    save_sound(tmp_path / "new/a.wav", make_noise(count), rate)
    result = infer(split_bundle(tmp_path, steps=steps), tmp_path / "new")
    kept = read_result(write_result(result, tmp_path / "out"))
    found = read_sound(write_run(kept, "a.wav", tmp_path / "one.wav"))[0]
    sound = read_audio(tmp_path / "new/a.wav")
    whole = ITEM_STEPS["resample"].apply(sound, {"rate": RATE}, {})["samples"]
    gaps = np.abs(found[:, 0] / 32767 - whole[:len(found), 0])
    assert gaps.max() < 1e-3

    # 重ねないと境目が崩れる. 録音の始めは, 重ねても値が変わらない
    result = infer(tmp_path / "bundle", tmp_path / "new",
                   options={"split_overlap": 0})
    kept = read_result(write_result(result, tmp_path / "flat"))
    flat = read_sound(write_run(kept, "a.wav", tmp_path / "two.wav"))[0]
    gaps = np.abs(flat[:, 0] / 32767 - whole[:len(flat), 0])
    assert len(flat) == len(found) and gaps.max() > 0.05
    assert np.array_equal(flat[:LENGTH // 2], found[:LENGTH // 2])


def test_seconds_are_rounded_to_the_nearest_sample() -> None:
    """
    秒とサンプルの数の差は, いつも 1 つより小さい
    """
    assert [sample_count(count / 44100, 16000)
            for count in (44100, 44101, 88200, 3)] == [16000, 16000, 32000, 1]
    assert sample_count(3 / 2, 1) == 2 and sample_count(5 / 2, 1) == 3
