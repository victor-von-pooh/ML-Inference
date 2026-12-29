"""
音声の出力 (audio) の, SI-SDR, wav の書き出し, 推論パッケージ, 渡した
データの正解と比べた数のテスト
"""
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
import pandas as pd
from ml_eda import export_dataset, load_data

from ml_inference import (
    conclude_audio, describe_bundle, infer, load_bundle, make_bundle,
    predict, read_result, si_sdr, truth_metric, write_result
)
from ml_inference.audio import write_wav

# 推論パッケージのテストのサンプリング周波数, 音声の秒, 1 件のサンプル数
RATE = 8000
SECONDS = 0.25
LENGTH = int(RATE * SECONDS)

# 1 件ごとの前処理 (サンプリング周波数, チャンネル数, 長さをそろえる)
ITEM_STEPS = [
    {"op": "resample", "rate": RATE},
    {"op": "mix_channels", "channels": 1},
    {"op": "fix_length", "seconds": SECONDS},
]


def write_wave(path: Path, samples: np.ndarray) -> None:
    """
    16 bit の PCM の音を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    samples: np.ndarray
        (サンプル数,) か (サンプル数, チャンネル数) の -1 から 1 の値

    Returns
    ----------
    None
    """
    # チャンネルの軸をそろえ, 16 bit の整数にして標準ライブラリの wave で
    # 書く
    path.parent.mkdir(parents=True, exist_ok=True)
    values = samples.reshape(len(samples), -1)
    numbers = np.round(np.clip(values, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(values.shape[1])
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(numbers.tobytes())


def read_wave(path: Path) -> tuple[np.ndarray, int]:
    """
    16 bit の PCM の音を読む関数

    Parameters
    ----------
    path: Path
        読むファイル

    Returns
    ----------
    found: tuple[np.ndarray, int]
        (チャンネル数, サンプル数) の -1 から 1 の値と, サンプリング周波数
    """
    # 交互に並んだチャンネルを分ける
    with wave.open(str(path), "rb") as stream:
        channels = stream.getnchannels()
        rate = stream.getframerate()
        assert stream.getsampwidth() == 2
        data = stream.readframes(stream.getnframes())
    numbers = np.frombuffer(data, dtype="<i2").reshape(-1, channels)
    found = (numbers.T.astype(np.float64) / 32767, rate)

    return found


def tone(index: int, seconds: float = SECONDS) -> np.ndarray:
    """
    件ごとに高さの違う音を返す関数

    Parameters
    ----------
    index: int
        件の番号
    seconds: float = SECONDS
        長さ (秒)

    Returns
    ----------
    samples: np.ndarray
        (サンプル数,) の float64
    """
    # 200 Hz から 40 Hz ずつ上げる
    times = np.arange(int(round(RATE * seconds))) / RATE
    samples = 0.5 * np.sin(2 * np.pi * (200 + 40 * index) * times)

    return samples


def gain_spec() -> dict:
    """
    入力の波形を定数倍して返すモデルの定義を返す関数

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 ((件数, 1, サンプル数) から同じ形)
    """
    # 幅 1 の畳み込み
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, LENGTH]}},
        "nodes": {
            "gain": {"unit": "nn.Conv1d",
                     "params": {"in_channels": 1, "out_channels": 1,
                                "kernel_size": 1},
                     "inputs": "x"},
        },
        "outputs": {"waveform": "gain"},
    }

    return spec


def gain_weights(path: Path, gain: float = 1.0) -> Path:
    """
    入力を gain 倍する重みを保存する関数

    Parameters
    ----------
    path: Path
        保存先
    gain: float = 1.0
        掛ける数

    Returns
    ----------
    path: Path
        保存先
    """
    # 重みは gain, 偏りは 0
    state = {
        "nodes.gain.weight": torch.full((1, 1, 1), gain),
        "nodes.gain.bias": torch.zeros(1),
    }
    torch.save(state, path)

    return path


def class_dataset(root: Path) -> Path:
    """
    クラスのフォルダに分けた音声の小さなデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    dataset: Path
        書き出したデータセット (正解の音声の手順の無いもの)
    """
    # 推論パッケージを作る確かめに使う見本の音声
    for index in range(4):
        write_wave(root / "sounds" / "low" / f"l{index}.wav", tone(index))
        write_wave(root / "sounds" / "high" / f"h{index}.wav",
                   tone(index + 4))
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [dict(step) for step in ITEM_STEPS],
        "split": {"method": "stratified", "valid": 0.25, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(root / "sounds"), recipe, dataset)

    return dataset


def write_pairs(root: Path, count: int, seed: int) -> None:
    """
    雑音の入った音声と雑音の無い音声の対と, 正解の表を書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ (雑音の入った音声は noisy/, 正解は clean/)
    count: int
        対の数
    seed: int
        雑音の乱数の種

    Returns
    ----------
    None
    """
    # 正解の列の名前は使う人が決める (ここでは clean)
    rng = np.random.default_rng(seed)
    rows = ["file_name,clean"]
    for index in range(count):
        clean = tone(index)
        noisy = clean + 0.05 * (index + 1) * rng.standard_normal(len(clean))
        write_wave(root / "clean" / f"{index:02d}.wav", clean)
        write_wave(root / "noisy" / f"{index:02d}.wav", noisy)
        rows.append(f"noisy/{index:02d}.wav,clean/{index:02d}.wav")
    (root / "metadata.csv").write_text("\n".join(rows) + "\n")


def pair_dataset(root: Path) -> Path:
    """
    雑音の除去の小さなデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    dataset: Path
        書き出したデータセット (正解は入力にそろえた正解の音声)
    """
    # 正解の表が指す正解の音声を, 入力と同じ形にそろえる
    write_pairs(root / "pairs", 8, 0)
    recipe = {
        "target": "clean", "item_steps": [dict(s) for s in ITEM_STEPS],
        "target_steps": [{"op": "align_audio"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(root / "pairs", loader="audio_folder"), recipe,
                   dataset)

    return dataset


def test_si_sdr() -> None:
    """
    SI-SDR が, 雑音の強さの比を dB にし, 正解の定数倍に左右されないことを
    確かめる関数

    Returns
    ----------
    None
    """
    # 1 周期の正弦と余弦は直交するので, 余弦を 0.1 倍で足すと 20 dB
    times = np.arange(800) / 800
    target = np.sin(2 * np.pi * 4 * times)
    noise = np.cos(2 * np.pi * 4 * times)
    values = si_sdr([target + 0.1 * noise, target + noise],
                    [target, target])
    assert values.shape == (2,) and values.dtype == np.float64
    assert values == pytest.approx([20.0, 0.0], abs=1e-6)

    # 推定を何倍しても, 平均がずれても同じ値
    again = si_sdr([3 * (target + 0.1 * noise) + 0.5], [target])
    assert again == pytest.approx([20.0], abs=1e-6)

    # 同じ波形は大きな有限の値, (件数, チャンネル数, サンプル数) と
    # テンソルも受ける
    same = si_sdr([target], [target])
    assert np.isfinite(same).all() and same[0] > 100
    stereo = np.stack([target, -target])[None]
    assert si_sdr(torch.tensor(stereo), stereo)[0] > 100
    assert si_sdr(stereo + 0.1 * np.stack([noise, noise])[None], stereo) == (
        pytest.approx([20.0], abs=1e-6)
    )

    # 無音の推定と無音の正解は -80 dB (無音の出力を良く見せない)
    silent = np.zeros_like(target)
    assert si_sdr([silent, target, silent], [target, silent, silent]) == (
        pytest.approx([-80.0] * 3, abs=1e-6)
    )

    # 勾配を持つテンソルも受ける
    tensor = torch.tensor(stereo, requires_grad=True)
    assert si_sdr(tensor, stereo)[0] > 100

    # 形が違う, 1 件が波形でない, 件かサンプルが無い, 数でない値
    cases = [
        ([target], [target[:-1]], "形"),
        (target, target, "件数"),
        (np.zeros((0, 4)), np.zeros((0, 4)), "件かサンプル"),
        (np.zeros((2, 0)), np.zeros((2, 0)), "件かサンプル"),
        ([target * np.nan], [target], "数でない"),
    ]
    for estimates, targets, message in cases:
        with pytest.raises(ValueError, match=message):
            si_sdr(estimates, targets)


def test_write_wav(tmp_path: Path) -> None:
    """
    波形を 16 bit の PCM の wav に書き, 範囲の外を端の値にすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 チャンネルの波形 (範囲の外の値も)
    waveform = np.array([[0.0, 0.5, -0.5, 2.0], [1.0, -1.0, 0.25, -3.0]],
                        dtype=np.float32)
    path = write_wav(tmp_path / "a.wav", waveform, 16000)
    samples, rate = read_wave(path)
    assert rate == 16000 and samples.shape == (2, 4)
    assert samples == pytest.approx(
        np.clip(waveform, -1, 1), abs=1 / 32767
    )

    # 形, 数でない値, 周波数
    cases = [
        (waveform[0], 16000, "チャンネル数, サンプル数"),
        (np.full_like(waveform, np.inf), 16000, "数でない"),
        (waveform, 0, "正の整数"),
        (waveform, 8000.0, "正の整数"),
    ]
    for values, rate, message in cases:
        with pytest.raises(ValueError, match=message):
            write_wav(tmp_path / "b.wav", values, rate)


def test_audio_bundle(tmp_path: Path) -> None:
    """
    音声の推論パッケージを作り, 推論で 1 件ごとの波形と秒を返し, 書き出すと
    wav になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # バージョン 22 で書き, 出力の欄は形だけ
    dataset = class_dataset(tmp_path)
    path = tmp_path / "bundle"
    info = make_bundle(path, gain_spec(), dataset,
                       gain_weights(tmp_path / "w.pt", 0.5), form="audio")
    assert info["format_version"] == 22
    assert info["output"] == {"form": "audio"}
    assert info["procedure"] is None and info["check"] is None
    assert load_bundle(path).audio_rate == RATE
    assert describe_bundle(path)["column_output"] is False

    # 長さの違う件 (長さをそろえる), 2 チャンネルの件 (1 チャンネルに
    # そろえる), 推論できない件
    fresh = tmp_path / "fresh"
    write_wave(fresh / "a.wav", tone(0, 0.5))
    write_wave(fresh / "b.wav", tone(1, 0.1))
    write_wave(fresh / "c.wav", np.stack([tone(2), tone(2)], axis=1))
    (fresh / "d.wav").write_bytes(b"RIFF....WAVEjunk")
    result = predict(path, fresh)
    assert result["status"].tolist() == ["ok", "ok", "ok", "skipped"]
    assert result["reason"][3]
    assert result["output"][0].shape == (1, LENGTH)
    assert result["output"][2].shape == (1, LENGTH)
    assert result["output"][0].dtype == np.float32
    assert result["output"][0][0] == pytest.approx(
        0.5 * tone(0)[:LENGTH], abs=1e-3
    )
    assert result["output"][2][0] == pytest.approx(0.5 * tone(2), abs=1e-3)
    assert result["seconds"].tolist()[:3] == pytest.approx([SECONDS] * 3)
    assert np.isnan(result["seconds"][3]) and result["output"][3] is None

    # 結論は件数と合計の秒, 結果に出力のサンプリング周波数. 正解の音声の
    # 手順の無いデータセットなので, 正解とは比べない. 短い件は, 足した無音の分だけ
    # 1 件の大きさが学習の件より小さいので, 範囲の外と伝える
    found = infer(path, fresh)
    assert found["form"] == "audio" and found["output_rate"] == RATE
    assert found["summary"] == {
        "rows": 4, "predicted": 3, "skipped": 1,
        "seconds": pytest.approx(3 * SECONDS), "outside": 1
    }
    told, = found["outside_sentences"]
    assert found["sentences"] == [
        "4 件のうち 3 件を推論 (1 件は推論できず)。", told,
        "1 件の音は、学習でそろえた長さの 0.25 秒より長いので、先頭の 0.25 秒だけか"
        "ら答えを出しています。残りの部分は使っていないので、全体の答えが要るとき"
        "は、音を 0.25 秒ごとのファイルに分けて渡してください。",
        "出力の音声は合計 0.75 秒。",
    ]
    assert found["frame"]["outside"].tolist() == ["", "音声", "", ""]
    assert found["frame"]["decision"].tolist() == ["", "", "", "予測なし"]
    assert found["truth_metric"]["metric"] == "si_sdr"
    assert "正解の音声を入力にそろえる手順が無い" in (
        found["truth_metric"]["reason"]
    )

    # 書き出すと, 結果の形のバージョン 6 で, 1 件ごとの wav と表の場所と秒
    root = write_result(found, tmp_path / "result")
    meta = yaml.safe_load((root / "result.yaml").read_text("utf-8"))
    assert meta["format_version"] == 6
    assert meta["artifacts"] == {
        "directory": "artifacts", "column": "artifact", "format": "wav",
        "count": 3, "rate": RATE, "form": "audio",
    }
    assert meta["output_rate"] == RATE
    back = read_result(root)
    frame = back["frame"]
    assert back["form"] == "audio"
    assert frame["artifact"].tolist() == [
        "artifacts/000000.wav", "artifacts/000001.wav",
        "artifacts/000002.wav", "",
    ]
    assert frame["seconds"].tolist()[:3] == pytest.approx([SECONDS] * 3)
    samples, rate = read_wave(root / "artifacts" / "000000.wav")
    assert rate == RATE and samples.shape == (1, LENGTH)
    assert samples[0] == pytest.approx(0.5 * tone(0)[:LENGTH], abs=1e-3)

    # 読んだ結果を別の場所に書き直すと wav を写し, 同じ場所ならそのまま.
    # どちらもバージョン 6 のまま
    again = write_result(back, tmp_path / "copied")
    meta = yaml.safe_load((again / "result.yaml").read_text("utf-8"))
    assert meta["format_version"] == 6
    assert meta["artifacts"]["format"] == "wav"
    assert meta["artifacts"]["rate"] == RATE
    assert (again / "artifacts" / "000001.wav").is_file()
    write_result(read_result(root), root)
    assert read_wave(root / "artifacts" / "000002.wav")[1] == RATE
    meta = yaml.safe_load((root / "result.yaml").read_text("utf-8"))
    assert meta["format_version"] == 6 and meta["artifacts"]["count"] == 3

    # 一番上の周波数が無くても, artifacts の記録の周波数で書き直せる. どちら
    # も無ければ止める
    kept = {k: v for k, v in back.items() if k != "output_rate"}
    write_result(kept, tmp_path / "kept")
    assert read_wave(tmp_path / "kept" / "artifacts" / "000000.wav")[1] == (
        RATE
    )
    bare = {k: v for k, v in found.items() if k != "output_rate"}
    with pytest.raises(ValueError, match="output_rate"):
        write_result(bare, tmp_path / "bare")

    # 1 件も推論できなかった結果も, wav の結果として書ける
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "x.wav").write_bytes(b"RIFF....WAVEjunk")
    empty = infer(path, broken)
    assert empty["summary"] == {"rows": 1, "predicted": 0, "skipped": 1,
                                "seconds": 0.0, "outside": 0}
    assert empty["sentences"] == ["1 件のうち 0 件を推論 (1 件は推論できず)。"]
    meta = yaml.safe_load(
        (write_result(empty, tmp_path / "none") / "result.yaml").read_text(
            "utf-8"
        )
    )
    assert meta["format_version"] == 6 and meta["artifacts"]["count"] == 0

    # 予測の表からも同じ結論 (範囲の外の件の数は infer が足す)
    again = conclude_audio(predict(path, fresh))["summary"]
    assert {**again, "outside": 1} == found["summary"]


def test_audio_bundle_checks(tmp_path: Path) -> None:
    """
    音声の推論パッケージを作るときと読むときのエラーを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 作るとき: 手順, データセット無し, 波形でない出力
    dataset = class_dataset(tmp_path)
    spec = gain_spec()
    weights = gain_weights(tmp_path / "w.pt")
    with pytest.raises(ValueError, match="procedure"):
        make_bundle(tmp_path / "bad", spec, dataset, weights, form="audio",
                    procedure={"name": "greedy", "steps": 2, "seed": 0})
    with pytest.raises(ValueError, match="audio"):
        make_bundle(tmp_path / "bad", spec, None, weights, form="audio",
                    procedure={"name": "ddim", "steps": 2, "seed": 0})
    flat = {**spec, "nodes": {
        **spec["nodes"],
        "flat": {"unit": "nn.Flatten", "params": {}, "inputs": "gain"},
    }, "outputs": {"waveform": "flat"}}
    with pytest.raises(ValueError, match="チャンネル数, サンプル数"):
        make_bundle(tmp_path / "bad", flat, dataset, weights, form="audio")
    shorter = {**spec, "nodes": {"gain": {
        **spec["nodes"]["gain"],
        "params": {"in_channels": 1, "out_channels": 1, "kernel_size": 2},
    }}}
    torch.save({"nodes.gain.weight": torch.full((1, 1, 2), 0.5),
                "nodes.gain.bias": torch.zeros(1)}, tmp_path / "w2.pt")
    with pytest.raises(ValueError, match="入力の 1 件の形"):
        make_bundle(tmp_path / "bad", shorter, dataset, tmp_path / "w2.pt",
                    form="audio")
    assert not (tmp_path / "bad").exists()

    # 読むとき: バージョンと出力の形の組, 手順, レシピの resample,
    # 音声でないデータセット
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights, form="audio")
    file = path / "inference.yaml"
    original = yaml.safe_load(file.read_text("utf-8"))
    cases = [
        ({"format_version": 21}, "audio はバージョン 22"),
        ({"output": {"form": "image"}}, "audio はバージョン 22"),
        ({"procedure": {"name": "greedy", "steps": 2, "seed": 0}},
         "procedure"),
        ({"model": {**original["model"], "kind": "logits"}}, "model.kind"),
        ({"dataset": None}, "dataset"),
        ({"items": {"input": "x", "prepare": "image"}}, "items"),
    ]
    for change, message in cases:
        file.write_text(yaml.safe_dump({**original, **change},
                                       allow_unicode=True), "utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(path)
    file.write_text(yaml.safe_dump(original, allow_unicode=True), "utf-8")
    recipe_file = path / "dataset" / "recipe.yaml"
    recipe = yaml.safe_load(recipe_file.read_text("utf-8"))
    recipe_file.write_text(yaml.safe_dump({
        **recipe, "item_steps": [
            s for s in recipe["item_steps"] if s["op"] != "resample"
        ],
    }, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match="resample"):
        load_bundle(path)
    recipe_file.write_text(yaml.safe_dump(recipe, allow_unicode=True),
                           "utf-8")
    described = path / "dataset" / "dataset.yaml"
    data_info = yaml.safe_load(described.read_text("utf-8"))
    described.write_text(yaml.safe_dump({**data_info, "kind": "image"},
                                        allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match="音声のデータセット"):
        load_bundle(path)


def test_audio_truth(tmp_path: Path) -> None:
    """
    渡したフォルダに正解の表があれば, 1 件ごとの SI-SDR の平均を出し,
    学習に使った件と正解の無い件を外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 入力をそのまま返すモデルの推論パッケージ
    dataset = pair_dataset(tmp_path)
    path = tmp_path / "bundle"
    make_bundle(path, gain_spec(), dataset, gain_weights(tmp_path / "w.pt"),
                form="audio", target={"kind": "audio"})

    # 新しい対 (1 件は正解の表の値を空にして正解の音声を消し, 1 件は長さが
    # 違う). 正解は入力と同じ形にそろえてから比べる
    fresh = tmp_path / "fresh"
    write_pairs(fresh, 4, 1)
    write_wave(fresh / "clean" / "03.wav", tone(3, 0.5))
    (fresh / "clean" / "02.wav").unlink()
    table = (fresh / "metadata.csv").read_text().splitlines()
    (fresh / "metadata.csv").write_text(
        "\n".join(table[:3] + ["noisy/02.wav,", table[4]]) + "\n"
    )
    result = infer(path, fresh)
    metric = result["truth_metric"]
    frame = result["frame"]
    chosen = [0, 1, 3]
    estimates = np.stack([frame["output"][i] for i in chosen])
    targets = np.stack([
        tone(i)[None, :LENGTH] for i in chosen
    ]).astype(np.float32)
    expected = si_sdr(estimates, np.round(targets * 32767) / 32767)
    assert metric["metric"] == "si_sdr" and metric["column"] == "clean"
    assert metric["rows"] == 3 and metric["missing"] == 1
    assert metric["skipped"] == 0 and metric["learned"] == 0
    assert metric["denominator"] == 3.0
    assert metric["value"] == pytest.approx(expected.mean(), abs=1e-3)
    assert metric["reason"] is None

    # 出力を定数倍しても同じ値 (SI-SDR は推定の大きさに左右されない)
    half = tmp_path / "half"
    make_bundle(half, gain_spec(), dataset, gain_weights(tmp_path / "h.pt",
                                                         0.25),
                form="audio")
    again = truth_metric(half, predict(half, fresh), fresh)
    assert again["value"] == pytest.approx(metric["value"], abs=1e-3)

    # 学習に使ったフォルダは学習に使った件を外す
    trained = infer(path, tmp_path / "pairs")["truth_metric"]
    assert trained["learned"] > 0
    assert trained["rows"] + trained["learned"] == 8

    # ML-EDA で読んだデータも渡せる
    prediction = predict(path, fresh)
    data = load_data(fresh, loader="audio_folder")
    assert truth_metric(path, prediction, data)["value"] == pytest.approx(
        metric["value"]
    )

    # 比べられないとき: 渡したデータが無い, 音声のフォルダでない, 書き出した
    # 結果の表, 読めない正解の音声, 形の違う出力
    assert "source を渡して" in truth_metric(path, prediction)["reason"]
    assert "音声のフォルダではない" in truth_metric(
        path, prediction, pd.DataFrame({"a": [1]})
    )["reason"]
    write_result(result, tmp_path / "result")
    written = read_result(tmp_path / "result")["frame"]
    assert "output の列" in truth_metric(path, written, fresh)["reason"]
    (fresh / "clean" / "01.wav").write_bytes(b"RIFF....WAVEjunk")
    broken = truth_metric(path, prediction, fresh)
    assert broken["value"] is None
    assert "正解の音声 clean/01.wav を読めない" in broken["reason"]
    write_pairs(fresh, 4, 1)
    shorter = prediction.copy()
    shorter["output"] = [o[:, :-1] for o in shorter["output"]]
    assert "形" in truth_metric(path, shorter, fresh)["reason"]
