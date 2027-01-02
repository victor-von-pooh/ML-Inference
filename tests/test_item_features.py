# 公開のモデルで 1 件ごとの特徴を取り出して保存する関数. ネットワークは使わず, 重
# みが乱数の小さなモデルを保存して読む
import os
import shutil
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import Data, load_data
from ml_modelcontrol import get_unit

from ml_inference import (
    extract_features, item_features, layers, read_features
)
from ml_inference.item_features import ItemSource, chosen_layer
from ml_inference.layers import PublicModel

transformers = pytest.importorskip("transformers")

RATE = 8000


def save_model(folder: Path, seed: int = 0) -> Path:
    """
    小さな音のモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存先のフォルダ
    seed: int = 0
        重みの乱数の種

    Returns
    ----------
    folder: Path
        保存したフォルダ
    """
    torch.manual_seed(seed)
    transformers.HubertModel(transformers.HubertConfig(
        hidden_size=16, num_hidden_layers=3, num_attention_heads=2,
        intermediate_size=16, conv_dim=(16, 16), conv_stride=(5, 4),
        conv_kernel=(10, 8), num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2
    )).save_pretrained(folder)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=RATE, do_normalize=False
    ).save_pretrained(folder)

    return folder


def write_sound(path: Path, seconds: float, pitch: float = 300.0) -> Path:
    """
    後ろほど高い音を wav に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    seconds: float
        長さ
    pitch: float = 300.0
        始まりの高さ

    Returns
    ----------
    path: Path
        書いたファイル
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(round(seconds * RATE)) / RATE
    sound = 0.5 * np.sin(2 * np.pi * (pitch + 100 * times) * times)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((sound * 32767).astype("<i2").tobytes())

    return path


@pytest.fixture
def songs(tmp_path: Path) -> Path:
    """
    長さの違う 7 つの音と, 壊れた 1 つのファイルのフォルダを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    folder = tmp_path / "songs"
    for number in range(7):
        write_sound(folder / f"{number}.wav", 1 + number % 3,
                    200 + 90 * number)
    (folder / "7.wav").write_bytes(b"RIFF broken")

    return folder


@pytest.fixture
def counted(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """
    中身を読んだ件の場所を記録する関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        読む関数を置き換える

    Returns
    ----------
    read: list[str]
        読んだ件の場所 (呼ぶたびに増える)
    """
    read: list[str] = []
    load = ItemSource.load

    def noting(self: ItemSource, index: int) -> Any:
        read.append(self.place(index))
        return load(self, index)

    monkeypatch.setattr(ItemSource, "load", noting)

    return read


def test_features_match_the_unit(tmp_path: Path, songs: Path) -> None:
    """
    特徴が, モデルの定義に層の番号を書いた部品の値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ

    Returns
    ----------
    None
    """
    model = save_model(tmp_path / "model")
    data = load_data(songs)
    told: list[tuple[int, int]] = []
    found = extract_features(
        {"name": str(model)}, data, tmp_path / "out" / "features",
        progress=lambda done, count: told.append((done, count))
    )
    assert found.values.shape == (8, 16) and found.values.dtype == np.float32
    assert told[0] == (0, 8) and told[-1] == (8, 8)

    # 読めない件は理由が残り, 値は使えない
    assert found.reasons[:7] == [""] * 7 and "読めません" in found.reasons[7]
    assert np.isnan(found.values[7]).all()
    assert np.isfinite(found.values[:7]).all()

    # 音は真ん中の層 (0 から 3 の 4 つのうちの 2)
    assert found.settings["layer"] == 2 and found.settings["rate"] == RATE
    sound = data.load_item(4)["samples"][:, 0]
    unit = get_unit("hf.AudioFeatures").builder(
        model_name=str(model), sampling_rate=RATE, layer=2
    ).eval()
    with torch.no_grad():
        value = unit(torch.from_numpy(sound[None]))["summary"][0].numpy()
    np.testing.assert_allclose(found.values[4], value, atol=1e-5)

    # 保存したファイルから同じものを読める. 途中の結果は残らない
    kept = read_features(tmp_path / "out" / "features.npz")
    np.testing.assert_array_equal(kept.values, found.values)
    assert kept.reasons == found.reasons and kept.settings == found.settings
    assert os.listdir(tmp_path / "out") == ["features.npz"]


def test_only_new_items_are_read(
    tmp_path: Path, songs: Path, counted: list[str]
) -> None:
    """
    前に取り出した件を計算し直さず, 足した件, 変えた件, 読めなかった件だけを読む
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ
    counted: list[str]
        読んだ件の場所

    Returns
    ----------
    None
    """
    model = {"name": str(save_model(tmp_path / "model"))}
    path = tmp_path / "features.npz"
    first = extract_features(model, load_data(songs), path)
    assert len(counted) == 8

    # 始めに並ぶ件を足し, 1 件を変え, 壊れた件を直す
    counted.clear()
    write_sound(songs / "00.wav", 1, 900)
    write_sound(songs / "3.wav", 2, 950)
    write_sound(songs / "7.wav", 2, 990)
    data = load_data(songs)
    second = extract_features(model, data, path)
    assert sorted(counted) == ["00.wav", "3.wav", "7.wav"]
    assert not any(second.reasons)
    places = data.frame["path"].tolist()
    for number in (0, 1, 2, 4, 5, 6):
        np.testing.assert_array_equal(
            second.values[places.index(f"{number}.wav")], first.values[number]
        )
    assert not np.allclose(second.values[places.index("3.wav")],
                           first.values[3])

    # 変わっていなければモデルも組み立てない
    counted.clear()
    told: list[tuple[int, int]] = []
    shutil.move(model["name"], tmp_path / "away")
    with pytest.raises(ValueError):
        extract_features(model, data, path)
    shutil.move(tmp_path / "away", model["name"])
    again = extract_features(
        model, data, path, progress=lambda *given: told.append(given)
    )
    np.testing.assert_array_equal(again.values, second.values)
    assert counted == [] and told == [(9, 9)]


def test_stopped_run_continues(
    tmp_path: Path, songs: Path, counted: list[str],
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中で止まっても, 保存した分の続きから始まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ
    counted: list[str]
        読んだ件の場所
    monkeypatch: pytest.MonkeyPatch
        保存する件数を減らし, 途中で止める

    Returns
    ----------
    None
    """
    monkeypatch.setattr(item_features, "SAVE_EVERY", 2)
    model = {"name": str(save_model(tmp_path / "model"))}
    data, path = load_data(songs), tmp_path / "features.npz"

    def stop(done: int, count: int) -> None:
        if done >= 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        extract_features(model, data, path, batch_size=1, progress=stop)
    assert not path.exists() and len(counted) == 5

    # 保存した 4 件は読まない. 書きかけで壊れたファイルの分は読み直す
    parts = sorted((tmp_path / "features.parts").iterdir())
    assert [part.name for part in parts] == ["000000.npz", "000001.npz"]
    parts[0].write_bytes(b"broken")
    counted.clear()
    told: list[tuple[int, int]] = []
    found = extract_features(
        model, data, path, progress=lambda *given: told.append(given)
    )
    assert sorted(counted) == [f"{k}.wav" for k in (0, 1, 4, 5, 6, 7)]
    assert told[0] == (2, 8) and told[-1] == (8, 8)
    assert not (tmp_path / "features.parts").exists()
    fresh = extract_features(model, data, tmp_path / "other.npz")
    np.testing.assert_allclose(found.values, fresh.values, atol=1e-5)


def test_new_revision_continues(
    tmp_path: Path, songs: Path, counted: list[str],
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    配布元のモデルが新しくなった後に途中で止めても, 続きから始まることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ
    counted: list[str]
        読んだ件の場所
    monkeypatch: pytest.MonkeyPatch
        保存する件数と, 配布元での変更の番号を替える

    Returns
    ----------
    None
    """
    monkeypatch.setattr(item_features, "SAVE_EVERY", 2)
    monkeypatch.setattr(layers, "read_commit", lambda *_: "old")
    model = {"name": str(save_model(tmp_path / "model"))}
    data, path = load_data(songs), tmp_path / "features.npz"
    first = extract_features(model, data, path, places=[0, 1])

    # 保存済みの件だけなら, 新しい番号を調べずに使う
    monkeypatch.setattr(layers, "read_commit", lambda *_: "new")
    assert extract_features(
        model, data, path, places=[1]
    ).settings["commit"] == "old"

    def stop(done: int, count: int) -> None:
        if done >= 5:
            raise KeyboardInterrupt

    counted.clear()
    with pytest.raises(KeyboardInterrupt):
        extract_features(model, data, path, batch_size=1, progress=stop)
    assert len(counted) == 5
    counted.clear()
    found = extract_features(model, data, path)
    assert sorted(counted) == ["4.wav", "5.wav", "6.wav", "7.wav"]
    assert found.settings["commit"] == "new"
    np.testing.assert_allclose(found.values[:2], first.values, atol=1e-5)


@pytest.mark.parametrize("change", ["layer", "seconds", "weights"])
def test_changed_settings_start_over(
    tmp_path: Path, songs: Path, counted: list[str], change: str
) -> None:
    """
    層, 読む長さ, 重みを変えたら, 前の特徴を使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ
    counted: list[str]
        読んだ件の場所
    change: str
        変えるもの

    Returns
    ----------
    None
    """
    model: dict = {"name": str(save_model(tmp_path / "model"))}
    data, path = load_data(songs), tmp_path / "features.npz"
    first = extract_features(model, data, path)
    counted.clear()
    more: dict = {}
    if change == "layer":
        model["layer"] = 1
    elif change == "seconds":
        more["seconds"] = 0.5
    else:
        save_model(tmp_path / "model", seed=1)
    second = extract_features(model, data, path, **more)
    assert len(counted) == 8
    assert not np.allclose(second.values[:7], first.values[:7])


def test_middle_of_the_sound(tmp_path: Path) -> None:
    """
    長い音は真ん中だけを, 短い音は全体を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_sound(tmp_path / "songs" / "a.wav", 9)
    write_sound(tmp_path / "songs" / "b.wav", 1.5)
    data = load_data(tmp_path / "songs")
    source = ItemSource(data, 2)
    whole = data.load_item(0)["samples"]
    read: list[str] = []
    load, data.item_loader = data.item_loader, lambda index: (
        read.append(str(index)) or load(index)
    )
    np.testing.assert_array_equal(
        source.load(0)["samples"], whole[4 * RATE:6 * RATE]
    )
    assert read == []
    assert len(source.load(1)["samples"]) == 1.5 * RATE

    # 長さの分からないデータと, 録音の区間は, 読んでから切り出す
    data.frame["duration"] = None
    np.testing.assert_array_equal(
        source.load(0)["samples"], whole[round(3.5 * RATE):round(5.5 * RATE)]
    )
    parts = load_data(tmp_path / "songs", split_seconds=3)
    assert "#t=" in parts.frame["path"].iloc[1]
    np.testing.assert_array_equal(
        ItemSource(parts, 1).load(1)["samples"], whole[4 * RATE:5 * RATE]
    )


def test_texts(tmp_path: Path) -> None:
    """
    文でも特徴を取り出し, 同じ文は 1 度だけ計算し, 読めない文は理由を残すことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(
        str(tmp_path / "vocab.txt"), model_max_length=8
    ).save_pretrained(tmp_path / "words")
    transformers.BertModel(transformers.BertConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, vocab_size=len(words), max_position_embeddings=8
    )).save_pretrained(tmp_path / "words")
    pd.DataFrame({"body": ["red", "blue", "red", "red blue"]}).to_csv(
        tmp_path / "texts.csv", index=False
    )
    data = load_data(tmp_path / "texts.csv", text_column="body")
    told: list[tuple[int, int]] = []
    found = extract_features(
        {"name": str(tmp_path / "words")}, data, tmp_path / "features.npz",
        progress=lambda *given: told.append(given)
    )
    assert found.settings["layer"] == 2 and told[-1] == (3, 3)
    np.testing.assert_array_equal(found.values[0], found.values[2])
    assert not np.allclose(found.values[0], found.values[1])

    # 読めない文が混ざっても, ほかの文は進む
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.txt").write_text("red", encoding="utf-8")
    (tmp_path / "notes" / "b.txt").write_text("blue", encoding="utf-8")
    (tmp_path / "notes" / "c.txt").symlink_to(tmp_path / "vocab.txt")
    mixed = extract_features(
        {"name": str(tmp_path / "words")}, load_data(tmp_path / "notes"),
        tmp_path / "notes.npz"
    )
    assert mixed.reasons[:2] == ["", ""] and "リンク" in mixed.reasons[2]
    np.testing.assert_allclose(mixed.values[0], found.values[0], atol=1e-5)


def test_names_with_dots(tmp_path: Path, songs: Path) -> None:
    """
    名前に点があっても別のファイルに保存し, 渡したのと同じ場所で読めることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ

    Returns
    ----------
    None
    """
    name = str(save_model(tmp_path / "model"))
    data = load_data(songs)
    for layer in (1, 3):
        extract_features({"name": name, "layer": np.int64(layer)}, data,
                         tmp_path / f"hubert.layer{layer}",
                         np.float32(0.5), places=np.array([0, 2]))
    for layer in (1, 3):
        found = read_features(tmp_path / f"hubert.layer{layer}")
        assert found.settings["layer"] == layer
        assert found.settings["seconds"] == 0.5 and len(found.values) == 2


def test_wrong_requests_stop(tmp_path: Path, songs: Path) -> None:
    """
    使えない指定を, 直し方の分かる文で断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    songs: Path
        音のフォルダ

    Returns
    ----------
    None
    """
    model = {"name": str(save_model(tmp_path / "model"))}
    data, path = load_data(songs), tmp_path / "features.npz"
    table = Data("table", pd.DataFrame({"x": [1.0]}))
    for request, given, more, told in (
        ({}, data, {}, "名前"), (model, table, {}, "画像、音声、文"),
        (model, data, {"seconds": 0}, "0 より大きい"),
        (model, data, {"seconds": "10"}, "0 より大きい"),
        (model, data, {"places": []}, "件がありません"),
        (model, data, {"places": [8]}, "0 から 7 の整数"),
        (model, data, {"places": [-1]}, "0 から 7 の整数"),
        (model, data, {"places": [0.5]}, "0 から 7 の整数"),
        ({**model, "layer": "2"}, data, {}, "整数で書いて"),
        ({**model, "layer": 9}, data, {}, "0 から 3 の間"),
        (model, data, {"places": [7]}, "取り出せた件がありません.*読めません"),
    ):
        with pytest.raises(ValueError, match=told):
            extract_features(request, given, path, **more)
    assert not path.exists()
    with pytest.raises(ValueError, match="features.npz がありません"):
        read_features(path)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="フォルダを作れません"):
        extract_features(model, data, path / "features.npz")
    with pytest.raises(ValueError, match="特徴のファイルとして読めません"):
        read_features(path)


def test_default_layers() -> None:
    """
    層を選ばないときに, 音は真ん中, 画像と文は最後の層になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    numbers = list(range(13))
    assert chosen_layer(None, numbers, "audio") == 6
    assert chosen_layer(None, numbers, "image") == 12
    assert chosen_layer(None, numbers, "text") == 12
    assert chosen_layer(0, numbers, "audio") == 0


def test_layer_numbers(tmp_path: Path) -> None:
    """
    データを使わずに, 選べる層の番号が分かることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    model = PublicModel(str(save_model(tmp_path / "model")), "audio")
    assert model.layer_numbers(model.build()) == [0, 1, 2, 3]
