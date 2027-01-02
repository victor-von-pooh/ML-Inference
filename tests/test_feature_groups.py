# 公開のモデルの特徴で分けたグループの推論パッケージ. ネットワークは使わず, 重みが
# 乱数の小さなモデルを保存して読む
import copy
import json
import os
import shutil
import wave
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import Data, load_data
from ml_modelcontrol.external import ImageFeatures

from ml_inference import (
    compare_sets, describe_bundle, extract_features, feature_groups,
    group_representatives, group_summary, infer, load_bundle,
    make_feature_group, predict, read_result, split_clusters,
    summarize_clusters, write_result
)
from ml_inference.clusters import Clusters
from ml_inference.item_features import ItemFeatures, ItemSource

transformers = pytest.importorskip("transformers")

RATE = 8000
SIZES = {"hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2}


class Made(NamedTuple):
    # 読んだフォルダかファイル, 特徴, グループ, 件ごとの情報, 推論パッケージ
    place: Path
    data: Data
    features: ItemFeatures
    clusters: Clusters
    table: Optional[pd.DataFrame]
    path: Path


def save_sound_model(folder: Path, seed: int = 0) -> Path:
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
        **SIZES, intermediate_size=16, conv_dim=(16, 16), conv_stride=(5, 4),
        conv_kernel=(10, 8), num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2
    )).save_pretrained(folder)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=RATE, do_normalize=False
    ).save_pretrained(folder)

    return folder


def write_sound(path: Path, pitch: float, seconds: float = 1.0) -> Path:
    """
    決まった高さの音を wav に書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    pitch: float
        高さ
    seconds: float = 1.0
        長さ

    Returns
    ----------
    path: Path
        書いたファイル
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    times = np.arange(round(seconds * RATE)) / RATE
    sound = 0.5 * np.sin(2 * np.pi * pitch * times)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(RATE)
        file.writeframes((sound * 32767).astype("<i2").tobytes())

    return path


def make_music(folder: Path, **more: Any) -> Made:
    """
    低い音 6 つ, 高い音 6 つ, 壊れた 1 つを分けて推論パッケージを作る関数

    Parameters
    ----------
    folder: Path
        作る場所
    **more: Any
        make_feature_group に渡す引数

    Returns
    ----------
    made: Made
        作ったもの
    """
    for number in range(12):
        write_sound(folder / "songs" / f"{number:02d}.wav",
                    (200 if number < 6 else 2500) + 20 * number)
    (folder / "songs" / "broken.wav").write_bytes(b"RIFF broken")
    data = load_data(folder / "songs")
    features = extract_features(
        {"name": str(save_sound_model(folder / "model"))}, data,
        folder / "features", seconds=0.5
    )
    clusters = split_clusters(features.values, [2])
    table = pd.DataFrame({
        "title": [f"song {number}" for number in range(13)],
        "artist": ["A"] * 6 + ["B"] * 6 + [None],
        "year": [*[1990, 1992] * 6, None], "group": ["rap"] * 13
    })
    make_feature_group(folder / "bundle", features, clusters, data, table,
                       **more)
    made = Made(folder / "songs", data, features, clusters, table,
                folder / "bundle")

    return made


@pytest.fixture(scope="module")
def music(tmp_path_factory: pytest.TempPathFactory) -> Made:
    """
    中身を変えないテストで使う, 音の推論パッケージを作る関数

    Parameters
    ----------
    tmp_path_factory: pytest.TempPathFactory
        一時ディレクトリを作る道具

    Returns
    ----------
    made: Made
        作ったもの
    """
    made = make_music(tmp_path_factory.mktemp("music"))

    return made


@pytest.fixture
def computed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """
    推論でモデルに通した件の場所を記録する関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        計算する関数を置き換える

    Returns
    ----------
    places: list[str]
        通した件の場所 (呼ぶたびに増える)
    """
    places: list[str] = []
    run = feature_groups.passed_values

    def noting(public: Any, model: Any, source: ItemSource, rows: list,
               *given: Any) -> Any:
        places.extend(
            str(source.data.frame.iloc[row, 0]) for row in rows
        )
        return run(public, model, source, rows, *given)

    monkeypatch.setattr(feature_groups, "passed_values", noting)

    return places


def snapshot(folder: Path) -> dict[str, tuple[int, bytes]]:
    """
    フォルダのファイルの, 更新の時刻と中身を返す関数

    Parameters
    ----------
    folder: Path
        フォルダ

    Returns
    ----------
    files: dict[str, tuple[int, bytes]]
        名前ごとの時刻と中身
    """
    files = {
        path.name: (path.stat().st_mtime_ns, path.read_bytes())
        for path in folder.iterdir()
    }

    return files


def test_known_sounds_are_not_computed(
    music: Made, computed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習に使った件は, モデルを組み立てずに学習と同じグループに入り, 読めない件は理
    由が残ることを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    computed: list[str]
        モデルに通した件
    monkeypatch: pytest.MonkeyPatch
        モデルの組み立てを断る

    Returns
    ----------
    None
    """
    def refused(*given: Any) -> None:
        raise AssertionError("モデルを組み立てました")

    monkeypatch.setattr(feature_groups, "PublicModel", refused)
    before = snapshot(music.path)
    found = predict(music.path, music.place)
    assert computed == [] and snapshot(music.path) == before
    assert found["status"].tolist() == ["ok"] * 12 + ["skipped"]
    assert found["group"][:12].tolist() == music.clusters.labels[:12].tolist()
    np.testing.assert_array_equal(
        found["distance"][:12], music.clusters.distance[:12]
    )
    assert "読めません" in found["reason"][12] and pd.isna(found["group"][12])
    assert not found["far"].any()

    # 読み込みの列の後ろに, 件ごとの情報が付く
    assert found["path"].tolist() == music.data.frame["path"].tolist()
    assert found["title"].tolist() == music.table["title"].tolist()
    assert found["group (入力)"].tolist() == ["rap"] * 13

    # 読み込んだ Data と 1 つのファイルでも使い回す
    again = predict(music.path, load_data(music.place))
    pd.testing.assert_frame_equal(again, found)
    one = predict(music.path, music.place / "07.wav")
    assert one["title"].tolist() == ["song 7"] and computed == []
    assert one["distance"][0] == pytest.approx(found["distance"][7])


def test_bundle_keeps_what_was_used(music: Made) -> None:
    """
    特徴の取り出し方, 重みの記録, 要約が推論パッケージに残ることを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ

    Returns
    ----------
    None
    """
    bundle = load_bundle(music.path)
    group, model = bundle.info["group"], bundle.info["model"]
    assert bundle.from_features and bundle.role == "group"
    assert group["extract"] == {
        "kind": "audio", "name": str(music.path.parent / "model"),
        "revision": "main", "commit": None, "layer": 1, "rate": RATE,
        "seconds": 0.5
    }
    assert group["summary"] == summarize_clusters(music.clusters, music.table)
    assert group["check"] == {"rows": 2, "agreement": 1.0}
    assert group["stability"]["stable"] and group["compared"] is None
    assert group["far"]["rows"] == 12 and group["rows"] == 13

    # 重みは写さず, 学習していない重みとしてライセンスを出す
    assert model["pretrained"][0]["place"] == "source"
    assert torch.load(music.path / "final_model.pt") == {}
    notes = "".join(bundle.info["notes"])
    for told in ("hash", "ライセンス", "手元のフォルダ", "人に渡す前に"):
        assert told in notes
    shown = describe_bundle(bundle)
    assert shown["kind"] == "group" and shown["group"] == group
    assert shown["reading"]["loader"] == "audio_folder"
    assert [item["trained"] for item in shown["licenses"]] == [False]
    json.dumps(shown, ensure_ascii=False)


def test_new_sounds(
    music: Made, computed: list[str], tmp_path: Path
) -> None:
    """
    新しい件は学習と同じ取り出し方で計算し, 学習の件が混ざっても新しい分だけを計算
    することを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    computed: list[str]
        モデルに通した件
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    made = make_music(tmp_path)
    write_sound(made.place / "more" / "high.wav", 2700, 1.5)
    write_sound(made.place / "more" / "low.wav", 190)
    computed.clear()
    found = predict(made.path, made.place)
    assert sorted(computed) == ["more/high.wav", "more/low.wav"]
    new = found["path"].str.startswith("more").to_numpy()
    assert found["status"][new].tolist() == ["ok"] * 2
    assert found["title"][new].isna().all()
    assert found["title"][~new].tolist() == made.table["title"].tolist()
    labels = dict(zip(found["path"], found["group"]))
    assert labels["more/high.wav"] == labels["07.wav"]
    assert labels["more/low.wav"] == labels["00.wav"]

    # 取り出し直した特徴と同じ距離になる
    fresh = extract_features(
        {"name": str(tmp_path / "model")}, load_data(made.place / "more"),
        tmp_path / "fresh", seconds=0.5
    )
    wanted = made.clusters.assign(fresh.values)[1]
    np.testing.assert_allclose(found["distance"][new], wanted, atol=1e-5)

    # 1 件だけの推論
    computed.clear()
    one = predict(made.path, made.place / "more" / "low.wav")
    assert computed == ["low.wav"] and one["status"].tolist() == ["ok"]
    np.testing.assert_allclose(one["distance"], wanted[1:], atol=1e-5)

    # 中身を変えた件と直した件は計算し直し, 上のフォルダから読んでも学習の件が分かる
    write_sound(made.place / "00.wav", 2660)
    write_sound(made.place / "broken.wav", 2680)
    computed.clear()
    found = predict(made.path, tmp_path)
    assert sorted(computed) == ["songs/00.wav", "songs/broken.wav"]
    labels = dict(zip(found["path"], found["group"]))
    assert labels["songs/00.wav"] == labels["songs/broken.wav"] == (
        labels["songs/07.wav"]
    )


def test_same_named_columns_are_not_mixed(tmp_path: Path) -> None:
    """
    音声の読み込みの表と同じ名前で別の情報の列 (レーベルなど) が, フォルダの名前や秒数
    に置き換わらず, 同じ情報の列は新しい件にも付くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for number in range(12):
        folder = "rock" if number < 6 else "jazz"
        write_sound(tmp_path / "songs" / folder / f"{number:02d}.wav",
                    (200 if number < 6 else 2500) + 20 * number)
    data = load_data(tmp_path / "songs")
    features = extract_features(
        {"name": str(save_sound_model(tmp_path / "model"))}, data,
        tmp_path / "features", seconds=0.5
    )
    clusters = split_clusters(features.values, [2])
    given = data.frame["label"].tolist()
    company = [{"rock": "A 社", "jazz": "B 社"}[name] for name in given]
    for folder in ("folk", "pop"):
        write_sound(tmp_path / "new" / folder / "high.wav", 2700)

    # 別の情報の列
    table = pd.DataFrame({"label": company, "duration": ["3:00"] * 12})
    info = make_feature_group(tmp_path / "apart", features, clusters, data,
                              table)
    assert info["group"]["reading"]["columns"] == []
    assert any("フォルダを移すか名前を変えると" in note for note in info["notes"])
    for place, wanted in (("songs", company), ("songs/rock", ["A 社"] * 6)):
        found = predict(tmp_path / "apart", tmp_path / place)
        assert found["label"].tolist() == wanted
        assert set(found["duration"]) == {"3:00"}
    found = predict(tmp_path / "apart", tmp_path / "songs")
    assert found["label (入力)"].tolist() == given
    assert group_summary(tmp_path / "apart", found) == info["group"]["summary"]
    found = predict(tmp_path / "apart", tmp_path / "new")
    assert found["label"].isna().all()
    assert found["label (入力)"].tolist() == ["folk", "pop"]

    # 読み込みの表から取った同じ情報の列 (欠けた値は空の文字でもよい)
    table = pd.DataFrame({"label": given, "error": [""] * 12})
    info = make_feature_group(tmp_path / "same", features, clusters, data,
                              table)
    assert info["group"]["reading"]["columns"] == ["label", "error"]
    found = predict(tmp_path / "same", tmp_path / "songs")
    assert found["label"].tolist() == given and "label (入力)" not in found
    found = predict(tmp_path / "same", tmp_path / "new")
    assert found["label"].tolist() == ["folk", "pop"]


def test_same_looking_file_elsewhere(
    music: Made, computed: list[str], tmp_path: Path
) -> None:
    """
    別のフォルダの, 名前, 大きさ, 時刻が同じファイルを学習の件と取り違えないことを
    確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    computed: list[str]
        モデルに通した件
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    known = music.place / "00.wav"
    other = write_sound(tmp_path / "00.wav", 2700)
    os.utime(other, ns=(known.stat().st_atime_ns, known.stat().st_mtime_ns))
    assert other.stat().st_size == known.stat().st_size
    found = predict(music.path, other)
    assert computed == ["00.wav"] and found["title"].isna().all()
    assert found["group"][0] == music.clusters.labels[7]


def test_moved_bundle(
    music: Made, computed: list[str], tmp_path: Path
) -> None:
    """
    推論パッケージを別の場所へ移しても, 学習の件も新しい件も推論できることを確かめ
    る関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    computed: list[str]
        モデルに通した件
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    archive = shutil.make_archive(str(tmp_path / "packed"), "zip", music.path)
    shutil.unpack_archive(archive, tmp_path / "moved")
    found = predict(tmp_path / "moved", music.place)
    pd.testing.assert_frame_equal(found, predict(music.path, music.place))
    assert computed == []
    write_sound(tmp_path / "new" / "high.wav", 2700)
    found = predict(tmp_path / "moved", tmp_path / "new")
    assert found["group"].tolist() == [music.clusters.labels[7]]


def test_conclusion(music: Made, tmp_path: Path) -> None:
    """
    結論の文が件で数え, 代表に場所と件ごとの情報が付き, 結果を書いて読み直しても同
    じになることを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    result = infer(music.path, music.place)
    told = result["sentences"]
    assert told[0] == (
        "13 件のうち 12 件を 2 個のグループに割り当てた (1 件は割り当てられず)。"
    )
    assert told[1] == "グループ 0 6 件 (50.0 %)、グループ 1 6 件 (50.0 %)。"
    assert "より遠い件は無い" in told[2] and "行" not in "".join(told)
    assert told[3].startswith("学習のグループの安定性 (標本を変えて作り直す、5 回)")
    assert len(told) == 4

    # 代表は中心に近い順
    groups = result["summary"]["representatives"]
    assert [item["group"] for item in groups] == [0, 1]
    for item in groups:
        rows = item["rows"]
        assert len(rows) == 3
        assert [row["distance"] for row in rows] == sorted(
            row["distance"] for row in rows
        )
        for row in rows:
            place = result["frame"]["path"][row["row"]]
            assert row["values"] == {
                "path": place, "title": f"song {int(place[:2])}",
                "artist": "AB"[int(place[:2]) >= 6],
                "year": 1990 + 2 * (int(place[:2]) % 2), "group (入力)": "rap"
            }

    # 要約は学習の要約と同じ列
    bundle = load_bundle(music.path)
    assert result["summary"]["groups"] == bundle.info["group"]["summary"]
    write_result(result, tmp_path / "result")
    kept = read_result(tmp_path / "result")
    assert group_summary(bundle, kept["frame"]) == result["summary"]["groups"]
    assert group_representatives(bundle, kept["frame"]) == groups


def make_photos(folder: Path) -> dict:
    """
    小さい画像のモデルと, 暗い画像と明るい画像を作り, 推論パッケージを作る関数

    Parameters
    ----------
    folder: Path
        モデル (eyes), 画像 (photos), 推論パッケージ (bundle) を置くディレクトリ

    Returns
    ----------
    info: dict
        inference.yaml の中身
    """
    image = pytest.importorskip("PIL.Image")
    torch.manual_seed(0)
    transformers.Dinov2Model(transformers.Dinov2Config(
        **SIZES, image_size=32, patch_size=8, mlp_ratio=2
    )).save_pretrained(folder / "eyes")
    transformers.BitImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32},
        image_mean=[0.5] * 3, image_std=[0.5] * 3
    ).save_pretrained(folder / "eyes")
    rng = np.random.default_rng(0)
    for number in range(12):
        place = folder / "photos" / ["dark", "light"][number % 2]
        place.mkdir(parents=True, exist_ok=True)
        pixels = rng.integers(0, 60, (40, 36, 3)) + 190 * (number % 2)
        image.fromarray(pixels.astype(np.uint8)).save(
            place / f"{number:02d}.png"
        )
    data = load_data(folder / "photos")
    features = extract_features({"name": str(folder / "eyes")}, data,
                                folder / "features")
    clusters = split_clusters(features.values, [2])
    info = make_feature_group(folder / "bundle", features, clusters, data)

    return info


@pytest.mark.parametrize("made, told", [
    (lambda kept: kept, None),
    (lambda kept: None, "hash が推論パッケージと違います"),
    (lambda kept: {**kept, "color": [[9.0] * 3] * 3},
     "color の値が、部品と合いません"),
    (lambda kept: {**kept, "pooled": False}, "pooled の値が、部品と合いません"),
    (lambda kept: {**kept, "base": [
        value + 1e-5 for value in kept["base"]
    ]}, "hash が推論パッケージと違います"),
    (lambda kept: {**kept, "color": [1.0]}, "color の値が、部品と合いません"),
    (lambda kept: {**kept, "color": "赤"}, "color の値が、部品と合いません"),
    (lambda kept: {"body": 0}, "body の値が、部品と合いません"),
    (lambda kept: [1], "made は、値の名前ごとの数の並び"),
])
def test_made_values_are_restored(
    made: Callable, told: Optional[str], tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像の値の直し方の最後の桁が読む側の環境で変わっても, 作ったときの値で推論でき
    ることを確かめる関数. 記録が無いか, 記録の値が違う推論パッケージは使わない

    Parameters
    ----------
    made: Callable
        記録に残した値の変え方
    told: Optional[str]
        エラーの文の一部 (推論できるなら None)
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest の差し替え

    Returns
    ----------
    None
    """
    record = make_photos(tmp_path)["model"]["pretrained"][0]
    assert sorted(record["made"]) == ["base", "color", "pooled"]

    # 読む側だけ, 直し方の最後の桁が違う環境
    rule = ImageFeatures.color_rule
    monkeypatch.setattr(ImageFeatures, "color_rule", staticmethod(
        lambda *given: (rule(*given)[0] * (1 + 2 ** -23), *rule(*given)[1:])
    ))
    place = tmp_path / "bundle" / "inference.yaml"
    info = yaml.safe_load(place.read_text(encoding="utf-8"))
    kept = info["model"]["pretrained"][0].pop("made")
    changed = made(kept)
    if changed is not None:
        info["model"]["pretrained"][0]["made"] = changed
    place.write_text(yaml.safe_dump(info, allow_unicode=True),
                     encoding="utf-8")
    if told is not None:
        with pytest.raises(ValueError, match=told):
            load_bundle(tmp_path / "bundle").model()
        return
    model = load_bundle(tmp_path / "bundle").model()
    assert model.nodes["features"].color.tolist() == kept["color"]


def test_images(tmp_path: Path, computed: list[str]) -> None:
    """
    画像でも分けて推論でき, 表を渡さなくてよいことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    computed: list[str]
        モデルに通した件

    Returns
    ----------
    None
    """
    image = pytest.importorskip("PIL.Image")
    info = make_photos(tmp_path)
    assert info["group"]["columns"] == info["group"]["shown"] == []
    assert info["group"]["table"] is None
    assert list(info["group"]["summary"][0]) == ["group", "rows", "share"]

    # 学習のフォルダと, 1 枚の新しい画像
    computed.clear()
    result = infer(tmp_path / "bundle", tmp_path / "photos")
    found = result["frame"]
    dark = found["path"].str.startswith("dark")
    assert computed == [] and found["group"][dark].nunique() == 1
    assert found["group"][~dark].nunique() == 1
    rows = result["summary"]["representatives"][0]["rows"]
    assert [list(row["values"]) for row in rows] == [["path"]] * 3
    image.fromarray(np.full((30, 50), 240, np.uint8)).save(
        tmp_path / "new.png"
    )
    one = predict(tmp_path / "bundle", tmp_path / "new.png")
    assert computed == ["new.png"]
    assert one["group"][0] == found["group"][~dark].iloc[0]


def save_word_model(folder: Path) -> Path:
    """
    小さな文のモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存先のフォルダ

    Returns
    ----------
    folder: Path
        保存したフォルダ
    """
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue",
             "one", "two", "three", "four"]
    folder.mkdir()
    (folder / "words.txt").write_text("\n".join(words), encoding="utf-8")
    torch.manual_seed(0)
    transformers.BertTokenizer(
        str(folder / "words.txt"), model_max_length=8
    ).save_pretrained(folder)
    transformers.BertModel(transformers.BertConfig(
        **SIZES, intermediate_size=16, vocab_size=len(words),
        max_position_embeddings=8
    )).save_pretrained(folder)

    return folder


def test_texts(tmp_path: Path, computed: list[str]) -> None:
    """
    文の表でも分けて推論でき, 別の場所の同じ文は計算し直さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    computed: list[str]
        モデルに通した件

    Returns
    ----------
    None
    """
    numbers = ["one", "two", "three", "four"]
    table = pd.DataFrame({
        "body": [f"{color} {color} {number}" for color in ("red", "blue")
                 for number in [*numbers, "one"]],
        "title": [f"t{row}" for row in range(10)],
        "color": [color for color in ("red", "blue") for _ in range(5)],
    })
    table.to_csv(tmp_path / "texts.csv", index=False)
    data = load_data(tmp_path / "texts.csv", text_column="body")
    features = extract_features(
        {"name": str(save_word_model(tmp_path / "words"))}, data,
        tmp_path / "features"
    )
    clusters = split_clusters(features.values, [2])
    info = make_feature_group(tmp_path / "bundle", features, clusters, data,
                              data.frame)
    assert info["group"]["id"] == "body"
    assert "color" in info["group"]["columns"]
    assert "title" not in info["group"]["columns"]

    # 同じ文は, 表の列が足りなくても情報が付く. 同じ文が 2 つあれば並んだ順
    computed.clear()
    table[["body"]].to_csv(tmp_path / "other.csv", index=False)
    result = infer(tmp_path / "bundle", tmp_path / "other.csv")
    assert computed == []
    assert result["frame"]["title"].tolist() == table["title"].tolist()
    first = result["summary"]["representatives"][0]["rows"][0]
    assert list(first["values"])[:2] == ["body", "title"]
    assert first["values"]["body"] == table["body"][first["row"]]

    # 表をそのまま渡し, 新しい文, 空の文, 長い文が混ざる場合
    given = pd.DataFrame({"body": ["red red one", "blue four four", None,
                                   "blue " * 20]})
    found = predict(tmp_path / "bundle", given)
    assert "red red one" not in computed and len(computed) == 3
    assert found["status"].tolist() == ["ok", "ok", "skipped", "ok"]
    assert "空です" in found["reason"][2]
    assert found["title"][0] == "t0" and found["title"][1:].isna().all()

    # 文のフォルダでは, 文の列の名前が違っても代表に文とファイルの場所が付く
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.txt").write_text("red red two", encoding="utf-8")
    (tmp_path / "notes" / "b.txt").write_text("red two", encoding="utf-8")
    computed.clear()
    result = infer(tmp_path / "bundle", tmp_path / "notes")
    assert computed == ["red two"]
    shown = [row["values"] for item in result["summary"]["representatives"]
             for row in item["rows"]]
    assert sorted((row["file"], row["body"]) for row in shown) == [
        ("a.txt", "red red two"), ("b.txt", "red two")
    ]


def compared_with(**more: Any) -> dict:
    """
    2 組を比べた結果の例を返す関数

    Parameters
    ----------
    **more: Any
        替える項目

    Returns
    ----------
    compared: dict
        例
    """
    compared = {
        "first": "A", "second": "B", "column": "artist", "same": 0.88,
        "chance": 0.5, "apart": True, "counts": [6, 6], "units": [6, 6],
        **more
    }

    return compared


def test_compared_sets(tmp_path: Path) -> None:
    """
    compare_sets の結果を渡すと, 2 組が離れているかの文が付くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    made = make_music(tmp_path)
    result = compare_sets(
        made.clusters.points(made.features.values), range(6), range(6, 12),
        made.clusters.labels
    )
    assert result["apart"]
    given = {**result, "first": "A", "second": "B", "column": "artist"}
    info = make_feature_group(
        made.path, made.features, made.clusters, made.data, made.table, given,
        name="曲のグループ", overwrite=True
    )
    assert info["name"] == "曲のグループ"
    told = infer(made.path, made.place)
    assert told["sentences"][-1] == (
        "artist が「A」の件と「B」の件は離れています (近い件の "
        f"{result['same'] * 100:.0f} % が同じ組で、組を混ぜたときは "
        f"{result['chance'] * 100:.0f} %)。"
    )
    assert told["summary"]["compared"]["clusters"] == result["clusters"]


@pytest.mark.parametrize("more, told", [
    ({}, "artist が「A」の件と「B」の件は離れています (近い件の 88 % が同じ組で、"
         "組を混ぜたときは 50 %)。"),
    ({"apart": False, "column": None, "same": 0.61},
     "「A」の件と「B」の件は離れているとは言えません (近い件の 61 % が同じ組で、"
     "組を混ぜたときは 50 %)。"),
    ({"apart": None, "units": [4, 3]},
     "artist が「A」の件と「B」の件は、近い件の 88 % が同じ組でしたが、一緒に作られた"
     "物 (アルバムなど) が 4 個と 3 個しかなく、離れているかは決められません。"),
    ({"apart": None}, "artist が「A」の件と「B」の件は、近い件の 88 % が同じ組でしたが、"
                      "件数が少なく、離れているかは決められません。"),
])
def test_compared_sentences(more: dict, told: str) -> None:
    """
    離れている, いるとは言えない, 決められないを別の文にすることを確かめる関数

    Parameters
    ----------
    more: dict
        比べた結果の, 替える項目
    told: str
        期待する文

    Returns
    ----------
    None
    """
    compared = compared_with(**more)
    assert feature_groups.check_compared(compared) == []
    assert feature_groups.compared_sentence(compared) == told


def test_unstable_groups_are_told(music: Made, tmp_path: Path) -> None:
    """
    分け直すと変わるグループでは, そのことを結論で伝えることを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    clusters = copy.copy(music.clusters)
    clusters.tried = [{**clusters.tried[0], "stability": 0.4},
                      {"count": 3, "stability": 0.3, "silhouette": 0.1}]
    info = make_feature_group(tmp_path / "bundle", music.features, clusters,
                              music.data)
    assert info["group"]["stability"]["ari"] == 0.4
    assert not info["group"]["stability"]["stable"]
    told = infer(tmp_path / "bundle", music.place)["sentences"]
    assert told[-1] == (
        "はっきりした境目は無く、分け直すと分かれ方が変わることがあります。"
    )


def test_summary_of_clusters() -> None:
    """
    数の列は平均, ほかの列は最も多い値と割合になり, 件ごとに違う列は除くことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    clusters = Clusters(
        np.eye(3), np.zeros(3), np.ones(3),
        np.array([0, 0, 0, 1, 1, -1]), np.zeros(6), []
    )
    table = pd.DataFrame({
        "title": list("abcdef"), "number": range(1, 7), "empty": [None] * 6,
        "artist": ["A", "A", None, "B", "B", "C"],
        "live": [True, True, True, False, False, True],
        "year": [1990, 1991, None, 2000, 2000, 1800]
    })
    rows = summarize_clusters(clusters, table)
    assert [row["group"] for row in rows] == [0, 1, 2, "全体"]
    assert list(rows[0]) == ["group", "rows", "share", "artist", "live",
                             "year"]
    assert rows[0] == {"group": 0, "rows": 3, "share": 0.6,
                       "artist": "A (67 %)", "live": "True (100 %)",
                       "year": 1990.5}
    assert rows[2] == {"group": 2, "rows": 0, "share": 0.0, "artist": None,
                       "live": None, "year": None}
    assert rows[3]["rows"] == 5 and rows[3]["year"] == 1995.25
    assert summarize_clusters(clusters) == [
        {key: row[key] for key in ("group", "rows", "share")} for row in rows
    ]


def test_summary_without_same_values() -> None:
    """
    どのグループでも同じ値になる列を, 要約から除くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    clusters = Clusters(
        np.eye(2), np.zeros(2), np.ones(2),
        np.array([0, 0, 0, 1, 1, -1]), np.zeros(6), []
    )
    table = pd.DataFrame({
        "format": ["m4a"] * 6, "rate": [44100] * 6,
        "mixed": [44100, 44100.0, None, 44100, 44100, 44100],
        "unused": ["A"] * 5 + ["B"],
        "prize": ["金", "金", None, None, None, None],
        "year": [1990, 1990, 1990, 2000, 2000, 2000]
    })
    rows = summarize_clusters(clusters, table)

    # 賞のように欠けた件がある列は, 値が 1 種類でもグループごとの割合が違う
    assert all(list(row) == ["group", "rows", "share", "prize", "year"]
               for row in rows)
    assert rows[0]["prize"] == "金 (67 %)" and rows[1]["prize"] is None


def test_commit_is_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    配布元のモデルが新しくなっても, 学習のときのリビジョンの重みで推論することを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ダウンロードしたファイルの置き場所を替える

    Returns
    ----------
    None
    """
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    place = tmp_path / "hub" / "models--someone--tiny"
    old, new = "0123456789" * 4, "abcdef0123" * 4
    save_sound_model(place / "snapshots" / old)
    save_sound_model(place / "snapshots" / new, seed=1)
    (place / "refs").mkdir()
    (place / "refs" / "main").write_text(old)
    for number in range(6):
        write_sound(tmp_path / "songs" / f"{number}.wav",
                    200 + 2300 * (number % 2) + 10 * number)
    data = load_data(tmp_path / "songs")
    features = extract_features({"name": "someone/tiny"}, data,
                                tmp_path / "features")
    (place / "refs" / "main").write_text(new)
    info = make_feature_group(
        tmp_path / "bundle", features, split_clusters(features.values, [2]),
        data
    )
    record = info["model"]["pretrained"][0]
    assert (record["model"], record["pinned_revision"]) == (
        "someone/tiny", old
    )
    assert record["hub_id"] == "someone/tiny"
    assert info["group"]["check"]["agreement"] == 1.0
    assert not any("違う値" in note for note in info["notes"])

    # 学習のフォルダの外に写した同じ音は計算し直しになり, 同じ距離になる
    shutil.copytree(tmp_path / "songs", tmp_path / "copy")
    found = predict(tmp_path / "bundle", tmp_path / "copy")
    known = predict(tmp_path / "bundle", tmp_path / "songs")
    np.testing.assert_allclose(found["distance"], known["distance"],
                               atol=1e-5)

    # 重みが入れ替わっていれば止まる
    save_sound_model(place / "snapshots" / old, seed=2)
    with pytest.raises(ValueError, match="hash が推論パッケージと違います"):
        predict(tmp_path / "bundle", tmp_path / "copy")


def test_wrong_values_stop(music: Made, tmp_path: Path) -> None:
    """
    食い違う値では推論パッケージを作らず, 何も残さないことを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    _, data, features, clusters, table, _ = music
    other = split_clusters(
        np.random.default_rng(0).normal(size=features.values.shape), [2]
    )
    turned = copy.copy(data)
    turned.frame = data.frame[::-1].reset_index(drop=True)
    gone = copy.copy(features)
    gone.settings = {**features.settings, "files": "changed"}
    twice = pd.concat([table, table], axis=1)
    for given, told in (
        ((features, other, data), "この特徴を分けたものではありません"),
        ((features, clusters, turned), "件の並びが"),
        ((gone, clusters, data), "フォルダ .* が無いか"),
        ((features, clusters, Data("text", data.frame)), "音声から取り出した"),
        ((features, clusters, load_data(music.place / "00.wav")), "1 件です"),
        ((features, clusters, data, table[:3]), "3 行ですが"),
        ((features, clusters, data, [1] * 13), "pandas の表"),
        ((features, clusters, data, twice), "同じ名前の列"),
        ((features, clusters, data, table, {"same": 1.0}), "first と second"),
        ((features, clusters, data, table, compared_with(apart="yes")),
         "apart は"),
        ((features, clusters, data, table, compared_with(same=None)),
         "same と chance"),
    ):
        with pytest.raises(ValueError, match=told):
            make_feature_group(tmp_path / "bundle", *given)
    assert list(tmp_path.iterdir()) == []

    # 推論パッケージだけを置き換える
    with pytest.raises(FileExistsError, match="既にあります"):
        make_feature_group(music.path, features, clusters, data)
    (tmp_path / "notes").mkdir()
    with pytest.raises(FileExistsError, match="推論パッケージではない"):
        make_feature_group(tmp_path / "notes", features, clusters, data,
                           overwrite=True)


def test_wrong_sources_stop(music: Made, tmp_path: Path) -> None:
    """
    音声でないデータを断り, 音声でないファイルは理由を付けて飛ばすことを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    (tmp_path / "a.txt").write_text("red", encoding="utf-8")
    result = infer(music.path, tmp_path / "a.txt")
    assert result["frame"]["status"].tolist() == ["skipped"]
    assert result["summary"]["groups"] == []
    table = pd.DataFrame({"x": [1.0]})
    for source, told in (
        (table, "ファイルかディレクトリ"),
        (Data("table", table), "使うのは音声です"),
        (tmp_path / "nothing", "ありません"),
    ):
        with pytest.raises(ValueError, match=told):
            predict(music.path, source)


@pytest.mark.parametrize("change, told", [
    ({"extract": {"kind": "audio"}}, "group.extract は"),
    ({"reading": None}, "group.reading は"),
    ({"shown": ["title"]}, "group.shown は"),
    ({"items": "../item_features.npz"}, "group.items は"),
    ({"table": "nothing.json"}, "無いか、読めません"),
    ({"rows": 5}, "大きさが"),
    ({"compared": {"first": "A"}}, "first と second"),
    ({"features": 3}, "null にしてください"),
    ({"far": None}, "group.far は"),
    ({"unknown": 1}, "知らない項目"),
])
def test_broken_bundle_stops(
    music: Made, tmp_path: Path, change: dict, told: str
) -> None:
    """
    書き換えられた推論パッケージを読まないことを確かめる関数

    Parameters
    ----------
    music: Made
        音の推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    change: dict
        group の欄で替える項目
    told: str
        エラーの文

    Returns
    ----------
    None
    """
    shutil.copytree(music.path, tmp_path / "bundle")
    file = tmp_path / "bundle" / "inference.yaml"
    info = yaml.safe_load(file.read_text(encoding="utf-8"))
    info["group"].update(change)
    file.write_text(yaml.safe_dump(info, allow_unicode=True),
                    encoding="utf-8")
    with pytest.raises(ValueError, match=told):
        load_bundle(tmp_path / "bundle")
