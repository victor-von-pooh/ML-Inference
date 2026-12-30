# 公開のモデルの層ごとに, 知りたい情報をどれだけ読み取れるかを測る関数. ネット
# ワークは使わず, 重みが乱数の小さなモデルを保存して読む
import json
import pickle
import shutil
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import load_data
from ml_modelcontrol import LayerError, get_unit

from ml_inference import layer_items, layer_measure, layers, measure_layers
from ml_inference.evaluation import (
    GROUP_ROLE, MissingColumnError, evaluation_rows
)
from ml_inference.layer_measure import counted_reasons
from ml_inference.layers import (
    NOT_FINITE, PublicModel, public_layers, unread_reason
)

transformers = pytest.importorskip("transformers")

RATE = 8000


def save_sound_model(folder: Path, width: int = 16) -> Path:
    """
    小さな音のモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ
    width: int = 16
        特徴の数

    Returns
    ----------
    folder: Path
        保存したディレクトリ
    """
    torch.manual_seed(0)
    transformers.HubertModel(transformers.HubertConfig(
        hidden_size=width, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, conv_dim=(16, width), conv_stride=(5, 4),
        conv_kernel=(10, 8), num_feat_extract_layers=2,
        num_conv_pos_embeddings=4, num_conv_pos_embedding_groups=2
    )).save_pretrained(folder)
    transformers.Wav2Vec2FeatureExtractor(
        sampling_rate=RATE, do_normalize=False
    ).save_pretrained(folder)

    return folder


def write_sounds(folder: Path, count: int = 40, rate: int = RATE) -> Path:
    """
    高さの違う音と, その高さを書いた表を置いたフォルダを作る関数

    Parameters
    ----------
    folder: Path
        作るフォルダ
    count: int = 40
        音の数
    rate: int = RATE
        標本化の周波数

    Returns
    ----------
    folder: Path
        作ったフォルダ
    """
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for number in range(count):
        # 長さは 2 通り, 高さは音ごとに違う
        high = number % 2
        pitch = (1500 if high else 200) * (1 + rng.uniform(0, 0.3))
        times = np.arange(rate // (4 if number % 3 else 5)) / rate
        sound = np.sin(2 * np.pi * pitch * times + rng.uniform(0, 6)) * 0.5
        name = f"{number:03d}.wav"
        with wave.open(str(folder / name), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(rate)
            file.writeframes((sound * 32767).astype("<i2").tobytes())
        rows.append({"file_name": name, "pitch": pitch,
                     "tone": ["low", "high"][high],
                     "person": f"p{number // 2}"})
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)

    return folder


def mean_score(entry: dict, metric: str) -> float:
    """
    1 件ごとの数から, 指標の値を求める関数

    Parameters
    ----------
    entry: dict
        layers か untrained の 1 つか, blind
    metric: str
        指標の名前

    Returns
    ----------
    score: float
        分子の和を分母の和で割った値
    """
    pair = entry["values"][metric]
    score = sum(pair["tops"]) / sum(pair["unders"])

    return score


def test_sounds_are_measured(tmp_path: Path) -> None:
    """
    音の高さを層ごとに読み取り, どの層も同じ件の並びで, 中身を見ない答えと乱数の重
    みのモデルと一緒に返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    before = {path: path.read_bytes() for path in sounds.iterdir()}
    told: list = []
    result = measure_layers(
        {"name": str(model)}, sounds, "tone", ["accuracy", "loss"],
        group_column="person", id_column="path",
        progress=lambda done, whole: told.append((done, whole))
    )
    assert [entry["name"] for entry in result["layers"]] == ["0", "1", "2"]
    assert [entry["name"] for entry in result["untrained"]] == ["0", "1", "2"]
    assert result["classes"] == ["high", "low"]
    assert result["unit"] == "件"
    assert result["left_out"] == {"failed": 0, "unlabeled": 0, "learned": 0}
    assert result["over_limit"] == 0 and result["reasons"] == {}
    assert told[-1] == (80, 80) and (40, 80) in told
    assert [done for done, _ in told] == sorted(done for done, _ in told)
    assert result["model"] == {"kind": "audio", "name": str(model),
                               "revision": "main", "commit": None,
                               "rate": RATE}
    assert result["data_version"] == evaluation_rows(sounds).version
    assert [item["id"] for item in result["items"]] == [
        f"{number:03d}.wav" for number in range(40)
    ]
    assert result["items"][3]["groups"] == {"person": "p1"}
    for entry in (*result["layers"], *result["untrained"], result["blind"]):
        assert {len(values) for pair in entry["values"].values()
                for values in pair.values()} == {40}
    assert mean_score(result["blind"], "accuracy") <= 0.5
    assert mean_score(result["layers"][0], "accuracy") > 0.9
    assert mean_score(result["layers"][0], "loss") < (
        0.5 * mean_score(result["blind"], "loss")
    )

    # 1 件ごとの形は measure_bundle の items と同じ
    items = layer_items(result, result["layers"][0])
    assert set(items[0]) == {"id", "groups", "at", "values"}
    assert items[0]["values"]["accuracy"] == [1.0, 1.0]

    # データは変わらず, 同じ測り方なら同じ数になる
    assert before == {path: path.read_bytes() for path in sounds.iterdir()}
    again = measure_layers(
        {"name": str(model)}, sounds, "tone", ["accuracy", "loss"],
        group_column="person", id_column="path"
    )
    assert again == result


def test_values_are_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数の答えは mae と rmse で測り, 元の単位の誤差を返すこと, 答えの無い件を数えて
    外すこと, モデルの版と時刻の列を使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    table = pd.read_csv(sounds / "metadata.csv")
    table.loc[[4, 9], "pitch"] = np.nan
    table["day"] = pd.date_range("2024-01-01", periods=40).astype(str)
    table.to_csv(sounds / "metadata.csv", index=False)
    asked: list = []
    original = layers.build_model

    def noting(spec: dict, **more: Any) -> Any:
        asked.append(spec["nodes"]["features"]["params"]["revision"])
        return original(spec, **more)

    monkeypatch.setattr(layers, "build_model", noting)
    result = measure_layers(
        {"name": str(model), "revision": "v2"}, sounds, "pitch",
        ["mae", "rmse"], untrained=False, time_column="day"
    )
    assert set(asked) == {"v2"} and result["model"]["revision"] == "v2"
    assert "2024-01-03" in str(result["items"][2]["at"])
    assert result["untrained"] is None and result["classes"] is None
    assert result["left_out"]["unlabeled"] == 2
    assert len(result["items"]) == 38
    assert "4" not in [item["id"] for item in result["items"]]
    blind = mean_score(result["blind"], "mae")
    assert 500 < blind < 1000
    assert mean_score(result["layers"][0], "mae") < 0.5 * blind


def test_numbers_match_unit(tmp_path: Path) -> None:
    """
    違う周波数の音を, モデルの周波数にそろえて渡し, どの番号の値も, その番号を
    layer に書いた部品の値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = save_sound_model(tmp_path / "model")
    data = load_data(write_sounds(tmp_path / "sounds", 6, 2 * RATE))
    model = PublicModel(str(folder), "audio")
    places = [5, 0, 3]
    found = public_layers(model, data, places, untrained=False, batch_size=2)
    assert found.reasons == [""] * 3 and found.untrained == {}
    for number in range(3):
        unit = get_unit("hf.AudioFeatures").builder(
            model_name=str(folder), sampling_rate=RATE, layer=number
        ).eval()
        for row, place in enumerate(places):
            sound = model.prepare(data.load_item(place))
            assert len(sound) == len(data.load_item(place)["samples"]) // 2
            with torch.no_grad():
                wanted = unit(torch.from_numpy(sound)[None])["summary"][0]
            assert np.allclose(found.trained[str(number)][row],
                               wanted.numpy(), atol=1e-5)


def test_positive_class_is_counted(tmp_path: Path) -> None:
    """
    適合率と再現率を, 選んだ陽性のクラスで数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    table = pd.read_csv(sounds / "metadata.csv")
    table.loc[:9, "tone"] = "low"
    table.to_csv(sounds / "metadata.csv", index=False)
    truth = table["tone"].tolist()
    for positive in ("high", "low"):
        result = measure_layers(
            {"name": str(model)}, sounds, "tone", ["recall", "precision"],
            positive=positive, untrained=False
        )
        for entry in (*result["layers"], result["blind"]):
            # 再現率の分母は, 正解が陽性の件
            assert entry["values"]["recall"]["unders"] == [
                float(one == positive) for one in truth
            ]
            assert entry["values"]["recall"]["tops"] == (
                entry["values"]["precision"]["tops"]
            )


def test_broken_items_are_left_out(tmp_path: Path) -> None:
    """
    読めない件だけを理由を添えて外し, 一緒に渡した件は測ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    # 1 件は短すぎて計算できず, 1 件は長さが 0
    for name, count in (("001.wav", 5), ("002.wav", 0)):
        with wave.open(str(sounds / name), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(b"\1\0" * count)
    result = measure_layers({"name": str(model)}, sounds, "tone", "accuracy",
                            id_column="path", untrained=False)
    assert result["left_out"]["failed"] == 2
    assert sum(result["reasons"].values()) == 2
    assert all(reason.endswith("。") for reason in result["reasons"])
    names = [item["id"] for item in result["items"]]
    assert len(names) == 38 and not {"001.wav", "002.wav"} & set(names)


def test_images_and_texts(tmp_path: Path) -> None:
    """
    大きさの違う画像と, 長さの違う文でも, 層ごとに測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    image = pytest.importorskip("PIL.Image")
    torch.manual_seed(0)
    sizes = {"hidden_size": 16, "num_hidden_layers": 2,
             "num_attention_heads": 2}
    transformers.Dinov2Model(transformers.Dinov2Config(
        **sizes, image_size=32, patch_size=8, mlp_ratio=2
    )).save_pretrained(tmp_path / "eyes")
    transformers.BitImageProcessor(
        size={"shortest_edge": 32}, crop_size={"height": 32, "width": 32},
        image_mean=[0.5] * 3, image_std=[0.5] * 3
    ).save_pretrained(tmp_path / "eyes")
    rng = np.random.default_rng(0)
    for number in range(30):
        kind = ["dark", "light"][number % 2]
        folder = tmp_path / "photos" / kind
        folder.mkdir(parents=True, exist_ok=True)
        # 白黒の画像と, 透明度のある画像も混ぜる
        shape = (40 + number % 3, 36, *((), (3,), (4,))[number % 3])
        image.fromarray((
            rng.integers(0, 100, shape) + 150 * (number % 2)
        ).astype(np.uint8)).save(folder / f"{number}.png")
    result = measure_layers({"name": str(tmp_path / "eyes")},
                            tmp_path / "photos", "label", "accuracy")
    assert len(result["items"]) == 30
    assert mean_score(result["layers"][1], "accuracy") > 0.9

    # 文は, 表の列を選んで渡す
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue",
             "one", "two", "six"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    transformers.BertTokenizer(
        str(tmp_path / "vocab.txt"), model_max_length=8
    ).save_pretrained(tmp_path / "words")
    transformers.BertModel(transformers.BertConfig(
        **sizes, intermediate_size=16, vocab_size=len(words),
        max_position_embeddings=8
    )).save_pretrained(tmp_path / "words")
    texts = [" ".join([words[5 + number % 2], *rng.choice(words[7:], count)])
             for number, count in enumerate(rng.integers(1, 12, 40))]
    pd.DataFrame({
        "body": texts, "color": [text.split()[0] for text in texts]
    }).to_csv(tmp_path / "texts.csv", index=False)
    result = measure_layers(
        {"name": str(tmp_path / "words")}, tmp_path / "texts.csv", "color",
        "accuracy", {"text_column": "body"}, untrained=False
    )
    assert result["unit"] == "行" and len(result["items"]) == 40
    assert mean_score(result["layers"][1], "accuracy") > 0.9


def test_same_sound_stays_together(tmp_path: Path) -> None:
    """
    名前だけが違う同じ音を同じ組に入れ, 片方で覚えた答えでもう片方を当てないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 特徴が多いほど, 中身を覚えて当てやすい
    model = save_sound_model(tmp_path / "model", 128)
    folder = tmp_path / "noise"
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for number in range(40):
        # 中身と関係の無い答えを, 同じ音の 3 つの写しに付ける
        sound = (rng.normal(size=1600) * 6000).astype("<i2").tobytes()
        for copy in "abc":
            name = f"{number}{copy}.wav"
            with wave.open(str(folder / name), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(RATE)
                file.writeframes(sound)
            rows.append({"file_name": name, "side": ["x", "y"][number % 2]})
    pd.DataFrame(rows).to_csv(folder / "metadata.csv", index=False)
    result = measure_layers({"name": str(model)}, folder, "side", "accuracy",
                            untrained=False)
    assert all(mean_score(entry, "accuracy") < 0.65
               for entry in result["layers"])


def test_limit_does_not_depend_on_order(tmp_path: Path) -> None:
    """
    件数の上限を超えたら間引き, 使わなかった件の数を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    result = measure_layers({"name": str(model)}, sounds, "tone", "accuracy",
                            id_column="path", limit=25, untrained=False)
    assert result["over_limit"] == 15 and len(result["items"]) == 25
    names = [item["id"] for item in result["items"]]
    assert names == sorted(names) and names != [
        f"{number:03d}.wav" for number in range(25)
    ]

    # 選んだ件の答えだけが全て同じなら, 上限のせいかもしれないことも伝える
    file = sounds / "metadata.csv"
    frame = pd.read_csv(file)
    frame["rare"] = np.where(frame["file_name"].isin(names), "no", "yes")
    frame.to_csv(file, index=False)
    with pytest.raises(ValueError, match="件数の上限を増やすか、違いのある列"):
        measure_layers({"name": str(model)}, sounds, "rare", "accuracy",
                       id_column="path", limit=25, untrained=False)


@pytest.mark.parametrize("change, words", [
    ({"target": "none"}, "読み取る答えの列 none がありません"),
    ({"metrics": "f1"}, "f1 は全ての件をまとめて求める指標"),
    ({"metrics": ["accuracy", "mae"]}, "一緒に測れません"),
    ({"metrics": "precision"}, "陽性のクラス"),
    ({"target": "tone", "metrics": "mae"}, "数がありません"),
    ({"target": "same"}, "答えのある件では、読み取る答えの列 same の値が、どの"
                         "件でも同じです。違いのある列"),
    ({"target": "path"}, "全ての件で違います"),
    ({"group_column": "same"}, "まとまりの列 same で数えて 1 個しか無い"),
    ({"model": {}}, "公開のモデルの名前"),
    ({"limit": 9}, "10 以上"),
    ({"batch_size": 0}, "1 以上"),
    ({"device": "abacus"}, "デバイス abacus は、この環境では使えません"),
    ({"source": pd.DataFrame({"tone": ["a"]})}, "場所を渡してください"),
    ({}, "公開のモデル .* を使えません"),
    ({"source": "table.csv"}, "画像、音声、文のデータだけ")
])
def test_wrong_requests_stop(
    tmp_path: Path, change: dict, words: str
) -> None:
    """
    測れない頼み方を, モデルを計算する前に, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    change: dict
        替える引数
    words: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    sounds = write_sounds(tmp_path / "sounds", 20)
    table = pd.read_csv(sounds / "metadata.csv").assign(same="one")
    table.to_csv(sounds / "metadata.csv", index=False)
    table.drop(columns="file_name").to_csv(tmp_path / "table.csv", index=False)
    given: dict[str, Any] = {
        "model": {"name": str(tmp_path / "missing")}, "source": sounds,
        "target": "tone", "metrics": "accuracy", **change
    }
    if isinstance(given["source"], str):
        given["source"] = tmp_path / "table.csv"
    with pytest.raises(ValueError, match=words):
        measure_layers(**given)


def test_models_without_layers_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中の層を選べないモデルでは, 件ごとの理由にせず, 全体を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")

    def refuse(*args: Any) -> dict:
        raise LayerError("このモデルは途中の層の出力を返しません。")

    monkeypatch.setattr("ml_inference.layers.layer_features", refuse)
    with pytest.raises(LayerError, match="途中の層"):
        measure_layers({"name": str(model)}, sounds, "tone", "accuracy")


def test_people_stay_together(tmp_path: Path) -> None:
    """
    まとまりの列を選ぶと, 人の声の違いから人ごとの答えを当てられないことと, 答え
    の空の件を, どの種類にも数えずに外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model", 64)
    folder = tmp_path / "people"
    folder.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for person in range(24):
        voice = rng.normal(size=1600)
        for number in range(4):
            name = f"{person:02d}-{number}.wav"
            sound = voice + rng.normal(size=1600) * 0.05
            with wave.open(str(folder / name), "wb") as file:
                file.setnchannels(1)
                file.setsampwidth(2)
                file.setframerate(RATE)
                file.writeframes((sound * 6000).astype("<i2").tobytes())
            rows.append({"file_name": name, "person": f"p{person}",
                         "side": ["x", "y"][person % 2]})
    table = pd.DataFrame(rows)
    table.loc[[1, 6], "side"] = None
    table.to_csv(folder / "metadata.csv", index=False)
    scores = []
    for group in (None, "person"):
        result = measure_layers(
            {"name": str(model)}, folder, "side", "accuracy",
            group_column=group, untrained=False, id_column="path"
        )
        assert result["classes"] == ["x", "y"]
        assert result["left_out"]["unlabeled"] == 2
        assert len(result["items"]) == 94
        scores.append(mean_score(result["layers"][0], "accuracy"))
    assert scores[0] > 0.9 and scores[1] < 0.75


def test_different_lengths_do_not_pile_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    長さが全て違う音でも, 読んだ中身をためずに計算し, 一緒に渡せるときと同じ値に
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    folder = save_sound_model(tmp_path / "model")
    sounds = tmp_path / "sounds"
    sounds.mkdir()
    rng = np.random.default_rng(0)
    for number in range(30):
        with wave.open(str(sounds / f"{number:02d}.wav"), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes((
                rng.normal(size=800 + 8 * number) * 6000
            ).astype("<i2").tobytes())
    data = load_data(sounds)
    model = PublicModel(str(folder), "audio")
    waiting, most = 0, 0
    prepare = model.prepare

    def counted(item: Any) -> np.ndarray:
        nonlocal waiting, most
        waiting += 1
        most = max(most, waiting)
        return prepare(item)

    def told(done: int, count: int) -> None:
        nonlocal waiting
        waiting = read - done if (read := len(seen)) else 0

    seen: list[int] = []
    load = type(data).load_item
    monkeypatch.setattr(type(data), "load_item", lambda self, place: (
        seen.append(place), load(self, place)
    )[1])
    monkeypatch.setattr(model, "prepare", counted)
    found = public_layers(model, data, list(range(30)), False, batch_size=2,
                          progress=told)
    assert most <= 8 and found.reasons == [""] * 30
    alone = public_layers(model, data, list(range(30)), False, batch_size=1)
    assert np.allclose(found.trained["2"], alone.trained["2"], atol=1e-5)

    # 件数が少なくても, 1 件が大きければ待たない
    monkeypatch.setattr("ml_inference.layers.WAITING_VALUES", 1000)
    waiting, most = 0, 0
    seen.clear()
    public_layers(model, data, list(range(30)), False, batch_size=30,
                  progress=told)
    assert most <= 2


def test_texts_are_cut_to_the_model(tmp_path: Path) -> None:
    """
    番号に直す手順に長さの上限が無くても, モデルが 1 度に読める長さで切って測り,
    長い文だけが外れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red", "blue",
             "one", "two", "six"]
    (tmp_path / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    folder = tmp_path / "words"
    transformers.BertTokenizer(
        str(tmp_path / "vocab.txt")
    ).save_pretrained(folder)
    transformers.BertModel(transformers.BertConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, vocab_size=len(words),
        max_position_embeddings=8
    )).save_pretrained(folder)
    rng = np.random.default_rng(0)
    pd.DataFrame({
        "body": [*(" ".join([words[5 + number % 2],
                             *rng.choice(words[5:], number)])
                   for number in range(20)), "  "],
        "color": [*(words[5 + number % 2] for number in range(20)), "red"]
    }).to_csv(tmp_path / "texts.csv", index=False)
    result = measure_layers({"name": str(folder)}, tmp_path / "texts.csv",
                            "color", "accuracy", {"text_column": "body"},
                            untrained=False)
    assert result["left_out"]["failed"] == 1 and len(result["items"]) == 20
    assert ["空です" in reason for reason in result["reasons"]] == [True]


def test_wrong_kinds_are_told(tmp_path: Path) -> None:
    """
    データに合わない種類のモデルを, 日本語の理由を添えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    sound = save_sound_model(tmp_path / "sound")
    text = tmp_path / "text"
    transformers.BertModel(transformers.BertConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=16, vocab_size=8, max_position_embeddings=8
    )).save_pretrained(text)
    for name, kind in ((text, "audio"), (sound, "text"), (sound, "image"),
                       (tmp_path / "none", "image")):
        with pytest.raises(ValueError, match="[ぁ-ん].*。$") as raised:
            PublicModel(str(name), kind).build()
        assert "部品を作れません" not in str(raised.value)

    # 重みが無いか, 壊れているか, 設定が壊れているか, 知らない種類のフォルダ
    for name, file, words in (("lost", "model.safetensors", None),
                              ("junk", "model.safetensors", b"junk"),
                              ("torn", "config.json", b"{torn"),
                              ("odd", "config.json",
                               b'{"model_type": "not-yet-known"}')):
        folder = tmp_path / name
        shutil.copytree(sound, folder)
        if words is None:
            (folder / file).unlink()
        else:
            (folder / file).write_bytes(words)
        with pytest.raises(ValueError, match="対応していない種類のモデル"):
            PublicModel(str(folder), "audio").build()


def test_commit_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    名前で読んだ公開のモデルでは, 版の名前が指す変更の番号を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ダウンロードしたファイルの置き場所を替える道具

    Returns
    ----------
    None
    """
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    commit, place = "0123456789abcdef" * 2 + "01234567", tmp_path / (
        "models--someone--tiny"
    )
    save_sound_model(place / "snapshots" / commit)
    (place / "refs").mkdir()
    (place / "refs" / "main").write_text(commit)
    public = PublicModel("someone/tiny", "audio")
    assert public.commit is None
    public.build()
    assert public.commit == commit


def test_reasons_are_joined(tmp_path: Path) -> None:
    """
    長さだけが違う同じ理由をまとめ, 壊れたファイルの場所を理由に入れず, 読めた件が
    無ければ全体を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    for number in range(6):
        with wave.open(str(sounds / f"{number:03d}.wav"), "wb") as file:
            file.setnchannels(1)
            file.setsampwidth(2)
            file.setframerate(RATE)
            file.writeframes(b"\1\0" * (3 + number))
    for name in ("038.wav", "039.wav"):
        (sounds / name).write_bytes(b"RIFF....WAVEjunk")
    told: list = []
    result = measure_layers(
        {"name": str(model)}, sounds, "tone", "accuracy", untrained=False,
        batch_size=1, progress=lambda done, whole: told.append((done, whole))
    )
    assert list(result["reasons"].values()) == [6, 2]
    assert "欄がありません" in list(result["reasons"])[1]

    # 英語の理由は, 日本語に言い直す
    told_in = unread_reason(ValueError("cannot identify image file"))
    assert "壊れているか、読めない形式" in told_in and "image" not in told_in

    # かなの入った名前の件でも同じ
    for name in ("'/data/しゃしん/いぬ03.png'", "/data/しゃしん/いぬ03.png"):
        assert unread_reason(OSError(f"cannot open {name}")) == told_in
    assert unread_reason(OSError("Can't open 'いぬ.wav'")) == told_in
    told_in = unread_reason(ValueError("画像/音声の形式が違います。"))
    assert "画像/音声の形式が違います" in told_in

    # 名前に空白が入っていても, 名前と数だけが違う理由はまとめる
    assert list(counted_reasons([
        "中身を読めません (いぬ 01.wav に欄がありません)。", "",
        "中身を読めません (ねこ02.wav に欄がありません)。",
        "計算できません (標本が 5 個)。", "計算できません (標本が 1,205 個)。",
        "計算できません (音が 0.5 秒)。"
    ]).values()) == [2, 2, 1]

    # 名前が後ろに付いた理由は, 理由が違えばまとめない
    assert len(counted_reasons([
        "計算できません (長さが 0 です: a.wav)。",
        "計算できません (形式が違います: b.wav)。",
        "計算できません (長さが 0 です: いぬ 2.wav)。"
    ])) == 2
    assert str(tmp_path / "sounds") not in "".join(result["reasons"])
    assert (40, 80) in told

    # 読めた件が足りない場合と, 1 つも無い場合
    for first, words in ((15, "まとまりで数えて 9 個"),
                         (0, "読めた件が 1 つもありません")):
        for path in sorted(sounds.glob("*.wav"))[first:]:
            path.write_bytes(b"RIFF....WAVEjunk")
        with pytest.raises(ValueError, match=words):
            measure_layers({"name": str(model)}, sounds, "tone", "accuracy")


def test_missing_column_is_told(tmp_path: Path) -> None:
    """
    評価のデータに無い列の名前と役割を, 呼ぶ側が見分けられる例外で伝えることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    sounds = write_sounds(tmp_path / "sounds")
    for change, role in (({"group_column": "nobody"}, GROUP_ROLE),
                         ({"id_column": "nobody"}, "識別子")):
        with pytest.raises(MissingColumnError) as raised:
            measure_layers({"name": "unused"}, sounds, "tone", "accuracy",
                           **change)
        assert (raised.value.name, raised.value.what) == ("nobody", role)
        told = f"評価のデータに{role}の列 nobody がありません。"
        assert str(raised.value) == told

        # 別のプロセスへ渡しても同じ
        assert str(pickle.loads(pickle.dumps(raised.value))) == told


def test_rare_answers_are_in_every_fold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    少ない答えの件も, 測るときの全ての組に分かれることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    model = save_sound_model(tmp_path / "model")
    sounds = write_sounds(tmp_path / "sounds")
    table = pd.read_csv(sounds / "metadata.csv")
    table["tone"] = ["rare" if number < 5 else "usual"
                     for number in range(40)]
    table.to_csv(sounds / "metadata.csv", index=False)
    made: list = []
    original = layer_measure.fold_numbers

    def noting(*args: Any) -> np.ndarray:
        made.append(original(*args))
        return made[-1]

    monkeypatch.setattr(layer_measure, "fold_numbers", noting)
    measure_layers({"name": str(model)}, sounds, "tone", "accuracy",
                   untrained=False)
    assert sorted(made[-1][:5]) == [0, 1, 2, 3, 4]


def test_untrained_model_is_random(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    比べるための乱数の重みが, 配布の重みと違い, 種だけで決まることと, 数でない値
    の出た件を外すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    model = PublicModel(str(save_sound_model(tmp_path / "model")), "audio")
    before = torch.get_rng_state()
    trained, first, again, other = (
        torch.cat([value.flatten() for value in
                   model.build(pretrained, seed).parameters()])
        for pretrained, seed in ((True, 0), (False, 1), (False, 1), (False, 2))
    )
    assert torch.equal(first, again) and torch.equal(
        before, torch.get_rng_state()
    )
    assert not torch.allclose(first, other)
    assert not torch.allclose(first, trained)

    # 比べる側の特徴は, 乱数の重みで計算したもの
    data = load_data(write_sounds(tmp_path / "sounds", 4))
    found = public_layers(model, data, [0, 3], True, seed=1)
    assert list(found.untrained) == list(found.trained)
    assert not np.allclose(found.untrained["2"], found.trained["2"])

    # 1 件だけ, 途中の値が数でない
    compute = layers.layer_features

    def broken(module: Any, batch: torch.Tensor) -> dict:
        found = compute(module, batch)
        found[1][0, 0] = torch.inf
        return found

    monkeypatch.setattr(layers, "layer_features", broken)
    found = public_layers(model, data, [0, 3], False, batch_size=2)
    assert sorted(found.reasons) == ["", NOT_FINITE]


def test_progress_starts_after_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    公開のモデルのファイルがそろった後, 組み立てる前と後に, 初めの進みを知らせるこ
    とを確かめる関数 (ファイルを待つ間は, ほかの推論を先に通せる)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    model = str(save_sound_model(tmp_path / "model"))
    events: list = []
    build, prepare = PublicModel.build, PublicModel.prepare
    monkeypatch.setattr(layers, "fetch_files", lambda *given: (
        events.append("fetch")
    ))
    monkeypatch.setattr(PublicModel, "build", lambda *given: (
        events.append("build") or build(*given)
    ))
    monkeypatch.setattr(PublicModel, "prepare", lambda *given: (
        events.append("prepare") or prepare(*given)
    ))
    measure_layers(
        {"name": model}, write_sounds(tmp_path / "sounds", 12), "tone",
        "accuracy", progress=lambda *given: events.append(given)
    )
    assert events[:6] == [
        "fetch", (0, 24), "build", "build", (0, 24), "prepare"
    ]


class FakeHub:
    # 配布元の代わり. 頼まれたファイルの名前を覚える
    def __init__(self, files: list[str], folder: Path):
        # 配布元にあるファイルの名前と, 読んだファイルの置き場所を保存
        self.files, self.folder = files, folder
        self.asked: list = []

    def model_info(self, name: str, **options: Any) -> SimpleNamespace:
        """
        ファイルの一覧を返す関数

        Parameters
        ----------
        name: str
            モデルの名前
        **options: Any
            残りの引数

        Returns
        ----------
        info: SimpleNamespace
            siblings を持つ値
        """
        self.asked.append((name, options["revision"]))
        info = SimpleNamespace(siblings=[
            SimpleNamespace(rfilename=file) for file in self.files
        ])

        return info

    def hf_hub_download(self, name: str, file: str, **options: Any) -> str:
        """
        1 つのファイルの場所を返す関数

        Parameters
        ----------
        name: str
            モデルの名前
        file: str
            ファイルの名前
        **options: Any
            残りの引数

        Returns
        ----------
        path: str
            ファイルの場所
        """
        self.asked.append((name, options["revision"], file))
        path = str(self.folder / file)

        return path

    def snapshot_download(self, name: str, **options: Any) -> None:
        """
        頼まれたファイルを覚える関数

        Parameters
        ----------
        name: str
            モデルの名前
        **options: Any
            残りの引数

        Returns
        ----------
        None
        """
        self.asked.append((name, options["revision"],
                           options["allow_patterns"]))


@pytest.mark.parametrize(("files", "wanted"), [
    # 同じ重みが 2 つの形であれば, 読むほうだけ. 使わない形の重みは読まない
    (["config.json", "vocab.txt", "spiece.model", "README.md", "tf_model.h5",
      "onnx/config.json", "pytorch_model.bin", "model.safetensors"],
     ["config.json", "model.safetensors", "spiece.model", "vocab.txt"]),
    (["config.json", "pytorch_model.bin"],
     ["config.json", "pytorch_model.bin"]),

    # 分けて保存した重み
    (["config.json", "model.safetensors.index.json", "a.safetensors",
      "b.safetensors", "other.safetensors", "pytorch_model.bin"],
     ["a.safetensors", "b.safetensors", "config.json",
      "model.safetensors.index.json"]),
    (["config.json"], ["config.json"]),
])
def test_files_are_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: list[str],
    wanted: list[str]
) -> None:
    """
    組み立てに使う設定と重みのファイルだけを, 頼まれた版からそろえることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    files: list[str]
        配布元にあるファイル
    wanted: list[str]
        そろえるファイル

    Returns
    ----------
    None
    """
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"x": "a.safetensors", "y": "b.safetensors",
                       "z": "a.safetensors"}
    }))
    hub = FakeHub(files, tmp_path)
    monkeypatch.setattr(layers, "import_module", lambda name: hub)
    layers.fetch_files("someone/tiny", "v2")
    assert hub.asked[0] == ("someone/tiny", "v2")
    assert hub.asked[-1] == ("someone/tiny", "v2", wanted)

    # 設定で名前を決めてある重みなら, それだけ
    hub.files = [*files, "custom.safetensors"]
    layers.fetch_files("someone/tiny", "v2", "custom.safetensors")
    settings = [file for file in wanted if not file.endswith((".safetensors",
                                                              ".bin"))]
    assert hub.asked[-1] == ("someone/tiny", "v2",
                             sorted([*settings, "custom.safetensors"]))

    # 保存した場所なら, 配布元に聞かない
    hub.asked.clear()
    layers.fetch_files(str(tmp_path), "main")
    assert not hub.asked


@pytest.mark.parametrize(("files", "ready"), [
    (["model.safetensors"], True),
    (["pytorch_model.bin"], True),
    (["model.safetensors.index.json", "a.safetensors", "b.safetensors"], True),

    # 途中で切れて, 一部だけがある
    ([], False),
    (["model.safetensors.index.json", "a.safetensors"], False),

    # 決まった名前でも, 設定で決めてある名前でもない重みは, 読まれない
    (["other.safetensors"], False),
    (["other.bin"], False)
])
@pytest.mark.parametrize("revision, named", [
    ("main", None), ("v2", None), ("main", "custom.safetensors")
])
def test_failed_fetch_needs_kept_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: list[str],
    ready: bool, revision: str, named: Optional[str]
) -> None:
    """
    重みのファイルを取れないときは, 前に取った重みがあれば組み立てに進み, 無ければ
    組み立てずに理由を伝えることを確かめる関数 (組み立ての中で取り直すと, その間は
    ほかの推論が止まる)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    files: list[str]
        手元にある重みのファイル
    ready: bool
        組み立てに進むか
    revision: str
        頼む版 (手元にあるのは, この版だけ)
    named: Optional[str]
        設定で名前を決めてある, 重みのファイル (決めてあれば, 決まった名前の重み
        があっても使わない)

    Returns
    ----------
    None
    """
    hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", True)
    place = tmp_path / "models--someone--tiny"
    folder = save_sound_model(place / "snapshots" / "abc")
    weights = (folder / "model.safetensors").read_bytes()
    (folder / "model.safetensors").unlink()
    for file in files:
        (folder / file).write_bytes(
            json.dumps({"weight_map": {
                "x": "a.safetensors", "y": "b.safetensors"
            }}).encode() if file.endswith(".json") else weights
        )
    if named is not None:
        settings = json.loads((folder / "config.json").read_text())
        settings["transformers_weights"] = named
        (folder / "config.json").write_text(json.dumps(settings))
        if ready:
            (folder / named).write_bytes(weights)
            for file in files:
                (folder / file).unlink()
    (place / "refs").mkdir()
    (place / "refs" / revision).write_text("abc")
    asked: list = []

    def refused(name: str, **options: Any) -> None:
        asked.append(name)
        raise OSError("no network")

    monkeypatch.setattr(hub, "model_info", refused)
    told: list = []

    def make() -> PublicModel:
        return PublicModel("someone/tiny", "audio", revision,
                           ready=lambda: told.append(True))

    if ready:
        model = make()
        if files == ["model.safetensors"]:
            model.build()
            assert model.commit == "abc"
    else:
        with pytest.raises(ValueError, match="someone/tiny の重みを、配布元"):
            make()
    assert asked == ["someone/tiny"] and told == [True] * ready


def test_only_named_weights_are_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定で重みのファイルの名前を決めてあれば, 決まった名前の重みだけが手元にあって
    も, 組み立てに進まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    hub = pytest.importorskip("huggingface_hub")
    folder = save_sound_model(tmp_path / "model")
    monkeypatch.setattr(hub, "model_info", lambda *_, **__: 1 / 0)
    monkeypatch.setattr(hub, "try_to_load_from_cache",
                        lambda *_, **__: str(folder / "config.json"))
    layers.fetch_files("someone/tiny", "main")
    with pytest.raises(ValueError, match="someone/tiny の重みを、配布元"):
        layers.fetch_files("someone/tiny", "main", "custom.safetensors")
    (folder / "model.safetensors").rename(folder / "custom.safetensors")
    layers.fetch_files("someone/tiny", "main", "custom.safetensors")


@pytest.mark.parametrize("kind, words", [
    ("gated", "HF_TOKEN"), ("offline", "HF_HUB_OFFLINE"),
    ("away", "接続"), ("broken", "ディスクの空き")
])
def test_failed_fetch_tells_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, words: str
) -> None:
    """
    重みを取れない理由が分かれば, その直し方を伝え, 重みの一覧が壊れているときも,
    取り直すように伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え
    kind: str
        取れない理由 (申請制, 使わない設定, つながらない, 一覧が壊れている)
    words: str
        エラーの文に入る言葉

    Returns
    ----------
    None
    """
    hub = pytest.importorskip("huggingface_hub")
    place = tmp_path / "models--someone--tiny"
    folder = save_sound_model(place / "snapshots" / "abc")
    (folder / "model.safetensors").unlink()
    (folder / "model.safetensors.index.json").write_text("{}")
    (place / "refs").mkdir()
    (place / "refs" / "main").write_text("abc")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr(hub.constants, "HF_HUB_OFFLINE", kind == "offline")
    monkeypatch.setenv("HF_HUB_OFFLINE", str(int(kind == "offline")))
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def refused(name: str, **_: Any) -> SimpleNamespace:
        if kind == "gated":
            raise type("GatedRepoError", (OSError,), {})("403")
        if kind == "offline":
            raise hub.errors.OfflineModeIsEnabled("offline mode is enabled")
        if kind == "away":
            raise type("ConnectError", (OSError,), {})("no route")
        return SimpleNamespace(siblings=[
            SimpleNamespace(rfilename="model.safetensors.index.json")
        ])

    monkeypatch.setattr(hub, "model_info", refused)
    monkeypatch.setattr(hub, "hf_hub_download", lambda _, file, **__: str(
        folder / file
    ))
    monkeypatch.setattr(layers, "import_module", lambda name: (
        hub if name == "huggingface_hub" else transformers
    ))
    monkeypatch.setattr(PublicModel, "read_settings", lambda _: None)
    with pytest.raises(ValueError, match=words) as told:
        PublicModel("someone/tiny", "audio")
    assert "someone/tiny" in str(told.value)
    assert str(told.value).endswith("。") and "weight_map" not in str(
        told.value
    )


def test_settings_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定で名前を決めてある重みと, 1 度に読める長さを覚え, 長さの上限が無いことを表
    す大きな数は使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    folder = save_sound_model(tmp_path / "sound")
    assert PublicModel(str(folder), "audio").named is None
    settings = json.loads((folder / "config.json").read_text())
    settings["transformers_weights"] = "custom.safetensors"
    (folder / "config.json").write_text(json.dumps(settings))
    asked: list = []
    monkeypatch.setattr(layers, "fetch_files",
                        lambda *given: asked.append(given))
    assert PublicModel(str(folder), "audio").named == "custom.safetensors"
    assert asked == [(str(folder), "main", "custom.safetensors")]

    (tmp_path / "vocab.txt").write_text("\n".join(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "red"]
    ), encoding="utf-8")
    for given, kept in ((8, 8), (10 ** 30, None)):
        words = tmp_path / f"words{kept}"
        transformers.BertTokenizer(
            str(tmp_path / "vocab.txt"), model_max_length=given
        ).save_pretrained(words)
        transformers.BertConfig(vocab_size=6).save_pretrained(words)
        assert PublicModel(str(words), "text").most == kept


@pytest.mark.parametrize("made, kind, words", [
    ("text", "audio", "音の特徴抽出の設定"),
    ("text", "image", "画像の前処理の設定"),
    ("sound", "text", "文を読むモデルではない"),
    ("sound", "image", "画像の前処理の設定"),
    ("bare", "audio", "音の特徴抽出の設定"),
    ("text", "text", "文を番号に直す手順の設定を読めない"),
    ("pieces", "text", "文を番号に直す手順の設定を読めない"),
    ("none", "audio", "モデルの名前の形ではありません"),
    ("odd", "audio", "対応していない種類のモデル"),
    ("sound", "table", "画像、音声、文のデータだけ")
])
def test_unusable_models_are_refused_before_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, made: str, kind: str,
    words: str
) -> None:
    """
    データの種類に合わないか, 前処理の設定が無いモデルは, 大きな重みを取らずに, 理
    由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    made: str
        使うモデル (音, 前処理の設定の無い音, 知らない種類の音, 語の表の無い文 2
        種類, 無い場所)
    kind: str
        データの種類
    words: str
        理由の文

    Returns
    ----------
    None
    """
    folder = tmp_path / made
    if made == "text":
        transformers.BertModel(transformers.BertConfig(
            hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=16, vocab_size=8, max_position_embeddings=8
        )).save_pretrained(folder)
    elif made == "pieces":
        # (語の表が無くても, 語の頭の印が表に入る種類)
        transformers.T5Config(
            d_model=16, d_kv=8, d_ff=16, num_layers=1, num_heads=2
        ).save_pretrained(folder)
    elif made != "none":
        save_sound_model(folder)
    if made == "bare":
        (folder / "preprocessor_config.json").unlink()
    elif made == "odd":
        (folder / "config.json").write_text('{"model_type": "not-yet-known"}')
    fetched, told = [], []
    monkeypatch.setattr(layers, "fetch_files",
                        lambda *given: fetched.append(given))
    places, build = [], PublicModel.build

    def watched(self: PublicModel, **options: Any) -> Any:
        places.append(torch.empty(1).device.type)
        return build(self, **options)

    monkeypatch.setattr(PublicModel, "build", watched)
    with pytest.raises(ValueError, match=words):
        PublicModel(str(folder), kind, ready=lambda: told.append(True))
    assert not fetched

    # 理由を調べるために組み立てる前にも, 組み立て始めることを知らせる. 重みの場所
    # は取らない
    assert told == ([] if kind == "table" else [True])
    assert places == ([] if kind == "table" else ["meta"])
    assert torch.empty(1).device.type == "cpu"


@pytest.mark.parametrize("rate, kept", [
    (RATE, RATE), (float(RATE), RATE), (0, None), (-RATE, None),
    (8000.5, None), (None, None), ("8 kHz", None), ([RATE], None),
    (float("nan"), None)
])
def test_unusable_rate_is_refused_before_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate: Any,
    kept: Optional[int]
) -> None:
    """
    音の周波数の設定が 1 以上の整数でないモデルは, 大きな重みを取らずに, その理由
    を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    rate: Any
        設定に書いてある周波数
    kept: Optional[int]
        読み取った周波数 (断るなら None)

    Returns
    ----------
    None
    """
    folder = save_sound_model(tmp_path / "model")
    path = folder / "preprocessor_config.json"
    path.write_text(json.dumps({
        **json.loads(path.read_text()), "sampling_rate": rate
    }))
    fetched: list = []
    monkeypatch.setattr(layers, "fetch_files",
                        lambda *given: fetched.append(given))
    if kept is not None:
        assert PublicModel(str(folder), "audio").rate == kept
        return
    with pytest.raises(ValueError, match="の周波数が 1 以上の整数では"):
        PublicModel(str(folder), "audio")
    assert not fetched


def test_failed_batch_is_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    一緒に計算した件のうち 1 件だけが計算できないとき, ほかの件は測ることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    model = PublicModel(str(save_sound_model(tmp_path / "model")), "audio")
    data = load_data(write_sounds(tmp_path / "sounds", 6))
    bad = torch.from_numpy(model.prepare(data.load_item(4)))
    compute = layers.layer_features

    def picky(module: Any, batch: torch.Tensor) -> dict:
        if any(torch.equal(row, bad) for row in batch):
            raise RuntimeError("この音は計算できません。")
        return compute(module, batch)

    monkeypatch.setattr(layers, "layer_features", picky)
    found = public_layers(model, data, list(range(6)), False, batch_size=6)
    assert [bool(reason) for reason in found.reasons] == [
        False, False, False, False, True, False
    ]


def test_sound_and_image_are_read_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    2 チャンネルの音は平均し, 画像は 0 から 1 の (色, 高さ, 幅) にして渡すことを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    image = pytest.importorskip("PIL.Image")
    model = PublicModel(str(save_sound_model(tmp_path / "model")), "audio")
    monkeypatch.setattr(PublicModel, "read_settings", lambda _: None)
    both = np.stack([np.linspace(-0.5, 0.5, 800), np.zeros(800)], axis=1)
    sound = model.prepare({
        "samples": both.astype(np.float32), "sample_rate": RATE
    })
    assert np.allclose(sound, both[:, 0] / 2, atol=1e-6)

    picture = np.zeros((4, 6, 3), dtype=np.uint8)
    picture[1, 2] = (255, 51, 0)
    (tmp_path / "photos").mkdir()
    image.fromarray(picture).save(tmp_path / "photos" / "a.png")
    array = PublicModel(str(tmp_path), "image").prepare(
        load_data(tmp_path / "photos").load_item(0)
    )
    assert array.shape == (3, 4, 6)
    assert np.allclose(array[:, 1, 2], [1, 0.2, 0]) and array.sum() < 1.3
