# 公開のモデルの層ごとに, 知りたい情報をどれだけ読み取れるかを測る関数. ネット
# ワークは使わず, 重みが乱数の小さなモデルを保存して読む
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from ml_eda import load_data
from ml_modelcontrol import LayerError, get_unit

from ml_inference import layer_items, measure_layers
from ml_inference.layers import PublicModel

transformers = pytest.importorskip("transformers")

RATE = 8000


def save_sound_model(folder: Path) -> Path:
    """
    小さな音のモデルを保存する関数

    Parameters
    ----------
    folder: Path
        保存先のディレクトリ

    Returns
    ----------
    folder: Path
        保存したディレクトリ
    """
    torch.manual_seed(0)
    transformers.HubertModel(transformers.HubertConfig(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=16, conv_dim=(16, 16), conv_stride=(5, 4),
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
    assert told[-1] == (40, 40)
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


def test_values_are_measured(tmp_path: Path) -> None:
    """
    数の答えは mae と rmse で測り, 元の単位の誤差を返すことと, 答えの無い件を数え
    て外すことを確かめる関数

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
    table.loc[[4, 9], "pitch"] = np.nan
    table.to_csv(sounds / "metadata.csv", index=False)
    result = measure_layers({"name": str(model)}, sounds, "pitch",
                            ["mae", "rmse"], untrained=False)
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
    from ml_inference.layers import public_layers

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
    model = save_sound_model(tmp_path / "model")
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
    assert all(mean_score(entry, "accuracy") < 0.75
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


@pytest.mark.parametrize("change, words", [
    ({"target": "none"}, "読み取る答えの列 none がありません"),
    ({"metrics": "f1"}, "f1 は全ての件をまとめて求める指標"),
    ({"metrics": ["accuracy", "mae"]}, "一緒に測れません"),
    ({"metrics": "precision"}, "陽性のクラス"),
    ({"target": "tone", "metrics": "mae"}, "数がありません"),
    ({"target": "same"}, "どの件でも同じ"),
    ({"target": "path"}, "全ての件で違います"),
    ({"group_column": "same"}, "まとまりで数えて 1 個しか無い"),
    ({"model": {}}, "公開のモデルの名前"),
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
    if given["source"] == "table.csv":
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
