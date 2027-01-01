import importlib.machinery
import sys
import types
import wave
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from conftest import save_weights
from ml_eda import audioprep, export_dataset, load_data, read_audio
from ml_eda import textunits
from ml_modelcontrol import get_unit, register_unit
from torch import nn

from ml_inference import describe_bundle, load_bundle, make_bundle, predict
from ml_inference import pretrained_steps

# 標本化の周波数, そろえる秒数, 1 件のサンプル数
RATE = 16000
SECONDS = 0.5
LENGTH = int(RATE * SECONDS)

# 前処理の手順が固定する revision と, それと違うハッシュ
PINNED = "c" * 40
OTHER = "d" * 40


class FakeExtractor:
    def __init__(self, mask: bool = True, name: str = "input_values"):
        # 入力の名前, 注意のマスクを使うか, 標本化の周波数を保存
        self.model_input_names = [name, "attention_mask"]
        self.return_attention_mask = mask
        self.sampling_rate = RATE

    def __call__(
        self, samples: np.ndarray, sampling_rate: int, return_tensors: str,
        padding: Optional[str] = None, max_length: Optional[int] = None,
        truncation: Optional[bool] = None,
        return_attention_mask: Optional[bool] = None
    ) -> dict:
        """
        音声を 2 倍にして決まった長さに埋めるか切る関数 (transformers の
        呼び方をまねる. input_features では (4, 10) の 1 を返す)

        Parameters
        ----------
        samples: np.ndarray
            (サンプル数,) のサンプル
        sampling_rate: int
            標本化の周波数
        return_tensors: str
            np だけを受け付ける
        padding: Optional[str] = None
            max_length か None
        max_length: Optional[int] = None
            埋めるか切るサンプル数
        truncation: Optional[bool] = None
            長い音声を切るか
        return_attention_mask: Optional[bool] = None
            マスクも返すか

        Returns
        ----------
        encoded: dict
            件数の軸を前に付けた配列
        """
        # 波形を 2 倍にし, 決まった長さに埋めるか切る
        assert samples.ndim == 1 and return_tensors == "np"
        assert sampling_rate == self.sampling_rate
        if self.model_input_names[0] == "input_features":
            encoded = {"input_features": np.ones((1, 4, 10), np.float32)}
            return encoded
        values = samples * 2
        mask = np.ones(len(values), dtype=np.int32)
        if padding == "max_length":
            values = np.pad(values[:max_length],
                            (0, max(max_length - len(values), 0)))
            mask = (np.arange(max_length) < len(samples)).astype(np.int32)
        encoded = {"input_values": values[None].astype(np.float32)}
        if return_attention_mask:
            encoded["attention_mask"] = mask[None]

        return encoded


class AudioNet(nn.Module):
    def __init__(
        self, model_name: str = "org/w2v", revision: str = "main",
        in_features: int = LENGTH, out_features: int = 2
    ):
        # 親クラスのコンストラクタを呼び出す
        super(AudioNet, self).__init__()

        # 学習済みのモデルの代わりの全結合の 1 層 (名前とリビジョンは読むだけ)
        self.fc = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        全結合の 1 層を通す関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, サンプル数) の波形か, (件数, メルの数, フレームの数) の
            特徴

        Returns
        ----------
        out: torch.Tensor
            (件数, クラスの数) の logits
        """
        # 件ごとに平らにしてから全結合
        out = self.fc(x.flatten(1))

        return out


register_unit(AudioNet, name="test.AudioNet", overwrite=True)


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    transformers の代わりに偽の feature extractor を読み込ませる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    hub: dict
        extractor (返す偽の feature extractor. 差し替えられる)
    """
    # 部品の一覧を先に読む (偽の transformers で学習済みのモデルの部品を使える
    # ものとして登録しないため)
    get_unit("nn.Linear")

    # 偽の transformers の AutoFeatureExtractor (当てはめたときの
    # バージョンは 9.9.9) と, 空にした読み込みのキャッシュ. revision は
    # ハッシュに固定できたことにし, 今の環境のバージョンは同じ 9.9.9
    hub: dict = {"extractor": FakeExtractor()}

    def from_pretrained(model: str, **kwargs: Any) -> FakeExtractor:
        return hub["extractor"]

    module = types.ModuleType("transformers")
    module.__spec__ = importlib.machinery.ModuleSpec("transformers", None)
    module.AutoFeatureExtractor = types.SimpleNamespace(  # type: ignore
        from_pretrained=from_pretrained
    )
    module.__version__ = "9.9.9"  # type: ignore
    monkeypatch.setitem(sys.modules, "transformers", module)
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(audioprep, "EXTRACTOR_CACHE", {})
    monkeypatch.setattr(
        textunits, "pinned_revision",
        lambda model, revision, filename="": PINNED
    )
    monkeypatch.setattr(
        pretrained_steps, "installed_transformers", lambda: "9.9.9"
    )

    return hub


def write_sounds(root: Path) -> None:
    """
    2 つのラベルの短い音声のフォルダを書く関数 (長さは 0.25 秒から 0.45 秒)

    Parameters
    ----------
    root: Path
        書くディレクトリ

    Returns
    ----------
    None
    """
    # クラスごとに 5 件の, 16 bit の PCM で 1 チャンネルの WAVE
    for label, pitch in (("cat", 440), ("dog", 220)):
        (root / label).mkdir(parents=True)
        for index in range(5):
            count = int(RATE * (0.25 + 0.05 * index))
            times = np.arange(count) / RATE
            tone = 0.5 * np.sin(2 * np.pi * pitch * times)
            numbers = np.round(tone * 32767).astype("<i2")
            with wave.open(str(root / label / f"{index}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(RATE)
                out.writeframes(numbers.tobytes())


def export_sounds(
    tmp_path: Path, model: str = "org/w2v",
    seconds: Optional[float] = SECONDS
) -> Path:
    """
    音声を学習済みのモデルの特徴の抽出で書き出した分類のデータセットを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    model: str = "org/w2v"
        学習済みのモデルの名前
    seconds: Optional[float] = SECONDS
        波形をそろえる秒数 (特徴を返すモデルは None)

    Returns
    ----------
    dataset: Path
        書き出したデータセットのディレクトリ
    """
    # 周波数とチャンネルをそろえてから特徴の抽出
    write_sounds(tmp_path / "sounds")
    step = {"op": "pretrained_feature_extractor", "model": model}
    if seconds is not None:
        step["seconds"] = seconds
    recipe = {
        "target": "label", "task": "classification",
        "item_steps": [
            {"op": "resample", "rate": RATE},
            {"op": "mix_channels", "channels": 1}, step,
        ],
        "split": {"method": "stratified", "valid": 0.2, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(tmp_path / "sounds"), recipe, dataset)

    return dataset


def two_input_spec(model: str = "org/w2v", revision: str = PINNED) -> dict:
    """
    input_values を学習済みのモデルの代わりのノードに, attention_mask を全結合
    に通して足す分類のモデルの定義を返す関数

    Parameters
    ----------
    model: str = "org/w2v"
        ノードの model_name
    revision: str = PINNED
        ノードの revision

    Returns
    ----------
    spec: dict
        モデルの定義 (ML-ModelControl の形)
    """
    # 2 つの入力をそれぞれクラスの数の幅にして足す
    spec = {
        "format_version": 1,
        "inputs": {
            "input_values": {"shape": [2, LENGTH]},
            "attention_mask": {"shape": [2, LENGTH]},
        },
        "nodes": {
            "audio": {
                "unit": "test.AudioNet",
                "params": {"model_name": model, "revision": revision},
                "inputs": "input_values",
            },
            "mask": {
                "unit": "nn.Linear",
                "params": {"in_features": LENGTH, "out_features": 2},
                "inputs": "attention_mask",
            },
            "sum": {"unit": "op.Add", "inputs": {"xs": ["audio", "mask"]}},
        },
        "outputs": {"logits": "sum"},
    }

    return spec


def test_masked_audio_bundle(tmp_path: Path, fake_hub: dict) -> None:
    """
    注意のマスクも書いた音声の推論パッケージが, 1 件の 0 行目を
    input_values, 1 行目を attention_mask に分けて推論することを確認する
    関数 (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 入力のつなぎ方を書かずに作ると, 行を ML-EDA の model_inputs から書く
    dataset = export_sounds(tmp_path)
    spec = two_input_spec()
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights, pretrained={})
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    assert info["format_version"] == 19
    assert info["inputs"] == {
        "input_values": {"row": 0}, "attention_mask": {"row": 1},
    }
    assert any(
        "feature extractor" in note and "org/w2v" in note
        for note in info["notes"]
    )
    assert describe_bundle(path)["pretrained_warnings"] == []

    # 予測は, 0 行目と 1 行目を別の入力にして通した確率
    result = predict(path, tmp_path / "sounds" / "cat")
    bundle = load_bundle(path)
    items = np.stack([
        bundle.dataset.transform_item(read_audio(file))
        for file in sorted((tmp_path / "sounds" / "cat").glob("*.wav"))
    ])
    assert items.shape[1:] == (2, LENGTH)
    with torch.no_grad():
        expected = bundle.model()(
            torch.from_numpy(items[:, 0]), torch.from_numpy(items[:, 1])
        ).softmax(dim=1)
    got = result[[f"p:{c}" for c in bundle.classes]].to_numpy()
    assert np.allclose(got, expected.numpy(), atol=1e-6)


def test_masked_audio_needs_input_names(
    tmp_path: Path, fake_hub: dict
) -> None:
    """
    マスクも書いた音声で, モデルの入力の名前が model_inputs と合わず行も
    書いていない場合は作らないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 入力の名前を wave にした定義は止まり, 行を書けば作れる
    dataset = export_sounds(tmp_path)
    spec = two_input_spec()
    spec["inputs"]["wave"] = spec["inputs"].pop("input_values")
    spec["nodes"]["audio"]["inputs"] = "wave"
    weights = save_weights(spec, tmp_path / "w.pt")
    with pytest.raises(ValueError, match="input_values、attention_mask"):
        make_bundle(tmp_path / "bundle", spec, dataset, weights,
                    pretrained={})
    info = make_bundle(
        tmp_path / "bundle", spec, dataset, weights, pretrained={},
        inputs={"wave": {"source": "items", "row": 0}}
    )
    assert info["inputs"]["wave"] == {"source": "items", "row": 0}


def test_unmasked_audio_bundle(tmp_path: Path, fake_hub: dict) -> None:
    """
    マスクを使わないモデルの音声は, 行を選ばない 1 つの入力のまま作る
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 1 件は (サンプル数,) の 1 つの配列なので, 行を書かずにバージョン 3
    fake_hub["extractor"] = FakeExtractor(mask=False)
    dataset = export_sounds(tmp_path)
    spec = two_input_spec()
    spec["inputs"] = {"input_values": spec["inputs"]["input_values"]}
    spec["nodes"] = {"audio": spec["nodes"]["audio"]}
    spec["outputs"] = {"logits": "audio"}
    weights = save_weights(spec, tmp_path / "w.pt")
    info = make_bundle(
        tmp_path / "bundle", spec, dataset, weights, pretrained={}
    )
    assert info["format_version"] == 3
    assert info["inputs"] == {}
    result = predict(tmp_path / "bundle", tmp_path / "sounds" / "dog")
    assert len(result) == 5


def test_source_name_must_match(tmp_path: Path, fake_hub: dict) -> None:
    """
    学習済みのモデルを読むノードの名前が前処理の手順と違えば, 推論パッケージを作る
    ときと読むときに止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 作るときは保存の前に止まる
    dataset = export_sounds(tmp_path)
    spec = two_input_spec(model="org/other")
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    with pytest.raises(ValueError, match="org/other.*org/w2v"):
        make_bundle(path, spec, dataset, weights, pretrained={})
    assert not path.exists()

    # 作った後に定義を書き換えると, 読むときに止まる
    make_bundle(path, two_input_spec(), dataset, weights, pretrained={})
    file = path / "model_spec.yaml"
    written = yaml.safe_load(file.read_text("utf-8"))
    written["nodes"]["audio"]["params"]["model_name"] = "org/other"
    file.write_text(yaml.safe_dump(written), "utf-8")
    with pytest.raises(ValueError, match="学習し直して"):
        load_bundle(path)


def test_source_revision(tmp_path: Path, fake_hub: dict) -> None:
    """
    リビジョンがどちらもハッシュで違えば止め, どちらかがハッシュでなければ警告を
    出して作ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # どちらもハッシュで違えば止まる
    dataset = export_sounds(tmp_path)
    weights = save_weights(two_input_spec(), tmp_path / "w.pt")
    path = tmp_path / "bundle"
    with pytest.raises(ValueError, match=f"revision を {PINNED}"):
        make_bundle(path, two_input_spec(revision=OTHER), dataset, weights,
                    pretrained={})

    # ブランチの名前なら警告を notes に残して作る. 読むときは出し直さない
    with pytest.warns(UserWarning, match="同じリビジョンかを確かめられません"):
        info = make_bundle(
            path, two_input_spec(revision="main"), dataset, weights,
            pretrained={}
        )
    warned = [n for n in info["notes"] if "同じリビジョンかを確かめ" in n]
    assert len(warned) == 1 and "(main)" in warned[0]
    assert describe_bundle(path)["pretrained_warnings"] == []

    # 作った後にレシピの revision を None に書き換えると, 読むときに
    # 説明の警告に出る
    recipe_file = path / "dataset" / "recipe.yaml"
    recipe = yaml.safe_load(recipe_file.read_text("utf-8"))
    recipe["item_steps"][-1]["state"]["revision"] = None
    recipe_file.write_text(yaml.safe_dump(recipe), "utf-8")
    with pytest.warns(UserWarning, match="指定なし"):
        warnings = describe_bundle(path)["pretrained_warnings"]
    assert len(warnings) == 1 and "(指定なし)" in warnings[0]


def test_source_revision_from_record(tmp_path: Path, fake_hub: dict) -> None:
    """
    推論パッケージの定義の revision を固定したバージョンに替えても, 読むときは記録
    の revision (定義に書いてあった値) で比べることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 写せない重みのノードは, 定義の revision が読んだリビジョン (OTHER) に替わる
    dataset = export_sounds(tmp_path)
    spec = two_input_spec(revision="main")
    weights = save_weights(spec, tmp_path / "w.pt")
    info = {
        "unit": "test.AudioNet", "model": "org/w2v", "hub_id": "org/w2v",
        "revision": "main", "pinned_revision": OTHER, "license": "other",
        "status": "unknown", "redistributable": False,
    }
    path = tmp_path / "bundle"
    with pytest.warns(UserWarning, match="同じリビジョンかを確かめられません"):
        make_bundle(path, spec, dataset, weights, pretrained={"audio": info})
    written = yaml.safe_load((path / "model_spec.yaml").read_text("utf-8"))
    assert written["nodes"]["audio"]["params"]["revision"] == OTHER

    # 定義の OTHER と前処理の PINNED では止めず, 記録の main で警告になる
    # (作るときに notes に書いたので出し直さない)
    assert load_bundle(path).cache["pretrained_warnings"] == []


def test_transformers_version(
    tmp_path: Path, fake_hub: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前処理の手順を当てはめたときと今の環境で, transformers のバージョンが
    違えば止めずに説明の警告に出し, transformers が無ければ止まることを確認
    する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 同じバージョンでは警告しない
    dataset = export_sounds(tmp_path)
    spec = two_input_spec()
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights, pretrained={})
    recipe = yaml.safe_load(
        (path / "dataset" / "recipe.yaml").read_text("utf-8")
    )
    assert recipe["item_steps"][-1]["state"]["transformers"] == "9.9.9"
    assert describe_bundle(path)["pretrained_warnings"] == []

    # 違えば警告を出して推論する
    monkeypatch.setattr(
        pretrained_steps, "installed_transformers", lambda: "9.10.0"
    )
    with pytest.warns(UserWarning, match="9.9.9 で、今の環境は 9.10.0"):
        bundle = load_bundle(path)
    assert len(bundle.cache["pretrained_warnings"]) == 1
    assert len(predict(bundle, tmp_path / "sounds" / "dog")) == 5

    # 今の環境に transformers が無ければ, 足し方を添えて読むときに止まる
    monkeypatch.setattr(
        pretrained_steps, "installed_transformers", lambda: None
    )
    with pytest.raises(ValueError, match="sentencepiece>=0.2"):
        load_bundle(path)


def test_installed_transformers() -> None:
    """
    今の環境に入っている transformers のバージョンを文字で返し, 無ければ
    None を返すことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 入っているかは環境で違うので, 型だけ
    version = pretrained_steps.installed_transformers()
    assert version is None or isinstance(version, str)


def test_whisper_features(tmp_path: Path, fake_hub: dict) -> None:
    """
    メルスペクトログラムを返すモデル (Whisper など) の input_features を,
    行を選ばない 1 つの入力として学習済みのモデルのノードに通すことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 1 件は (4, 10) の特徴. 名前とリビジョンは前処理と同じ
    fake_hub["extractor"] = FakeExtractor(mask=False, name="input_features")
    dataset = export_sounds(tmp_path, seconds=None)
    spec = {
        "format_version": 1,
        "inputs": {"input_features": {"shape": [2, 4, 10]}},
        "nodes": {"audio": {
            "unit": "test.AudioNet",
            "params": {"model_name": "org/w2v", "revision": PINNED,
                       "in_features": 40},
            "inputs": "input_features",
        }},
        "outputs": {"logits": "audio"},
    }
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    info = make_bundle(path, spec, dataset, weights, pretrained={})
    assert info["format_version"] == 3 and info["inputs"] == {}
    assert not any("同じリビジョンか" in note for note in info["notes"])
    assert describe_bundle(path)["pretrained_warnings"] == []
    assert len(predict(path, tmp_path / "sounds" / "cat")) == 5


def test_recipe_model_rewritten(tmp_path: Path, fake_hub: dict) -> None:
    """
    作った後にレシピの state.model を書き換えると, 読むときに作り直すよう
    案内して止まることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 定義を直しても重みは合わないので, 学習し直す案内
    dataset = export_sounds(tmp_path)
    spec = two_input_spec()
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights, pretrained={})
    file = path / "dataset" / "recipe.yaml"
    recipe = yaml.safe_load(file.read_text("utf-8"))
    recipe["item_steps"][-1]["state"]["model"] = "org/other"
    file.write_text(yaml.safe_dump(recipe), "utf-8")
    with pytest.raises(ValueError, match="org/w2v.*org/other") as error:
        load_bundle(path)
    assert "学習し直して" in str(error.value)
    assert "model_name を" not in str(error.value)


def test_indirect_node_not_compared(tmp_path: Path, fake_hub: dict) -> None:
    """
    モデルの入力との間に別のノードを挟んだ学習済みのモデルのノードは比べない
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 名前が違っても, 入力を直に受け取らないので止めない
    dataset = export_sounds(tmp_path)
    spec = two_input_spec(model="org/other", revision="main")
    spec["nodes"]["pre"] = {"unit": "nn.Identity", "inputs": "input_values"}
    spec["nodes"]["audio"]["inputs"] = "pre"
    weights = save_weights(spec, tmp_path / "w.pt")
    info = make_bundle(
        tmp_path / "bundle", spec, dataset, weights, pretrained={}
    )

    # 設定を写せなかったことは, 公開のモデルを読むライブラリがあれば別に伝える
    assert not any("org/other" in note for note in info["notes"]
                   if "写せませんでした" not in note)


def test_local_directory(
    tmp_path: Path, fake_hub: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元のディレクトリから読んだモデルは, ハッシュに固定するよう勧めずに,
    同じファイルか確かめられないことを警告することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # ディレクトリの revision は書いたまま (ML-EDA の決まり)
    saved = tmp_path / "saved"
    saved.mkdir()
    monkeypatch.setattr(
        textunits, "pinned_revision",
        lambda model, revision, filename="": revision
    )
    dataset = export_sounds(tmp_path, model=str(saved))
    spec = two_input_spec(model=str(saved), revision="main")
    weights = save_weights(spec, tmp_path / "w.pt")
    with pytest.warns(UserWarning, match="手元のディレクトリ"):
        info = make_bundle(
            tmp_path / "bundle", spec, dataset, weights, pretrained={}
        )
    text = "".join(info["notes"])
    assert "同じファイルかは確かめられません" in text
    assert "手元のディレクトリ" in text
    assert "コミットのハッシュに固定" not in text
    assert "既定のブランチ" not in text


def test_record_and_spec_disagree(tmp_path: Path, fake_hub: dict) -> None:
    """
    記録と定義の revision が食い違えば定義の値で比べて警告し, 記録の値で
    止めるときは何と何が違ったかを示すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: dict
        偽の feature extractor

    Returns
    ----------
    None
    """
    # 前処理と同じハッシュで作る. 写せない重みなので定義は OTHER に固定
    dataset = export_sounds(tmp_path)
    spec = two_input_spec(revision=PINNED)
    weights = save_weights(spec, tmp_path / "w.pt")
    info = {
        "unit": "test.AudioNet", "model": "org/w2v", "hub_id": "org/w2v",
        "revision": PINNED, "pinned_revision": OTHER, "license": "other",
        "status": "unknown", "redistributable": False,
    }
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights, pretrained={"audio": info})
    assert load_bundle(path).cache["pretrained_warnings"] == []
    spec_file = path / "model_spec.yaml"
    original = spec_file.read_text("utf-8")

    # 定義だけを別のハッシュに書き換えると, 定義の値で比べて止まる
    written = yaml.safe_load(original)
    written["nodes"]["audio"]["params"]["revision"] = "e" * 40
    spec_file.write_text(yaml.safe_dump(written), "utf-8")
    with pytest.raises(ValueError, match="学習し直して"):
        load_bundle(path)

    # ブランチの名前に書き換えると, 記録との食い違いと, リビジョンを
    # 確かめられないことの 2 つを警告する
    written["nodes"]["audio"]["params"]["revision"] = "main"
    spec_file.write_text(yaml.safe_dump(written), "utf-8")
    with pytest.warns(UserWarning, match="食い違っています"):
        found = load_bundle(path).cache["pretrained_warnings"]
    assert len(found) == 2 and OTHER in found[0]
    assert "(main)" in found[1]

    # 記録の値で止めるときは, 作ったときの定義の値だと分かる文
    spec_file.write_text(original, "utf-8")
    file = path / "dataset" / "recipe.yaml"
    recipe = yaml.safe_load(file.read_text("utf-8"))
    recipe["item_steps"][-1]["state"]["revision"] = "e" * 40
    file.write_text(yaml.safe_dump(recipe), "utf-8")
    with pytest.raises(
        ValueError, match=f"作ったときの定義では.*revision は {PINNED}"
    ):
        load_bundle(path)
