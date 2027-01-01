from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import save_weights
from ml_eda import export_dataset, load_data, load_dataset
from ml_eda import textunits

from ml_inference import describe_bundle, load_bundle, make_bundle, predict
from ml_inference import bundle as bundle_module
from ml_inference import pretrained_steps

# 学習に使う文と分類のラベル
TEXTS = ["this is good", "this is bad", "good good", "bad is bad"] * 4
LABELS = ["pos", "neg", "pos", "neg"] * 4

# 偽の tokenizer の語の番号 (0 はパディング, 1 は語彙に無い語)
VOCAB = {"[PAD]": 0, "[UNK]": 1, "this": 2, "is": 3, "good": 4, "bad": 5}


class FakeTokenizer:
    def __init__(self):
        # パディングトークンと長さの上限を保存
        self.pad_token = "[PAD]"
        self.model_max_length = 512

    def __call__(
        self, text: str, padding: str, truncation: bool, max_length: int
    ) -> dict:
        """
        文を語の番号と attention_mask にする関数 (transformers の呼び方を
        まねる)

        Parameters
        ----------
        text: str
            文
        padding: str
            max_length だけを受ける
        truncation: bool
            True だけを受ける
        max_length: int
            トークン列の長さ

        Returns
        ----------
        encoded: dict
            input_ids と attention_mask
        """
        # 空白で区切り, 長さで切ってからパディングで埋める
        assert padding == "max_length" and truncation
        ids = [VOCAB.get(word, 1) for word in text.split()][:max_length]
        encoded = {
            "input_ids": ids + [0] * (max_length - len(ids)),
            "attention_mask": [1] * len(ids) + [0] * (max_length - len(ids)),
        }

        return encoded


@pytest.fixture
def fake_hub(monkeypatch: pytest.MonkeyPatch) -> list:
    """
    transformers の代わりに偽の tokenizer を読み込ませる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    calls: list
        tokenizer の読み込みに渡した (モデル, revision) の並び
    """
    # 偽の tokenizer を返す読み込み (transformers のモジュールは差し替え
    # ない. モデルの部品の一覧が transformers の有無を調べるため).
    # revision はハッシュに固定できたことにし, 推論パッケージを読む側にも
    # transformers が入っていることにする
    calls: list = []

    def pretrained_tokenizer(model: str, revision: Any) -> FakeTokenizer:
        calls.append((model, revision))
        return FakeTokenizer()

    monkeypatch.setattr(
        textunits, "pretrained_tokenizer", pretrained_tokenizer
    )
    monkeypatch.setattr(textunits, "has_pretrained", lambda: True)
    monkeypatch.setattr(
        textunits, "pinned_revision", lambda model, revision: "a" * 40
    )
    monkeypatch.setattr(
        pretrained_steps, "installed_transformers", lambda: "9.9.9"
    )

    return calls


def export_texts(tmp_path: Path, model: str, length: int) -> Path:
    """
    文を学習済みのモデルの tokenizer で番号にしたデータセットを書き出す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    model: str
        tokenizer のモデルの名前かディレクトリ
    length: int
        トークン列の長さ

    Returns
    ----------
    dataset: Path
        書き出したデータセットのディレクトリ
    """
    # 文の列とラベルの表から, 分類のデータセット
    source = tmp_path / "requests.csv"
    pd.DataFrame({"text": TEXTS, "label": LABELS}).to_csv(
        source, index=False
    )
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [],
        "item_steps": [
            {"op": "pretrained_tokenizer", "model": model, "length": length}
        ],
        "split": {"method": "random", "valid": 0.25, "test": 0.0, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(source, text_column="text"), recipe, dataset)

    return dataset


def two_input_spec(length: int, words: int) -> dict:
    """
    input_ids と attention_mask の 2 つを受ける小さな分類のモデルの定義を
    返す関数

    Parameters
    ----------
    length: int
        トークン列の長さ
    words: int
        語彙の大きさ

    Returns
    ----------
    spec: dict
        モデルの定義 (ML-ModelControl の形)
    """
    # 番号と attention_mask をそれぞれ埋め込みの平均にして足し, 全結合
    bag = {"unit": "nn.EmbeddingBag", "params": {"mode": "mean"}}
    spec = {
        "format_version": 1,
        "inputs": {
            "input_ids": {"shape": [2, length], "dtype": "int64"},
            "attention_mask": {"shape": [2, length], "dtype": "int64"},
        },
        "nodes": {
            "ids": {**bag, "params": {
                **bag["params"], "num_embeddings": words, "embedding_dim": 4
            }, "inputs": {"input": "input_ids"}},
            "mask": {**bag, "params": {
                **bag["params"], "num_embeddings": 2, "embedding_dim": 4
            }, "inputs": {"input": "attention_mask"}},
            "sum": {"unit": "op.Add", "inputs": {"xs": ["ids", "mask"]}},
            "head": {
                "unit": "nn.Linear",
                "params": {"in_features": 4, "out_features": 2},
                "inputs": "sum",
            },
        },
        "outputs": {"logits": "head"},
    }

    return spec


def check_same_ids(tmp_path: Path, dataset: Path, words: int) -> Path:
    """
    推論パッケージを作り, 前処理で書き出した番号と推論で作る番号が同じで,
    予測が手で 2 つの入力に分けて通した確率と一致することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    dataset: Path
        書き出したデータセット
    words: int
        語彙の大きさ

    Returns
    ----------
    path: Path
        作った推論パッケージのディレクトリ
    """
    # 入力のつなぎ方を書かずに作る (行と tokenizer は ML-EDA から)
    written = load_dataset(dataset)
    x, _ = written.arrays("train")
    length = int(x.shape[-1])
    spec = two_input_spec(length, words)
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights)

    # 推論パッケージのレシピで, 学習用の分割の文を番号にすると, 前処理で
    # 書き出した番号と同じ
    bundle = load_bundle(path)
    texts = written.frames["train"]["text"].tolist()
    again = np.stack([bundle.dataset.transform_item(t) for t in texts])
    assert again.dtype == np.int64
    assert np.array_equal(again, np.asarray(x))

    # 予測は, 0 行目を input_ids, 1 行目を attention_mask にして通した確率
    frame = pd.DataFrame({"text": ["this is good", "unknown words here"]})
    result = predict(path, frame)
    items = np.stack([bundle.dataset.transform_item(t) for t in frame["text"]])
    with torch.no_grad():
        expected = bundle.model()(
            torch.from_numpy(items[:, 0]), torch.from_numpy(items[:, 1])
        ).softmax(dim=1)
    got = result[[f"p:{c}" for c in bundle.classes]].to_numpy()
    assert np.allclose(got, expected.numpy(), atol=1e-6)

    return path


def test_tokenizer_bundle(
    tmp_path: Path, fake_hub: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習済みのモデルの tokenizer で番号にした文の推論パッケージが, 同じ
    tokenizer で番号にして 2 つの入力に分けて推論し, tokenizer の名前と
    revision を残すことを確認する関数 (ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 前処理から推論まで同じ番号
    dataset = export_texts(tmp_path, "org/bert", 6)
    path = check_same_ids(tmp_path, dataset, len(VOCAB))

    # inference.yaml に行と, input_ids には tokenizer の名前と revision
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    tokenizer = {"model": "org/bert", "revision": "a" * 40}
    assert info["inputs"] == {
        "input_ids": {"row": 0, "tokenizer": tokenizer},
        "attention_mask": {"row": 1},
    }
    assert any("org/bert" in note for note in info["notes"])
    inputs = describe_bundle(path)["model"]["inputs"]
    assert inputs["input_ids"]["tokenizer"] == tokenizer
    assert inputs["attention_mask"]["row"] == 1

    # 推論でも固定した revision で読む
    assert fake_hub[-1] == ("org/bert", "a" * 40)

    # 行を選ぶ入力はバージョン 19. 18 までしか知らない読む側は止める
    assert info["format_version"] == 19
    monkeypatch.setattr(bundle_module, "BUNDLE_FORMAT_VERSION", 18)
    with pytest.raises(ValueError, match="format_version 19"):
        load_bundle(path)


def test_tokenizer_beside_photo(tmp_path: Path, fake_hub: list) -> None:
    """
    写真に学習済みのモデルの tokenizer の文を足した推論パッケージが, 足した文の
    行を input_ids と attention_mask に分けて渡し, 手で通した確率と一致する
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 写真のフォルダと, 文と分類の表
    image = pytest.importorskip("PIL.Image")
    folder = tmp_path / "photos"
    folder.mkdir()
    names = [f"{index:02d}.png" for index in range(len(TEXTS))]
    rng = np.random.default_rng(0)
    for name in names:
        pixels = rng.integers(0, 255, size=(4, 4, 3), dtype=np.uint8)
        image.fromarray(pixels).save(folder / name)
    pd.DataFrame({
        "file_name": names, "comment": TEXTS, "mood": LABELS
    }).to_csv(folder / "metadata.csv", index=False)
    recipe = {
        "target": "mood", "task": "classification", "steps": [],
        "item_steps": [{"op": "normalize"}],
        "split": {"method": "random", "valid": 0.25, "test": 0.0, "seed": 0},
        "materials": [{
            "name": "text", "kind": "text", "column": "comment",
            "item_steps": [{"op": "pretrained_tokenizer",
                            "model": "org/bert", "length": 6}],
        }],
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(folder, loader="image_folder"), recipe, dataset)

    # 文の 2 つの入力に写真をつなぐ定義
    spec = two_input_spec(6, len(VOCAB))
    spec["inputs"]["x"] = {"shape": [2, 3, 4, 4]}
    spec["nodes"] |= {
        "flat": {"unit": "nn.Flatten", "inputs": "x"},
        "join": {"unit": "op.Concat", "params": {"dim": 1},
                 "inputs": {"xs": ["sum", "flat"]}},
        "head": {"unit": "nn.Linear", "inputs": "join",
                 "params": {"in_features": 52, "out_features": 2}},
    }
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, save_weights(spec, tmp_path / "w.pt"))
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    used = {"model": "org/bert", "revision": "a" * 40}
    assert info["inputs"] == {
        "input_ids": {"source": "items", "material": "text", "row": 0,
                      "tokenizer": used},
        "attention_mask": {"source": "items", "material": "text", "row": 1},
        "x": {"source": "items"},
    }
    assert any("org/bert" in note for note in info["notes"])

    # 分割ごとの確率 (予測の表とは件の順が違うので, 並べ替えて比べる)
    bundle = load_bundle(path)
    result = predict(bundle, folder)
    written = load_dataset(dataset)
    place = bundle.classes.index("pos")
    for split in ("train", "valid"):
        x, text = written.tensors(split)[0]
        with torch.no_grad():
            output = bundle.model()(
                input_ids=text[:, 0], attention_mask=text[:, 1], x=x
            )
        inside = np.sort(output.softmax(dim=1)[:, place].numpy())
        outside = np.sort(result.loc[result["learned"] == split, "p:pos"])
        assert len(inside) and np.allclose(inside, outside, atol=1e-6)


def test_tokenizer_bundle_needs_input_names(
    tmp_path: Path, fake_hub: list
) -> None:
    """
    tokenizer で番号にした文で, モデルの入力の名前が input_ids と
    attention_mask でなく行も書いていない場合は作らないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 入力の名前を tokens にした定義
    dataset = export_texts(tmp_path, "org/bert", 6)
    spec = two_input_spec(6, len(VOCAB))
    spec["inputs"]["tokens"] = spec["inputs"].pop("input_ids")
    spec["nodes"]["ids"]["inputs"] = {"input": "tokens"}
    weights = save_weights(spec, tmp_path / "w.pt")
    with pytest.raises(ValueError, match="input_ids、attention_mask"):
        make_bundle(tmp_path / "bundle", spec, dataset, weights)

    # 行を書けば作れる
    make_bundle(
        tmp_path / "bundle", spec, dataset, weights,
        inputs={"tokens": {"source": "items", "row": 0}}
    )
    info = yaml.safe_load(
        (tmp_path / "bundle" / "inference.yaml").read_text("utf-8")
    )
    assert info["inputs"]["tokens"] == {"source": "items", "row": 0}


def test_tokenizer_row_checks(tmp_path: Path, fake_hub: list) -> None:
    """
    inference.yaml の row と tokenizer の書き方のエラーを読み込みで止める
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 正しい推論パッケージを作ってから, inference.yaml を書き換える
    dataset = export_texts(tmp_path, "org/bert", 6)
    spec = two_input_spec(6, len(VOCAB))
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(path, spec, dataset, weights)
    file = path / "inference.yaml"
    original = yaml.safe_load(file.read_text("utf-8"))
    cases = [
        ({"row": -1}, "row は 0 以上の整数"),
        ({"row": True}, "row は 0 以上の整数"),
        ({"row": 0, "source": "features"}, "source が items の入力だけ"),
        ({"row": 0, "tokenizer": "org/bert"}, "tokenizer は model"),
    ]
    for item, message in cases:
        info = {**original, "inputs": {**original["inputs"], "x": item}}
        file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(path)

    # 行を選ぶ入力とバージョン 19 は必ずセットにする
    for version, inputs, message in (
        (19, {}, "行 \\(row\\) を選ぶ入力が必要"),
        (3, original["inputs"], "バージョン 19、20、21、22 のどれかにしてください"),
    ):
        info = {**original, "format_version": version, "inputs": inputs}
        file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(path)


def test_tokenizer_bundle_real(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元に保存した本物の tokenizer で, 前処理から推論まで同じ番号になる
    ことを確認する関数 (transformers が無ければ飛ばす. ネットワークを
    使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # Hugging Face に取りに行かない設定で, 語彙だけの tokenizer を
    # 作って保存 (読み込みは保存したディレクトリから)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    core = Tokenizer(models.WordLevel(dict(VOCAB), unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    saved = tmp_path / "saved"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]"
    ).save_pretrained(saved)
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})

    # 前処理から推論まで同じ番号. 保存したディレクトリは書いた値のまま
    dataset = export_texts(tmp_path, str(saved), 8)
    path = check_same_ids(tmp_path, dataset, len(VOCAB))
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    assert info["inputs"]["input_ids"]["tokenizer"] == {
        "model": str(saved), "revision": None,
    }


def hf_spec(model: str, revision: str) -> dict:
    """
    input_ids と attention_mask を学習済みのモデルのノード (hf.*) で受ける
    分類のモデルの定義を返す関数

    Parameters
    ----------
    model: str
        ノードの model_name
    revision: str
        ノードの revision

    Returns
    ----------
    spec: dict
        モデルの定義 (ML-ModelControl の形)
    """
    # 学習済みのモデルの分類の頭の logits をそのまま出す
    spec = {
        "format_version": 1,
        "inputs": {
            "input_ids": {"shape": [2, 6], "dtype": "int64"},
            "attention_mask": {"shape": [2, 6], "dtype": "int64"},
        },
        "nodes": {"bert": {
            "unit": "hf.AutoModelForSequenceClassification",
            "params": {"model_name": model, "revision": revision,
                       "num_labels": 2},
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask"},
        }},
        "outputs": {"logits": "bert:logits"},
    }

    return spec


def test_tokenizer_compared_with_hf_node(
    tmp_path: Path, fake_hub: list
) -> None:
    """
    文の推論パッケージで, 入力を受ける学習済みのモデルのノード (hf.*) の名前と
    リビジョンを tokenizer と比べることを確認する関数 (ネットワークを
    使わない. 名前の違いはモデルを組み立てる前に止まる)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    fake_hub: list
        偽の読み込みの呼び出しの記録

    Returns
    ----------
    None
    """
    # 名前が違えば, 重みを読む前に止まる
    dataset = export_texts(tmp_path, "org/bert", 6)
    weights = tmp_path / "w.pt"
    torch.save({}, weights)
    with pytest.raises(ValueError, match="org/other.*org/bert"):
        make_bundle(tmp_path / "bundle", hf_spec("org/other", "main"),
                    dataset, weights, pretrained={})

    # 同じ名前とハッシュなら警告なし, ブランチの名前なら警告
    recipe = yaml.safe_load((dataset / "recipe.yaml").read_text("utf-8"))
    assert pretrained_steps.compare_sources(
        hf_spec("org/bert", "a" * 40), recipe
    ) == []
    found = pretrained_steps.compare_sources(
        hf_spec("org/bert", "main"), recipe
    )
    assert len(found) == 1 and "(main)" in found[0]
    with pytest.raises(ValueError, match="revision を " + "a" * 40):
        pretrained_steps.compare_sources(hf_spec("org/bert", "b" * 40), recipe)
