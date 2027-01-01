"""
学習済みのモデルの画像の前処理器 (pretrained_image_processor) で書き出した
画像と説明文のデータセットから, 説明文を生成する推論パッケージのテスト

小さな ViT と, GPT-2 か BERT の形の文を出す側を組んだ VisionEncoderDecoder
を手元に保存して使う (ネットワークを使わない)
"""
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import save_weights
from ml_eda import export_dataset, imageprep, load_data, model_inputs
from ml_eda import targetprep, textunits

from ml_inference import load_bundle, make_bundle, predict
from ml_inference.bundle import Bundle, source_notes
from ml_inference.predict import decode

# 画像の一辺の画素の数 (前処理器がそろえる大きさ)
SIZE = 32

# 正解の並びの長さと, 生成する番号の数
LENGTH = 32
STEPS = 6

# 説明文 (画像の番号ごと)
CAPTIONS = ["あかい まる", "あおい まる", "きいろい まる", "あかい しかく",
            "あおい しかく", "きいろい しかく", "あかい さんかく",
            "あおい さんかく"]


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> Any:
    """
    Hugging Face に取りに行かない設定で, 読み込みのキャッシュを空にする
    関数 (transformers か Pillow が無ければ飛ばす)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    transformers: Any
        transformers のモジュール
    """
    # 手元のディレクトリだけの読み込み
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("PIL")
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    monkeypatch.setattr(targetprep, "PREFIXED_CACHE", {})
    monkeypatch.setattr(targetprep, "CONFIG_CACHE", {})
    monkeypatch.setattr(imageprep, "PROCESSOR_CACHE", {})

    return transformers


def write_images(root: Path, count: int, table: bool = True) -> None:
    """
    色と大きさの違う画像と, 画像ごとの説明文の metadata.csv を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    count: int
        画像の数
    table: bool = True
        metadata.csv も書くか (推論に渡す画像では書かない)

    Returns
    ----------
    None
    """
    # ばらつかせた大きさ (前処理器がそろえる) と, 1 枚だけ灰色の画像
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    lines = ["file_name,caption"]
    for index in range(count):
        color = (index * 30 % 256, 100, 200 - index * 20)
        image = Image.new("RGB", (20 + index, 24), color)
        if index == 1:
            image = image.convert("L")
        image.save(root / f"{index:02d}.png")
        lines.append(f"{index:02d}.png,{CAPTIONS[index % len(CAPTIONS)]}")
    if table:
        (root / "metadata.csv").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")


def save_model(transformers: Any, place: Path, decoder: Any,
               **values: Any) -> None:
    """
    小さな ViT の前処理器と, ViT と文を出す側を組んだモデルを保存する関数

    Parameters
    ----------
    transformers: Any
        transformers のモジュール
    place: Path
        保存するディレクトリ
    decoder: Any
        文を出す側の設定 (GPT2Config か BertConfig)
    **values: Any
        組んだ設定に書く値 (decoder_start_token_id など)

    Returns
    ----------
    None
    """
    # 平均と標準偏差は 0.5 (学習済みのモデルが学んだ値の代わり)
    transformers.ViTImageProcessor(
        size={"height": SIZE, "width": SIZE}, do_resize=True,
        do_normalize=True, image_mean=[0.5] * 3, image_std=[0.5] * 3
    ).save_pretrained(place)
    encoder = transformers.ViTConfig(
        hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, image_size=SIZE, patch_size=8
    )
    config = transformers.VisionEncoderDecoderConfig \
        .from_encoder_decoder_configs(encoder, decoder)
    for name, value in values.items():
        setattr(config, name, value)
    torch.manual_seed(0)
    transformers.VisionEncoderDecoderModel(config=config).save_pretrained(
        place
    )


def save_vit_gpt2(transformers: Any, place: Path) -> None:
    """
    ViT と GPT-2 の形のモデルを保存する関数 (GPT-2 の tokenizer は終わりの
    番号を付けず, 始まりと終わりの番号はどちらも <|endoftext|> (0))

    Parameters
    ----------
    transformers: Any
        transformers のモジュール
    place: Path
        保存するディレクトリ

    Returns
    ----------
    None
    """
    # バイトごとの語彙
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    vocab = {"<|endoftext|>": 0}
    for char in bytes_to_unicode().values():
        vocab.setdefault(char, len(vocab))
    core = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    core.decoder = decoders.ByteLevel()
    tokenizer = transformers.GPT2TokenizerFast(
        tokenizer_object=core, bos_token="<|endoftext|>",
        eos_token="<|endoftext|>", unk_token="<|endoftext|>",
        pad_token="<|endoftext|>"
    )
    tokenizer.save_pretrained(place)
    decoder = transformers.GPT2Config(
        vocab_size=len(tokenizer), n_embd=16, n_layer=1, n_head=2,
        n_positions=64, bos_token_id=0, eos_token_id=0,
        add_cross_attention=True, is_decoder=True
    )
    save_model(transformers, place, decoder, decoder_start_token_id=0,
               pad_token_id=0, eos_token_id=0)


def save_vit_bert(transformers: Any, place: Path) -> None:
    """
    ViT と BERT の形のモデルを保存する関数 (BERT の tokenizer は [CLS]
    (2) で始まり [SEP] (3) で終わり, eos_token_id を持たない)

    Parameters
    ----------
    transformers: Any
        transformers のモジュール
    place: Path
        保存するディレクトリ

    Returns
    ----------
    None
    """
    # 先頭の 5 つは特別な番号, 後は文字ごとの番号
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from tokenizers import processors

    index = {word: k for k, word in enumerate(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    )}
    for letter in sorted(set("".join(CAPTIONS)) | {"▁"}):
        index.setdefault(letter, len(index))
    core = Tokenizer(models.WordLevel(vocab=index, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Metaspace(), pre_tokenizers.Split("", "isolated")]
    )
    core.decoder = decoders.Metaspace()
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]"
    )
    tokenizer.save_pretrained(place)
    decoder = transformers.BertConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=64, is_decoder=True,
        add_cross_attention=True, pad_token_id=0, eos_token_id=3
    )
    save_model(transformers, place, decoder, decoder_start_token_id=2,
               pad_token_id=0)


def caption_spec(saved: Path) -> dict:
    """
    画像と文を出す側の番号の並びを受け, 次の番号の logits を出すモデルの
    定義を返す関数

    Parameters
    ----------
    saved: Path
        学習済みのモデルのディレクトリ

    Returns
    ----------
    spec: dict
        モデルの定義 (ML-ModelControl の形)
    """
    # 学習済みの画像から文へのモデルの logits をそのまま出力に
    spec = {
        "format_version": 1,
        "inputs": {
            "pixel_values": {"shape": [2, 3, SIZE, SIZE],
                             "dtype": "float32"},
            "decoder_input_ids": {"shape": [2, 4], "dtype": "int64"},
        },
        "nodes": {"i2t": {
            "unit": "hf.AutoModelForImageTextToText",
            "params": {"model_name": str(saved)},
            "inputs": {"pixel_values": "pixel_values",
                       "decoder_input_ids": "decoder_input_ids"},
        }},
        "outputs": {"logits": "i2t:logits"},
    }

    return spec


def greedy_rows(model: Any, pixels: torch.Tensor, prefix: list[int],
                eos: int) -> list[list[int]]:
    """
    始まりの番号から, 最も確率の高い番号を 1 つずつ手で足した並びを返す
    関数 (全ての件が終わりの番号を出したら止め, 出した件はその後を終わりの
    番号で埋める)

    Parameters
    ----------
    model: Any
        画像と番号の並びから logits を出すモデル
    pixels: torch.Tensor
        (件数, チャンネル, 高さ, 幅) の pixel_values
    prefix: list[int]
        始まりの番号
    eos: int
        終わりの番号

    Returns
    ----------
    rows: list[list[int]]
        件ごとの番号の並び (始まりの番号を含む)
    """
    # 手順 greedy と同じ止め方
    ids = torch.tensor([prefix] * len(pixels), dtype=torch.long)
    done = torch.zeros(len(pixels), dtype=torch.bool)
    with torch.no_grad():
        for _ in range(STEPS):
            step = model(pixels, ids)[:, -1].argmax(dim=1)
            step = torch.where(done, torch.full_like(step, eos), step)
            done = done | (step == eos)
            ids = torch.cat([ids, step[:, None]], dim=1)
            if bool(done.all()):
                break
    rows = [[int(v) for v in row] for row in ids]

    return rows


def expected_texts(tokenizer: Any, rows: list[list[int]], prefix: list[int],
                   eos: int) -> list[str]:
    """
    番号の並びから始まりの番号を除き, 最初の終わりの番号で切って文に戻す
    関数

    Parameters
    ----------
    tokenizer: Any
        正解の文の tokenizer
    rows: list[list[int]]
        件ごとの番号の並び
    prefix: list[int]
        始まりの番号
    eos: int
        終わりの番号

    Returns
    ----------
    texts: list[str]
        件ごとの文
    """
    # 特別な番号を除いた文
    texts = []
    for row in rows:
        body = row[len(prefix):]
        body = body[:body.index(eos)] if eos in body else body
        texts.append(tokenizer.decode(body, skip_special_tokens=True).strip())

    return texts


@pytest.mark.parametrize(
    "shape, prefix, eos, start, end",
    [("gpt2", [0], 0, 0, 0), ("bert", [2], 3, None, None)]
)
def test_image_caption_bundle(
    tmp_path: Path, offline: Any, monkeypatch: pytest.MonkeyPatch,
    shape: str, prefix: list[int], eos: int, start: Any, end: Any
) -> None:
    """
    学習済みのモデルの画像の前処理器で書き出した画像と説明文のデータセット
    から, 推論パッケージが画像の言い方の注意書きを付け, 新しい画像を同じ
    前処理器で pixel_values にして, 始まりの番号から文を生成し, 正解の文の
    tokenizer で文に戻すことを確かめる関数

    GPT-2 の形は始まりと終わりの番号が同じで, ML-EDA が正解の並びの頭と
    後ろに足す (start と end). BERT の形は tokenizer が [CLS] と [SEP] を
    付け, 終わりの番号は [SEP] になる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    offline: Any
        transformers のモジュール (ネットワークを使わない設定)
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え (モデルに渡す値を見る)
    shape: str
        文を出す側の形 (gpt2 か bert)
    prefix: list[int]
        ML-EDA が決める正解の並びの先頭の番号
    eos: int
        ML-EDA が決める終わりの番号
    start: Any
        ML-EDA が並びの頭に足す始まりの番号
    end: Any
        ML-EDA が並びの後ろに足す終わりの番号

    Returns
    ----------
    None
    """
    # 画像は前処理器で, 説明文は同じモデルの tokenizer で番号に
    transformers = offline
    saved = tmp_path / f"tiny-vit-{shape}"
    {"gpt2": save_vit_gpt2, "bert": save_vit_bert}[shape](
        transformers, saved
    )
    images = tmp_path / "images"
    write_images(images, 8)
    recipe = {
        "target": "caption",
        "item_steps": [
            {"op": "pretrained_image_processor", "model": str(saved)}
        ],
        "target_steps": [{"op": "pretrained_tokenizer", "model": str(saved),
                          "length": LENGTH}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(images), recipe, dataset)
    written = yaml.safe_load((dataset / "recipe.yaml").read_text("utf-8"))
    state = written["target_steps"][-1]["state"]
    assert (state["prefix"], state["eos"]) == (prefix, eos)
    assert (state["start"], state["end"]) == (start, end)
    found = model_inputs(dataset)["inputs"]
    assert [item["name"] for item in found] == ["pixel_values"]
    assert found[0]["image_processor"]["model"] == str(saved)

    # 学習のスクリプトと同じく, 始まりの番号は state.prefix, 終わりの番号は
    # state.eos
    spec = caption_spec(saved)
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(
        path, spec, dataset, weights, form="text", role="predict",
        inputs={"pixel_values": {"source": "items"},
                "decoder_input_ids": {"source": "state",
                                      "prepend": list(state["prefix"])}},
        pretrained={},
        procedure={"name": "greedy", "steps": STEPS, "seed": 0,
                   "options": {"eos": state["eos"]}}
    )
    bundle = load_bundle(path)
    assert bundle.kind == "image" and bundle.state_start == "prepend"

    # 推論に要るものの注意書きは画像の言い方 (音声と取り違えない)
    notes = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))[
        "notes"
    ]
    told = [note for note in notes if "image processor" in note]
    assert len(told) == 1 and told[0].startswith("画像は学習済みのモデルの")
    assert str(saved) in told[0] and "transformers" in told[0]
    assert not any("音声" in note or "feature extractor" in note
                   for note in notes)

    # 新しい画像をモデルに渡す pixel_values は, 前処理器を直に呼んだ値と
    # 同じ (灰色の画像も RGB にしてから前処理器へ)
    from PIL import Image

    fresh = tmp_path / "fresh"
    write_images(fresh, 3, table=False)
    seen: list = []
    built = Bundle.model

    def spied(self: Bundle) -> Any:
        model = built(self)
        model.register_forward_pre_hook(
            lambda module, args: seen.append(args[0].detach().clone())
        )
        return model

    monkeypatch.setattr(Bundle, "model", spied)
    frame = predict(path, str(fresh)).set_index("path").sort_index()
    processor = transformers.AutoImageProcessor.from_pretrained(saved)
    pixels = torch.from_numpy(np.stack([
        processor(images=Image.open(file).convert("RGB"),
                  return_tensors="np")["pixel_values"][0]
        for file in sorted(fresh.glob("*.png"))
    ]).astype(np.float32))
    assert seen and torch.allclose(seen[0], pixels, atol=1e-6)
    assert not torch.allclose(pixels[0], pixels[1])

    # 生成した並びは, 手で始まりの番号から 1 つずつ足した並びと同じで,
    # 文は始まりの番号を除いて終わりの番号で切ったもの
    model = built(bundle)
    rows = greedy_rows(model, pixels, prefix, eos)
    tokenizer = transformers.AutoTokenizer.from_pretrained(saved)
    assert frame["tokens"].tolist() == [
        " ".join(str(v) for v in row) for row in rows
    ]
    assert frame["prediction"].tolist() == expected_texts(
        tokenizer, rows, prefix, eos
    )

    # 途中で出る番号を手順の終わりの番号にした推論パッケージでの, 止め方と
    # 文の切り方 (乱数の重みのモデルは終わりの番号をなかなか出さないため)
    stop = rows[0][len(prefix) + 1]
    assert stop not in rows[0][:len(prefix) + 1]
    early = tmp_path / "early"
    make_bundle(
        early, spec, dataset, weights, form="text", role="predict",
        inputs={"pixel_values": {"source": "items"},
                "decoder_input_ids": {"source": "state",
                                      "prepend": list(state["prefix"])}},
        pretrained={},
        procedure={"name": "greedy", "steps": STEPS, "seed": 0,
                   "options": {"eos": stop}}
    )
    frame = predict(early, str(fresh)).set_index("path").sort_index()
    rows = greedy_rows(model, pixels, prefix, stop)
    assert len(rows[0]) < len(prefix) + STEPS
    assert frame["tokens"].tolist() == [
        " ".join(str(v) for v in row) for row in rows
    ]
    assert frame["prediction"].tolist() == expected_texts(
        tokenizer, rows, prefix, stop
    )

    # 文に戻すときの切り方は, 先頭の始まりの番号を除いた後の最初の終わりの
    # 番号 (GPT-2 の形で始まりと終わりの番号が同じでも空の文にはならない.
    # BERT の形では [SEP])
    words = tokenizer(CAPTIONS[0], add_special_tokens=False)["input_ids"]
    other = tokenizer(CAPTIONS[2], add_special_tokens=False)["input_ids"]
    made = np.array([[*prefix, *words, eos, *other]])
    assert decode(bundle, made)["prediction"] == [
        tokenizer.decode(words, skip_special_tokens=True).strip()
    ]
    assert CAPTIONS[0].replace(" ", "") in decode(bundle, made)[
        "prediction"
    ][0].replace(" ", "")


def test_image_caption_eos_from_state(tmp_path: Path, offline: Any) -> None:
    """
    手順に終わりの番号が無い推論パッケージでも, 正解の文の手順の state.eos
    ([SEP]) で文を切ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    offline: Any
        transformers のモジュール (ネットワークを使わない設定)

    Returns
    ----------
    None
    """
    # BERT の形で, 手順の設定に eos の無い推論パッケージ
    transformers = offline
    saved = tmp_path / "tiny-vit-bert"
    save_vit_bert(transformers, saved)
    images = tmp_path / "images"
    write_images(images, 8)
    recipe = {
        "target": "caption",
        "item_steps": [
            {"op": "pretrained_image_processor", "model": str(saved)}
        ],
        "target_steps": [{"op": "pretrained_tokenizer", "model": str(saved),
                          "length": LENGTH}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(images), recipe, dataset)
    spec = caption_spec(saved)
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    make_bundle(
        path, spec, dataset, weights, form="text", role="predict",
        inputs={"pixel_values": {"source": "items"},
                "decoder_input_ids": {"source": "state", "prepend": [2]}},
        pretrained={}, procedure={"name": "greedy", "steps": STEPS, "seed": 0}
    )
    bundle = load_bundle(path)

    # [CLS] を除き, [SEP] から後ろを切った文
    tokenizer = transformers.AutoTokenizer.from_pretrained(saved)
    words = tokenizer(CAPTIONS[3], add_special_tokens=False)["input_ids"]
    tail = tokenizer(CAPTIONS[4], add_special_tokens=False)["input_ids"]
    made = np.array([[2, *words, 3, *tail]])
    columns = decode(bundle, made)
    assert columns["prediction"] == [
        tokenizer.decode(words, skip_special_tokens=True).strip()
    ]
    assert columns["tokens"] == [" ".join(str(v) for v in made[0])]
    assert pd.Series(columns["prediction"]).str.len().gt(0).all()


def test_image_processor_note_from_hub() -> None:
    """
    Hugging Face の名前と revision で読む image processor の注意書きが,
    画像の言い方で名前と revision を書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 音声の feature extractor の入力と並べても, それぞれの言い方
    notes = source_notes([
        {"name": "pixel_values",
         "image_processor": {"model": "org/vit", "revision": "a" * 40}},
        {"name": "input_values",
         "feature_extractor": {"model": "org/w2v", "revision": None}},
    ])
    assert notes == [
        "画像は学習済みのモデルの image processor (org/vit、revision "
        f"{'a' * 40}) でモデルに渡す画素の値にします。推論には transformers"
        " と、この image processor のファイル (手元のキャッシュかネットワーク)"
        " が要ります。",
        "音声は学習済みのモデルの feature extractor (org/w2v、revision 既定の"
        "ブランチ) で特徴を取り出します。推論には transformers と、この "
        "feature extractor のファイル (手元のキャッシュかネットワーク) が"
        "要ります。",
    ]
