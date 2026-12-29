"""
調整した言語モデルに, 渡した文の続きを書かせる推論パッケージのテスト. ネットワー
クは使わず, 重みが乱数の小さな言語モデルを保存場所に置く
"""
import json
import shutil
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock, call

import pandas as pd
import pytest
import torch
import yaml
from conftest import linear_spec, save_weights
from ml_eda import load_data, load_dataset
from ml_modelcontrol import build_model
from torch import nn

from ml_inference import (
    add_language_bundle, describe_bundle, infer, load_bundle,
    make_language_bundle, measure_bundle, predict, read_formula_bundles,
    read_result, write_result
)
from ml_inference.bundle import make_bundle
from ml_inference.language import (
    CUT, NO_JOINED_TALKS, LoraLayer, check_notes, compared_texts, free_memory,
    joined_text, number_text
)

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

# 公開のモデルの名前とコミットの例
NAME, COMMIT = "lab/words", "0123456789abcdef0123456789abcdef01234567"

# 語彙 (番号は並びの順)
WORDS = ("<s>", "</s>", "<unk>", "<user>", "<system>", "<assistant>", "a",
         "bag", "can", "chair", "good", "i", "is", "it", "lamp", "morning",
         "return", "the", "today", "you")

# 対話の書き方. system の発言は 1 つだけで, 先頭のほかでは受け付けない
TALK = (
    "{% for m in messages %}{% if m.role == 'system' and not loop.first %}"
    "{{ raise_exception('system') }}{% endif %}<{{ m.role }}> {{ m.content }}"
    " {% endfor %}{% if add_generation_prompt %}<assistant> {% endif %}"
)

# 文の列の名前と, 渡す文の例, 書かせる長さ
COLUMN, TEXTS, LENGTH = "question", ["can i return the bag", "is it good"], 6

# つないで 1 つの文にする 2 つの列の名前
PARTS = ["notes", "question"]


class AddedLayer(nn.Module):
    # LoRA を足すライブラリと同じ属性を持つ層 (テストの環境にライブラリが無いため)
    def __init__(self, base: nn.Linear, rank: int = 2, scale: float = 2.0):
        # 親クラスのコンストラクタを呼び出す
        super(AddedLayer, self).__init__()

        # 元の層, 足す行列, 倍率
        self.base_layer = base
        self.lora_A = nn.ModuleDict({"default": nn.Linear(
            base.in_features, rank, bias=False
        )})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(
            rank, base.out_features, bias=False
        )})
        self.scaling = {"default": scale}

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """
        元の層の値に, 足した行列の値を足す関数

        Parameters
        ----------
        values: torch.Tensor
            層の入力

        Returns
        ----------
        outputs: torch.Tensor
            元の層と同じ型の出力
        """
        added = self.lora_B["default"](self.lora_A["default"](values.float()))
        outputs = self.base_layer(values)
        outputs = (outputs + added * self.scaling["default"]).to(
            outputs.dtype
        )

        return outputs


def word_tokenizer(talks: bool = True) -> Any:
    """
    空白で区切った語を番号にする, 小さな tokenizer を作る関数

    Parameters
    ----------
    talks: bool = True
        対話の書き方を持たせるか

    Returns
    ----------
    tokenizer: Any
        Hugging Face の tokenizer
    """
    inner = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {word: place for place, word in enumerate(WORDS)}, unk_token="<unk>"
    ))
    inner.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    inner.post_processor = tokenizers.processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", 0)]
    )
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=inner, bos_token="<s>", eos_token="</s>",
        unk_token="<unk>"
    )
    if talks:
        tokenizer.chat_template = TALK

    return tokenizer


@pytest.fixture
def words(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    小さな言語モデルを, 配布元から読んだ後と同じ形で保存場所に置く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    spec: dict
        配布元の名前で書いた, 続きの文を書くモデルの定義
    """
    place = tmp_path / "cache"
    root = place / f"models--{NAME.replace('/', '--')}"
    folder = root / "snapshots" / COMMIT
    torch.manual_seed(3)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=len(WORDS), hidden_size=16, intermediate_size=16,
        num_hidden_layers=2, num_attention_heads=2, bos_token_id=0,
        eos_token_id=1, max_position_embeddings=40, tie_word_embeddings=True,
        initializer_range=1.0
    ))

    # 配られているモデルと同じく, 半分の精度の重みと, 書き方の設定 (使わない値も
    # 書いてあることがある)
    model.to(torch.bfloat16).save_pretrained(folder)
    (folder / "generation_config.json").write_text(json.dumps({
        "eos_token_id": 1, "repetition_penalty": 1.3, "temperature": 0.7
    }), encoding="utf-8")
    word_tokenizer().save_pretrained(folder)
    (root / "refs").mkdir()
    (root / "refs/main").write_text(COMMIT, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(place))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    spec = {
        "format_version": 1, "name": "words",
        "inputs": {
            "input_ids": {"shape": [2, 8], "dtype": "int64"},
            "attention_mask": {"shape": [2, 8], "dtype": "int64",
                               "fill": "ones"}
        },
        "nodes": {"lm": {
            "unit": "hf.AutoModelForCausalLM",
            "params": {"model_name": NAME, "local_files_only": True},
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask"}
        }},
        "outputs": {"logits": "lm:logits"}
    }

    return spec


def learned(spec: dict, lora: bool = True) -> nn.Module:
    """
    学習を終えたことにした, 言語モデルを作る関数

    Parameters
    ----------
    spec: dict
        モデルの定義
    lora: bool = True
        LoRA を足すか (False なら元の重みを直す)

    Returns
    ----------
    network: nn.Module
        モデル
    """
    network = build_model(spec, seed=0)
    torch.manual_seed(5)
    for name, module in list(network.named_modules()):
        if not name.endswith(("q_proj", "v_proj")):
            continue
        if lora:
            layer = AddedLayer(module)
            nn.init.normal_(layer.lora_B["default"].weight)
            parent, _, child = name.rpartition(".")
            setattr(network.get_submodule(parent), child, layer)
        else:
            module.weight.data += torch.randn(module.weight.shape)

    return network.eval()


def reference(
    network: nn.Module, text: str, chat: bool = True, count: int = LENGTH
) -> str:
    """
    学習のコードと同じ書かせ方で, 続きの文を書かせる関数

    Parameters
    ----------
    network: nn.Module
        学習したモデル
    text: str
        渡す文
    chat: bool = True
        対話の書き方で渡すか
    count: int = LENGTH
        書かせるトークンの数

    Returns
    ----------
    reply: str
        書いた文
    """
    tokenizer = word_tokenizer()
    if chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True
        )
    ids = torch.tensor([tokenizer(
        text, add_special_tokens=not chat
    )["input_ids"]])
    model = next(module for module in network.modules()
                 if hasattr(module, "generate"))
    whole = model.generate(
        ids, attention_mask=torch.ones_like(ids), do_sample=False,
        max_new_tokens=count, eos_token_id=1, pad_token_id=1
    )
    reply = tokenizer.decode(whole[0, ids.shape[1]:],
                             skip_special_tokens=True)

    return reply


def bundled(path: Path, spec: dict, network: nn.Module, **options: Any
            ) -> dict:
    """
    決まった設定で, 言語モデルの推論パッケージを作る関数

    Parameters
    ----------
    path: Path
        作るディレクトリ
    spec: dict
        モデルの定義
    network: nn.Module
        学習したモデル
    **options: Any
        make_language_bundle の, 変える設定

    Returns
    ----------
    info: dict
        書いた inference.yaml の中身
    """
    info = make_language_bundle(path, spec, network, **{
        "tokenizer": word_tokenizer(), "column": COLUMN, "chat": True,
        "max_tokens": 20, "new_tokens": LENGTH, "pretrained": {}, **options
    })

    return info


@pytest.mark.parametrize("lora", [True, False])
@pytest.mark.parametrize("chat", [True, False])
def test_same_reply(
    chat: bool, lora: bool, tmp_path: Path, words: dict
) -> None:
    """
    元のモデルが無い PC でも, 学習したモデルと同じ文を書くことを確かめる関数

    Parameters
    ----------
    chat: bool
        対話の書き方で渡すか
    lora: bool
        LoRA を足して学習したか
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words, lora)
    replies = [reference(network, text, chat) for text in TEXTS]
    assert len(set(replies)) == 2 and all(replies)
    plain = build_model(words, seed=0).eval()
    assert replies != [reference(plain, text, chat) for text in TEXTS]
    info = bundled(tmp_path / "bundle", words, network, chat=chat, written=[
        {"text": text, "reply": reply} for text, reply in zip(TEXTS, replies)
    ])
    assert info["language"]["check"] == {"device": "cpu", "count": 2,
                                         "same": 2, "cpu": None,
                                         "reason": None}
    assert not info["notes"]
    shutil.rmtree(tmp_path / "cache")
    result = predict(tmp_path / "bundle", pd.DataFrame({COLUMN: TEXTS}))
    assert list(result["prediction"]) == replies
    assert list(result["status"]) == ["ok", "ok"]

    # LoRA で足した重みは別のファイルに分け, 元の重みは配られた型のまま
    state = torch.load(tmp_path / "bundle/final_model.pt", weights_only=True)
    assert {value.dtype for value in state.values()} == {torch.bfloat16}
    assert (tmp_path / "bundle/lora.pt").is_file() == lora
    layers = [module for module in load_bundle(tmp_path / "bundle").model()
              .modules() if isinstance(module, LoraLayer)]
    assert len(layers) == (4 if lora else 0)

    # 入力と出力で同じ重みは, 1 つ分だけ書く
    ends = [value for key, value in state.items()
            if key.endswith(("embed_tokens.weight", "lm_head.weight"))]
    assert len({value.data_ptr() for value in ends}) == 1


@pytest.mark.parametrize("lora", [True, False])
def test_weights_of_origin(lora: bool, tmp_path: Path, words: dict) -> None:
    """
    写して配れない重みは配布元から読み, 学習で変えた重みは写すことを確かめる関数

    Parameters
    ----------
    lora: bool
        LoRA を足して学習したか (False なら元の重みを直した)
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words, lora)
    reply = reference(network, TEXTS[0])
    info = bundled(tmp_path / "bundle", words, network, pretrained={"lm": {
        "node": "lm", "unit": "hf.AutoModelForCausalLM", "model": NAME,
        "hub_id": NAME, "revision": "main", "pinned_revision": COMMIT,
        "license": "cc-by-nc-4.0", "status": "noncommercial",
        "redistributable": False, "source": "テストの情報"
    }}, written=[{"text": TEXTS[0], "reply": reply}])
    assert info["language"]["check"]["same"] == 1
    place = "source" if lora else "bundle"
    assert info["model"]["pretrained"][0]["place"] == place
    state = torch.load(tmp_path / "bundle/final_model.pt", weights_only=True)
    assert bool(state) != lora
    result = predict(tmp_path / "bundle", pd.DataFrame({COLUMN: TEXTS[:1]}))
    assert list(result["prediction"]) == [reply]


def test_real_lora(tmp_path: Path, words: dict) -> None:
    """
    LoRA を足すライブラリの層でも, 学習したモデルと同じ文を書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    peft = pytest.importorskip("peft")
    network = build_model(words, seed=0)
    torch.manual_seed(5)
    peft.inject_adapter_in_model(peft.LoraConfig(
        r=2, lora_alpha=4, lora_dropout=0.5, target_modules=["q_proj"]
    ), network)
    for name, value in network.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(value)
    network.eval()
    reply = reference(network, TEXTS[0])
    bundled(tmp_path / "bundle", words, network)
    result = predict(tmp_path / "bundle", pd.DataFrame({COLUMN: TEXTS[:1]}))
    assert list(result["prediction"]) == [reply]


def test_rows_of_file(tmp_path: Path, words: dict) -> None:
    """
    CSV の文の列を行ごとに読み, 書けない行は理由を付けて飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words)
    bundled(tmp_path / "bundle", words, network)
    path = tmp_path / "asks.csv"
    pd.DataFrame({
        "id": [1, 2, 3, 4], CUT: ["x"] * 4, "words": [5, 6, 7, 8],
        COLUMN: [TEXTS[0], None, "a " * 30, TEXTS[1]]
    }).to_csv(path, index=False)
    result = infer(tmp_path / "bundle", path)
    frame = result["frame"]
    assert list(frame["status"]) == ["ok", "skipped", "skipped", "ok"]
    assert frame["reason"][1] == "文が空です。"
    assert "上限の 20 を超えています" in frame["reason"][2]
    assert [frame["prediction"][row] for row in (0, 3)] == [
        reference(network, text) for text in TEXTS
    ]
    assert frame["prediction"][1] is None
    assert list(frame["id"]) == [1, 2, 3, 4]
    assert list(frame[f"{CUT} (入力)"]) == ["x"] * 4
    assert list(frame["words"]) == [5, 6, 7, 8]
    assert not {"length", "length_2", "words_2"} & set(frame.columns)
    assert "truth_metric" not in result

    # 結果のファイルに書いて読んでも同じ
    write_result(result, tmp_path / "result")
    kept = read_result(tmp_path / "result")["frame"]
    assert list(kept["prediction"][[0, 3]]) == list(
        frame["prediction"][[0, 3]]
    )

    # 列の名前が違う表は, 使う列を選べる
    other = tmp_path / "other.csv"
    pd.DataFrame({"文": TEXTS}).to_csv(other, index=False)
    with pytest.raises(ValueError, match=r"学習のとき \(question\) と違う"):
        predict(tmp_path / "bundle", other)
    chosen = predict(tmp_path / "bundle", other, {"text_column": "文"})
    assert list(chosen["prediction"]) == [
        reference(network, text) for text in TEXTS
    ]

    # 1 行に 1 つの文を書いたファイルと, 表
    lines = tmp_path / "asks.txt"
    lines.write_text("\n".join(TEXTS), encoding="utf-8")
    listed = predict(tmp_path / "bundle", lines)
    assert list(listed["prediction"]) == list(chosen["prediction"])
    assert list(listed.columns) == ["text", "status", "reason",
                                    "prediction", CUT]
    given = pd.DataFrame({COLUMN: TEXTS, "length": [1, 2]})
    assert "length" in predict(tmp_path / "bundle", given).columns


def test_reply_cut(tmp_path: Path, words: dict) -> None:
    """
    長さの上限で切れた文と, 書き終えた文を見分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words)
    reply = reference(network, TEXTS[0]).split()

    # 2 つ目に書く語を, 書き終える印にする
    place = next(i for i, word in enumerate(reply) if word != reply[0])
    bundled(tmp_path / "bundle", words, network,
            ends=[1, WORDS.index(reply[place])])
    asks = pd.DataFrame({COLUMN: TEXTS})
    result = infer(tmp_path / "bundle", asks)
    frame = result["frame"]
    assert frame["prediction"][0].split() == reply[:place + 1]
    assert frame[CUT][0] is False
    count = sum(frame[CUT])
    told = [line for line in result["sentences"] if "途中で切れて" in line]
    assert len(told) == bool(count)

    # 上限を 1 つにすると, どちらも切れる
    bundled(tmp_path / "short", words, network, new_tokens=1)
    result = infer(tmp_path / "short", asks)
    assert list(result["frame"][CUT]) == [True, True]
    assert any("2 件の文は、長さの上限の 1 トークン" in line
               for line in result["sentences"])


@pytest.mark.parametrize("last", [0, 1, 3])
def test_stopped_writing(last: int, tmp_path: Path, words: dict) -> None:
    """
    1 件を書くたびに件数を知らせ, 止めると, 残りの行を飛ばして書けた分を返すこと
    を確かめる関数

    Parameters
    ----------
    last: int
        この件数を書いたら止める
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    bundled(tmp_path / "bundle", words, learned(words))
    asks = pd.DataFrame({COLUMN: [TEXTS[0], "", TEXTS[1], "good lamp"]})
    whole = infer(tmp_path / "bundle", asks)
    calls: list[tuple[int, int]] = []

    def note(count: int, total: int) -> bool:
        calls.append((count, total))
        return count < last

    result = infer(tmp_path / "bundle", asks, progress=note)

    # 空の行は, 書く件数に入れない
    assert calls == [(count, 3) for count in range(last + 1)]
    frame, rows = result["frame"], [0, 2, 3]
    assert frame["reason"][1] == whole["frame"]["reason"][1]
    for row in rows[:last]:
        assert frame["prediction"][row] == whole["frame"]["prediction"][row]
    for row in rows[last:]:
        assert frame["status"][row] == "skipped"
        assert frame["reason"][row] == "途中で止めたので、書いていません。"
        assert frame["prediction"][row] is None

    # 渡した件数と, 書けた件数の両方が残る
    assert result["summary"] == {
        "rows": 4, "predicted": last, "skipped": 4 - last
    }
    assert result["sentences"][0].startswith(f"4 件のうち {last} 件を推論")
    told = [line for line in result["sentences"] if "途中で止めた" in line]
    assert told == ([] if last == 3 else [
        f"途中で止めたので、残りの {3 - last} 件は書いていません。"
    ])
    assert "途中で止めた" not in "".join(whole["sentences"])


def test_progress_refused(tmp_path: Path, regression_dataset: Path) -> None:
    """
    言語モデルでない推論パッケージには, 進みを受け取る関数を渡せないことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    regression_dataset: Path
        表のデータセット

    Returns
    ----------
    None
    """
    width = load_dataset(regression_dataset).tensors("train")[0].shape[1]
    spec = linear_spec(width, 1)
    make_bundle(tmp_path / "bundle", spec, regression_dataset,
                save_weights(spec, tmp_path / "w.pt"))
    for run in (infer, predict):
        with pytest.raises(ValueError, match="言語モデルの推論パッケージだけ"):
            run(tmp_path / "bundle", pd.DataFrame(), progress=print)


@pytest.mark.parametrize("value, reason", [
    ([{"role": "user", "content": "is it good"}], None),
    ([{"from": "human", "value": "is it good"}], None),
    ({"messages": [{"role": "user", "content": "is it good"},
                   {"role": "assistant", "content": "you"}]}, None),
    ([{"role": "system", "content": "a"}], "役割の順が違います"),
    ([{"role": "user", "content": "a"}, {"role": "user", "content": "a"}],
     "役割の順が違います"),
    ([{"role": "user", "content": " "}], "中身が空"),
    ([{"role": "tool", "content": "a"}, {"role": "user", "content": "a"}],
     "道具"),
    ([{"role": "judge", "content": "a"}, {"role": "user", "content": "a"}],
     "役割の名前"),
])
def test_talks(
    value: Any, reason: Optional[str], tmp_path: Path, words: dict
) -> None:
    """
    発言の並びは最後の user の発言までを渡し, 使えない並びは理由を返すことを確か
    める関数

    Parameters
    ----------
    value: Any
        発言の並び
    reason: Optional[str]
        使えない理由の一部 (使えるなら None)
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words)
    bundled(tmp_path / "bundle", words, network)

    # JSON と, 表を CSV に書いたときの書き方
    written = [json.dumps(value), str(value)]
    result = predict(tmp_path / "bundle", pd.DataFrame({COLUMN: written}))
    if reason is None:
        assert list(result["prediction"]) == [
            reference(network, "is it good")
        ] * 2
    else:
        assert all(reason in text for text in result["reason"])


def test_talk_history(tmp_path: Path, words: dict) -> None:
    """
    前の発言と system の発言を, 対話の書き方のままモデルに渡すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network, tokenizer = learned(words), word_tokenizer()
    plain = bundled(tmp_path / "bundle", words, network)["language"]
    told = bundled(tmp_path / "told", words, network,
                   system="good morning")["language"]
    after = bundled(tmp_path / "after", words, network,
                    chat=False)["language"]

    def given(language: dict, value: Any) -> str:
        ids, reason = number_text(tokenizer, language, value)
        return reason or " ".join(tokenizer.convert_ids_to_tokens(ids))

    ask = {"role": "user", "content": "is it good"}
    system = {"role": "system", "content": "you can"}
    reply = {"role": "assistant", "content": "it is"}
    assert given(plain, "is it good") == "<user> is it good <assistant>"
    assert given(plain, json.dumps([system, ask])) == (
        "<system> you can <user> is it good <assistant>"
    )
    assert given(plain, json.dumps([ask, reply, ask])) == (
        "<user> is it good <assistant> it is <user> is it good <assistant>"
    )

    # 決まった system の発言は, 文だけを渡したときに足す
    assert given(told, "is it good") == (
        "<system> good morning <user> is it good <assistant>"
    )
    assert given(told, json.dumps([system, ask])) == (
        "<system> you can <user> is it good <assistant>"
    )

    # 文の続きを書くモデルには, 始まりの印を付けて文のまま渡す
    assert given(after, "is it good") == "<s> is it good"
    assert "発言の並びは渡せません" in given(after, json.dumps([ask]))
    assert "読めません" in given(plain, '[{"role": "user", "content": "a')
    tokenizer.chat_template = "{{ raise_exception('no') }}"
    assert "受け付けません" in given(plain, "is it good")


def test_room(tmp_path: Path, words: dict) -> None:
    """
    モデルが受け取れる長さを超えて書かせないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    bundled(tmp_path / "bundle", words, learned(words), chat=False,
            max_tokens=100, new_tokens=30, ends=[2])
    asks = pd.DataFrame({COLUMN: ["a " * 35, "a " * 39]})
    result = predict(tmp_path / "bundle", asks)
    assert list(result["status"]) == ["ok", "skipped"]
    assert result[CUT][0] is True
    assert "モデルが受け取れる長さ" in result["reason"][1]


@pytest.mark.parametrize("chat", [True, False])
def test_spaces_around_ask(chat: bool) -> None:
    """
    対話の書き方で渡すときだけ, 文の前後の空白を除くことを確かめる関数

    Parameters
    ----------
    chat: bool
        対話の書き方で渡すか

    Returns
    ----------
    None
    """
    class Letters:
        # 1 文字を 1 つの番号にする tokenizer
        eos_token_id = -1

        def apply_chat_template(self, talk: list, **options: Any) -> str:
            return "".join(item["content"] for item in talk)

        def __call__(self, text: str, **options: Any) -> dict:
            return {"input_ids": [ord(letter) for letter in text]}

    language = {"chat": chat, "system": None, "max_tokens": 20}
    ids, reason = number_text(Letters(), language, " a  b\n")
    assert "".join(map(chr, ids)) == ("a  b" if chat else " a  b\n")
    assert reason == ""


def test_difference_noted(tmp_path: Path, words: dict) -> None:
    """
    学習の後と違う文になっても, 注意を残して作ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words)
    info = bundled(tmp_path / "bundle", words, network, written=[
        {"text": TEXTS[0], "reply": "you"}, {"text": "a " * 30, "reply": "a"},
        {"text": TEXTS[1], "reply": "a"}
    ])
    assert info["language"]["check"]["count"] == 1
    assert info["language"]["check"]["same"] == 0
    assert "1 件のうち 1 件で、違う文" in info["notes"][0]
    assert "比べられない件" in info["notes"][1]
    written = yaml.safe_load(
        (tmp_path / "bundle/inference.yaml").read_text(encoding="utf-8")
    )
    assert written == info


@pytest.mark.parametrize(("learned_at", "at_cpu", "check", "notes"), [
    ((8, 8, None), (2, 2, None), (8, 8, 2, 2), []),
    ((8, 8, None), (2, 1, None), (8, 8, 2, 1),
     ["(mps) では、比べた 8 件とも、学習の後に書かせた文と同じでした。CPU では"
      "、2 件のうち 1 件が違う文になりました。"]),
    ((8, 5, None), (2, 1, None), (8, 5, 2, 1),
     ["8 件のうち 3 件で、違う文", "CPU では、2 件のうち 1 件が違う文"]),
    (RuntimeError("メモリが足りない"), (2, 2, None), (0, 0, 2, 2),
     ["(mps) で書かせられませんでした (RuntimeError)"])
])
def test_devices_compared(
    learned_at: Any, at_cpu: tuple, check: tuple, notes: list[str],
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    GPU で学習したモデルは, 使い終わったメモリを返してから, 学習と同じ機器と CPU
    の両方で比べ, 数えた結果を注意に書くことを確かめる関数

    Parameters
    ----------
    learned_at: Any
        学習と同じ機器で比べた結果 (same_texts の値か, 出すエラー)
    at_cpu: tuple
        CPU で比べた結果
    check: tuple
        残す件数 (学習と同じ機器の count と same, CPU の count と same)
    notes: list[str]
        注意の文の一部
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    calls = Mock()
    same = calls.same_texts
    same.side_effect = [learned_at, at_cpu]
    for name in ("same_texts", "free_memory"):
        monkeypatch.setattr(f"ml_inference.language.{name}",
                            getattr(calls, name))
    found = compared_texts(Mock(), [{"text": "a", "reply": "b"}] * 9,
                           torch.device("mps"))
    assert calls.mock_calls[0] == call.free_memory(torch.device("mps"))
    assert [(len(one.args[1]), one.args[2])
            for one in same.call_args_list] == [(8, "mps"), (2, "cpu")]
    assert found is not None and found["device"] == "mps"
    assert (found["count"], found["same"],
            *found["cpu"].values()) == check
    told = check_notes(found)
    assert len(told) == len(notes)
    assert all(words in text for words, text in zip(notes, told))


@pytest.mark.parametrize(("device", "freed"), [
    ("cpu", []), ("mps", ["mps"]), (torch.device("cuda", 0), ["cuda"])
])
def test_gpu_memory_is_freed(
    device: Any, freed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    使っていた GPU のメモリだけを返すことを確かめる関数

    Parameters
    ----------
    device: Any
        使っていた機器
    freed: list[str]
        メモリを返す機器の種類
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    emptied = {name: Mock() for name in ("cuda", "mps")}
    for name, empty in emptied.items():
        monkeypatch.setattr(getattr(torch, name), "empty_cache", empty)
    free_memory(device)
    assert [name for name, empty in emptied.items() if empty.called] == freed


def test_memory_is_freed_after_writing(
    tmp_path: Path, words: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    文を書かせ終わると, 使った機器のメモリを返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    bundled(tmp_path / "bundle", words, learned(words))
    freed = Mock()
    monkeypatch.setattr("ml_inference.language.free_memory", freed)
    predict(tmp_path / "bundle", pd.DataFrame({COLUMN: TEXTS[:1]}),
            device="cpu")
    freed.assert_called_once_with("cpu")


def test_fewer_words(tmp_path: Path, words: dict) -> None:
    """
    語彙の数を変えて学習したモデルも使えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network = learned(words)
    model = next(module for module in network.modules()
                 if hasattr(module, "generate"))
    model.resize_token_embeddings(len(WORDS) - 1)
    reply = reference(network, TEXTS[0])
    bundled(tmp_path / "bundle", words, network)
    result = predict(tmp_path / "bundle", pd.DataFrame({COLUMN: TEXTS[:1]}))
    assert list(result["prediction"]) == [reply]


def test_described(tmp_path: Path, words: dict,
                   monkeypatch: pytest.MonkeyPatch) -> None:
    """
    画面に出す説明を返し, 測る関数と古い読む側は断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    path = tmp_path / "bundle"
    bundled(path, words, learned(words), system="good morning")
    description = describe_bundle(path)
    assert description["kind"] == description["output"]["form"] == "text"
    assert description["text_column"] == COLUMN
    assert description["role"] == "generate"
    assert description["language"]["new_tokens"] == LENGTH
    assert any("good morning" in line
               for line in description["language"]["sentences"])
    with pytest.raises(ValueError, match="まだ評価で測れません"):
        measure_bundle(path, pd.DataFrame({COLUMN: TEXTS}), COLUMN)
    with pytest.raises(ValueError, match="ファイルか表を渡して"):
        predict(path, {"count": 2, "seed": 0})
    monkeypatch.setattr("ml_inference.bundle.BUNDLE_FORMAT_VERSION", 27)
    with pytest.raises(ValueError, match="読めません"):
        load_bundle(path)


def test_refused(tmp_path: Path, words: dict) -> None:
    """
    作れないモデルと設定を, 書き始める前に断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    path, network = tmp_path / "bundle", learned(words)
    with pytest.raises(ValueError, match="対話の書き方"):
        bundled(path, words, network, tokenizer=word_tokenizer(False))
    with pytest.raises(ValueError, match="重ならないように 2 つ以上"):
        bundled(path, words, network, column=["a", "a"])
    with pytest.raises(ValueError, match="new_tokens は 1 以上"):
        bundled(path, words, network, new_tokens=0)
    with pytest.raises(ValueError, match="書き終える所"):
        bundled(path, words, network, ends=[])
    with pytest.raises(ValueError, match="続きの文を書けるモデル"):
        bundled(path, words, nn.Linear(2, 2))
    layer = next(module for module in network.modules()
                 if isinstance(module, AddedLayer))
    layer.lora_magnitude = nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match="LoRA は"):
        bundled(path, words, network)
    assert not path.exists()

    # 置き換えるのは推論パッケージだけ
    path.mkdir()
    network = learned(words)
    with pytest.raises(FileExistsError, match="既にあります"):
        bundled(path, words, network)
    with pytest.raises(FileExistsError, match="推論パッケージではない"):
        bundled(path, words, network, overwrite=True)
    path.rmdir()
    bundled(path, words, network)
    bundled(path, words, network, overwrite=True, name="返事")
    assert describe_bundle(path)["name"] == "返事"


def test_columns_become_one_text() -> None:
    """
    いくつかの列の文を空の行を挟んでつなぎ, 空の列を飛ばすことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert joined_text(["a lamp\n", " is it good "]) == "a lamp\n\nis it good"
    assert joined_text(["a", "b\n\nc", 3]) == "a\n\nb\n\nc\n\n3"
    for blank in (None, float("nan"), pd.NA, "", " \n"):
        assert joined_text([blank, "is it good"]) == "is it good"
        assert joined_text(["a lamp", blank]) == "a lamp"
        assert joined_text([blank, blank]) == ""

    # 対話の書き方では, つないだ文の全体が, ユーザーの発言 1 つになる
    tokenizer = word_tokenizer()
    settings = {"chat": True, "system": None, "max_tokens": 20,
                "columns": PARTS}
    text = joined_text(["a lamp", "is it good"])
    ids, reason = number_text(tokenizer, settings, text)
    assert not reason and tokenizer.convert_ids_to_tokens(ids) == [
        "<user>", "a", "lamp", "is", "it", "good", "<assistant>"
    ]


@pytest.mark.parametrize("chat", [True, False])
def test_joined_columns(chat: bool, tmp_path: Path, words: dict) -> None:
    """
    2 つの列をつないで学習したモデルに, 同じ 2 列の表をそのまま渡せることを確か
    める関数

    Parameters
    ----------
    chat: bool
        対話の書き方で渡すか
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    network, path = learned(words), tmp_path / "bundle"
    asks = ["a lamp is good\n\nis it good", "can i return the bag",
            "the chair\n\ncan you return it"]
    replies = [reference(network, text, chat) for text in asks]
    assert len(set(replies)) == 3
    info = bundled(path, words, network, column=PARTS, chat=chat, written=[
        {"text": text, "reply": reply} for text, reply in zip(asks, replies)
    ])
    assert info["format_version"] == 30
    assert info["language"]["columns"] == PARTS
    assert info["language"]["check"]["same"] == 2 and not info["notes"]

    # 列は名前で合わせるので, 並びが違っても, ほかの列があってもよい. 空の列は飛
    # ばし, 全て空の行と長すぎる行は, 切らずに理由を付けて飛ばす
    frame = pd.DataFrame({
        "question": ["is it good", "can i return the bag",
                     "can you return it", None, "is it good"],
        "length": [1, 2, 3, 4, 5],
        "notes": ["a lamp is good", None, "the chair", " ", "a " * 30]
    })
    place = tmp_path / "asks.csv"
    frame.to_csv(place, index=False)
    read = load_data(place, text_column="notes")
    for source, options in ((frame, None), (place, None), (read, None),
                            (place, {"text_column": "notes"})):
        result = predict(path, source, options)
        assert list(result["prediction"][:3]) == replies
        assert list(result["status"]) == ["ok"] * 3 + ["skipped"] * 2
        assert result["reason"][3] == "文が空です。"
        assert "上限の 20 を超えています" in result["reason"][4]
        assert list(result["length"]) == [1, 2, 3, 4, 5]
        assert not {"length_2", "words"} & set(result.columns)

    # つないだ文を持つ 1 列だけの表 (画面に書いた文など) も渡せる
    name = load_bundle(path).dataset.info["text_column"]
    assert name == info["language"]["column"] == "notes, question"
    typed = predict(path, pd.DataFrame({name: asks}))
    assert list(typed["prediction"]) == replies


def test_written_as_it_is(tmp_path: Path, words: dict) -> None:
    """
    つなぐ列の, 数や欠損に見える文字を, 書いてあるまま渡すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    path, place = tmp_path / "bundle", tmp_path / "asks.csv"
    bundled(path, words, learned(words), column=PARTS)
    place.write_text("notes,question\n007,1\nNone,2\n,3\n", encoding="utf-8")
    result = predict(path, place)
    assert list(result["question"]) == ["1", "2", "3"]
    assert list(result["notes"][:2]) == ["007", "None"]


@pytest.mark.parametrize("frame, lost", [
    ({"notes": ["a"], "文": ["b"]}, "列「question」がありません。"),
    ({"text": ["a"]}, "列「notes」「question」がありません。")
])
def test_lost_column(
    frame: dict, lost: str, tmp_path: Path, words: dict
) -> None:
    """
    つなぐ列が足りない表は, 片方の列だけで書かずに, 足りない列の名前を伝えて断る
    ことを確かめる関数

    Parameters
    ----------
    frame: dict
        渡す表
    lost: str
        エラーの文の一部
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    path, place = tmp_path / "bundle", tmp_path / "asks.csv"
    bundled(path, words, learned(words), column=PARTS)
    given = pd.DataFrame(frame)
    given.to_csv(place, index=False)
    lines = tmp_path / "asks.txt"
    lines.write_text("is it good\ncan you return it", encoding="utf-8")
    for source in (given, place, *([lines] if "text" in frame else [])):
        with pytest.raises(ValueError, match=lost) as error:
            predict(path, source, {"text_column": next(iter(frame))})
        assert "(notes、question)" in str(error.value)
        assert str(error.value).endswith(
            f"渡された表の列は、{'、'.join(frame)} です。"
        ) or source == lines
    with pytest.raises(ValueError, match="がありません"):
        predict(path, tmp_path / "none.csv")


def test_joined_talks(tmp_path: Path, words: dict) -> None:
    """
    列をつなぐモデルに発言の並びを渡すと, 理由を付けて飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    path = tmp_path / "bundle"
    bundled(path, words, learned(words), column=PARTS)
    talk = [{"role": "user", "content": "is it good"}]
    for notes in ([json.dumps(talk)] * 2, [talk, talk]):
        result = predict(path, pd.DataFrame({
            "notes": notes, "question": ["is it good", None]
        }))
        assert list(result["reason"]) == [NO_JOINED_TALKS] * 2


def test_joined_version(tmp_path: Path, words: dict,
                        monkeypatch: pytest.MonkeyPatch) -> None:
    """
    列をつなぐ推論パッケージだけを新しいバージョンで書き, 画面の文でつなぎ方を伝
    えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    network, single, joined = learned(words), tmp_path / "a", tmp_path / "b"
    info = bundled(single, words, network, column=[COLUMN])
    assert info["format_version"] == 28
    assert info["language"]["column"] == COLUMN
    assert "columns" not in info["language"]
    bundled(joined, words, network, column=PARTS)
    told = describe_bundle(single)["language"]
    assert told["columns"] == [COLUMN]
    assert not any("つなぎ" in line for line in told["sentences"])
    told = describe_bundle(joined)["language"]
    assert told["columns"] == PARTS
    assert "「notes」「question」を、この順に" in told["sentences"][0]
    assert not any("発言の並び" in line for line in told["sentences"])

    # 古い読む側は, 列が 1 つのものだけを読む
    monkeypatch.setattr("ml_inference.bundle.BUNDLE_FORMAT_VERSION", 28)
    load_bundle(single)
    with pytest.raises(ValueError, match="読めません"):
        load_bundle(joined)


@pytest.mark.parametrize("version, columns, message", [
    (30, None, "2 つ以上並べて"), (30, ["a"], "2 つ以上並べて"),
    (30, ["a", "a"], "2 つ以上並べて"), (30, ["a", 1], "2 つ以上並べて"),
    (28, ["a", "b"], "だけに書いてください")
])
def test_broken_columns(
    version: int, columns: Any, message: str, tmp_path: Path, words: dict
) -> None:
    """
    つなぐ列の並びの間違いと, バージョンに合わない並びを断ることを確かめる関数

    Parameters
    ----------
    version: int
        推論パッケージのバージョン
    columns: Any
        つなぐ列の並び (None なら, 書かない)
    message: str
        エラーの文の一部
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    path = tmp_path / "bundle"
    info = bundled(path, words, learned(words))
    language = {**info["language"],
                **({} if columns is None else {"columns": columns})}
    (path / "inference.yaml").write_text(yaml.safe_dump(
        {**info, "format_version": version, "language": language},
        allow_unicode=True
    ), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_bundle(path)


@pytest.mark.parametrize("key, value, message", [
    ("format_version", 27, "必ず一緒に書いて"),
    ("language", None, "必ず一緒に書いて"),
    ("language", [], "辞書にして"),
    ("language", {"column": "", "chat": 1, "system": 2, "max_tokens": True,
                  "new_tokens": 0, "ends": ["a"], "lora": 1, "other": 1},
     "知らない項目があります: other"),
])
def test_broken_file(
    key: str, value: Any, message: str, tmp_path: Path, words: dict
) -> None:
    """
    手で直した inference.yaml の間違いを, 読むときに断ることを確かめる関数

    Parameters
    ----------
    key: str
        書き換える項目
    value: Any
        書き換えた値
    message: str
        エラーの文の一部
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    path = tmp_path / "bundle"
    info = bundled(path, words, learned(words))
    (path / "inference.yaml").write_text(
        yaml.safe_dump({**info, key: value}, allow_unicode=True),
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match=message) as error:
        load_bundle(path)
    if isinstance(value, dict):
        names = ("column", "tokenizer", "chat", "system", "lora",
                 "max_tokens", "new_tokens", "ends")
        assert all(f"language.{name}" in str(error.value) for name in names)


def test_listed_with_values(tmp_path: Path, words: dict) -> None:
    """
    言語モデルの推論パッケージを, 使う値の一覧に並べて足せることと, 作れなくても
    理由を残して終わることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    words: dict
        モデルの定義

    Returns
    ----------
    None
    """
    place, network = tmp_path / "run/inference", learned(words)
    given = {"spec": words, "network": network, "column": COLUMN,
             "tokenizer": word_tokenizer(talks=False), "max_tokens": 20,
             "new_tokens": LENGTH, "pretrained": {}}
    value = {"name": "温度", "formula": "u(x)", "bundle": None,
             "reason": "作れない理由。"}
    place.mkdir(parents=True)
    (place / "formulas.json").write_text(json.dumps(
        {"format_version": 1, "formulas": [value]}
    ), encoding="utf-8")
    made = add_language_bundle(place, "policy が書く文", "policy", chat=False,
                               **given)
    failed = add_language_bundle(place, "other が書く文", "other", chat=True,
                                 **given)
    assert made == {"name": "policy が書く文", "formula": "policy",
                    "bundle": "text_2", "reason": None}
    assert failed["bundle"] is None and "chat_template" in failed["reason"]
    rows = read_formula_bundles(place)
    assert rows == [value, {**made, "bundle": str(place / "text_2")}, failed]
    assert sorted(item.name for item in place.iterdir()) == [
        "formulas.json", "text_2"
    ]
    assert load_bundle(rows[1]["bundle"]).info["name"] == made["name"]
    with pytest.raises(ValueError, match="一覧に既にあります"):
        add_language_bundle(place, "policy が書く文", "policy", chat=False,
                            **given)
