"""
文を出す課題のための, 決まった番号から始める手順, 学習済みの tokenizer で文に
戻す処理, 文の 1 件ごとの数のテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import save_weights
from ml_eda import export_dataset, load_data, textunits

from ml_inference import (
    fixed_start, load_bundle, make_bundle, make_generator, predict,
    run_procedure, text_errors, text_rivals
)
from ml_inference.scores import edit_distance
from ml_inference.texts import pretrained_text


class FakeTokenizer:
    """
    番号を文字にする小さな tokenizer (0 は特別な番号)
    """

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        letters = {1: " a", 2: "b", 3: "c"}
        return "".join(
            letters.get(v, "") if skip_special_tokens or v else "<s>"
            for v in ids
        )


def counting_model(state: torch.Tensor) -> torch.Tensor:
    """
    最後の番号の次の番号に最も大きい logits を返すモデル (語彙は 6)
    """
    logits = torch.zeros(len(state), 6)
    logits[torch.arange(len(state)), (state[:, -1] + 1) % 6] = 1.0
    return logits


def test_fixed_start() -> None:
    """
    決まった始まりの番号を件数の分だけ並べ, 生成をそこから始められること
    を確かめる関数

    Returns
    ----------
    None
    """
    state = fixed_start([1, 2], 3)
    assert state.dtype == torch.int64
    assert state.tolist() == [[1, 2]] * 3
    out = run_procedure(
        "greedy", counting_model, state, 4, make_generator(0), eos=5
    )
    # 3, 4, 5 と足して全ての件が終わりの番号を出したので止まる
    assert out.tolist() == [[1, 2, 3, 4, 5]] * 3
    for ids, count in (([], 1), ([1, -1], 1), ([1.0], 1), ([True], 1),
                       ([1], 0), ([1], True), (None, 1)):
        with pytest.raises(ValueError):
            fixed_start(ids, count)


class NoDoubleTensor(torch.Tensor):
    """
    cpu に移すまで float64 に変換できない tensor. Apple の GPU (mps) が無い
    計算機でも, GPU の tensor をそのまま float64 にする書き方を見つけるため
    """

    @classmethod
    def __torch_function__(
        cls, func: Any, types: Any, args: tuple = (),
        kwargs: Optional[dict] = None
    ) -> Any:
        given = kwargs or {}
        wide = func is torch.Tensor.double or (
            func is torch.Tensor.to
            and torch.float64 in (*args, *given.values())
        )
        if wide:
            raise TypeError("float64 には変換できません。")
        result = super().__torch_function__(func, types, args, given)
        if func is torch.Tensor.cpu:
            result = result.as_subclass(torch.Tensor)
        return result


def test_sample_converts_after_moving_to_cpu() -> None:
    """
    sample が, モデルの出力を cpu に移してから float64 に変換し, 同じ種なら
    普通の tensor と同じ番号を引くことを確かめる関数

    Returns
    ----------
    None
    """
    def gpu_like(state: torch.Tensor) -> torch.Tensor:
        return counting_model(state).as_subclass(NoDoubleTensor)

    # 代わりの tensor が, そのままの float64 への変換を断ること
    start = fixed_start([1, 2], 3)
    with pytest.raises(TypeError):
        gpu_like(start).double()
    with pytest.raises(TypeError):
        gpu_like(start).to(torch.float64)

    options = {"temperature": 0.7, "suppress": [0], "begin_suppress": [4]}
    out = run_procedure(
        "sample", gpu_like, start, 5, make_generator(0), **options
    )
    expected = run_procedure(
        "sample", counting_model, start, 5, make_generator(0), **options
    )
    assert torch.equal(out, expected)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple の GPU (mps) が無い"
)
@pytest.mark.parametrize("name", ["greedy", "sample"])
def test_text_procedures_on_mps(name: str) -> None:
    """
    文の生成の手順が, Apple の GPU (mps) でも cpu と同じ番号を返すことを
    確かめる関数

    Parameters
    ----------
    name: str
        手順の名前

    Returns
    ----------
    None
    """
    def on_mps(state: torch.Tensor) -> torch.Tensor:
        assert state.device.type == "mps"
        return counting_model(state.cpu()).to("mps")

    start = fixed_start([1, 2], 3)
    out = run_procedure(name, on_mps, start.to("mps"), 5, make_generator(0))
    expected = run_procedure(
        name, counting_model, start, 5, make_generator(0)
    )
    assert out.device.type == "mps"
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("name", ["greedy", "sample"])
def test_suppress(name: str) -> None:
    """
    選ばない番号を, greedy と sample のどちらも選ばないことを確かめる関数

    Returns
    ----------
    None
    """
    state = fixed_start([2], 2)
    options = {"temperature": 0.01} if name == "sample" else {}
    out = run_procedure(
        name, counting_model, state, 1, make_generator(0), suppress=[3, 99],
        **options
    )
    assert 3 not in out[:, -1].tolist()
    plain = run_procedure(
        name, counting_model, state, 1, make_generator(0), **options
    )
    assert plain[:, -1].tolist() == [3, 3]


def test_pretrained_text() -> None:
    """
    始まりの番号を除き, 終わりの番号で切って, 特別な番号を外した文に戻す
    ことを確かめる関数

    Returns
    ----------
    None
    """
    tokenizer = FakeTokenizer()
    assert pretrained_text([0, 0, 1, 2, 3], tokenizer, start=2) == "abc"
    assert pretrained_text([0, 1, 4, 2], tokenizer, start=1, eos=4) == "a"
    # 始まりの番号の中の終わりの番号では切らない
    assert pretrained_text([4, 1, 2], tokenizer, start=1, eos=4) == "ab"


def test_text_errors() -> None:
    """
    文の 1 件ごとの誤った文字の数と正解の文字の数を確かめる関数

    Returns
    ----------
    None
    """
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    errors, lengths = text_errors(
        ["kitten", "あいう", ""], ["sitting", "あいう", "ab"]
    )
    assert errors.dtype == np.float64 and lengths.dtype == np.float64
    assert errors.tolist() == [3.0, 0.0, 2.0]
    assert lengths.tolist() == [7.0, 3.0, 2.0]
    # 大文字と小文字, 句読点はそろえない
    assert text_errors(["Hello."], ["hello"])[0].tolist() == [2.0]
    with pytest.raises(ValueError):
        text_errors(["a"], [])


def test_text_rivals() -> None:
    """
    常に同じ文を返す相手が, 最も多い正解の文 (同じ数なら先に出た文) を
    返すことを確かめる関数

    Returns
    ----------
    None
    """
    assert text_rivals(["b", "a", "a", "b", "c", "a"]) == "a"
    assert text_rivals(["b", "a", "a", "b"]) == "b"
    assert text_rivals(["x", "y"]) == "x"
    with pytest.raises(ValueError):
        text_rivals([])


def test_suppress_in_bundle() -> None:
    """
    推論パッケージの手順の設定で, 選ばない番号の形を確かめることを確かめる
    関数

    Returns
    ----------
    None
    """
    from ml_inference.bundle import check_procedure

    def errors(suppress: object) -> list[str]:
        procedure = {"name": "greedy", "steps": 3, "seed": 0,
                     "options": {"suppress": suppress}}
        return [
            error for error in check_procedure(procedure, {})
            if "suppress" in error
        ]

    assert errors([1, 2]) == []
    procedure = {"name": "greedy", "steps": 3, "seed": 0,
                 "options": {"eos": 2, "suppress": [1, 2],
                             "begin_suppress": [2, "x"]}}
    found = check_procedure(procedure, {})
    assert any("終わりの番号 (eos)" in error for error in found)
    assert any("begin_suppress" in error for error in found)
    for wrong in ([-1], [1.0], [True], "1", 3):
        assert errors(wrong) == [
            "procedure.options.suppress は 0 以上の整数の並びにしてください。"
        ]


def test_suppress_every_step() -> None:
    """
    選ばない番号が全ての回で効き, 最初の 1 つでだけ選ばない番号は最初の
    回にだけ効くことを確かめる関数

    Returns
    ----------
    None
    """
    state = fixed_start([0], 1)
    # 1 と 3 はどの回でも選ばないので, 0 → 2 → (3 の代わりに 0) と進む
    out = run_procedure(
        "greedy", counting_model, state, 3, make_generator(0),
        suppress=[1, 3]
    )
    assert out.tolist() == [[0, 0, 0, 0]]
    # 最初の回だけ 1 を選ばない. 2 回目からは 1 を選べる
    out = run_procedure(
        "greedy", counting_model, state, 2, make_generator(0),
        begin_suppress=[1]
    )
    assert out[0, 1].item() != 1
    assert out[0, 2].item() == out[0, 1].item() + 1


def test_suppress_errors() -> None:
    """
    選ばない番号の誤った渡し方を止め, 配列や tensor は受けることを確かめる
    関数

    Returns
    ----------
    None
    """
    from ml_inference.procedures import suppressed

    logits = torch.zeros(2, 4)
    # 終わりの番号は選ばない番号に入れられない
    with pytest.raises(ValueError):
        suppressed(logits, [1, 3], eos=3)
    # 全ての番号を選ばないと選べる番号が無い
    with pytest.raises(ValueError):
        suppressed(logits, [0, 1, 2, 3])
    for wrong in ([True], [1.5], "1", 3):
        with pytest.raises(ValueError):
            suppressed(logits, wrong)
    # numpy の配列と tensor も受け, 負の番号と語彙の外の番号は無視する
    for ids in (np.array([1, -1, 9]), torch.tensor([1]), [np.int64(1)]):
        masked = suppressed(logits, ids)
        assert torch.isinf(masked[:, 1]).all()
        assert not torch.isinf(masked[:, [0, 2, 3]]).any()
    # 元の logits は変えない
    assert not torch.isinf(logits).any()
    # 3 次元の logits は最後の位置を使ってから選ばない番号を掛ける
    state = fixed_start([2], 1)

    def sequence_model(state: torch.Tensor) -> torch.Tensor:
        return counting_model(state).unsqueeze(1).repeat(1, 2, 1)

    out = run_procedure(
        "greedy", sequence_model, state, 1, make_generator(0), suppress=[3]
    )
    assert out[0, -1].item() != 3


def test_text_value_errors() -> None:
    """
    文でない値を黙って文字にしないことと, 配列も受けることを確かめる関数

    Returns
    ----------
    None
    """
    for wrong in ([None], [float("nan")], [1]):
        with pytest.raises(ValueError):
            text_errors(wrong, ["a"])
    errors, _ = text_errors(np.array(["ab"]), np.array(["ac"]))
    assert errors.tolist() == [1.0]
    assert text_rivals(np.array(["a", "b", "b"])) == "b"
    with pytest.raises(ValueError):
        text_rivals(np.array([], dtype=str))
    with pytest.raises(ValueError):
        pretrained_text([0, 1], FakeTokenizer(), start=-1)


def test_suppress_combined_and_scalars() -> None:
    """
    2 つの選ばない番号を合わせて選べる番号が無くなるときと, 並びでない値
    と, 文を 1 つだけ渡したときに止めることを確かめる関数

    Returns
    ----------
    None
    """
    state = fixed_start([0], 1)
    for name in ("greedy", "sample"):
        with pytest.raises(ValueError):
            run_procedure(
                name, counting_model, state, 1, make_generator(0),
                suppress=[0, 1, 2], begin_suppress=[3, 4, 5]
            )
    with pytest.raises(ValueError):
        fixed_start(np.array(3), 1)
    with pytest.raises(ValueError):
        text_errors("abc", "abd")
    with pytest.raises(ValueError):
        text_errors(np.array("abc"), np.array("abd"))
    for wrong in ("abc", "", np.array("abc"), [None, None, "a"]):
        with pytest.raises(ValueError):
            text_rivals(wrong)
    assert type(text_rivals(np.array(["a", "a"]))) is str


def test_prepend_start_and_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    文を出す側の入力 (ほかにデータの入力がある state) は始まりの番号から
    生成を始め, 正解の文の手順の tokenizer で文に戻すことを確かめる関数

    Returns
    ----------
    None
    """
    from types import SimpleNamespace

    import ml_eda
    from ml_inference.predict import step_placeholder
    from ml_inference.texts import target_texts, target_tokenizer_step

    # データの種類は見ない (音声でも文でも同じ)
    bundle = SimpleNamespace(kind="audio", state_start="prepend")
    procedure = {"name": "greedy", "steps": 3, "seed": 0}
    state = step_placeholder(
        bundle, {"source": "state", "prepend": [7, 8]}, {}, 2, procedure
    )
    assert state.tolist() == [[7, 8], [7, 8]]
    with pytest.raises(ValueError, match="prepend"):
        step_placeholder(
            bundle, {"source": "state", "prepend": []}, {}, 2, procedure
        )
    items = {"items": np.array([[3, 4], [5, 6]])}
    bundle = SimpleNamespace(kind="text", state_start="prepend")
    state = step_placeholder(
        bundle, {"source": "state", "prepend": [7]}, items, 2, procedure
    )
    assert state.tolist() == [[7], [7]]

    # 続きを書く state は渡した番号の並びに始まりの番号を足したもの
    bundle = SimpleNamespace(kind="text", state_start="items")
    state = step_placeholder(
        bundle, {"source": "state", "prepend": [7]}, items, 2, procedure
    )
    assert state.tolist() == [[7, 3, 4], [7, 5, 6]]

    # 手順の状態の言語と課題で tokenizer を読み, 始まりの番号と終わりの
    # 番号から後ろを除いて文に戻す
    seen = []

    def fake_tokenizer(model: str, revision: object, params: dict) -> object:
        seen.append((model, revision, params))
        return FakeTokenizer()

    monkeypatch.setattr(ml_eda, "target_tokenizer", fake_tokenizer)
    recipe = {"target_steps": [{
        "op": "pretrained_tokenizer", "model": "m",
        "state": {"model": "m", "revision": "r", "eos": 4,
                  "language": "japanese", "task": "transcribe"},
    }]}
    step = target_tokenizer_step(recipe)
    assert step is not None
    assert target_texts([[7, 8, 1, 2, 4, 3]], step, [7, 8], None) == ["ab"]
    assert seen == [("m", "r", {"language": "japanese",
                                "task": "transcribe"})]
    assert target_tokenizer_step({"target_steps": [{"op": "x"}]}) is None
    assert target_tokenizer_step({}) is None


def test_decode_text_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    出した番号を, 続きならレシピの語彙, 他は正解の文の tokenizer で文に
    戻し, 文を出す側の入力から出した並びは入力の語彙で戻さないことを
    確かめる関数

    Returns
    ----------
    None
    """
    from types import SimpleNamespace

    import ml_eda
    from ml_inference.predict import decode_text

    monkeypatch.setattr(
        ml_eda, "target_tokenizer", lambda model, revision, params: (
            FakeTokenizer()
        )
    )
    vocabulary = {"op": "vocabulary", "unit": "char", "length": 3,
                  "state": {"vocabulary": ["<pad>", "<unk>", "x", "y"]}}
    target = {"op": "pretrained_tokenizer", "model": "m",
              "state": {"model": "m", "revision": None}}
    procedure = {"name": "greedy", "steps": 1, "seed": 0}
    plan = {"ids": {"source": "state", "prepend": []}}

    def stub(start: object, recipe: dict) -> SimpleNamespace:
        return SimpleNamespace(
            state_start=start, procedure=None if start is None else procedure,
            input_plan=lambda: plan, dataset=SimpleNamespace(recipe=recipe),
            output_info={}
        )

    outputs = np.array([[2, 3, 2]])
    both = {"item_steps": [vocabulary], "target_steps": [target]}

    # 手順の無いものは正解の文の tokenizer を先に, 続きは語彙だけ
    assert decode_text(stub(None, both), outputs)["prediction"] == ["bcb"]
    assert decode_text(stub("items", both), outputs)["prediction"] == [
        "xyx"
    ]
    assert decode_text(stub(None, {"item_steps": [vocabulary]}), outputs)[
        "prediction"
    ] == ["xyx"]

    # 文を出す側の入力から出した並びは, 正解の文の手順が無ければ番号のまま
    assert decode_text(stub("prepend", both), outputs)["prediction"] == [
        "bcb"
    ]
    assert decode_text(
        stub("prepend", {"item_steps": [vocabulary]}), outputs
    )["prediction"] == ["2 3 2"]


# 小さな文から文のモデルの語彙 (0 は始まり, 1 は埋め草, 2 は終わり)
PAIR_VOCAB = {
    "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
    "good": 4, "morning": 5, "cat": 6, "thank": 7, "you": 8,
}

# 文から文のデータセットの入力の文と正解の文
PAIRS = [
    ("good morning", "morning good"), ("cat", "cat cat"),
    ("thank you", "you thank"), ("good cat", "cat good"),
] * 3


def save_tiny_pair_model(root: Path) -> Path:
    """
    層を 1 つにした BART と語だけの tokenizer を手元に保存する関数
    (ネットワークを使わない)

    Parameters
    ----------
    root: Path
        保存先の親のディレクトリ

    Returns
    ----------
    saved: Path
        モデルと tokenizer を保存したディレクトリ
    """
    # 前後に始まりと終わりの番号を足す tokenizer と, 乱数の重みの BART
    import transformers
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    core = Tokenizer(models.WordLevel(dict(PAIR_VOCAB), unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    saved = root / "tiny-bart"
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<s>", pad_token="<pad>",
        eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(saved)
    config = transformers.BartConfig(
        vocab_size=len(PAIR_VOCAB), d_model=16, encoder_layers=1,
        decoder_layers=1, encoder_attention_heads=1,
        decoder_attention_heads=1, encoder_ffn_dim=16, decoder_ffn_dim=16,
        max_position_embeddings=32, pad_token_id=1, bos_token_id=0,
        eos_token_id=2, decoder_start_token_id=0, init_std=0.5,
    )
    # 始まり, 埋め草, 語彙に無い語は出さない (乱数の重みでも, 入力の文
    # ごとに違う語を出す)
    torch.manual_seed(3)
    model = transformers.BartForConditionalGeneration(config)
    model.final_logits_bias[0, [0, 1, 3]] = -1e4
    model.save_pretrained(saved)

    return saved


def pair_spec(saved: Path, length: int, target: int) -> dict:
    """
    文と注意のマスクを受け, 文を出す側の番号の並びから次の番号の logits
    を出す文から文のモデルの定義を返す関数

    Parameters
    ----------
    saved: Path
        学習済みのモデルのディレクトリ
    length: int
        入力の文の番号の並びの長さ
    target: int
        正解の文の番号の並びの長さ

    Returns
    ----------
    spec: dict
        モデルの定義 (ML-ModelControl の形)
    """
    # 学習済みの文から文のモデルの logits をそのまま出す
    spec = {
        "format_version": 1,
        "inputs": {
            "input_ids": {"shape": [2, length], "dtype": "int64"},
            "attention_mask": {"shape": [2, length], "dtype": "int64"},
            "decoder_input_ids": {"shape": [2, target], "dtype": "int64"},
        },
        "nodes": {"seq2seq": {
            "unit": "hf.AutoModelForSeq2SeqLM",
            "params": {"model_name": str(saved)},
            "inputs": {"input_ids": "input_ids",
                       "attention_mask": "attention_mask",
                       "decoder_input_ids": "decoder_input_ids"},
        }},
        "outputs": {"logits": "seq2seq:logits"},
    }

    return spec


def test_text_to_text_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    文のデータセットで, 文を出す側の入力 (source が state) を別に持つ
    推論パッケージが, 始まりの番号から文を生成し, 正解の文の tokenizer で
    文に戻すことを確かめる関数 (transformers が無ければ飛ばす.
    ネットワークを使わない)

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
    # 手元に保存した小さな BART で, 入力の文と正解の文を番号にする
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("transformers")
    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    saved = save_tiny_pair_model(tmp_path)
    source = tmp_path / "pairs.csv"
    pd.DataFrame(PAIRS, columns=["text", "translation"]).to_csv(
        source, index=False
    )
    recipe = {
        "format_version": 1, "target": "translation", "task": "none",
        "steps": [],
        "item_steps": [{"op": "pretrained_tokenizer", "model": str(saved),
                        "length": 6}],
        "target_steps": [{"op": "pretrained_tokenizer",
                          "model": str(saved), "length": 6}],
        "split": {"method": "random", "valid": 0.25, "test": 0.0, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(source, text_column="text"), recipe, dataset)
    written = yaml.safe_load((dataset / "recipe.yaml").read_text("utf-8"))
    state = written["target_steps"][-1]["state"]
    assert state["prefix"] == [0] and state["eos"] == 2

    # 入力の文は 2 つの入力に, 文を出す側の入力は始まりの番号から
    spec = pair_spec(saved, 6, 6)
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    inputs = {
        "input_ids": {"source": "items", "row": 0},
        "attention_mask": {"source": "items", "row": 1},
        "decoder_input_ids": {"source": "state",
                              "prepend": list(state["prefix"])},
    }
    make_bundle(
        path, spec, dataset, weights, form="text", role="predict",
        inputs=inputs, pretrained={},
        procedure={"name": "greedy", "steps": 4, "seed": 0,
                   "options": {"eos": 2}}
    )
    bundle = load_bundle(path)
    assert bundle.kind == "text" and bundle.state_start == "prepend"

    # 手で始まりの番号から 1 つずつ足した並び (全ての件が終わりの番号を
    # 出したら止める) と同じで, 始まりの番号は文に残さない
    frame = pd.DataFrame({"text": ["good morning", "cat"]})
    result = predict(path, frame)
    items = np.stack(
        [bundle.dataset.transform_item(t) for t in frame["text"]]
    )
    model = bundle.model()
    state_ids = torch.zeros((2, 1), dtype=torch.long)
    with torch.no_grad():
        for _ in range(4):
            logits = model(
                torch.from_numpy(items[:, 0]), torch.from_numpy(items[:, 1]),
                state_ids
            )
            step = logits[:, -1].argmax(dim=1, keepdim=True)
            state_ids = torch.cat([state_ids, step], dim=1)
            if bool((state_ids[:, 1:] == 2).any(dim=1).all()):
                break
    rows = [[int(v) for v in row] for row in state_ids]
    expected_tokens = [" ".join(str(v) for v in row) for row in rows]
    words = {v: k for k, v in PAIR_VOCAB.items()}
    expected = []
    for row in rows:
        body = row[1:]
        body = body[:body.index(2)] if 2 in body else body
        expected.append(" ".join(
            words[v] for v in body if v not in (0, 1, 2)
        ))
    assert result["tokens"].tolist() == expected_tokens
    assert result["prediction"].tolist() == expected
    assert len(set(expected)) == 2

    # 始まりの番号が無ければ読み込みで止める
    file = path / "inference.yaml"
    info = yaml.safe_load(file.read_text("utf-8"))
    info["inputs"]["decoder_input_ids"]["prepend"] = []
    file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError, match="prepend"):
        load_bundle(path)


def test_ctc_collapse() -> None:
    """
    続く同じ番号を 1 つにしてから空白の番号を除き, 空白を挟んだ同じ番号は
    2 つ残すことを確かめる関数

    Returns
    ----------
    None
    """
    from ml_inference import ctc_collapse

    assert ctc_collapse([5, 5, 0, 5, 6, 6, 0, 0], 0) == [5, 5, 6]
    assert ctc_collapse(np.array([0, 0, 7, 7]), 0) == [7]
    assert ctc_collapse([], 3) == []
    for blank in (-1, 1.0, True, None):
        with pytest.raises(ValueError, match="blank"):
            ctc_collapse([1], blank)  # type: ignore[arg-type]


# 文字の CTC の語彙 (0 は空白を兼ねる詰め物, 4 は語の区切り)
CTC_WORDS = ["<pad>", "<s>", "</s>", "<unk>", "|", *"abcdefghijklmnop"]


def save_tiny_ctc_model(root: Path) -> Path:
    """
    層を 1 つにした wav2vec2 の CTC のモデル, 文字の tokenizer, 特徴の
    抽出器を手元に保存する関数 (ネットワークを使わない)

    Parameters
    ----------
    root: Path
        保存先の親のディレクトリ

    Returns
    ----------
    saved: Path
        モデル, tokenizer, 特徴の抽出器を保存したディレクトリ
    """
    # 語の表から作った tokenizer と, 乱数の重みの小さな Wav2Vec2ForCTC
    import json

    import transformers

    saved = root / "tiny-ctc"
    saved.mkdir()
    (saved / "vocab.json").write_text(
        json.dumps({word: k for k, word in enumerate(CTC_WORDS)}), "utf-8"
    )
    transformers.Wav2Vec2CTCTokenizer(
        str(saved / "vocab.json")
    ).save_pretrained(saved)
    transformers.Wav2Vec2FeatureExtractor(
        return_attention_mask=False, do_normalize=True
    ).save_pretrained(saved)
    config = transformers.Wav2Vec2Config(
        vocab_size=len(CTC_WORDS), hidden_size=8, num_hidden_layers=1,
        num_attention_heads=1, intermediate_size=8, conv_dim=(8, 8),
        conv_kernel=(10, 3), conv_stride=(5, 2), num_conv_pos_embeddings=4,
        num_conv_pos_embedding_groups=1, pad_token_id=0,
        architectures=["Wav2Vec2ForCTC"]
    )
    torch.manual_seed(0)
    transformers.Wav2Vec2ForCTC(config).save_pretrained(saved)

    return saved


def test_ctc_text(tmp_path: Path) -> None:
    """
    tokenizer の縮め方を効かせずに文に戻し, 正解の文は縮めず, 空白の番号を
    渡した出力だけを縮めることを確かめる関数 (transformers が無ければ
    飛ばす. ネットワークを使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # Wav2Vec2CTCTokenizer の decode の既定は hello を helo にする
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    saved = save_tiny_ctc_model(tmp_path)
    tokenizer = AutoTokenizer.from_pretrained(saved)
    label = tokenizer("hello hello")["input_ids"]
    assert tokenizer.decode(label, skip_special_tokens=True) == "helo helo"
    assert pretrained_text(label, tokenizer) == "hello hello"

    # 刻みごとの出力は空白の番号を渡して縮める. eos が None でもよい
    h, e, l, o = (CTC_WORDS.index(c) for c in "helo")
    frames = [0, h, h, e, 0, l, l, 0, l, o, 4, 4, 0, h, 0]
    assert pretrained_text(frames, tokenizer, eos=None, blank=0) == "hello h"
    assert pretrained_text([0, 1, 2, 2, 3], FakeTokenizer(), blank=0) == (
        "abc"
    )


def write_ctc_sounds(root: Path, texts: list[str]) -> None:
    """
    16 kHz の短い音と, 音ごとの正解の文を書いた metadata.csv を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    texts: list[str]
        音ごとの正解の文

    Returns
    ----------
    None
    """
    # 長さと音の高さを変えた正弦波
    import wave

    root.mkdir(parents=True)
    lines = ["file_name,text"]
    for index, text in enumerate(texts):
        times = np.arange(2000 + 300 * index) / 16000
        numbers = np.round(
            0.5 * np.sin(2 * np.pi * (200 + 50 * index) * times) * 32767
        )
        with wave.open(str(root / f"{index}.wav"), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(numbers.astype("<i2").tobytes())
        lines.append(f"{index}.wav,{text}")
    (root / "metadata.csv").write_text("\n".join(lines) + "\n", "utf-8")


def test_ctc_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    CTC のモデルの推論パッケージが, 手順の無い文の出力を受け, 出力の設定の
    空白の番号で縮めてから文に戻すことを確かめる関数 (transformers が
    無ければ飛ばす. ネットワークを使わない)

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
    # 正解の文の手順は戻し方 ctc と空白の番号を残す
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    saved = save_tiny_ctc_model(tmp_path)
    texts = ["abc", "bad cab", "face", "dog", "egg", "fig", "hop", "ink"]
    write_ctc_sounds(tmp_path / "sounds", texts)
    recipe = {
        "format_version": 1, "target": "text",
        "item_steps": [{"op": "resample", "rate": 16000},
                       {"op": "pretrained_feature_extractor",
                        "model": str(saved), "seconds": 0.25}],
        "target_steps": [{"op": "pretrained_tokenizer",
                          "model": str(saved), "length": 8}],
        "split": {"method": "random", "valid": 0.25, "test": 0.0, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(tmp_path / "sounds"), recipe, dataset)
    written = yaml.safe_load((dataset / "recipe.yaml").read_text("utf-8"))
    state = written["target_steps"][-1]["state"]
    assert state["decoding"] == "ctc" and state["eos"] is None

    # 手順を持たず, 出力の設定に空白の番号を書く
    spec = {
        "format_version": 1,
        "inputs": {"input_values": {"shape": [2, 4000],
                                    "dtype": "float32"}},
        "nodes": {"ctc": {
            "unit": "hf.AutoModelForCTC",
            "params": {"model_name": str(saved), "local_files_only": True},
            "inputs": {"input_values": "input_values"},
        }},
        "outputs": {"logits": "ctc:logits"},
    }
    weights = save_weights(spec, tmp_path / "w.pt")
    path = tmp_path / "bundle"
    info = make_bundle(
        path, spec, dataset, weights, form="text", role="predict",
        pretrained={}, output_options={"blank": state["blank"]}
    )
    assert info["output"] == {"form": "text", "blank": 0}
    assert info["format_version"] == 20 and info["procedure"] is None

    # 文は番号の列 (刻みごとの最も大きい番号. 縮めない) を縮めて戻した
    # もの
    from ml_inference import ctc_collapse

    result = predict(path, tmp_path / "sounds")
    assert len(result) == len(texts)
    tokenizer = AutoTokenizer.from_pretrained(saved)
    tokens = [[int(v) for v in row.split()] for row in result["tokens"]]
    assert any(len(ctc_collapse(row, 0)) < len(row) for row in tokens)
    expected = [pretrained_text(row, tokenizer, blank=0) for row in tokens]
    assert result["prediction"].tolist() == expected

    # 空白の番号とバージョン 20 はセットで, 片方だけなら読み込みで止まる
    file = path / "inference.yaml"
    written_info = yaml.safe_load(file.read_text("utf-8"))
    for version, output in ((19, {"form": "text", "blank": 0}),
                            (20, {"form": "text"})):
        file.write_text(yaml.safe_dump(
            {**written_info, "format_version": version, "output": output},
            allow_unicode=True
        ), "utf-8")
        with pytest.raises(ValueError, match="output.blank"):
            load_bundle(path)

    # レシピの戻し方と空白の番号が食い違えば, 作る前に止める (自動では
    # 埋めない)
    for options, match in (({}, "blank \\(0\\) を書いて"),
                           ({"blank": 3}, "blank 3 が")):
        with pytest.raises(ValueError, match=match):
            make_bundle(
                tmp_path / "bad", spec, dataset, weights, form="text",
                role="predict", pretrained={}, output_options=options
            )
    recipe_file = dataset / "recipe.yaml"
    written["target_steps"][-1]["state"]["decoding"] = "autoregressive"
    recipe_file.write_text(yaml.safe_dump(written, allow_unicode=True),
                           "utf-8")
    with pytest.raises(ValueError, match="CTC の戻し方ではない"):
        make_bundle(
            tmp_path / "bad", spec, dataset, weights, form="text",
            role="predict", pretrained={}, output_options={"blank": 0}
        )
    del written["target_steps"]
    recipe_file.write_text(yaml.safe_dump(written, allow_unicode=True),
                           "utf-8")
    assert make_bundle(
        tmp_path / "plain", spec, dataset, weights, form="text",
        role="predict", pretrained={}, output_options={"blank": 0}
    )["format_version"] == 20

    # 空白の番号は text の出力だけで, 0 以上の整数
    for options, form, match in (({"blank": -1}, "text", "0 以上"),
                                 ({"blank": 0}, "class", "text だけ")):
        with pytest.raises(ValueError, match=match):
            make_bundle(
                tmp_path / "bad", spec, dataset, weights, form=form,
                role="predict", pretrained={}, output_options=options
            )
