"""
文を出す課題のための, 決まった番号から始める手順, 既製の tokenizer で文に
戻す処理, 文の 1 件ごとの数のテスト
"""
import numpy as np
import pytest
import torch

from ml_inference import (
    fixed_start, make_generator, run_procedure, text_errors, text_rivals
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


def test_audio_text_start_and_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    文でないデータセットでは始まりの番号から生成を始め, 正解の文の手順の
    tokenizer で文に戻すことを確かめる関数

    Returns
    ----------
    None
    """
    from types import SimpleNamespace

    import ml_eda
    from ml_inference.predict import step_placeholder
    from ml_inference.texts import target_texts, target_tokenizer_step

    bundle = SimpleNamespace(kind="audio")
    procedure = {"name": "greedy", "steps": 3, "seed": 0}
    state = step_placeholder(
        bundle, {"source": "state", "prepend": [7, 8]}, {}, 2, procedure
    )
    assert state.tolist() == [[7, 8], [7, 8]]
    with pytest.raises(ValueError, match="prepend"):
        step_placeholder(
            bundle, {"source": "state", "prepend": []}, {}, 2, procedure
        )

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
