# 計算で作る値を, 配布元から読む重みの記録に残し, 読むときに入れ直す決まり
import pytest
import torch

from ml_inference.weights import place_weights, restore_made


@pytest.mark.parametrize("redistributable", [True, False])
def test_made_values_in_records(redistributable: bool) -> None:
    """
    重みをコピーしない画像の公開モデルの記録にだけ, 計算で作った値を残すことと, 読む
    側で値が離れていれば断ることを確かめる関数

    Parameters
    ----------
    redistributable: bool
        重みを再配布できるか (できれば推論パッケージにコピーする)

    Returns
    ----------
    None
    """
    state = {
        "nodes.eye.body.weight": torch.ones(2),
        "nodes.eye.color": torch.eye(3) / 0.224,
        "nodes.eye.base": torch.zeros(3),
        "nodes.eye.pooled": torch.tensor(True),
    }
    info = {"unit": "hf.ImageFeatures", "license": "mit",
            "pinned_revision": "abc", "redistributable": redistributable}
    [record], kept, _ = place_weights(
        {"eye": info}, state, {key: value.clone()
                               for key, value in state.items()},
        True, {"nodes": {"eye": {"unit": "hf.ImageFeatures"}}}
    )
    if redistributable:
        assert record["place"] == "bundle" and "made" not in record
        assert set(kept) == set(state)
        return
    assert record["place"] == "source" and kept == {}

    # 最後の桁だけ違う環境では, 作ったときの値
    there = {key: value.clone() for key, value in state.items()}
    there["nodes.eye.color"] *= 1 + 2 ** -23
    assert not torch.equal(there["nodes.eye.color"], state["nodes.eye.color"])
    restore_made(there, record)
    assert torch.equal(there["nodes.eye.color"], state["nodes.eye.color"])

    # 書き換えた値
    record["made"]["color"][0][0] = 9.0
    with pytest.raises(ValueError, match="color の値が、部品と合いません"):
        restore_made(there, record)
