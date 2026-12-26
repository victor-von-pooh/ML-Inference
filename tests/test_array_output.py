"""
数値の配列の出力 (array) の, 誤差のテスト
"""
import numpy as np
import pytest
import torch

from ml_inference import (
    ARRAY_METRICS, array_errors, error_means, relative_l2_note
)

# 単位の違う 2 つのチャンネル (温度 K と流速 m/s) の名前
CHANNELS = ["temperature", "speed"]


def test_array_errors() -> None:
    """
    1 件ごとの誤差と, 全ての件の値へのまとめ方を確かめる関数

    Returns
    ----------
    None
    """
    # 手で数えられる 2 件 (2 チャンネル, 位置は 2 つ)
    target = np.array([[[3.0, 4.0], [0.0, 0.0]], [[1.0, 1.0], [2.0, 2.0]]])
    gap = np.array([[[1.0, -1.0], [1.0, 1.0]], [[0.0, 0.0], [2.0, -4.0]]])
    errors = array_errors(target + gap, target)
    assert tuple(errors) == ARRAY_METRICS
    assert errors["rmse"] == pytest.approx([1.0, np.sqrt(5.0)])
    assert errors["mae"] == pytest.approx([1.0, 1.5])
    assert errors["relative_l2"] == pytest.approx(
        [2.0 / 5.0, np.sqrt(20.0 / 10.0)]
    )

    # チャンネルごと. 正解が全て 0 のチャンネルは相対 L2 誤差を求められない
    apart = array_errors(target + gap, target, by_channel=True)
    assert apart["rmse"] == pytest.approx(
        np.array([[1.0, 1.0], [0.0, np.sqrt(10.0)]])
    )
    assert np.isnan(apart["relative_l2"][0, 1])
    assert apart["relative_l2"][1] == pytest.approx([0.0, np.sqrt(20 / 8)])

    # RMSE は全ての位置をまとめた値と同じ, 他は件の平均. 求められない件は
    # 平均に入れない
    means = error_means(errors)
    assert means["rmse"] == pytest.approx(np.sqrt((gap ** 2).mean()))
    assert means["mae"] == pytest.approx(np.abs(gap).mean())
    assert means["relative_l2"] == pytest.approx(
        errors["relative_l2"].mean()
    )
    assert error_means(apart)["relative_l2"] == pytest.approx(
        [0.1 * np.sqrt(2), np.sqrt(20 / 8)]
    )
    blank = array_errors(np.ones((2, 1, 3)), np.zeros((2, 1, 3)))
    assert np.isnan(error_means(blank)["relative_l2"])
    assert error_means(blank)["rmse"] == 1.0

    # 勾配を持つテンソルも受ける
    tensor = torch.tensor(target + gap, requires_grad=True)
    assert array_errors(tensor, torch.tensor(target))["mae"] == (
        pytest.approx([1.0, 1.5])
    )

    # 形の違いは, どの軸がどう違うかまで
    zeros = np.zeros((2, 1, 16, 32))
    cases = [
        (zeros, np.zeros((2, 2, 32, 32)),
         r"チャンネルの数が 1 \(正解は 2\)、空間の 1 番目の軸の長さが 16 "
         r"\(正解は 32\)です。"),
        (zeros, np.zeros((3, 1, 16, 32)), r"件の数が 2 \(正解は 3\)"),
        (zeros, np.zeros((2, 1, 16)), r"空間の軸の数が 2 \(正解は 1\)"),
        (np.zeros((2, 3)), np.zeros((2, 3)), "空間"),
        (np.zeros((0, 1, 3)), np.zeros((0, 1, 3)), "件か位置がありません"),
        (zeros * np.nan, zeros, "数でない値"),
    ]
    for estimates, targets, message in cases:
        with pytest.raises(ValueError, match=message):
            array_errors(estimates, targets)


def test_relative_l2_note() -> None:
    """
    0 から離れた値のチャンネルだけを挙げて, 相対 L2 誤差の読み方を述べる
    ことを確かめる関数

    Returns
    ----------
    None
    """
    # 300 K の周りの 20 K の揺れは離れていて, 0 の周りの流速は離れていない
    note = relative_l2_note({"center": [300.0, 0.0], "scale": [20.0, 0.01]},
                            CHANNELS)
    assert note is not None
    assert note.startswith("temperature の値は、") and "speed" not in note
    assert relative_l2_note({"center": [0.0], "scale": [1.0]}, ["a"]) is None
    assert relative_l2_note(None, ["a"]) is None
