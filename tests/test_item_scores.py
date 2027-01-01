import numpy as np
import pytest
import torch
from torch import nn

import ml_inference
from ml_inference import class_rivals, item_scores, value_rivals
from ml_inference.bundle import FORM_KINDS

# ML-Quest の列のテンプレートの相手の呼び方と, value_rivals の相手の種類
RIVAL_KINDS = {"平均値": "mean", "中央値": "median", "最頻値": "mode"}


def skeleton_row_errors(error: torch.Tensor, metric: str) -> torch.Tensor:
    """
    ML-Quest の列のテンプレートの row_errors と同じ式で, 1 件ごとの誤差を求める
    関数

    Parameters
    ----------
    error: torch.Tensor
        予測 - 正解
    metric: str
        mae か rmse

    Returns
    ----------
    values: torch.Tensor
        MAE なら絶対誤差, RMSE なら二乗誤差
    """
    # テンプレートの式のまま
    error = error.double()
    values = error.pow(2) if metric == "rmse" else error.abs()

    return values


def skeleton_column_rivals(known: torch.Tensor, mean: float) -> list:
    """
    ML-Quest の列のテンプレートの column_rivals と同じ式で, 値の相手を決める関数

    Parameters
    ----------
    known: torch.Tensor
        学習用の分割の 1 つの列の値
    mean: float
        その列の学習用の平均

    Returns
    ----------
    rivals: list
        (呼び方, 返す値) の並び
    """
    # テンプレートの式のまま
    known = known.double()
    values, counts = torch.unique(known, return_counts=True)
    found = [("平均値", mean), ("中央値", float(known.median()))]
    if counts.numel() and int(counts.max()) >= 0.1 * known.numel():
        found.append(("最頻値", float(values[counts.argmax()])))
    rivals: list = []
    for label, answer in found:
        if all(abs(answer - value) >= 1e-9 for _, value in rivals):
            rivals.append((label, answer))

    return rivals


def standardized_case(
    y_train: list[float], y_test: list[float], seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    列のテンプレートの save_trivial と同じ手順で, 標準化を戻した予測を作る関数

    Parameters
    ----------
    y_train: list[float]
        学習用の分割の目的の値
    y_test: list[float]
        テスト用の分割の目的の値
    seed: int
        モデルの出力 (標準化した値) の乱数の種

    Returns
    ----------
    case: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]
        学習用の値, 元の単位の予測, テスト用の値, 標準化の中心
    """
    # 中心と幅は学習用の float32 の平均と標準偏差. 予測は float32 で戻す
    train = torch.tensor(y_train, dtype=torch.float32)
    y = torch.tensor(y_test, dtype=torch.float32)
    center, scale = train.mean().item(), train.std().item()
    generator = torch.Generator().manual_seed(seed)
    output = torch.randn(y.shape[0], 1, generator=generator)
    pred = output.squeeze(-1) * scale + center
    case = (train, pred, y, center)

    return case


@pytest.mark.parametrize("metric", ["mae", "rmse"])
@pytest.mark.parametrize("y_train", [
    # 0 が多い値 (最頻値が加わる)
    [0.0, 0.0, 0.0, 0.0, 3.5, 7.25, 0.0, 12.0, 0.0, 1.5],
    # 偶数の件数で値が全て違う (中央値は真ん中の小さい方. 最頻値は無し)
    [float(value) for value in range(1, 13)],
    # 最頻値が中央値と同じ (1 つにまとまる)
    [2.0, 2.0, 2.0, 5.0, 1.0, 9.0, 2.0],
    # 最頻値の候補が同じ数 (小さい値)
    [4.0, 4.0, 1.0, 1.0, 8.0, 3.0, 9.0, 6.0, 7.0, 5.0],
])
def test_values_match_skeleton(metric: str, y_train: list[float]) -> None:
    """
    値の 1 件ごとの数と相手の答えが, 列のテンプレートの式と同じになることを
    確かめる関数

    Parameters
    ----------
    metric: str
        mae か rmse
    y_train: list[float]
        学習用の分割の目的の値

    Returns
    ----------
    None
    """
    # テンプレートの regression_metric_rows と同じく, float64 にしてから引く
    train, pred, y, center = standardized_case(
        y_train, [0.0, 2.5, 1.0, 7.0, 0.0, 11.0], seed=len(y_train)
    )
    expected = skeleton_row_errors(pred.double() - y.double(), metric)
    found = item_scores(metric, pred.numpy(), y.numpy())
    assert found.dtype == np.float64
    assert np.array_equal(found, expected.numpy())

    # 相手の並びと答え. 中心をそのまま渡す
    expected_rivals = [
        (RIVAL_KINDS[label], answer)
        for label, answer in skeleton_column_rivals(train, center)
    ]
    rivals = value_rivals(train.numpy(), center)
    assert rivals == expected_rivals

    # 相手の 1 件ごとの数は, 答えを全ての件の予測にして同じ関数で
    for _, answer in rivals:
        expected = skeleton_row_errors(answer - y.double(), metric)
        constant = np.full(y.shape[0], answer)
        assert np.array_equal(item_scores(metric, constant, y.numpy()),
                              expected.numpy())


def test_value_rivals_rules() -> None:
    """
    値の相手の決まり (中央値, 最頻値の 1 割, 同じ値のまとめ, 平均の既定)
    を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 偶数の件数の中央値は真ん中の小さい方. 1 割に届かない最頻値は無し
    known = np.arange(1.0, 13.0)
    assert value_rivals(known) == [("mean", 6.5), ("median", 6.0)]

    # 0 が 1 割以上なら最頻値の 0 が加わる
    zeros = np.array([0.0] * 3 + list(np.arange(1.0, 28.0)))
    assert ("mode", 0.0) in value_rivals(zeros)

    # 全て同じ値なら相手は平均値の 1 つ
    assert value_rivals(np.full(5, 3.0)) == [("mean", 3.0)]

    # 件が無ければ止まる
    with pytest.raises(ValueError, match="件が無い"):
        value_rivals(np.array([]))


@pytest.mark.parametrize("y_train", [
    # 全てのクラスがある
    [0, 1, 1, 2, 1, 0, 2, 1],
    # 学習用に無いクラス (2) がある. 最頻値の候補が同じ数 (番号の小さい方)
    [1, 0, 1, 0, 3, 3],
])
def test_classes_match_skeleton(y_train: list[int]) -> None:
    """
    分類の 1 件ごとの数と相手の答えが, 列のテンプレートの式と同じになることを
    確かめる関数

    Parameters
    ----------
    y_train: list[int]
        学習用の分割のクラスの番号

    Returns
    ----------
    None
    """
    # モデルの出力は float32 の logits (4 クラス)
    generator = torch.Generator().manual_seed(len(y_train))
    output = torch.randn(7, 4, generator=generator) * 3
    y = torch.tensor([0, 1, 2, 3, 1, 2, 0])
    train = torch.tensor(y_train)

    # accuracy: 当たりと, 最頻値を常に返す相手 (テンプレートの式)
    hits = (output.argmax(dim=1) == y).double()
    answer = int(torch.bincount(train).argmax())
    rivals = class_rivals(train.numpy(), output.shape[1])
    assert rivals["mode"] == answer
    found = item_scores("accuracy", output.numpy(), y.numpy())
    assert np.array_equal(found, hits.numpy())
    share = np.tile(rivals["share"], (y.shape[0], 1))
    found = item_scores("accuracy", share, y.numpy(), kind="probabilities")
    assert np.array_equal(found, (y == answer).double().numpy())

    # cross-entropy: -log p と, 学習用の割合を常に返す相手 (テンプレートの式)
    counts = torch.bincount(train, minlength=output.shape[1])
    expected_share = counts.double() / counts.sum()
    assert np.array_equal(rivals["share"], expected_share.numpy())
    ce = nn.CrossEntropyLoss(reduction="none")
    expected = ce(output.double(), y).numpy()
    found = item_scores("loss", output.numpy(), y.numpy())
    assert np.allclose(found, expected, rtol=1e-12, atol=1e-12)
    expected = (-expected_share.clamp_min(1e-12).log()[y]).numpy()
    found = item_scores("loss", share, y.numpy(), kind="probabilities")
    assert np.allclose(found, expected, rtol=1e-12, atol=1e-12)


def test_probabilities_match_logits() -> None:
    """
    確率の出力の -log p が, 同じ logits の -log p と同じになることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 大きな logits でも桁あふれしない
    logits = np.array([[1000.0, 0.0, -5.0], [0.5, 0.25, 2.0]])
    target = np.array([1, 2])
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability = shifted / shifted.sum(axis=1, keepdims=True)
    from_logits = item_scores("loss", logits, target)
    from_probability = item_scores("loss", probability, target,
                                   kind="probabilities")
    assert np.isfinite(from_logits).all()
    assert from_logits[0] == pytest.approx(1000.0)
    assert from_probability[1] == pytest.approx(from_logits[1])

    # 確率が 0 のクラスは 1e-12 で切る
    assert from_probability[0] == pytest.approx(-np.log(1e-12))


def test_item_scores_errors() -> None:
    """
    求められない指標, 出力の種類, 分類の形で止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 指標, 出力の種類, 出力の形
    with pytest.raises(ValueError, match="position_error"):
        item_scores("position_error", np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="scores"):
        item_scores("loss", np.zeros((2, 2)), np.zeros(2), kind="scores")
    with pytest.raises(ValueError, match="件数, クラスの数"):
        item_scores("accuracy", np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError, match="件が無い"):
        class_rivals(np.array([], dtype=np.int64), 2)


@pytest.mark.parametrize("metric", ["mae", "rmse"])
def test_value_shapes_must_match(metric: str) -> None:
    """
    値の予測と正解の形が違うと, 広げずに止まることを確かめる関数

    Parameters
    ----------
    metric: str
        mae か rmse

    Returns
    ----------
    None
    """
    # (3, 1) と (3,) を広げると (3, 3) になるので止める
    with pytest.raises(ValueError, match="同じ形"):
        item_scores(metric, np.zeros((3, 1)), np.zeros(3))
    with pytest.raises(ValueError, match="同じ形"):
        item_scores(metric, np.zeros(3), np.zeros(4))


@pytest.mark.parametrize("metric", ["accuracy", "loss"])
@pytest.mark.parametrize("target", [
    # 負の番号 (最後のクラスを読んでしまう), 整数でない値, クラスの数以上
    [0, -1], [0.0, 1.7], [0, 3], ["a", "b"],
])
def test_class_labels_checked(metric: str, target: list) -> None:
    """
    分類の正解の番号が, 0 以上でクラスの数より小さい整数でなければ止まる
    ことを確かめる関数

    Parameters
    ----------
    metric: str
        accuracy か loss
    target: list
        誤った正解

    Returns
    ----------
    None
    """
    # 出力は 3 クラス
    with pytest.raises(ValueError, match="正解"):
        item_scores(metric, np.zeros((2, 3)), np.array(target))


def test_class_labels_accepted() -> None:
    """
    整数の値の小数 (1.0 など) の正解は番号として受けることと, 学習用の
    正解の負の番号で相手が止まることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 1.0 は 1 番のクラス
    output = np.array([[0.0, 2.0], [3.0, 0.0]])
    found = item_scores("accuracy", output, np.array([1.0, 1.0]))
    assert np.array_equal(found, [1.0, 0.0])

    # 学習用の正解の負の番号
    with pytest.raises(ValueError, match="0 以上の整数"):
        class_rivals(np.array([0, -1, 1]), 2)


def test_not_finite_values_stop() -> None:
    """
    正解と学習用の値の NaN と inf で止まり, 予測の NaN は数に出すことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 正解と学習用の値
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="有限でない"):
            item_scores("mae", np.zeros(2), np.array([0.0, bad]))
        with pytest.raises(ValueError, match="有限でない"):
            item_scores("accuracy", np.zeros((2, 2)), np.array([0.0, bad]))
        with pytest.raises(ValueError, match="有限でない"):
            value_rivals(np.array([1.0, bad, 2.0]))

    # 予測の NaN はそのまま
    found = item_scores("mae", np.array([np.nan, 1.0]), np.zeros(2))
    assert np.isnan(found[0]) and found[1] == 1.0


def test_public_names() -> None:
    """
    関数と指標の一覧をパッケージの直下から読めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 公開の名前の一覧と, 指標の一覧
    for name in ("item_scores", "class_rivals", "value_rivals",
                 "ITEM_SCORE_METRICS", "CLASS_OUTPUT_KINDS"):
        assert name in ml_inference.__all__
    assert ml_inference.ITEM_SCORE_METRICS == ("accuracy", "loss", "mae",
                                               "rmse")

    # 分類の出力の種類は, 推論パッケージの出力の形 class の種類と同じ
    assert ml_inference.CLASS_OUTPUT_KINDS == FORM_KINDS["class"]
