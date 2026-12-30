# 層の値などの, 1 件ごとの値の並びから答えを読み取る簡単な読み取り器
from typing import Optional

import numpy as np
import pytest
import torch

from ml_inference import probes
from ml_inference.probes import (
    SLOPE, STRENGTHS, Splits, blind_guesses, fit_classes, fit_values,
    fold_numbers, joined_groups, read_out, scaling, strength_losses
)


def names_of(count: int) -> list[str]:
    """
    件の識別子を作る関数

    Parameters
    ----------
    count: int
        件数

    Returns
    ----------
    names: list[str]
        識別子
    """
    names = [f"item{place}" for place in range(count)]

    return names


def test_groups_are_joined() -> None:
    """
    人か中身のどちらかが同じ件を, 間に別の件を挟んでも 1 つのまとまりにし, 名前の
    無い件どうしはつながないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    people = ["a", "b", "a", None, "c", None, "d"]
    marks = [b"1", b"2", b"3", b"2", b"3", b"4", None]
    groups = joined_groups(people, marks)
    assert groups.tolist() == [0, 1, 0, 1, 0, 5, 6]


@pytest.mark.parametrize("seed", range(5))
def test_folds_keep_groups(seed: int) -> None:
    """
    まとまりが組に分かれず, クラスの割合が組でそろい, 件の並びを変えても同じ組にな
    ることを確かめる関数

    Parameters
    ----------
    seed: int
        乱数の種

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(seed)
    count = 200
    people = [f"p{number}" for number in rng.integers(0, 80, count)]
    classes = rng.integers(0, 3, count)
    names = names_of(count)
    numbers = fold_numbers(joined_groups(people), names, classes)
    for person in set(people):
        places = [place for place in range(count) if people[place] == person]
        assert len(set(numbers[places].tolist())) == 1
    assert set(numbers.tolist()) == set(range(5))
    assert np.bincount(numbers).max() <= 2 * np.bincount(numbers).min()

    turn = rng.permutation(count)
    again = fold_numbers(
        joined_groups([people[place] for place in turn]),
        [names[place] for place in turn], classes[turn]
    )
    assert again.tolist() == numbers[turn].tolist()


def test_rare_class_is_in_every_fold() -> None:
    """
    少ないクラスの件も, 全ての組に散らばることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    classes = np.array([1] * 10 + [0] * 190)
    numbers = fold_numbers(np.arange(200), names_of(200), classes)
    assert np.bincount(numbers[:10]).tolist() == [2] * 5


@pytest.mark.parametrize("count, width", [(80, 6), (12, 40)])
def test_values_match_closed_form(count: int, width: int) -> None:
    """
    特徴が件数より多くても少なくても, 重みを小さく保つ最小 2 乗の答えになることを
    確かめる関数

    Parameters
    ----------
    count: int
        件数
    width: int
        特徴の数

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(count, width)), rng.normal(size=count)
    x = x - x.mean(axis=0)
    for strength, (weight, bias) in zip((1.0, 0.01), fit_values(
        torch.from_numpy(x), torch.from_numpy(y), (1.0, 0.01)
    )):
        wanted = np.linalg.solve(
            x.T @ x / count + strength * np.eye(width),
            x.T @ (y - y.mean()) / count
        )
        assert np.allclose(weight[:, 0].numpy(), wanted)
        assert float(bias) == pytest.approx(y.mean())


def test_classes_reach_the_bottom() -> None:
    """
    クラスの式が, 傾きがほぼ 0 になるまで当てはまり, 当てはめに無いクラスの確率は
    0 になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(90, 4)))
    y = torch.from_numpy(rng.choice([0, 1, 3], 90))
    weight, bias = fit_classes(x, y, 5, 0.1, fit_classes(x, y, 5, 1.0))
    assert bias[[2, 4]].tolist() == [-torch.inf] * 2
    known = [0, 1, 3]
    share = torch.softmax(x @ weight[:, known] + bias[known], dim=1)
    hot = torch.stack([(y == code).double() for code in known], dim=1)
    slope = x.T @ (share - hot) / 90 + 0.1 * weight[:, known]
    assert slope.abs().max() < 1e-4
    assert (share - hot).mean(dim=0).abs().max() < 1e-4


def test_still_features_are_dropped() -> None:
    """
    どの件でも同じ特徴は 0 を掛けて消し, ほかの特徴は大きさをそろえることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x = torch.tensor([[1e6, 2.0, 0.0], [1e6 + 1e-4, 4.0, 0.0]],
                     dtype=torch.float64)
    center, factor = scaling(x)
    assert ((x - center) * factor).tolist() == [[0, -1, 0], [0, 1, 0]]


@pytest.mark.parametrize("classes", [None, 3])
def test_reads_what_is_there(classes: int) -> None:
    """
    答えの情報がある特徴からは読み取り, 雑音からは, 中身を見ない答えより良くならな
    いことを確かめる関数

    Parameters
    ----------
    classes: int
        クラスの数 (値なら None)

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    count = 300
    hidden = rng.normal(size=(count, 3))
    truth = hidden[:, 0] if classes is None else hidden.argmax(axis=1)
    known = hidden @ rng.normal(size=(3, 40)) + rng.normal(
        size=(count, 40)
    ) * 0.1
    noise = rng.normal(size=(count, 40))
    numbers = fold_numbers(np.arange(count), names_of(count),
                           None if classes is None else truth)

    def wrong(guesses: np.ndarray) -> float:
        if classes is None:
            share = np.square(guesses - truth).mean()
        else:
            share = (guesses.argmax(axis=1) != truth).mean()
        return float(share)

    blind = wrong(blind_guesses(truth, numbers, classes))
    found = read_out(known, truth, numbers, classes)
    assert wrong(found.guesses) < 0.1 * blind
    assert wrong(read_out(noise, truth, numbers, classes).guesses) > (
        0.9 * blind
    )
    assert len(found.strengths) == 5
    if classes is not None:
        assert np.allclose(found.guesses.sum(axis=1), 1)


@pytest.mark.parametrize("classes", [None, 3])
def test_measured_fold_is_not_seen(classes: Optional[int]) -> None:
    """
    測る組の答えを変えても, その組の当てた答えは 1 つも変わらず, 測る組の 1 件の特
    徴を変えても, ほかの件の答えは変わらないことを確かめる関数

    Parameters
    ----------
    classes: Optional[int]
        クラスの数 (値なら None)

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    x, truth = rng.normal(size=(60, 8)), rng.normal(size=60)
    if classes is not None:
        truth = rng.integers(0, classes, 60)
    numbers = fold_numbers(np.arange(60), names_of(60))
    before = read_out(x, truth, numbers, classes).guesses
    blind = blind_guesses(truth, numbers, classes)
    changed = np.where(numbers == 2, (
        truth + 100 if classes is None else (truth + 1) % classes
    ), truth)
    after = read_out(x, changed, numbers, classes).guesses
    inside = numbers == 2
    assert np.array_equal(before[inside], after[inside])
    assert not np.allclose(before[~inside], after[~inside])
    assert np.array_equal(
        blind[inside], blind_guesses(changed, numbers, classes)[inside]
    )

    # 大きさをそろえる数も, 測る組の特徴を見ずに決める
    moved = x.copy()
    place = np.flatnonzero(inside)[0]
    moved[place] += 50
    after = read_out(moved, truth, numbers, classes).guesses
    others = inside & (np.arange(60) != place)
    assert np.array_equal(before[others], after[others])


@pytest.mark.parametrize("classes", [None, 3])
def test_strength_is_chosen(classes: Optional[int]) -> None:
    """
    雑音では強く, 情報のはっきりした特徴では弱く保つ強さを選び, 強さを 1 つに決め
    ておいたときの最も良い数に近くなることを確かめる関数

    Parameters
    ----------
    classes: Optional[int]
        クラスの数 (値なら None)

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(1)
    hidden = rng.normal(size=(200, 3))
    truth = hidden[:, 0] if classes is None else hidden.argmax(axis=1)
    numbers = fold_numbers(np.arange(200), names_of(200))
    clear = hidden @ rng.normal(size=(3, 30)) + rng.normal(
        size=(200, 30)
    ) * 0.05

    def wrong(guesses: np.ndarray) -> float:
        if classes is None:
            return float(np.square(guesses - truth).mean())
        return float(-np.log(guesses[np.arange(200), truth]).mean())

    noise = read_out(rng.normal(size=(200, 30)), truth, numbers, classes)
    found = read_out(clear, truth, numbers, classes)
    assert min(noise.strengths) > max(found.strengths)
    fixed = [wrong(read_out(clear, truth, numbers, classes, (one,)).guesses)
             for one in (100.0, 1.0, 0.01, 0.0001)]
    assert wrong(found.guesses) < 2 * min(fixed)
    assert wrong(found.guesses) < 0.5 * max(fixed)


def test_folds_choose_their_own_strength(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    組によって良い強さが違うときも, 途中で終えずに組ごとに選び, 選んだ強さの式を
    最後まで当てはめることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(3)
    hidden = rng.normal(size=(60, 10))
    truth = hidden[:, :2].argmax(axis=1)
    x = hidden @ rng.normal(size=(10, 16)) + rng.normal(size=(60, 16)) * 0.1
    numbers = fold_numbers(np.arange(60), names_of(60), truth)
    found = read_out(x, truth, numbers, 2)

    # 強さを 1 つずつ, 始めから細かく当てはめて選んだもの
    monkeypatch.setattr(probes, "ROUGH", SLOPE)
    splits = Splits(torch.from_numpy(x), torch.from_numpy(truth), numbers)
    whole = np.concatenate([
        strength_losses(splits, 2, (one,)) for one in STRENGTHS
    ], axis=1)
    wanted = [STRENGTHS[place] for place in whole.argmin(axis=1)]
    assert min(wanted) < 0.1 * max(wanted)
    assert found.strengths == wanted

    # 答えも, 選んだ強さで始めから細かく当てはめた式と同じ確率
    for fold, strength in enumerate(wanted):
        inside, y, ruler = splits.rest({fold})
        weight, bias = fit_classes(inside, y, 2, strength, None, SLOPE)
        guesses = (splits.scaled(fold, ruler) @ weight + bias).softmax(dim=1)
        assert np.allclose(
            found.guesses[numbers == fold], guesses.numpy(), atol=1e-3
        )


def test_one_strange_item_does_not_decide() -> None:
    """
    ほかの件でほぼ一定の特徴が 1 件だけ大きく外れても, その 1 件の答えが桁違いに外
    れないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    x, truth = rng.normal(size=(100, 5)), rng.normal(size=100)
    x[:, 0] = 1 + rng.normal(size=100) * 1e-4
    x[7, 0] = 1000
    numbers = fold_numbers(np.arange(100), names_of(100))
    found = read_out(x, truth, numbers).guesses
    assert np.abs(found).max() < 5 * np.abs(truth).max()


def test_room_is_left_for_measured_items() -> None:
    """
    当てはめた件の値の幅の 1 つ分外までの件は, 収めずにそのまま当てることを確かめ
    る関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    x = torch.linspace(0, 1, 40, dtype=torch.float64)[:, None]
    x[3], x[17] = 1.9, 5.0
    numbers = np.ones(40, dtype=int)
    numbers[[3, 17]] = 0
    splits = Splits(x, x[:, 0], numbers)
    inside, _, ruler = splits.rest({0})
    low, high = inside.min(), inside.max()
    near, far = splits.scaled(0, ruler)[:, 0]
    assert high < near < high + (high - low)
    assert far == high + (high - low)


def test_quiet_directions_are_read() -> None:
    """
    答えが, ばらつきの小さい向きだけにあるときも読み取ることを確かめる関数. 強い順
    に試すと, 外れはいちど大きくなってから小さくなる

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    loud, truth = rng.normal(size=(200, 20)), rng.integers(0, 2, 200)
    turn = np.linalg.qr(rng.normal(size=(64, 64)))[0]
    quiet = (2 * truth - 1) * 0.1 + rng.normal(size=200) * 0.04
    x = loud @ (turn[:20] * np.linspace(3, 1, 20)[:, None])
    x = x + np.outer(quiet, turn[20]) + rng.normal(size=(200, 64)) * 0.005
    numbers = fold_numbers(np.arange(200), names_of(200), truth)
    found = read_out(x, truth, numbers, 2)
    assert (found.guesses.argmax(axis=1) == truth).mean() > 0.9

    # 良くなる前に, 一度は悪くなる
    totals = strength_losses(Splits(
        torch.from_numpy(x), torch.from_numpy(truth), numbers
    ), 2, STRENGTHS)
    best = totals.argmin(axis=1)
    assert any(totals[fold, :best[fold]].max() > totals[fold, 0]
               for fold in range(len(totals)))


def test_same_person_is_not_a_clue() -> None:
    """
    特徴が人の違いしか表さないデータで, 人をまとめれば当たらず, まとめなければ当た
    ってしまうことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(3)
    people = np.repeat(np.arange(40), 5)
    truth = np.tile([0, 1], 20)[people]
    x = rng.normal(size=(40, 32))[people] + rng.normal(size=(200, 32)) * 0.1
    scores = []
    for groups in (np.arange(200), joined_groups(people.tolist())):
        numbers = fold_numbers(groups, names_of(200), truth)
        found = read_out(x, truth, numbers, 2).guesses.argmax(axis=1)
        scores.append(float((found == truth).mean()))
    assert scores[0] > 0.95
    assert scores[1] < 0.7
