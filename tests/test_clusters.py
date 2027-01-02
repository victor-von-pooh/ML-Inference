# 1 件ごとの特徴をグループに分け, 挙げた 2 組が離れているかを測る関数
import warnings

import numpy as np
import pandas as pd
import pytest

from ml_inference import compare_sets, split_clusters
from ml_inference.clusters import (
    LEFT_OUT, adjusted_rand, best_count, made_together, silhouette
)


def make_values(
    sizes: tuple[int, ...], width: int = 20, gap: float = 8.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    グループに分かれる特徴を作る関数

    Parameters
    ----------
    sizes: tuple[int, ...]
        グループごとの件数
    width: int = 20
        特徴の数
    gap: float = 8.0
        グループの中心のばらつき (件のばらつきは 1)
    seed: int = 0
        乱数の種

    Returns
    ----------
    made: tuple[np.ndarray, np.ndarray]
        (件数, 特徴) の値と, 件ごとの本当のグループの番号
    """
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    centers = rng.normal(0, gap, (len(sizes), width))
    values = centers[truth] + rng.normal(0, 1, (len(truth), width))
    made = (values.astype(np.float32), truth)

    return made


def test_clusters_are_found() -> None:
    """
    本当のグループの数と分け方を見つけ, 件の多い順に番号を付けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, truth = make_values((30, 90, 60, 20))

    # 桁違いに大きい特徴と, どの件でも同じ特徴が混ざった表
    noise = np.random.default_rng(1).normal(0, 1e4, (len(values), 1))
    values = np.hstack([values, noise, np.ones((len(values), 1))])
    values[5] = np.nan
    told: list[tuple[int, int]] = []
    found = split_clusters(
        values, progress=lambda *given: told.append(given)
    )
    assert len(found.centers) == 4 and told[-1] == (11, 11)
    assert found.stable
    assert found.labels[5] == LEFT_OUT and np.isnan(found.distance[5])
    rest = np.arange(len(values)) != 5
    assert adjusted_rand(found.labels[rest], truth[rest]) == 1.0
    sizes = np.bincount(found.labels[rest])
    assert sizes.tolist() == sorted(sizes, reverse=True)
    chosen = next(item for item in found.tried if item["count"] == 4)
    assert chosen["stability"] == pytest.approx(1)
    assert chosen["silhouette"] == max(
        item["silhouette"] for item in found.tried
    )

    # 新しい件の割り当てと, 同じ種での分け直し
    labels, distance = found.assign(values[:40] + 0.01)
    np.testing.assert_array_equal(labels, found.labels[:40])
    assert np.isnan(distance[5]) and np.isfinite(np.delete(distance, 5)).all()
    again = split_clusters(values)
    np.testing.assert_array_equal(again.labels, found.labels)


@pytest.mark.parametrize("count", [6, 8, 10, 12])
def test_many_clusters_are_found(count: int) -> None:
    """
    グループが多くても, 数と分け方を見つけることを確かめる関数

    Parameters
    ----------
    count: int
        本当のグループの数

    Returns
    ----------
    None
    """
    for seed in range(3):
        values, truth = make_values((40,) * count, seed=seed)
        found = split_clusters(values, seed=seed)
        assert len(found.centers) == count
        assert adjusted_rand(found.labels, truth) == 1.0


def test_constant_feature_does_not_move_new_items() -> None:
    """
    どの件でも同じ値の列が, 新しい件の割り当てを壊さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0.1 は, 足して割ると丸め誤差の標準偏差が残る値
    values, _ = make_values((30, 30))
    values = np.hstack([values, np.full((60, 1), 0.1)]).astype(np.float64)
    assert values[:, -1].std() > 0
    found = split_clusters(values, [2])
    assert found.scale[-1] == 1.0
    moved = values.copy()
    moved[:, -1] += 1e-6
    np.testing.assert_array_equal(found.assign(moved)[0], found.labels)


def test_data_without_clusters() -> None:
    """
    はっきりしたグループの無い件を分けたことが分かることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = np.random.default_rng(0).normal(0, 1, (200, 20))
    found = split_clusters(values, range(3, 8))
    assert not found.stable
    assert all(item["stability"] < 0.8 for item in found.tried)

    # 違う特徴の件が足りない表
    with pytest.raises(ValueError, match="同じ特徴の件ばかり"):
        split_clusters(np.ones((30, 4)))
    two = np.repeat([[0.0, 1.0], [1.0, 0.0]], 15, axis=0)
    assert [item["count"] for item in split_clusters(two).tried] == [2]
    with pytest.raises(ValueError, match="3 つのグループに分けられません"):
        split_clusters(two, [3, 4])


def test_infinite_values_are_left_out() -> None:
    """
    無限大を含む件を, 警告を出さずに, 分けないで残すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, _ = make_values((20, 20))
    values[3, 0] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = split_clusters(values, [2])
    assert found.labels[3] == LEFT_OUT and (found.labels >= 0).sum() == 39


def test_count_can_be_chosen() -> None:
    """
    グループの数を 1 つだけ渡すと, その数に分けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, _ = make_values((40, 40))
    found = split_clusters(values, [3])
    assert sorted(set(found.labels)) == [0, 1, 2]
    assert [item["count"] for item in found.tried] == [3]

    # 件数より多い候補の除外
    small = split_clusters(values[:5])
    assert [item["count"] for item in small.tried] == [2, 3, 4]


def test_best_count() -> None:
    """
    分け直しても同じになる数を先に選ぶことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tried = [
        {"count": 2, "stability": 0.9, "silhouette": 0.2},
        {"count": 3, "stability": 0.85, "silhouette": 0.4},
        {"count": 4, "stability": 0.5, "silhouette": 0.9},
    ]
    assert best_count(tried) == 3
    assert best_count(tried[2:]) == 4
    assert best_count([{**item, "stability": item["stability"] - 0.3}
                       for item in tried]) == 2


def test_scores_match_the_definitions() -> None:
    """
    調整ランド指数とシルエット係数が, 定義どおりの値になることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 番号の付け方だけが違う分け方と, 本当に違う分け方
    first = np.array([0, 0, 1, 1])
    assert adjusted_rand(first, np.array([5, 5, 2, 2])) == 1.0
    assert adjusted_rand(first, np.array([0, 0, 1, 2])) == pytest.approx(4 / 7)
    assert adjusted_rand(first, np.array([0, 1, 0, 1])) == pytest.approx(-0.5)

    # 1 件ずつの, 自分のグループまでと, 最も近い別のグループまでの平均の距離の比較
    values, truth = make_values((6, 5, 1), width=3, gap=2)
    distance = np.linalg.norm(values[:, None] - values[None, :], axis=2)
    scores = []
    for row, own in enumerate(truth):
        others = np.arange(len(truth)) != row
        if not (others & (truth == own)).any():
            scores.append(0.0)
            continue
        inside = distance[row, others & (truth == own)].mean()
        outside = min(distance[row, truth == other].mean()
                      for other in set(truth) - {own})
        scores.append((outside - inside) / max(outside, inside))
    assert silhouette(values.astype(float), truth) == pytest.approx(
        np.mean(scores), abs=1e-5
    )


def test_sets_apart_and_mixed() -> None:
    """
    離れた 2 組と混ざった 2 組を見分けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, truth = make_values((40, 160))
    found = split_clusters(values, [2])
    points = found.points(values)
    first, second = np.flatnonzero(truth == 0), np.flatnonzero(truth == 1)
    result = compare_sets(points, first, second, found.labels)
    assert result["apart"] is True and result["same"] == 1.0
    assert result["counts"] == result["units"] == [40, 160]
    assert result["clusters"] == [{1: 40}, {0: 160}]

    # 1 つのグループの中の, 件数の違う 2 組
    mixed = compare_sets(points, second[:20], second[20:])
    assert mixed["apart"] is False and "clusters" not in mixed
    assert mixed["same"] == pytest.approx(0.5, abs=0.1)
    assert mixed["chance"] == pytest.approx(0.5, abs=0.05)
    assert mixed["chance"] < mixed["chance_high"] < 0.7


def test_small_sets() -> None:
    """
    件の少ない組でも離れていれば 1 になり, 特徴の無い件を数えないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, truth = make_values((4, 60))
    points = split_clusters(values, [2]).points(values)
    first, second = np.flatnonzero(truth == 0), np.flatnonzero(truth == 1)
    points[second[0]] = np.nan
    result = compare_sets(points, first, second)
    assert result["near"] == 3 and result["same"] == 1.0
    assert result["counts"] == [4, 59] and result["apart"] is True


def test_items_made_together_are_left_out() -> None:
    """
    同じアルバムの件だけが近い 2 組を, 離れているとしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 組とは関係が無く, 互いに離れた 10 のアルバム
    values, album = make_values((12,) * 10, gap=3)
    points = split_clusters(values, [2]).points(values)
    first, second = np.flatnonzero(album < 5), np.flatnonzero(album >= 5)
    assert compare_sets(points, first, second)["apart"] is True
    names = [f"album {number}" for number in album]
    result = compare_sets(points, first, second, together=names)
    assert result["apart"] is False and result["units"] == [5, 5]

    # 組の全ての件が 1 つのアルバムの場合
    with pytest.raises(ValueError, match="比べる件が残りません"):
        compare_sets(points, np.flatnonzero(album == 0), second,
                     together=names)


def test_few_albums_are_not_decided() -> None:
    """
    アルバムが少なくて偶然でないと言い切れないときは, 決めないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 組ごとに離れていて, アルバムの違いは小さい表
    values, side = make_values((60, 60))
    points = split_clusters(values, [2]).points(values)
    first, second = np.flatnonzero(side == 0), np.flatnonzero(side == 1)
    order = np.empty(len(side), dtype=int)
    order[first], order[second] = np.arange(60), np.arange(60)
    for albums, apart in ((2, None), (4, None), (5, True), (12, True)):
        names = [f"{a} {b % albums}" for a, b in zip(side, order)]
        result = compare_sets(points, first, second, together=names)
        assert result["same"] == 1.0 and result["apart"] is apart
        assert result["units"] == [albums, albums]

    # アルバムが少なく, 割合も足りない 2 組
    mixed = compare_sets(points, first[::2], first[1::2], together=[
        f"{row % 2} {row % 4}" for row in range(len(side))
    ], wanted=np.float64(0.8))
    assert mixed["same"] < 0.8 and mixed["apart"] is False


def test_unrelated_albums_are_rarely_apart() -> None:
    """
    組と関係の無いアルバムの違いを, 離れているとしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    told = []
    for seed in range(40):
        values, album = make_values((8,) * 10, width=4, gap=2, seed=seed)
        points = split_clusters(values, [2]).points(values)
        told.append(compare_sets(
            points, np.flatnonzero(album < 5), np.flatnonzero(album >= 5),
            together=[str(number) for number in album], wanted=0.5
        )["apart"])
    assert None not in told and sum(told) <= 2


def test_names_of_items_made_together() -> None:
    """
    アルバムの名前を件の順に読み, 名前の無い件を別の物とみなすことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    names = ["a", "b", "a", None, float("nan"), pd.NA, "", " "]
    made = made_together(names, len(names))
    assert made[0] == made[2] and len(set(made)) == len(names) - 1

    # 並べ替えて番号の順が変わった表の列
    column = pd.Series(names, index=range(len(names))[::-1])
    np.testing.assert_array_equal(made_together(column, len(names)), made)
    with pytest.raises(ValueError, match="8 件分を渡して.*今は 7 件分"):
        made_together(names[1:], len(names))


def test_wrong_requests_stop() -> None:
    """
    使えない頼み方を, 直し方の分かる文で断ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, _ = make_values((20, 20))
    for given, counts, told in (
        (values[0], [2], "表で渡して"), (values, [], "2 以上の整数"),
        (values, [1, 2], "2 以上の整数"),
        (np.full((9, 3), np.nan), [2], "今は 0 件しか"),
        (values[:2], [2], "3 件以上必要です。今は 2 件"),
    ):
        with pytest.raises(ValueError, match=told):
            split_clusters(given, counts)
    found = split_clusters(values, [2])
    for given in (values[:, :1], values[0]):
        with pytest.raises(ValueError, match=r"20\) の表で渡して"):
            found.assign(given)
    points = found.points(values)
    with pytest.raises(ValueError, match="両方の組に入っている"):
        compare_sets(points, [0, 1, 2], [2, 3])
    with pytest.raises(ValueError, match="2 件以上"):
        compare_sets(points, [0], [2, 3])
