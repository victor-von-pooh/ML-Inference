# 1 件ごとの特徴をまとまりに分け, 挙げた 2 組が離れているかを測る関数
import numpy as np
import pytest

from ml_inference import compare_sets, split_clusters
from ml_inference.clusters import (
    LEFT_OUT, adjusted_rand, best_count, silhouette
)


def make_values(
    sizes: tuple[int, ...], width: int = 20, gap: float = 8.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """
    まとまりのある特徴を作る関数

    Parameters
    ----------
    sizes: tuple[int, ...]
        まとまりごとの件数
    width: int = 20
        特徴の数
    gap: float = 8.0
        まとまりの中心のばらつき (件のばらつきは 1)
    seed: int = 0
        乱数の種

    Returns
    ----------
    made: tuple[np.ndarray, np.ndarray]
        (件数, 特徴) の値と, 件ごとの本当のまとまりの番号
    """
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.repeat(np.arange(len(sizes)), sizes))
    centers = rng.normal(0, gap, (len(sizes), width))
    values = centers[truth] + rng.normal(0, 1, (len(truth), width))
    made = (values.astype(np.float32), truth)

    return made


def test_clusters_are_found() -> None:
    """
    本当のまとまりの数と分け方を見つけ, 件の多い順に番号を付けることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values, truth = make_values((30, 90, 60, 20))

    # 桁違いに大きい特徴と, どの件でも同じ特徴が混ざっても変わらない
    noise = np.random.default_rng(1).normal(0, 1e4, (len(values), 1))
    values = np.hstack([values, noise, np.ones((len(values), 1))])
    values[5] = np.nan
    told: list[tuple[int, int]] = []
    found = split_clusters(
        values, progress=lambda *given: told.append(given)
    )
    assert len(found.centers) == 4 and told[-1] == (11, 11)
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

    # 新しい件も同じまとまりに入る. 同じ種なら同じ結果
    labels, distance = found.assign(values[:40] + 0.01)
    np.testing.assert_array_equal(labels, found.labels[:40])
    assert np.isnan(distance[5]) and np.isfinite(np.delete(distance, 5)).all()
    again = split_clusters(values)
    np.testing.assert_array_equal(again.labels, found.labels)


def test_count_can_be_chosen() -> None:
    """
    まとまりの数を 1 つだけ渡すと, その数に分けることを確かめる関数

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

    # 件数より多い候補は試さない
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
    # 番号の付け方が違っても同じ分け方なら 1
    first = np.array([0, 0, 1, 1])
    assert adjusted_rand(first, np.array([5, 5, 2, 2])) == 1.0
    assert adjusted_rand(first, np.array([0, 0, 1, 2])) == pytest.approx(4 / 7)
    assert adjusted_rand(first, np.array([0, 1, 0, 1])) == pytest.approx(-0.5)

    # 1 件ずつ, 自分のまとまりまでと最も近い別のまとまりまでの平均の距離を比べる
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
    assert result["counts"] == [40, 160]
    assert result["clusters"] == [{1: 40}, {0: 160}]

    # 1 つのまとまりの中の 2 組は, 件数が違っても偶然と同じ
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
    # 10 のアルバムは互いに離れていて, 組とは関係が無い
    values, album = make_values((12,) * 10, gap=3)
    points = split_clusters(values, [2]).points(values)
    first, second = np.flatnonzero(album < 5), np.flatnonzero(album >= 5)
    assert compare_sets(points, first, second)["apart"] is True
    names = [f"album {number}" for number in album]
    result = compare_sets(points, first, second, together=names)
    assert result["apart"] is False

    # 組の全ての件が 1 つのアルバムなら測れない
    with pytest.raises(ValueError, match="比べる件が残りません"):
        compare_sets(points, np.flatnonzero(album == 0), second,
                     together=names)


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
        (np.full((9, 3), np.nan), [2], "0 件しかない"),
        (values[:2], [2], "2 件しかない"),
    ):
        with pytest.raises(ValueError, match=told):
            split_clusters(given, counts)
    points = split_clusters(values, [2]).points(values)
    with pytest.raises(ValueError, match="両方の組に入っている"):
        compare_sets(points, [0, 1, 2], [2, 3])
    with pytest.raises(ValueError, match="2 件以上"):
        compare_sets(points, [0], [2, 3])
