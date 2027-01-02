"""
1 件ごとの特徴をまとまりに分け, 挙げた 2 組が離れているかを測る

音声, 画像, 文のどれから取り出した特徴でも使える. まとまりの数は, 分け直しても同じ
分け方になるかと, まとまりどうしが離れているかで決める
"""
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ml_inference.grouping import assign

# まとまりの数の候補
COUNTS = tuple(range(2, 13))

# 分け直したときの一致がこれ以上の数だけを, まとまりの数の候補に残す
STABLE = 0.8

# まとまりの数を比べるときに使う件数の上限 (計算に掛かる時間を抑える)
TRIED_ROWS = 2000

# 分け直す回数と, そのたびに引き直す件の割合
REPEATS = 5
FRACTION = 0.8

# k-means の繰り返しの上限と, 中心の置き方を変える回数
ITERATIONS = 100
INITS = 5

# 2 組を比べるときの, 近い件の数と, 離れているとみなす割合
NEAR = 10
WANTED = 0.8

# 偶然の割合を求めるために, 組を混ぜ直す回数
SHUFFLES = 200

# まとまりに入れなかった件の番号
LEFT_OUT = -1


@dataclass
class Clusters:
    # まとまりの中心 (まとまりの数, 特徴)
    centers: np.ndarray
    # 特徴をそろえるときに引く値と割る値
    mean: np.ndarray
    scale: np.ndarray
    # 件ごとの, まとまりの番号 (特徴の無い件は -1) と中心までの距離
    labels: np.ndarray
    distance: np.ndarray
    # 試したまとまりの数ごとの count, stability, silhouette
    tried: list[dict]

    def points(self, values: np.ndarray) -> np.ndarray:
        """
        特徴を, まとまりを分けたときと同じ大きさにそろえる関数

        Parameters
        ----------
        values: np.ndarray
            (件数, 特徴) の値

        Returns
        ----------
        points: np.ndarray
            そろえた値 (長さは 1. 特徴の無い件は NaN)
        """
        points = scaled(values, self.mean, self.scale)

        return points

    def assign(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        新しい件を, 最も近いまとまりに入れる関数

        Parameters
        ----------
        values: np.ndarray
            (件数, 特徴) の値

        Returns
        ----------
        assigned: tuple[np.ndarray, np.ndarray]
            件ごとの, まとまりの番号 (特徴の無い件は -1) と中心までの距離
        """
        points = self.points(values)
        usable = np.isfinite(points).all(axis=1)
        labels = np.full(len(points), LEFT_OUT)
        distance = np.full(len(points), np.nan)
        if usable.any():
            labels[usable], distance[usable] = assign(
                points[usable], self.centers
            )
        assigned = (labels, distance)

        return assigned


def scaled(
    values: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """
    特徴ごとの大きさをそろえてから, 1 件ごとの長さを 1 にする関数

    公開のモデルの特徴は, 一部の特徴だけが桁違いに大きいことがある

    Parameters
    ----------
    values: np.ndarray
        (件数, 特徴) の値
    mean: np.ndarray
        特徴ごとの平均
    scale: np.ndarray
        特徴ごとの標準偏差

    Returns
    ----------
    points: np.ndarray
        そろえた値
    """
    points = (np.asarray(values, dtype=np.float64) - mean) / scale
    length = np.linalg.norm(points, axis=1, keepdims=True)
    points = points / np.where(length > 0, length, 1.0)

    return points


def kmeans(
    points: np.ndarray, count: int, rng: np.random.Generator,
    inits: int = INITS
) -> np.ndarray:
    """
    k-means でまとまりの中心を求める関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    count: int
        まとまりの数
    rng: np.random.Generator
        中心の始めの置き方の乱数
    inits: int = INITS
        中心の置き方を変える回数

    Returns
    ----------
    centers: np.ndarray
        中心までの二乗距離の和が最も小さかった (まとまりの数, 特徴) の中心
    """
    best, smallest = points[:count], np.inf
    for _ in range(inits):
        centers = spread_centers(points, count, rng)
        for _ in range(ITERATIONS):
            labels, _ = assign(points, centers)

            # 件の無いまとまりの中心は動かさない
            moved = np.stack([
                points[labels == number].mean(axis=0)
                if (labels == number).any() else centers[number]
                for number in range(count)
            ])
            if np.allclose(moved, centers):
                break
            centers = moved
        total = float((assign(points, centers)[1] ** 2).sum())
        if total < smallest:
            best, smallest = centers, total

    return best


def spread_centers(
    points: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    """
    互いに離れた件を, まとまりの中心の始めの位置に選ぶ関数 (k-means++)

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    count: int
        まとまりの数
    rng: np.random.Generator
        選ぶ乱数

    Returns
    ----------
    centers: np.ndarray
        (まとまりの数, 特徴) の値
    """
    chosen = [int(rng.integers(len(points)))]
    closest = ((points - points[chosen[0]]) ** 2).sum(axis=1)
    while len(chosen) < count:
        # 選んだ件から遠いほど選ばれやすい. 全て同じ値なら無作為に選ぶ
        total = closest.sum()
        chosen.append(int(rng.choice(
            len(points), p=closest / total if total > 0 else None
        )))
        closest = np.minimum(
            closest, ((points - points[chosen[-1]]) ** 2).sum(axis=1)
        )
    centers = points[chosen].copy()

    return centers


def silhouette(points: np.ndarray, labels: np.ndarray) -> float:
    """
    まとまりどうしが離れているか (シルエット係数) を求める関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    labels: np.ndarray
        件ごとのまとまりの番号

    Returns
    ----------
    score: float
        -1 から 1 (大きいほど離れている. まとまりが 1 つなら 0)
    """
    numbers, own = np.unique(labels, return_inverse=True)
    if len(numbers) < 2:
        return 0.0
    squared = (points ** 2).sum(axis=1)
    distance = np.sqrt(np.maximum(
        squared[:, None] + squared[None, :] - 2 * points @ points.T, 0.0
    ))

    # 自分のまとまりの他の件までの平均と, 最も近い別のまとまりの件までの平均
    member = own[:, None] == np.arange(len(numbers))
    sums, sizes = distance @ member, member.sum(axis=0)
    rows = np.arange(len(points))
    inside = sums[rows, own] / np.maximum(sizes[own] - 1, 1)
    means = sums / sizes
    means[rows, own] = np.inf
    outside = means.min(axis=1)
    scores = (outside - inside) / np.maximum(
        np.maximum(inside, outside), 1e-12
    )

    # 1 件だけのまとまりは 0 と決まっている
    scores[sizes[own] == 1] = 0.0
    score = float(scores.mean())

    return score


def adjusted_rand(first: np.ndarray, second: np.ndarray) -> float:
    """
    2 通りの分け方の一致 (調整ランド指数) を求める関数

    Parameters
    ----------
    first: np.ndarray
        件ごとのまとまりの番号
    second: np.ndarray
        件ごとのまとまりの番号 (番号の付け方は first と違ってよい)

    Returns
    ----------
    score: float
        1 なら同じ分け方, 0 なら偶然と同じ
    """
    rows = np.unique(first, return_inverse=True)[1]
    columns = np.unique(second, return_inverse=True)[1]
    table = np.zeros((rows.max() + 1, columns.max() + 1))
    np.add.at(table, (rows, columns), 1)

    def pairs(counts: Any) -> float:
        total = float((counts * (counts - 1) / 2).sum())
        return total

    same, every = pairs(table), pairs(np.array([len(rows)]))
    left, right = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
    expected = left * right / every if every else 0.0
    most = (left + right) / 2
    score = 1.0 if most == expected else (same - expected) / (most - expected)

    return score


def stability(
    points: np.ndarray, count: int, rng: np.random.Generator
) -> float:
    """
    件を引き直して分け直したときに, 同じ分け方になるかを求める関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    count: int
        まとまりの数
    rng: np.random.Generator
        件を引き直す乱数

    Returns
    ----------
    score: float
        分け直した結果どうしの一致 (調整ランド指数) の平均
    """
    size = max(count, int(len(points) * FRACTION))
    found = [
        assign(points, kmeans(
            points[rng.choice(len(points), size, replace=False)], count, rng
        ))[0] for _ in range(REPEATS)
    ]
    score = float(np.mean([
        adjusted_rand(found[i], found[j])
        for i in range(REPEATS) for j in range(i)
    ]))

    return score


def best_count(tried: Sequence[dict]) -> int:
    """
    試した中から, まとまりの数を選ぶ関数

    Parameters
    ----------
    tried: Sequence[dict]
        数ごとの count, stability, silhouette

    Returns
    ----------
    count: int
        分け直しても同じになる数のうち, まとまりどうしが最も離れている数 (同じに
        なる数が無ければ, 最も同じになりやすい数)
    """
    stable = [item for item in tried if item["stability"] >= STABLE]
    best = (
        max(stable, key=lambda item: item["silhouette"]) if stable
        else max(tried, key=lambda item: item["stability"])
    )
    count = int(best["count"])

    return count


def split_clusters(
    values: np.ndarray, counts: Sequence[int] = COUNTS, seed: int = 0,
    progress: Optional[Callable[[int, int], None]] = None
) -> Clusters:
    """
    1 件ごとの特徴をまとまりに分ける関数

    Parameters
    ----------
    values: np.ndarray
        (件数, 特徴) の値 (NaN のある件は分けずに残す)
    counts: Sequence[int] = COUNTS
        まとまりの数の候補 (1 つだけ渡すと, その数に分ける)
    seed: int = 0
        乱数の種
    progress: Optional[Callable[[int, int], None]] = None
        試した数と候補の数を受け取る関数

    Returns
    ----------
    clusters: Clusters
        まとまり

    Raises
    ----------
    ValueError
        候補が正しくない場合と, 特徴のある件が足りない場合
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("特徴は (件数, 特徴の数) の表で渡してください。")
    counts = sorted(set(counts))
    if not counts or counts[0] < 2:
        raise ValueError("まとまりの数の候補は 2 以上の整数にしてください。")
    usable = np.isfinite(values).all(axis=1)
    if usable.sum() <= counts[0]:
        raise ValueError(
            f"特徴のある件が {int(usable.sum())} 件しかないので、{counts[0]} つの"
            "まとまりに分けられません。データを増やしてください。"
        )
    counts = [count for count in counts if count < usable.sum()]

    # 特徴ごとの大きさ. どの件でも同じ値の特徴は 0 のままにする
    mean, scale = values[usable].mean(axis=0), values[usable].std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    points = scaled(values[usable], mean, scale)

    # まとまりの数ごとに, 一部の件で分け直して比べる
    rng = np.random.default_rng(seed)
    part = points
    if len(part) > TRIED_ROWS:
        part = part[rng.choice(len(part), TRIED_ROWS, replace=False)]
    tried = []
    for number, count in enumerate(counts):
        labels, _ = assign(part, kmeans(part, count, rng))
        tried.append({
            "count": int(count), "stability": stability(part, count, rng),
            "silhouette": silhouette(part, labels)
        })
        if progress is not None:
            progress(number + 1, len(counts))

    # 選んだ数で全ての件を分け, 件の多い順に番号を付ける
    centers = kmeans(points, best_count(tried), rng)
    sizes = np.bincount(assign(points, centers)[0], minlength=len(centers))
    clusters = Clusters(
        centers[np.argsort(-sizes, kind="stable")], mean, scale,
        np.zeros(0), np.zeros(0), tried
    )
    clusters.labels, clusters.distance = clusters.assign(values)

    return clusters


def compare_sets(
    points: np.ndarray, first: Sequence[int], second: Sequence[int],
    labels: Optional[np.ndarray] = None,
    together: Optional[Sequence[Any]] = None, near: int = NEAR,
    wanted: float = WANTED, seed: int = 0
) -> dict:
    """
    挙げた 2 組の件が, 特徴の上で離れているかを測る関数

    組の中の 1 件ごとに, 2 組の中で最も近い件のうち何割が同じ組かを数える. 離れて
    いれば 1, 混ざっていれば偶然の割合に近づく

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値 (Clusters.points の結果)
    first: Sequence[int]
        1 つ目の組の件の位置
    second: Sequence[int]
        2 つ目の組の件の位置
    labels: Optional[np.ndarray] = None
        件ごとのまとまりの番号 (渡すと, 組ごとにどのまとまりに入ったかも返す)
    together: Optional[Sequence[Any]] = None
        件ごとの, 一緒に作られた物の名前 (アルバムなど. 名前が同じ件は近くて当然な
        ので数えない)
    near: int = NEAR
        1 件ごとに見る, 近い件の数 (同じ組の件がそれより少なければ, その数まで減らす)
    wanted: float = WANTED
        離れているとみなす割合
    seed: int = 0
        偶然の割合を求める乱数の種

    Returns
    ----------
    result: dict
        same (同じ組の割合), sides (組ごとの割合), chance (組を混ぜたときの割合の平
        均), chance_high (混ぜた 100 回のうち 99 回が届かない割合), apart (離れて
        いるか), counts (使った件数), near, wanted, clusters (組ごとの, まとまりの
        番号から件数)

    Raises
    ----------
    ValueError
        両方の組に入っている件がある場合と, 比べる件が足りない場合
    """
    if set(map(int, first)) & set(map(int, second)):
        raise ValueError(
            "両方の組に入っている件があります。どちらか 1 つの組にしてください。"
        )
    sides = [usable_rows(points, rows) for rows in (first, second)]
    if min(map(len, sides)) < 2:
        raise ValueError(
            "離れているかを測るには、特徴のある件がそれぞれの組に 2 件以上必要です。"
        )
    rows = np.concatenate(sides)
    side = np.repeat([0, 1], [len(part) for part in sides])

    # 近い順の並び. 自分と, 一緒に作られた件は除く
    found = points[rows]
    alike = found @ found.T
    barred = np.eye(len(rows), dtype=bool)
    if together is not None:
        names = np.array([str(together[row]) for row in rows])
        barred |= names[:, None] == names[None, :]
    alike[barred] = -np.inf
    partners = ((side[:, None] == side[None, :]) & ~barred).sum(axis=1)
    if partners.min() < 1:
        raise ValueError(
            "一緒に作られた件を除くと、同じ組に比べる件が残りません。組に件を足して"
            "ください。"
        )
    near = min(near, int(partners.min()))
    order = np.argsort(-alike, axis=1, kind="stable")[:, :near]

    shares = near_shares(side, order)
    rng = np.random.default_rng(seed)
    mixed = np.array([
        near_shares(rng.permutation(side), order).mean()
        for _ in range(SHUFFLES)
    ])
    same, high = float(shares.mean()), float(np.quantile(mixed, 0.99))
    result = {
        "same": same, "sides": shares.tolist(),
        "chance": float(mixed.mean()), "chance_high": high,
        "apart": bool(same >= wanted and same > high),
        "counts": [len(part) for part in sides], "near": near,
        "wanted": wanted,
    }
    if labels is not None:
        result["clusters"] = [
            {int(number): int(count) for number, count
             in zip(*np.unique(labels[part], return_counts=True))}
            for part in sides
        ]

    return result


def usable_rows(points: np.ndarray, rows: Sequence[int]) -> np.ndarray:
    """
    特徴のある件だけを返す関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    rows: Sequence[int]
        件の位置

    Returns
    ----------
    usable: np.ndarray
        特徴に NaN の無い件の位置 (小さい順. 同じ件は 1 つにする)
    """
    places = np.unique(np.asarray(rows, dtype=int))
    usable = places[np.isfinite(points[places]).all(axis=1)]

    return usable


def near_shares(side: np.ndarray, order: np.ndarray) -> np.ndarray:
    """
    近い件のうち同じ組の割合を, 組ごとに平均する関数

    全ての件で平均すると, 件数の多い組の割合に引かれるため

    Parameters
    ----------
    side: np.ndarray
        件ごとの組の番号 (0 か 1)
    order: np.ndarray
        件ごとの, 近い件の位置

    Returns
    ----------
    shares: np.ndarray
        2 つの組の割合
    """
    same = (side[order] == side[:, None]).mean(axis=1)
    shares = np.array([same[side == number].mean() for number in (0, 1)])

    return shares
