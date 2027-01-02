"""
1 件ごとの特徴をグループに分け, 挙げた 2 組が離れているかを測る

音声, 画像, 文のどれから取り出した特徴でも使える. グループの数は, 分け直しても同じ
分け方になるかと, グループどうしが離れているかで決める
"""
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Callable, Optional, Sequence

import numpy as np
import pandas as pd

from ml_inference.grouping import assign

# グループの数の候補
COUNTS = tuple(range(2, 13))

# 分け直したときの一致がこれ以上の数だけを, グループの数の候補に残す
STABLE = 0.8

# グループの数を比べるときに使う件数の上限 (計算に掛かる時間を抑える)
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
SHUFFLES = 1000

# 混ぜたときの割合のうち, 偶然の上限とみなす位置
CHANCE = 0.99

# グループに入れなかった件の番号
LEFT_OUT = -1


@dataclass
class Clusters:
    # グループの中心 (グループの数, 特徴)
    centers: np.ndarray
    # 特徴をそろえるときに引く値と割る値
    mean: np.ndarray
    scale: np.ndarray
    # 件ごとの, グループの番号 (特徴の無い件は -1) と中心までの距離
    labels: np.ndarray
    distance: np.ndarray
    # 試したグループの数ごとの count, stability, silhouette
    tried: list[dict]

    @property
    def stable(self) -> bool:
        """
        選んだ数で, 分け直しても同じ分け方になるかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        stable: bool
            同じ分け方になるか (False なら, はっきりしたグループが無い)
        """
        chosen = next(
            item for item in self.tried if item["count"] == len(self.centers)
        )
        stable = chosen["stability"] >= STABLE

        return stable

    def points(self, values: np.ndarray) -> np.ndarray:
        """
        特徴を, グループを分けたときと同じ大きさにそろえる関数

        Parameters
        ----------
        values: np.ndarray
            (件数, 特徴) の値

        Returns
        ----------
        points: np.ndarray
            そろえた値 (長さは 1. 特徴の無い件は NaN)

        Raises
        ----------
        ValueError
            特徴の数が, グループを分けたときと違う場合
        """
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(self.mean):
            raise ValueError(
                f"特徴は (件数, {len(self.mean)}) の表で渡してください。グループを"
                "分けたときと同じ数の特徴が必要です。"
            )

        # 無限大を含む件も, 特徴の無い件と同じ扱い
        usable = np.isfinite(values).all(axis=1, keepdims=True)
        points = scaled(
            np.where(usable, values, np.nan), self.mean, self.scale
        )

        return points

    def assign(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        新しい件を, 最も近いグループに入れる関数

        Parameters
        ----------
        values: np.ndarray
            (件数, 特徴) の値

        Returns
        ----------
        assigned: tuple[np.ndarray, np.ndarray]
            件ごとの, グループの番号 (特徴の無い件は -1) と中心までの距離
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
    k-means でグループの中心を求める関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    count: int
        グループの数
    rng: np.random.Generator
        中心の始めの置き方の乱数
    inits: int = INITS
        中心の置き方を変える回数

    Returns
    ----------
    centers: np.ndarray
        中心までの二乗距離の和が最も小さかった (グループの数, 特徴) の中心
    """
    best, smallest = points[:count], np.inf
    for _ in range(inits):
        centers = spread_centers(points, count, rng)
        for _ in range(ITERATIONS):
            labels, _ = assign(points, centers)

            # 新しい中心 (件の無いグループは前の中心)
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
    互いに離れた件を, グループの中心の始めの位置に選ぶ関数 (k-means++)

    1 つ選ぶたびに幾つかの候補を出し, 中心までの二乗距離の和が最も減る件を選ぶ. 候補
    が 1 つだと, 2 つの中心が同じグループに入りやすい

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    count: int
        グループの数
    rng: np.random.Generator
        選ぶ乱数

    Returns
    ----------
    centers: np.ndarray
        (グループの数, 特徴) の値
    """
    tries = 2 + int(math.log(count))
    squared = (points ** 2).sum(axis=1)
    chosen: list[int] = []
    closest = np.ones(len(points))
    while len(chosen) < count:
        # 選んだ件から遠いほど選ばれやすい候補 (全て同じ値なら無作為)
        total = closest.sum()
        drawn = rng.choice(
            len(points), tries if chosen else 1,
            p=closest / total if total > 0 else None
        )

        # 候補ごとの, 最も近い中心までの二乗距離
        distance = np.maximum(
            squared[:, None] + squared[drawn] - 2 * points @ points[drawn].T,
            0.0
        )
        if chosen:
            distance = np.minimum(distance, closest[:, None])
        best = int(distance.sum(axis=0).argmin())
        chosen.append(int(drawn[best]))
        closest = distance[:, best]
    centers = points[chosen].copy()

    return centers


def silhouette(points: np.ndarray, labels: np.ndarray) -> float:
    """
    グループどうしが離れているか (シルエット係数) を求める関数

    Parameters
    ----------
    points: np.ndarray
        (件数, 特徴) の値
    labels: np.ndarray
        件ごとのグループの番号

    Returns
    ----------
    score: float
        -1 から 1 (大きいほど離れている. グループが 1 つなら 0)
    """
    numbers, own = np.unique(labels, return_inverse=True)
    if len(numbers) < 2:
        return 0.0
    squared = (points ** 2).sum(axis=1)
    distance = np.sqrt(np.maximum(
        squared[:, None] + squared[None, :] - 2 * points @ points.T, 0.0
    ))

    # 自分のグループの他の件までの平均と, 最も近い別のグループの件までの平均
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

    # 1 件だけのグループの係数は 0 (シルエット係数の定義)
    scores[sizes[own] == 1] = 0.0
    score = float(scores.mean())

    return score


def adjusted_rand(first: np.ndarray, second: np.ndarray) -> float:
    """
    2 通りの分け方の一致 (調整ランド指数) を求める関数

    Parameters
    ----------
    first: np.ndarray
        件ごとのグループの番号
    second: np.ndarray
        件ごとのグループの番号 (番号の付け方は first と違ってよい)

    Returns
    ----------
    score: float
        1 なら同じ分け方, 0 なら偶然と同じ
    """
    rows = np.unique(first, return_inverse=True)[1]
    columns = np.unique(second, return_inverse=True)[1]
    table = np.zeros((rows.max() + 1, columns.max() + 1))
    np.add.at(table, (rows, columns), 1)

    # 同じグループに入る 2 件の組の数
    same, every = count_pairs(table), count_pairs(np.array([len(rows)]))
    left = count_pairs(table.sum(axis=1))
    right = count_pairs(table.sum(axis=0))
    expected = left * right / every if every else 0.0
    most = (left + right) / 2
    score = 1.0 if most == expected else (same - expected) / (most - expected)

    return score


def count_pairs(counts: np.ndarray) -> float:
    """
    グループごとの件数から, 同じグループの 2 件を選ぶ選び方の数を求める関数

    Parameters
    ----------
    counts: np.ndarray
        件数

    Returns
    ----------
    pairs: float
        選び方の数の合計
    """
    pairs = float((counts * (counts - 1) / 2).sum())

    return pairs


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
        グループの数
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
    試した中から, グループの数を選ぶ関数

    Parameters
    ----------
    tried: Sequence[dict]
        数ごとの count, stability, silhouette

    Returns
    ----------
    count: int
        分け直しても同じになる数のうち, グループどうしが最も離れている数 (同じに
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
    1 件ごとの特徴をグループに分ける関数

    Parameters
    ----------
    values: np.ndarray
        (件数, 特徴) の値 (NaN のある件は分けずに残す)
    counts: Sequence[int] = COUNTS
        グループの数の候補 (1 つだけ渡すと, その数に分ける)
    seed: int = 0
        乱数の種
    progress: Optional[Callable[[int, int], None]] = None
        試した数と候補の数を受け取る関数

    Returns
    ----------
    clusters: Clusters
        グループ

    Raises
    ----------
    ValueError
        候補が正しくない場合, 特徴のある件が足りない場合, 同じ特徴の件ばかりで分け
        られない場合
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("特徴は (件数, 特徴の数) の表で渡してください。")
    counts = sorted(set(counts))
    if not counts or counts[0] < 2:
        raise ValueError("グループの数の候補は 2 以上の整数にしてください。")
    usable = np.isfinite(values).all(axis=1)
    if usable.sum() <= counts[0]:
        raise ValueError(
            f"{counts[0]} つのグループに分けるには、特徴のある件が {counts[0] + 1} "
            f"件以上必要です。今は {int(usable.sum())} 件しかありません。"
        )

    # 特徴ごとの割る値 (どの件でも同じ値の列は 1. 丸め誤差の標準偏差で割ると, 新しい
    # 件の値が桁違いに大きくなるため)
    mean, scale = values[usable].mean(axis=0), values[usable].std(axis=0)
    scale = np.where(np.ptp(values[usable], axis=0) > 0, scale, 1.0)
    points = scaled(values[usable], mean, scale)

    # 分けられる数への, 候補の絞り込み
    kinds = len(np.unique(points.round(9), axis=0))
    if kinds < counts[0]:
        raise ValueError(
            f"同じ特徴の件ばかりで、{counts[0]} つのグループに分けられません。違いの"
            "ある件を足してください。"
        )
    counts = [
        count for count in counts if count < len(points) and count <= kinds
    ]

    # グループの数ごとの, 一部の件で分け直した結果の比較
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

    # 選んだ数での, 全ての件のグループ (番号は件の多い順)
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
        件ごとのグループの番号 (渡すと clusters も返す)
    together: Optional[Sequence[Any]] = None
        件ごとの, 一緒に作られた物の名前 (アルバムなど). 名前が同じ件は近くて当然な
        ので数えない. 名前の無い件は, どの件とも別の物とみなす
    near: int = NEAR
        1 件ごとに見る, 近い件の数 (比べられる同じ組の件がこれより少ない件があれば,
        その数まで減らす)
    wanted: float = WANTED
        離れているとみなす割合
    seed: int = 0
        偶然の割合を求める乱数の種

    Returns
    ----------
    result: dict
        次の値
        - same, sides: 同じ組の割合と, その組ごとの値
        - chance, chance_high: 組を混ぜたときの割合の平均と 99 パーセント点
        - apart: 離れているか. 一緒に作られた物が少なく, 偶然でないと言い切れない
          ときは None
        - counts, units: 組ごとの, 使った件数と一緒に作られた物の数
        - near, wanted: 使った設定
        - clusters: 組ごとの, グループの番号ごとの件数

    Raises
    ----------
    ValueError
        両方の組に入っている件がある場合, 比べる件が足りない場合, together の数が
        件数と違う場合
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
    made = made_together(together, len(points))[rows]

    # 近い順の並び (自分と, 一緒に作られた件は最後)
    found = points[rows]
    alike = found @ found.T
    barred = made[:, None] == made[None, :]
    alike[barred] = -np.inf
    partners = ((side[:, None] == side[None, :]) & ~barred).sum(axis=1)
    if partners.min() < 1:
        raise ValueError(
            "一緒に作られた件を除くと、同じ組に比べる件が残りません。組に件を足して"
            "ください。"
        )
    near = min(near, int(partners.min()))
    order = np.argsort(-alike, axis=1, kind="stable")[:, :near]

    # 実際の割合と, 組を混ぜたときの割合
    shares = near_shares(side, order)
    mixed, enough = mixed_shares(side, made, order, seed)
    same, high = float(shares.mean()), float(np.quantile(mixed, CHANCE))
    apart: Optional[bool] = bool(same >= wanted and same > high)
    if same >= wanted and not enough:
        apart = None
    result = {
        "same": same, "sides": shares.tolist(),
        "chance": float(mixed.mean()), "chance_high": high, "apart": apart,
        "counts": [len(part) for part in sides],
        "units": [len(np.unique(made[side == number])) for number in (0, 1)],
        "near": near, "wanted": wanted,
    }
    if labels is not None:
        result["clusters"] = [
            {int(number): int(count) for number, count
             in zip(*np.unique(labels[part], return_counts=True))}
            for part in sides
        ]

    return result


def made_together(
    together: Optional[Sequence[Any]], count: int
) -> np.ndarray:
    """
    一緒に作られた物の名前を, 物ごとの番号に替える関数

    Parameters
    ----------
    together: Optional[Sequence[Any]]
        件ごとの名前 (None なら, 全ての件を別の物とみなす)
    count: int
        件数

    Returns
    ----------
    made: np.ndarray
        件ごとの番号 (名前の無い件は, 1 件ずつ別の番号)

    Raises
    ----------
    ValueError
        名前の数が件数と違う場合
    """
    if together is None:
        return np.arange(count)

    # 件の順のリスト (並べ替えた表の列を, 行の番号で引かないため)
    names = list(together)
    if len(names) != count:
        raise ValueError(
            f"一緒に作られた物の名前は、特徴と同じ {count} 件分を渡してください。"
            f"今は {len(names)} 件分です。"
        )
    numbers: dict[str, int] = {}
    made = np.array([
        count + row if pd.isna(name) or not str(name).strip()
        else numbers.setdefault(str(name), len(numbers))
        for row, name in enumerate(names)
    ])

    return made


def mixed_shares(
    side: np.ndarray, made: np.ndarray, order: np.ndarray, seed: int
) -> tuple[np.ndarray, bool]:
    """
    組を混ぜたときの, 近い件のうち同じ組の割合を求める関数

    一緒に作られた件どうしは似ているので, 1 件ずつ混ぜると偶然の上限を低く見積もる.
    一緒に作られた件は, まとめて同じ組に移す

    Parameters
    ----------
    side: np.ndarray
        件ごとの組の番号 (0 か 1)
    made: np.ndarray
        件ごとの, 一緒に作られた物の番号
    order: np.ndarray
        件ごとの, 近い件の位置
    seed: int
        乱数の種

    Returns
    ----------
    mixed: tuple[np.ndarray, bool]
        混ぜ方ごとの割合と, 偶然かどうかを決められるだけの混ぜ方があるか
    """
    # まとめて移す件の番号 (両方の組にある物は, 組ごとに別の番号)
    kinds, unit = np.unique(
        np.stack([made, side]), axis=1, return_inverse=True
    )
    unit = unit.reshape(-1)
    first, total = int((kinds[1] == 0).sum()), kinds.shape[1]

    # 組の混ぜ方 (少なければ全て, 多ければ無作為に選んだもの)
    ways = math.comb(total, first)
    if ways <= SHUFFLES:
        mixes = [
            np.isin(np.arange(total), chosen, invert=True).astype(int)
            for chosen in combinations(range(total), first)
        ]
    else:
        rng = np.random.default_rng(seed)
        mixes = [rng.permutation(kinds[1]) for _ in range(SHUFFLES)]
    shares = np.array([near_shares(mix[unit], order).mean() for mix in mixes])

    # 実際と同じ割合になる混ぜ方の数 (一緒に作られた物の数が 2 組で同じなら, 2 組を
    # 入れ替えた混ぜ方も同じ割合)
    same_ways = 2 if 2 * first == total else 1
    mixed = (shares, same_ways / ways < 1 - CHANCE)

    return mixed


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
