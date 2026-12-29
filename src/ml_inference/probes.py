"""
モデルの途中の値から, 知りたい情報をどれだけ読み取れるかを測る

1 件ごとの値の並び (ある層の特徴など) から答えを当てる, 線形の簡単な読み取り
器を当てはめ, 当てはめに使っていない件で当てる. 読み取り器が簡単なほど, 当た
った分は, 読み取り器が学んだものでなく, 渡した値に入っていた情報とみなせる.

件を組に分け, 1 組ずつ外して当てはめるので, 全ての件を 1 回ずつ測れる. 同じ人
の件や中身の同じ件が両側に入ると, 答えを覚えるだけで当たるので, まとまりは
分けない
"""
import hashlib
from dataclasses import dataclass
from typing import Hashable, Optional, Sequence

import numpy as np
import torch
from torch import nn, optim

# 件を分ける組の数
FOLDS = 5

# 読み取り器の重みを小さく保つ強さの候補 (強い順). 特徴の数が件数より多くても
# 当てはめ過ぎないように, 当てはめに使う件の中で選ぶ
STRENGTHS = (100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 0.0001)

# クラスの読み取り器の当てはめを繰り返す回数の上限
STEPS = 200

# 確率の下限 (正解の確率が 0 でも, 強さを選ぶ数を無限大にしないため)
SMALLEST = 1e-12


@dataclass
class ReadOut:
    # 値なら件ごとの予測 (件数,), クラスなら件ごとの確率 (件数, クラスの数)
    guesses: np.ndarray
    # 組ごとの, 選んだ強さ
    strengths: list[float]


def joined_groups(*keys: Sequence[Optional[Hashable]]) -> np.ndarray:
    """
    どれかの名前が同じ件を, 1 つのまとまりにつなぐ関数

    Parameters
    ----------
    *keys: Sequence[Optional[Hashable]]
        件ごとの名前の並び (同じ人の番号, 中身の指紋など). None は, どの件とも
        同じでない

    Returns
    ----------
    groups: np.ndarray
        件ごとの, まとまりの始めの件の位置
    """
    # 名前ごとに始めの件へつなぎ, つながった先をまとめる
    count = len(keys[0]) if keys else 0
    parents = list(range(count))

    def top(place: int) -> int:
        while parents[place] != place:
            parents[place] = parents[parents[place]]
            place = parents[place]
        return place

    for names in keys:
        seen: dict = {}
        for place, name in enumerate(names):
            if name is None:
                continue
            first, own = top(seen.setdefault(name, place)), top(place)
            parents[max(first, own)] = min(first, own)
    groups = np.array([top(place) for place in range(count)], dtype=np.int64)

    return groups


def fold_numbers(
    groups: np.ndarray, names: Sequence[str],
    classes: Optional[np.ndarray] = None, folds: int = FOLDS
) -> np.ndarray:
    """
    まとまりを分けずに, 件を組に分ける関数

    件の並びと乱数には依らず, 名前だけで決まる. どのモデルを測っても同じ組にな
    るので, 同じ条件で比べられる

    Parameters
    ----------
    groups: np.ndarray
        件ごとのまとまりの番号 (joined_groups の結果)
    names: Sequence[str]
        件ごとの識別子 (重ならない文字)
    classes: Optional[np.ndarray] = None
        件ごとのクラスの番号. 渡すと, どの組にも同じ割合で入れる
    folds: int = FOLDS
        組の数

    Returns
    ----------
    numbers: np.ndarray
        件ごとの組の番号 (0 から)
    """
    # まとまりの名前は, 中の件の識別子の最も小さいもの
    members: dict[int, list[int]] = {}
    for place, group in enumerate(groups.tolist()):
        members.setdefault(group, []).append(place)
    order = sorted(
        members.values(), key=lambda places: (-len(places), hashlib.sha256(
            min(names[place] for place in places).encode()
        ).digest())
    )

    # 大きいまとまりから, 同じクラスの件が最も少ない組に入れる
    numbers = np.zeros(len(groups), dtype=np.int64)
    totals = np.zeros(folds, dtype=np.int64)
    shares: dict[int, np.ndarray] = {}
    for places in order:
        # 同じ数なら番号の小さいクラス (件の並びで変わらないように)
        kind = 0 if classes is None else int(
            np.bincount(classes[places]).argmax()
        )
        share = shares.setdefault(kind, np.zeros(folds, dtype=np.int64))
        chosen = min(range(folds), key=lambda fold: (
            share[fold], totals[fold], fold
        ))
        numbers[places] = chosen
        share[chosen] += len(places)
        totals[chosen] += len(places)

    return numbers


def scaling(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    特徴ごとの大きさをそろえる, 引く数と掛ける数を返す関数

    Parameters
    ----------
    x: torch.Tensor
        当てはめに使う件の特徴 (件数, 特徴)

    Returns
    ----------
    scale: tuple[torch.Tensor, torch.Tensor]
        特徴ごとの平均と, 標準偏差の逆数 (どの件でも同じ特徴は 0)
    """
    # 丸め誤差だけのばらつきを広げると, 雑音が大きな特徴に化ける
    center = x.mean(dim=0)
    spread = (x - center).square().mean(dim=0).sqrt()
    still = spread <= 1e-6 * center.abs().clamp(min=1e-30)
    factor = torch.where(still, 0.0, 1.0 / spread.masked_fill(still, 1.0))
    scale = (center, factor)

    return scale


def fit_values(
    x: torch.Tensor, y: torch.Tensor, strengths: Sequence[float]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    値を読み取る線形の式を, 強さごとに当てはめる関数

    Parameters
    ----------
    x: torch.Tensor
        大きさをそろえた特徴 (件数, 特徴)
    y: torch.Tensor
        正解 (件数,)
    strengths: Sequence[float]
        重みを小さく保つ強さ

    Returns
    ----------
    fitted: list[tuple[torch.Tensor, torch.Tensor]]
        強さごとの, 重み (特徴, 1) と切片 (1,)
    """
    # 件数と特徴の数の小さい方の大きさの連立方程式を解く (答えは同じ)
    count, width = x.shape
    base, right = y.mean(), (y - y.mean())[:, None]
    narrow = width <= count
    square = (x.T @ x if narrow else x @ x.T) / count
    side = x.T @ right / count if narrow else right / count
    eye = torch.eye(len(square), dtype=x.dtype)
    fitted = []
    for strength in strengths:
        solved = torch.cholesky_solve(
            side, torch.linalg.cholesky(square + strength * eye)
        )
        fitted.append((solved if narrow else x.T @ solved, base[None]))

    return fitted


def fit_classes(
    x: torch.Tensor, y: torch.Tensor, count: int, strengths: Sequence[float]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    クラスを読み取る線形の式 (ロジスティック回帰) を, 強さごとに当てはめる関数

    Parameters
    ----------
    x: torch.Tensor
        大きさをそろえた特徴 (件数, 特徴)
    y: torch.Tensor
        正解のクラスの番号 (件数,)
    count: int
        クラスの数
    strengths: Sequence[float]
        重みを小さく保つ強さ (強い順. 前の答えから始めると速い)

    Returns
    ----------
    fitted: list[tuple[torch.Tensor, torch.Tensor]]
        強さごとの, 重み (特徴, クラスの数) と切片 (クラスの数,). 当てはめる件
        に無いクラスの切片は, 確率が 0 になる -inf
    """
    # 当てはめる件にあるクラスだけで解く (無いクラスの切片はどこまでも下がり,
    # 収束しないため). 始まりは, 中身を見ずにクラスの割合を答える式
    known, labels = torch.unique(y, return_inverse=True)
    shares = torch.bincount(labels).to(x.dtype) / len(labels)
    weight = torch.zeros(x.shape[1], len(known), dtype=x.dtype)
    bias = shares.log()
    loss = nn.CrossEntropyLoss()
    fitted = []
    for strength in strengths:
        weight = weight.clone().requires_grad_(True)
        bias = bias.clone().requires_grad_(True)
        optimizer = optim.LBFGS(
            [weight, bias], max_iter=STEPS, tolerance_grad=1e-6,
            tolerance_change=1e-10, line_search_fn="strong_wolfe"
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            total = loss(x @ weight + bias, labels) + (
                strength / 2 * weight.square().sum()
            )
            total.backward()
            return total

        optimizer.step(closure)
        weight, bias = weight.detach(), bias.detach()
        whole = torch.zeros(x.shape[1], count, dtype=x.dtype)
        whole[:, known] = weight
        ends = torch.full((count,), -torch.inf, dtype=x.dtype)
        ends[known] = bias
        fitted.append((whole, ends))

    return fitted


def answers(
    x: torch.Tensor, fitted: tuple[torch.Tensor, torch.Tensor],
    classes: Optional[int]
) -> torch.Tensor:
    """
    当てはめた式で, 件ごとの答えを求める関数

    Parameters
    ----------
    x: torch.Tensor
        大きさをそろえた特徴 (件数, 特徴)
    fitted: tuple[torch.Tensor, torch.Tensor]
        重みと切片
    classes: Optional[int]
        クラスの数 (値なら None)

    Returns
    ----------
    found: torch.Tensor
        値なら予測 (件数, 1), クラスなら確率 (件数, クラスの数)
    """
    weight, bias = fitted
    found = x @ weight + bias
    if classes is not None:
        found = nn.Softmax(dim=1)(found)

    return found


def losses(
    found: torch.Tensor, y: torch.Tensor, classes: Optional[int]
) -> float:
    """
    強さを選ぶための, 外れの大きさの合計を返す関数

    Parameters
    ----------
    found: torch.Tensor
        answers の結果
    y: torch.Tensor
        正解の値か, クラスの番号
    classes: Optional[int]
        クラスの数 (値なら None)

    Returns
    ----------
    total: float
        値なら 2 乗誤差, クラスなら正解の確率の対数の符号を変えたものの合計
    """
    if classes is None:
        total = float((found[:, 0] - y).square().sum())
    else:
        chosen = found[torch.arange(len(y)), y].clamp(min=SMALLEST)
        total = float(-chosen.log().sum())

    return total


def read_out(
    features: np.ndarray, truth: np.ndarray, numbers: np.ndarray,
    classes: Optional[int] = None, strengths: Sequence[float] = STRENGTHS
) -> ReadOut:
    """
    全ての件の答えを, その件の組を外して当てはめた読み取り器で求める関数

    重みを小さく保つ強さも, 測る組を見ずに, 残りの組の中で選ぶ

    Parameters
    ----------
    features: np.ndarray
        件ごとの特徴 (件数, 特徴). どれも有限の数
    truth: np.ndarray
        件ごとの正解 (値か, クラスの番号)
    numbers: np.ndarray
        件ごとの組の番号 (fold_numbers の結果)
    classes: Optional[int] = None
        クラスの数. None なら値を読み取る
    strengths: Sequence[float] = STRENGTHS
        選ぶ強さの候補 (強い順)

    Returns
    ----------
    found: ReadOut
        件ごとの答えと, 組ごとの選んだ強さ
    """
    x = torch.from_numpy(np.asarray(features, dtype=np.float64))
    y = torch.from_numpy(np.asarray(
        truth, dtype=np.float64 if classes is None else np.int64
    ))
    folds = [torch.from_numpy(np.flatnonzero(numbers == fold))
             for fold in np.unique(numbers)]

    def fit(left_out: set[int], chosen: Sequence[float]) -> tuple:
        # 外した組の件は, 大きさをそろえる数を決めるときも見ない
        rows = torch.cat([places for fold, places in enumerate(folds)
                          if fold not in left_out])
        center, factor = scaling(x[rows])
        inside = (x[rows] - center) * factor
        fitted = fit_values(inside, y[rows], chosen) if classes is None else (
            fit_classes(inside, y[rows], classes, chosen)
        )
        return center, factor, fitted

    # 2 つの組を外して当てはめ, 片方の組を測るための強さを, もう片方で選ぶ
    count = len(folds)
    totals = np.zeros((count, len(strengths)))
    for first in range(count):
        for second in range(first + 1, count):
            center, factor, fitted = fit({first, second}, strengths)
            for fold, other in ((first, second), (second, first)):
                part = (x[folds[other]] - center) * factor
                totals[fold] += [
                    losses(answers(part, one, classes), y[folds[other]],
                           classes) for one in fitted
                ]

    # 選んだ強さで, 測る組だけを外して当てはめる
    guesses = torch.zeros((len(x), classes or 1), dtype=x.dtype)
    picked = []
    for fold in range(count):
        best = int(np.argmin(totals[fold]))
        center, factor, fitted = fit({fold}, strengths[:best + 1])
        guesses[folds[fold]] = answers(
            (x[folds[fold]] - center) * factor, fitted[-1], classes
        )
        picked.append(float(strengths[best]))
    found = ReadOut(
        guesses[:, 0].numpy() if classes is None else guesses.numpy(), picked
    )

    return found


def blind_guesses(
    truth: np.ndarray, numbers: np.ndarray, classes: Optional[int] = None
) -> np.ndarray:
    """
    件の中身を見ない答えを, read_out と同じ組の分け方で求める関数

    Parameters
    ----------
    truth: np.ndarray
        件ごとの正解 (値か, クラスの番号)
    numbers: np.ndarray
        件ごとの組の番号
    classes: Optional[int] = None
        クラスの数. None なら値

    Returns
    ----------
    guesses: np.ndarray
        ほかの組の正解の平均か, ほかの組でのクラスの割合 (read_out の guesses
        と同じ形)
    """
    guesses = np.zeros(len(truth) if classes is None else (
        len(truth), classes
    ))
    for fold in np.unique(numbers):
        others = truth[numbers != fold]
        guesses[numbers == fold] = others.mean() if classes is None else (
            np.bincount(others, minlength=classes) / len(others)
        )

    return guesses
