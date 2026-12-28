"""
乱数から新しい値を作る式 (乱数を画像に変えるモデルなど) の推論パッケージ

データも座標も受け取らず, 作る件数と乱数の種だけを渡す
"""
import torch

# 作る件どうしで計算する式の注意
DRAWN_NOTE = (
    "この式は、一緒に作る件どうしで計算します。作る件数を変えると、同じ種でも"
    "答えが変わります。"
)


def is_draws(spec: dict) -> bool:
    """
    データも座標も受け取らない式かを返す関数

    Parameters
    ----------
    spec: dict
        式の定義

    Returns
    ----------
    draws: bool
        入力が無ければ True
    """
    draws = not spec.get("inputs")

    return draws


def check_draws(spec: dict, needs: list[str]) -> None:
    """
    入力の無い式が, 渡した件数だけ新しい値を作れるかを確かめる関数

    Parameters
    ----------
    spec: dict
        入力の無い式の定義
    needs: list[str]
        式を計算するときに渡すもの (generator と count)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        乱数を引かない式の場合と, 件数を使わない式の場合
    """
    text = f"式「{spec['formula']}」は、"
    if "generator" not in needs:
        raise ValueError(
            f"{text}データも乱数も使わないので、いつも同じ答えになります。"
            "新しく求める値が無いので、推論パッケージを作れません。答えは、"
            "学習の結果で見てください。"
        )
    if "count" not in needs:
        raise ValueError(
            f"{text}引く乱数の数が決まっていて、作る件数を選べません。"
            "normal(件数, 8) のように、件数を使って引く式にしてください。"
        )


def spread_draws(
    values: list[torch.Tensor], count: int
) -> list[torch.Tensor]:
    """
    件ごとに引いた乱数を, 件ごとに大きさの違う値に変える関数

    Parameters
    ----------
    values: list[torch.Tensor]
        式が引いた順の乱数
    count: int
        一度に作った件数

    Returns
    ----------
    spread: list[torch.Tensor]
        先頭に件が並ぶ小数の乱数だけを変えたもの
    """
    scales = torch.linspace(0.25, 1.0, count)
    spread = [
        value * scales.to(value.device).reshape(-1, *[1] * (value.ndim - 1))
        if value.is_floating_point() and value.shape[:1] == (count,)
        else value for value in values
    ]

    return spread
