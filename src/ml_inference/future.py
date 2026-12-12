from typing import Iterable, Optional

from ml_inference.bundle import Bundle


def lag_sources(bundle: Bundle) -> dict[str, tuple[str, int]]:
    """
    lag の手順が作る列から, 元の列と何期前の値かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ

    Returns
    ----------
    sources: dict[str, tuple[str, int]]
        作る列の名前から (元の列, 最も新しい値が何期前か). ずらした列
        (<列>_lag<幅>) は幅, 移動平均の列 (<列>_mean<幅> と, gap が 1 で
        なければ <列>_mean<幅>_gap<gap>) は gap
    """
    # 列の名前の付け方は ML-EDA の lag の手順と同じ
    sources: dict[str, tuple[str, int]] = {}
    for spec in bundle.dataset.recipe.get("steps", []):
        if spec.get("op") != "lag":
            continue
        gap = int(spec.get("gap", 1))
        for name in spec.get("state", {}).get("columns", []):
            for lag in spec.get("lags", [1]) or []:
                sources[f"{name}_lag{int(lag)}"] = (str(name), int(lag))
            for window in spec.get("windows") or []:
                column = f"{name}_mean{int(window)}" + (
                    f"_gap{gap}" if gap != 1 else ""
                )
                sources[column] = (str(name), gap)

    return sources


def newest_lag(
    bundle: Bundle, given: Iterable[str] = ()
) -> Optional[int]:
    """
    モデルが読む値のうち, 最も新しい値が何期前かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論の推論パッケージ
    given: Iterable[str] = ()
        数えない元の列 (段をつないだ推論で, 前の段の予測から受け取る列)

    Returns
    ----------
    lag: Optional[int]
        学習に使う列ごとに何期前かを数えた中で一番小さい値. lag の手順が
        作る列はずらした幅か gap, 他の列は 0 と数える. 表と時系列でない
        推論パッケージ, 学習に使う列が分からない推論パッケージ, 数える列が
        無い (全て given から作る) 推論パッケージは None
    """
    # 表と時系列の推論パッケージだけ
    dataset = bundle.dataset
    if dataset is None or dataset.info.get("kind") not in (
        "table", "timeseries"
    ):
        return None
    features = [str(name) for name in dataset.features or []]
    if not features:
        return None

    # 学習に使う列ごとに何期前かを数える (given から作る列は数えない)
    skipped = {str(name) for name in given}
    sources = lag_sources(bundle)
    lags = []
    for name in features:
        origin, lag = sources.get(name, (name, 0))
        if origin in skipped or name in skipped:
            continue
        lags.append(lag)
    lag = min(lags) if lags else None

    return lag
