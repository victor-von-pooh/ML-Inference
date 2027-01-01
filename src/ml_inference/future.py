from typing import Iterable, Optional

import pandas as pd

from ml_inference.bundle import Bundle


def lag_sources(bundle: Bundle) -> dict[str, tuple[str, int]]:
    """
    lag の手順が作る列から, 元の列と何期前の値かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    sources: dict[str, tuple[str, int]]
        作る列の名前から (元の列, 最も新しい値が何期前か). ずらした列は幅,
        移動平均の列は gap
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


def lag_columns(
    bundle: Bundle, given: Iterable[str] = (),
    within: Optional[int] = None
) -> list[str]:
    """
    モデルが lag で読む元の列を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    given: Iterable[str] = ()
        数えない元の列 (段をつないだ推論で, 前の段の予測から受け取る列)
    within: Optional[int] = None
        渡すと, ずらす幅 (移動平均は gap) がこの数以下の列だけを返す

    Returns
    ----------
    columns: list[str]
        学習に使う列を作る lag の手順の元の列 (名前の順. given は除く).
        データセットの無い推論パッケージは空
    """
    dataset = bundle.dataset
    if dataset is None:
        return []
    features = {str(name) for name in dataset.features or []}
    skipped = {str(name) for name in given}
    columns = sorted({
        origin for name, (origin, lag) in lag_sources(bundle).items()
        if name in features and origin not in skipped
        and (within is None or lag <= within)
    })

    return columns


def newest_lag(
    bundle: Bundle, given: Iterable[str] = ()
) -> Optional[int]:
    """
    モデルが読む値のうち, 最も新しい値が何期前かを返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ
    given: Iterable[str] = ()
        数えない元の列 (段をつないだ推論で, 前の段の予測から受け取る列)

    Returns
    ----------
    lag: Optional[int]
        学習に使う列ごとに何期前かを数えた中で一番小さい値. lag の手順が
        作る列はずらした幅か gap, 他の列は 0 と数える. 数えられなければ None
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



def time_lag(bundle: Bundle) -> Optional[dict]:
    """
    時刻でずらす lag の手順を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    spec: Optional[dict]
        時刻でずらす最初の lag の手順 (使えなければ None)
    """
    # 時刻の列と 1 つ分の間隔が要る (行でずらすと先の行の時刻が決まらない)
    dataset = bundle.dataset
    steps = dataset.recipe.get("steps", []) if dataset is not None else []
    timed = [s for s in steps if s.get("op") == "lag" and s.get("time")]
    if not timed or any(not s.get("freq") for s in timed):
        return None
    # (間隔の違う lag が 2 つ以上あると, 短い lag が足した行の写した値を
    # 読むので足さない)
    try:
        steps_of = {pd.to_timedelta(s["freq"]) for s in timed}
    except ValueError:
        return None
    spec = timed[0] if len(steps_of) == 1 else None

    return spec


def future_rows(
    bundle: Bundle, frame: pd.DataFrame, count: int,
    columns: Optional[Iterable[str]] = None
) -> pd.DataFrame:
    """
    系列ごとに, 最後の時刻の後の行を足す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ (時刻でずらす lag の time, freq, by を使う)
    frame: pd.DataFrame
        渡したデータ
    count: int
        系列ごとに足す行の数
    columns: Optional[Iterable[str]] = None
        最後の行で空でないことを確かめる列 (省くと lag_columns(bundle,
        within=count))

    Returns
    ----------
    extended: pd.DataFrame
        渡したデータの後ろに足した行を並べた表 (行の名前は 0 から). 足した
        行の時刻は系列の最後の時刻から freq ずつ進め, 他の列は系列の最後の
        行の値 (blank_future で空に戻す). 最後の行で columns の値が空の系列
        には足さない (足した行の答えがその空を読んでしまうため)
    """
    # 時刻でずらす lag と, 渡したデータの時刻の列
    extended = frame.reset_index(drop=True)
    spec = time_lag(bundle)
    if count <= 0 or spec is None or spec["time"] not in extended.columns:
        return extended
    try:
        step = pd.to_timedelta(spec["freq"])
    except ValueError:
        return extended
    column = extended[spec["time"]]
    stamped = pd.api.types.is_datetime64_any_dtype(column)
    times = column if stamped else pd.to_datetime(
        column, errors="coerce", format="mixed"
    )
    if times.isna().all():
        return extended

    # 系列ごとの最後の時刻の行 (系列を分ける列が無ければ 1 つの系列)
    by = spec.get("by") or []
    by = [c for c in ([by] if isinstance(by, str) else by)
          if c in extended.columns]
    keys = extended[by].astype(str).agg("\u0000".join, axis=1) if by else (
        pd.Series("", index=extended.index)
    )
    known = times.notna()
    lasts = times[known].groupby(keys[known]).idxmax()
    # (lag で読む元の列が最後の行で空なら, その系列には足さない)
    wanted = lag_columns(bundle, within=count) if columns is None else (
        columns
    )
    sources = sorted({
        str(name) for name in wanted if str(name) in extended.columns
    })
    lasts = lasts[[
        not is_blank(extended.loc[row, sources]) for row in lasts
    ]] if sources else lasts

    # 最後の行を写して時刻を進める. 写すのは, 前処理の欠損を除く手順で行が
    # 落ちないようにするため. 時刻の列が文字で, どの時刻も 0 時ちょうどなら,
    # 足す行の時刻は日付だけで書く
    daily = bool((times[known] == times[known].dt.normalize()).all())
    added = []
    for row in lasts.tolist():
        for shift in range(1, count + 1):
            line = extended.loc[row].copy()
            moment = times[row] + step * shift
            line[spec["time"]] = moment if stamped else (
                moment.strftime("%Y-%m-%d") if daily else moment.isoformat(
                    sep=" "
                )
            )
            added.append(line)
    if added:
        extended = pd.concat(
            [extended, pd.DataFrame(added)], ignore_index=True
        )

    return extended


def is_blank(values: pd.Series) -> bool:
    """
    1 行の値のうち, どれかが空かを返す関数

    Parameters
    ----------
    values: pd.Series
        1 行の値

    Returns
    ----------
    blank: bool
        欠損, 空の文字, 空白だけの文字のどれかがあるか
    """
    blank = bool(values.isna().any()) or bool(
        (values.astype(str).str.strip() == "").any()
    )

    return blank


def blank_future(
    frame: pd.DataFrame, start: int, columns: Iterable[str],
    keep: Iterable[str] = ()
) -> pd.DataFrame:
    """
    足した行の, 写した入力の値を空に戻す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (足した行は start 行目から後ろ)
    start: int
        最初の足した行の位置
    columns: Iterable[str]
        渡したデータの列
    keep: Iterable[str] = ()
        空にしない列 (時刻の列と系列を分ける列)

    Returns
    ----------
    blanked: pd.DataFrame
        書き換えた表
    """
    # 予測の表にある入力の列だけ (足した行は実際の値がまだ無い)
    blanked = frame.copy()
    if start >= len(blanked):
        return blanked
    kept = {str(name) for name in keep}
    for name in columns:
        if str(name) in kept or name not in blanked.columns:
            continue
        # (空を持てない整数や真偽値の列は, 値を変えずに object に)
        if not pd.api.types.is_object_dtype(blanked[name]) and not (
            pd.api.types.is_float_dtype(blanked[name])
        ):
            blanked[name] = blanked[name].astype(object)
        blanked.loc[blanked.index[start:], name] = None

    return blanked


def time_keys(bundle: Bundle) -> list[str]:
    """
    足した行でも空にしない列 (時刻の列と系列を分ける列) を返す関数

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    keys: list[str]
        時刻でずらす lag の time と by (lag が無ければ空)
    """
    spec = time_lag(bundle) or {}
    by = spec.get("by") or []
    keys = [str(c) for c in ([by] if isinstance(by, str) else by)]
    if spec.get("time"):
        keys.insert(0, str(spec["time"]))

    return keys
