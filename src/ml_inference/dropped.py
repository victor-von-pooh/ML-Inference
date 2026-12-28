"""
前処理の手順で落ちた行の理由の文
"""
from typing import Any, Optional

import pandas as pd
from ml_eda import STEPS

# 行を落とす手順ごとの理由 (ユーザーに分かる言い方. 予測の表の理由に出る)
DROP_REASONS = {
    "drop_missing": "欠損のある行なので、前処理で除きます (学習でも使わない行)。",
    "filter_rows": "前処理の条件に合わない行なので除きます (学習でも使わない行)。",
}

# 前処理の後に欠損の残る行の理由の書き出し
MISSING_PREFIX = "前処理の後に欠損: "


def dropped_reason(op: str) -> str:
    """
    前処理の手順で落ちた行の理由の文を返す関数

    手順の名前 (レシピの op) はユーザーに通じないので, 手順の働きで言う

    Parameters
    ----------
    op: str
        行を落とした手順の名前

    Returns
    ----------
    reason: str
        理由の文 (知らない手順は ML-EDA の手順の説明から作る)
    """
    # 決めた文, 無ければ登録簿の説明, それも無ければ働きを言わない文
    if op in DROP_REASONS:
        return DROP_REASONS[op]
    step = STEPS.get(op)
    if step is not None and step.description:
        reason = (f"前処理 ({step.description}) で除く行です "
                  "(学習でも使わない行)。")
        return reason
    reason = "前処理で除く行です (学習でも使わない行)。"

    return reason


def listed(value: Any) -> list:
    """
    1 つの値でも並びでも書ける手順の設定を, 並びにして返す関数

    Parameters
    ----------
    value: Any
        設定の値

    Returns
    ----------
    values: list
        並び (書いていなければ空)
    """
    values = [] if value is None else (
        [*value] if isinstance(value, (list, tuple)) else [value]
    )

    return values


def neighbor_name(name: str, offset: int) -> str:
    """
    前後の行の値を並べる手順 (ML-EDA の neighbor_rows) が作る列の名前を返す
    関数

    Parameters
    ----------
    name: str
        元の列の名前
    offset: int
        行のずれ (正なら先の行, 負なら前の行)

    Returns
    ----------
    made: str
        列の名前
    """
    made = f"{name}_{'next' if offset > 0 else 'prev'}{abs(offset)}"

    return made


def missing_reason(reason: str) -> bool:
    """
    行の理由が, 欠損で落ちたことを言う文かを返す関数

    Parameters
    ----------
    reason: str
        行の理由

    Returns
    ----------
    missing: bool
        欠損のある行を除く手順か, 前処理の後の欠損の文か
    """
    # 欠損を除く手順の文と, 前処理の後の欠損の文
    missing = reason == DROP_REASONS["drop_missing"] or reason.startswith(
        MISSING_PREFIX
    )

    return missing


def history_need(spec: dict) -> int:
    """
    過去の値の手順 (lag) が, 1 行の値を作るのに要る前の期の数を返す関数

    Parameters
    ----------
    spec: dict
        lag の手順

    Returns
    ----------
    need: int
        最も長いずらしと, 移動平均の始まり (gap) から幅の終わりまでの
        うちの大きい方
    """
    # ずらしは lags 期前まで, 移動平均は gap + 幅 - 1 期前まで
    lags = [int(v) for v in spec.get("lags", [1]) or []]
    gap = int(spec.get("gap", 1))
    windows = [gap + int(v) - 1 for v in spec.get("windows") or []]
    need = max([*lags, *windows, 0])

    return need


def span_text(span: pd.Timedelta) -> str:
    """
    時刻の長さを, 日, 時間, 分の分かりやすい単位で書く関数

    Parameters
    ----------
    span: pd.Timedelta
        長さ

    Returns
    ----------
    text: str
        「7 日分」「12 時間分」など (割り切れなければ pandas の書き方)
    """
    # 大きい単位から割り切れるもの
    for unit, name in ((pd.Timedelta(days=1), "日"),
                       (pd.Timedelta(hours=1), "時間"),
                       (pd.Timedelta(minutes=1), "分"),
                       (pd.Timedelta(seconds=1), "秒")):
        if span % unit == pd.Timedelta(0):
            return f"{span // unit} {name}分"
    text = f"{span} 分"

    return text


def short_rows(spec: dict, frame: pd.DataFrame) -> Optional[pd.Series]:
    """
    lag の手順 1 つで, 渡した行の中に前の期の行が足りない行を返す関数

    Parameters
    ----------
    spec: dict
        lag の手順
    frame: pd.DataFrame
        渡したデータ (前処理の前)

    Returns
    ----------
    short: Optional[pd.Series]
        行ごとの真偽値 (系列の始めから要る期の数に届かない行). 系列を
        分ける列か時刻の列が無ければ None
    """
    # 系列ごとに, 時刻でずらすなら始めの時刻からの長さ, 行でずらすなら
    # 前の行の数で数える
    need = history_need(spec)
    by = spec.get("by") or []
    by = [by] if isinstance(by, str) else list(by)
    time = spec.get("time")
    needed = [*by, time] if time else by
    if any(name not in frame.columns for name in needed):
        return None
    keys = [frame[name].astype(str) for name in by]
    if time:
        times = pd.to_datetime(frame[time], errors="coerce", format="mixed")
        first = times.groupby(keys).transform("min") if keys else times.min()
        step = pd.to_timedelta(spec.get("freq", "1D"))
        short = (times - first) < need * step
    else:
        position = (frame.groupby(keys).cumcount() if keys
                    else pd.Series(range(len(frame)), index=frame.index))
        short = position < need

    return short


def history_reasons(
    steps: list[dict], frame: pd.DataFrame, reasons: list[str]
) -> list[str]:
    """
    過去の値の列を作れずに落ちた行の理由を, 前の何期分の行を一緒に渡せば
    よいかの文に替える関数

    Parameters
    ----------
    steps: list[dict]
        データセットのレシピの手順
    frame: pd.DataFrame
        渡したデータ (前処理の前. reasons と同じ行の並び)
    reasons: list[str]
        行ごとの予測できない理由 (予測できる行は空の文字)

    Returns
    ----------
    reasons: list[str]
        系列の始めから前の期が足りずに欠損で落ちた行の理由を替えた並び
    """
    # 落ちた行のうち, lag の手順で前の期が足りない行 (要る期の長い手順を
    # 後にして, その文を残す)
    specs = sorted((s for s in steps if s.get("op") == "lag"),
                   key=history_need)
    reasons = list(reasons)
    for spec in specs:
        try:
            short = short_rows(spec, frame)
        except ValueError:
            continue
        if short is None:
            continue
        need = history_need(spec)
        if spec.get("time"):
            span = need * pd.to_timedelta(spec.get("freq", "1D"))
            amount = f"{span_text(span)}の行"
        else:
            amount = f"{need} 行"
        text = (f"この行より前の行が足りず、過去の値の列を作れません。この行"
                f"の前の {amount}も一緒に渡してください。")
        for row, flag in enumerate(short.to_numpy()):
            if flag and missing_reason(reasons[row]):
                reasons[row] = text

    return reasons
