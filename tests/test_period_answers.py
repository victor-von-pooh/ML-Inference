"""
今のやり方と簡単なやり方を, 推論パッケージと同じ期間で測る
measure_period_answers のテスト
"""
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import pytest
from test_recent_period import DROP, FIRST, ahead_bundle, day_name, sales

from ml_inference import (
    NoRecentPeriod, load_bundle, measure_bundle, measure_period_answers,
    recent_period
)
from ml_inference.evaluation import evaluation_rows
from ml_inference.period_answers import past_answers
from ml_inference.recent import ahead_form

# 日ごとの表の, 店ごとの前の値を使う決まり
DAILY = {"time": "day", "by": ["shop"], "freq": "86400s"}


def weekly(days: int) -> pd.DataFrame:
    """
    曜日ごとに違う売上の, 2 つの店の日別の表を, 行の順をばらばらにして作る
    関数

    Parameters
    ----------
    days: int
        日数

    Returns
    ----------
    frame: pd.DataFrame
        sales の表の y を替えたもの
    """
    frame = sales(days)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    frame["y"] = (
        100.0 + 40 * (number % 7) + number * 0.5
        + number * number % 13 + 300 * (frame["shop"] == "西")
    )

    return frame


def hand_errors(
    frame: pd.DataFrame, period: dict, shifts: list[int],
    answer: Callable[[dict, int, str, int], float]
) -> dict:
    """
    期間の中で出した答えの絶対誤差の和を, 1 行ずつ数えて返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        weekly の表
    period: dict
        recent_period の値
    shifts: list[int]
        予測する期
    answer: Callable[[dict, int, str, int], float]
        日と店から売上への辞書, 予測を出す日, 店, 何日先かから, 答えを返す関数

    Returns
    ----------
    values: dict
        予測を出した行の位置から [分子, 分母]
    """
    sold = {((pd.Timestamp(row.day) - FIRST).days, row.shop): row.y
            for row in frame.itertuples()}
    first, last = ((pd.Timestamp(period[key]) - FIRST).days
                   for key in ("start", "end"))
    values = {}
    for place, row in enumerate(frame.itertuples()):
        number = (pd.Timestamp(row.day) - FIRST).days
        if not first <= number <= last:
            continue
        values[str(place)] = [
            sum(abs(answer(sold, number, row.shop, shift)
                    - sold[number + shift, row.shop]) for shift in shifts),
            float(len(shifts))
        ]

    return values


@pytest.mark.parametrize("mode, horizon", [("point", 3), ("range", 3),
                                           ("point", 10), ("range", 10)])
@pytest.mark.parametrize("periods, lag, backs", [
    # 何日先かごとの, 予測を出す日から何日前の値か. 7 日前と同じなら, 7 日先
    # までは前の週の同じ曜日で, その先は曜日を変えずにもう 1 週間さかのぼる
    (7, 0, [6, 5, 4, 3, 2, 1, 0, 6, 5, 4]),
    (7, 1, [6, 5, 4, 3, 2, 1, 7, 6, 5, 4]),
    (7, 3, [6, 5, 4, 3, 9, 8, 7, 6, 5, 4]),
    # 前の日と同じなら, 分かっている中で一番新しい日
    (1, 0, [0] * 10),
    (1, 2, [2] * 10),
])
def test_past_value_known_when_predicting(
    tmp_path: Path, mode: str, horizon: int, periods: int, lag: int,
    backs: list[int]
) -> None:
    """
    k 期前と同じというやり方の答えが, 予測を出す日に分かっている値だけになり,
    モデルと同じ件の同じ正解と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mode: str
        point か range
    horizon: int
        何日先か
    periods: int
        何日前と同じか
    lag: int
        予測を出す日に, 何日前の分まで分かっているか
    backs: list[int]
        何日先かごとの, 予測を出す日から何日前の値を使うか

    Returns
    ----------
    None
    """
    frame = weekly(200)
    path = ahead_bundle(tmp_path, "model", frame, mode, horizon, [2.0, 1.0])
    period = recent_period([path], frame)
    shifts = [horizon] if mode == "point" else list(range(1, horizon + 1))
    model = measure_bundle(path, frame, "mae", period=period)
    result = measure_period_answers(
        path, frame, [{"type": "lag", "periods": periods, **DAILY}], "mae",
        period, available_lag=lag
    )[0]
    want = hand_errors(
        frame, period, shifts,
        lambda sold, day, shop, shift: sold[day - backs[shift - 1], shop]
    )
    found = {item["id"]: item["values"]["mae"] for item in result["items"]}
    assert len(want) >= 28 and list(found) == list(want)
    for name, pair in found.items():
        assert pair == pytest.approx(want[name], abs=1e-6)

    # モデルの結果と, 件, まとまり, 時刻, データの印が同じ
    for one, other in zip(result["items"], model["items"], strict=True):
        assert {**one, "values": None} == {**other, "values": None}
    assert result["data_version"] == model["data_version"]
    assert result["left_out"] == model["left_out"]
    # 当てる日から数えて, 何日前の値か
    assert result["periods"] is None
    assert result["backs"] == [
        shift + backs[shift - 1] for shift in shifts
    ]


@pytest.mark.parametrize("lag, gap", [(0, 1), (1, 1), (3, 3)])
def test_mean_known_when_predicting(
    tmp_path: Path, lag: int, gap: int
) -> None:
    """
    直前の k 期の平均が, 予測を出す日に分かっている値だけの平均になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    lag: int
        予測を出す日に, 何日前の分まで分かっているか
    gap: int
        平均を何日前から始めるか (学習の段階と同じく, 予測を出す日の値は
        使わない)

    Returns
    ----------
    None
    """
    frame = weekly(200)
    path = ahead_bundle(tmp_path, "model", frame, "range", 3, [2.0, 1.0])
    period = recent_period([path], frame)
    result = measure_period_answers(
        path, frame, [{"type": "mean", "periods": 7, **DAILY}], "mae", period,
        available_lag=lag
    )[0]
    want = hand_errors(
        frame, period, [1, 2, 3],
        lambda sold, day, shop, shift: float(np.mean(
            [sold[day - back, shop] for back in range(gap, gap + 7)]
        ))
    )
    found = {item["id"]: item["values"]["mae"] for item in result["items"]}
    assert list(found) == list(want)
    for name, pair in found.items():
        assert pair == pytest.approx(want[name], abs=1e-6)
    assert result["backs"] == []


@pytest.mark.parametrize("rule", [
    {"type": "lag", "periods": 1}, {"type": "lag", "periods": 7},
    {"type": "mean", "periods": 5},
    {"type": "mean", "periods": 8, "freq": "43200s"}
])
@pytest.mark.parametrize("lag", [0, 1, 4])
def test_unknown_values_do_not_change_answers(
    tmp_path: Path, rule: dict, lag: int
) -> None:
    """
    予測を出す日にまだ分からない値をどう変えても, 今のやり方の答えが変わら
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rule: dict
        今のやり方の決まり
    lag: int
        予測を出す日に, 何日前の分まで分かっているか

    Returns
    ----------
    None
    """
    frame = weekly(60)
    form = ahead_form(load_bundle(
        ahead_bundle(tmp_path, "model", frame, "range", 10, [2.0, 1.0])
    ))
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    origin = 40
    changed = frame.assign(y=frame["y"].where(number <= origin - lag, 1e9))
    # 分かっている値のうち一番新しいものを変えると, 答えも変わる
    touched = frame.assign(y=frame["y"].where(number != origin - lag, 1e9))
    answers = [
        past_answers(evaluation_rows(table), form, ["shop"], rule, lag)[0][
            number == origin
        ] for table in (frame, changed, touched)
    ]
    assert answers[0].shape == (2, 10) and not np.isnan(answers[0]).any()
    assert np.array_equal(answers[0], answers[1])
    # (平均は, 学習の段階と同じく予測を出す日の値を使わない)
    assert (answers[0] == answers[2]).all() == (
        rule["type"] == "mean" and lag == 0
    )


@pytest.mark.parametrize("rule, backs", [
    # 半日を 1 期として 14 期前は 7 日前. 予測を出す日の 5 日前の分までしか
    # 分からないので, 3 日先は, もう 7 日さかのぼって 11 日前の値になる
    ({"type": "lag", "periods": 14}, [6, 5, 11]),
    # 前の期と同じなら, 分かっている中で一番新しい 5 日前の値
    ({"type": "lag", "periods": 1}, [5, 5, 5]),
])
def test_rule_with_shorter_interval(
    tmp_path: Path, rule: dict, backs: list[int]
) -> None:
    """
    決まりの 1 期がモデルの 1 期より短くても, 何日前の分まで分かっているかは
    モデルの 1 期で数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    rule: dict
        今のやり方の決まり
    backs: list[int]
        何日先かごとの, 予測を出す日から何日前の値を使うか

    Returns
    ----------
    None
    """
    frame = weekly(200)
    path = ahead_bundle(tmp_path, "model", frame, "range", 3, [2.0, 1.0])
    period = recent_period([path], frame)
    result = measure_period_answers(
        path, frame, [{**DAILY, **rule, "freq": "43200s"}], "mae", period,
        available_lag=5
    )[0]
    want = hand_errors(
        frame, period, [1, 2, 3],
        lambda sold, day, shop, shift: sold[day - backs[shift - 1], shop]
    )
    found = {item["id"]: item["values"]["mae"] for item in result["items"]}
    assert len(want) >= 28 and list(found) == list(want)
    for name, pair in found.items():
        assert pair == pytest.approx(want[name], abs=1e-6)
    assert result["backs"] == [
        2 * (shift + backs[shift - 1]) for shift in (1, 2, 3)
    ]


def test_same_answer_every_time(tmp_path: Path) -> None:
    """
    いつも同じ答えを, 1 つの値でも, 先の期ごとの値でも測れることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = weekly(200)
    path = ahead_bundle(tmp_path, "model", frame, "range", 3, [2.0, 1.0])
    period = recent_period([path], frame)
    given = [300.0, [290.0, 300.0, 310.0]]
    results = measure_period_answers(path, frame, given, ["mae", "rmse"],
                                     period)
    for result, want in zip(results, ([300.0] * 3, given[1]), strict=True):
        errors = hand_errors(
            frame, period, [1, 2, 3],
            lambda sold, day, shop, shift, want=want: want[shift - 1]
        )
        found = {item["id"]: item["values"]["mae"]
                 for item in result["items"]}
        assert list(found) == list(errors)
        for name, pair in found.items():
            assert pair == pytest.approx(errors[name], abs=1e-6)
        assert result["backs"] == []


def test_usual_value_of_each_shop(tmp_path: Path) -> None:
    """
    店ごとのふだんの値を, 学習に使った時期の, 予測を出す日に分かっている値だけ
    から求め, 後から開いた店には答えを作らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    train = weekly(200)
    path = ahead_bundle(tmp_path, "model", train, "range", 3, [2.0, 1.0])
    number = (pd.to_datetime(train["day"]) - FIRST).dt.days
    opened = train[(train["shop"] == "西") & (number >= 190)]
    frame = pd.concat([train, opened.assign(shop="南")], ignore_index=True)
    period = recent_period([path], frame)
    last = (pd.Timestamp(period["learned_until"][0]) - FIRST).days
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    results = measure_period_answers(
        path, frame, [{"type": "usual", "value": value}
                      for value in ("mean", "median")], "mae", period,
        available_lag=2
    )
    for result, value in zip(results, ("mean", "median"), strict=True):
        levels = frame[number <= last - 2].groupby("shop")["y"].agg(value)
        want = hand_errors(
            train, period, [1, 2, 3],
            lambda sold, day, shop, shift, levels=levels: levels[shop]
        )
        found = {item["id"]: item["values"]["mae"]
                 for item in result["items"]}
        assert list(found) == list(want)
        for name, pair in found.items():
            assert pair == pytest.approx(want[name], abs=1e-6)
        # 南の店は 190 日目から, 3 日先まで正解の分かる 196 日目まで
        assert result["left_out"]["failed"] == 7
        assert (result["periods"], result["backs"]) == (None, [])


@pytest.mark.parametrize("case, periods", [
    ("曜日", 7), ("休業日", 7), ("小さい整数", 7), ("増えるだけ", 1),
    ("期間の中だけ", 1)
])
def test_same_place_of_last_cycle(
    tmp_path: Path, case: str, periods: int
) -> None:
    """
    前の周期の同じ所と同じというやり方の周期を, 学習に使った時期の値から求め,
    繰り返しが無ければ直前の値と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    case: str
        目的の値の変わり方
    periods: int
        何日ごとの繰り返しか

    Returns
    ----------
    None
    """
    frame = weekly(200)
    days = pd.to_datetime(frame["day"])
    number = (days - FIRST).dt.days
    rising = frame["x"] + 0.25
    # 毎週 1 日の休業日の行が無くても, 6 日ごとの繰り返しと見ない
    if case == "休業日":
        frame = frame[number % 7 != 3].reset_index(drop=True)
    elif case == "小さい整数":
        frame["y"] = (number % 7).isin([5, 6]) * 3 + number % 2
    elif case == "増えるだけ":
        frame["y"] = rising
    elif case == "期間の中だけ":
        # 学習に使わない日にだけ繰り返しがあっても, 周期に使わない
        frame["y"] = rising.where(number < 170, frame["y"])
    path = ahead_bundle(tmp_path, "model", frame, "point", 3, [2.0, 1.0])
    period = recent_period([path], frame)
    season, week, latest = measure_period_answers(
        path, frame, [{"type": "season"}, *(
            {"type": "lag", "periods": one, **DAILY} for one in (7, 1)
        )], "mae", period
    )
    assert season["periods"] == periods
    # 3 日先の 7 日前は 4 日前. 直前の値は, 分かっている中で一番新しい 1 日前
    assert season["backs"] == [7 if periods == 7 else 4]
    same = week if periods == 7 else latest
    assert len(season["items"]) >= 28 and season["items"] == same["items"]
    assert season["items"] != (latest if periods == 7 else week)["items"]


def test_column_of_predicted_day(tmp_path: Path) -> None:
    """
    列で書いた今のやり方は, 当てる日の行の値と比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = weekly(200)
    path = ahead_bundle(tmp_path, "model", frame, "range", 3, [2.0, 1.0])
    # 計画の数は, 売上より 0 から 4 だけ多い
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    frame["plan"] = frame["y"] + number % 5
    period = recent_period([path], frame)
    result = measure_period_answers(
        path, frame, [{"type": "column", "column": "plan"}], "mae", period
    )[0]
    want = hand_errors(
        frame, period, [1, 2, 3],
        lambda sold, day, shop, shift: sold[day + shift, shop]
        + (day + shift) % 5
    )
    found = {item["id"]: item["values"]["mae"] for item in result["items"]}
    assert len(want) >= 28 and list(found) == list(want)
    for name, pair in found.items():
        assert pair == pytest.approx(want[name], abs=1e-6)


def test_missing_past_value(tmp_path: Path) -> None:
    """
    前の週の行が無いか値の無い件は, 別の日の値で埋めずに, 答えを作れなかった
    件として数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    whole = weekly(200)
    path = ahead_bundle(tmp_path, "model", whole, "point", 3, [2.0, 1.0])
    number = (pd.to_datetime(whole["day"]) - FIRST).dt.days
    gone = (number == 180) & (whole["shop"] == "東")
    frame = whole[~gone].reset_index(drop=True)
    frame.loc[
        (frame["day"] == day_name(183)[:10]) & (frame["shop"] == "西"), "y"
    ] = np.nan
    period = recent_period([path], frame)
    result = measure_period_answers(
        path, frame, [{"type": "lag", "periods": 7, **DAILY}], "mae", period
    )[0]
    # 予測を出した日と店 (7 日前と同じ値は, 予測を出す日の 4 日前の値)
    counted = {
        ((pd.Timestamp(frame["day"][int(item["id"])]) - FIRST).days,
         frame["shop"][int(item["id"])]) for item in result["items"]
    }
    first, last = ((pd.Timestamp(period[key]) - FIRST).days
                   for key in ("start", "end"))
    everything = {(day, shop) for day in range(first, last + 1)
                  for shop in ("東", "西")}
    lost = {(177, "東"), (180, "東"), (180, "西")}
    assert everything - counted == lost | {(184, "東"), (187, "西")}
    assert result["left_out"] == {"failed": 2, "unlabeled": 2, "learned": 0}

    # 答えも正解も無い件は, 日ごとの数でも答えの無いほうだけに数える
    frame.loc[
        (frame["day"] == day_name(187)[:10]) & (frame["shop"] == "東"), "y"
    ] = np.nan
    result = measure_period_answers(
        path, frame, [{"type": "lag", "periods": 7, **DAILY}], "mae",
        recent_period([path], frame)
    )[0]
    days = {one["at"][:10]: one for one in result["recut"]["times"]}
    assert (days[day_name(184)[:10]]["failed"],
            days[day_name(184)[:10]]["unlabeled"]) == (1, 0)


def test_same_truth_as_model(tmp_path: Path) -> None:
    """
    前処理で除く休業日の行を, 相手の正解にも使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = weekly(200)
    days = pd.to_datetime(frame["day"])
    frame["open"] = (days.dt.day_of_week != 2).astype(int)
    frame.loc[frame["open"] == 0, "y"] = 0.0
    steps = [
        {"op": "filter_rows", "column": "open", "compare": "==", "value": 1},
        {"op": "lead", "mode": "point", "horizon": 3, "by": ["shop"],
         "time": "day", "freq": "1D"},
        {**DROP, "columns": ["day", "shop", "open"]},
    ]
    path = ahead_bundle(tmp_path, "open", frame, "point", 3, [2.0, 1.0],
                        steps=steps)
    period = recent_period([path], frame)
    model = measure_bundle(path, frame, "mae", period=period)
    result, usual = measure_period_answers(
        path, frame, [0.0, {"type": "usual", "value": "median"}], "mae",
        period
    )
    assert [item["id"] for item in result["items"]] == [
        item["id"] for item in model["items"]
    ]
    assert all(item["values"]["mae"][0] > 0 for item in result["items"])

    # 店ごとのふだんの値にも, 休業日の 0 を入れない
    number = (days - FIRST).dt.days
    last = (pd.Timestamp(period["learned_until"][0]) - FIRST).days
    levels = frame[(frame["open"] == 1) & (number <= last - 1)].groupby(
        "shop"
    )["y"].median()
    sold = frame.set_index([number.rename("number"), "shop"])["y"]
    for item in usual["items"]:
        shop, day = (one[int(item["id"])] for one in (frame["shop"], number))
        assert item["values"]["mae"][0] == pytest.approx(
            abs(levels[shop] - sold[day + 3, shop])
        )


def test_refused_answers(tmp_path: Path) -> None:
    """
    測れない答えと指標を, 理由を書いて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = weekly(200)
    path = ahead_bundle(tmp_path, "model", frame, "range", 3, [2.0, 1.0])
    period = recent_period([path], frame)
    good: dict[str, Any] = {"type": "lag", "periods": 7, **DAILY}
    cases: list[tuple[Any, str, int, str]] = [
        ([1.0, 2.0], "mae", 1, "答えの数 \\(2\\) が、予測する期の数 \\(3\\)"),
        ({**good, "periods": 0}, "mae", 1, "periods は 1 以上の整数"),
        ({"type": "seasonal"}, "mae", 1, "type は"),
        ({"type": "column", "column": "none"}, "mae", 1,
         "列 none がデータにありません"),
        ({"type": "usual", "value": "max"}, "mae", 1, "mean、median"),
        (good, "mae", -1, "0 以上の整数"),
        (good, "accuracy", 1, "accuracy"),
    ]
    for answers, metric, lag, text in cases:
        with pytest.raises(ValueError, match=text):
            measure_period_answers(path, frame, [answers], metric, period,
                                   available_lag=lag)

    # 学習に使った時期の入った期間
    early = {**period, "blocks": period["blocks"] + 20,
             "start": day_name(20)}
    with pytest.raises(NoRecentPeriod, match="学習に使っています"):
        measure_period_answers(path, frame, [good], "mae", early)
