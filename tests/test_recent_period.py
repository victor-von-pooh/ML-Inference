"""
どの推論パッケージも学習に使っていない期間を選び, その期間に出した予測だけを
測る recent_period と measure_bundle の period のテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from test_measure import fixed_bundle

from ml_inference import NoRecentPeriod, measure_bundle, recent_period
from ml_inference.recent import Ahead, block_length

# 最初の日と, 時刻の順の分割
FIRST = pd.Timestamp("2026-01-01")
BY_TIME = {"method": "time", "valid": 0.15, "test": 0.15}

# 日付の列と店の列は, 先へずらした後に落とす
DROP = {"op": "drop_columns", "columns": ["day", "shop"]}


def day_name(number: int) -> str:
    """
    最初の日から数えた日の, ISO 8601 の時刻を返す関数

    Parameters
    ----------
    number: int
        最初の日から何日後か

    Returns
    ----------
    name: str
        時刻の文字
    """
    name = (FIRST + pd.Timedelta(days=number)).isoformat()

    return name


def sales(days: int, seed: int = 0) -> pd.DataFrame:
    """
    2 つの店の日別の表を, 行の順をばらばらにして作る関数

    日数を増やしても, 前からある日の値は変わらない

    Parameters
    ----------
    days: int
        日数
    seed: int = 0
        行の順の乱数の種

    Returns
    ----------
    frame: pd.DataFrame
        day, shop, x, y と, 天気にあたる z の列. number は最初の日から
        何日後か
    """
    number = np.repeat(np.arange(days), 2)
    shop = np.tile([0, 1], days)
    frame = pd.DataFrame({
        "day": [day_name(one)[:10] for one in number],
        "shop": np.where(shop == 0, "東", "西"),
        "x": 100.0 + number * 10 + shop,
        "z": (number * 7 + shop * 3) % 5 * 1.0,
        "y": 200.0 + number * 20 + (number * 3 + shop) % 11,
    })
    order = np.random.default_rng(seed).permutation(len(frame))
    frame = frame.iloc[order].reset_index(drop=True)

    return frame


def ahead_bundle(
    root: Path, name: str, train: pd.DataFrame, mode: str, horizon: int,
    slopes: list[float], split: Optional[dict] = None,
    steps: Optional[list[dict]] = None, **more: Any
) -> Path:
    """
    入力の列に決めた傾きをかけて, 先の期の y を予測する推論パッケージを作る
    関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        推論パッケージの名前
    train: pd.DataFrame
        学習のデータ
    mode: str
        point か range
    horizon: int
        何期先か
    slopes: list[float]
        入力の列 (x, z の順) の傾き. 何期先の予測でも同じ
    split: Optional[dict] = None
        分割 (省くと時刻の順)
    steps: Optional[list[dict]] = None
        先へずらす手順からの手順 (省くと, 店ごとに日付でずらす)
    **more: Any
        fixed_bundle の他の引数

    Returns
    ----------
    path: Path
        推論パッケージのディレクトリ
    """
    lead = {"op": "lead", "mode": mode, "horizon": horizon, "by": ["shop"],
            "time": "day", "freq": "1D"}
    outputs = horizon if mode == "range" else 1
    path = fixed_bundle(
        root, name, train,
        {"target": "y", "task": "regression",
         "steps": steps or [lead, DROP], "split": split or BY_TIME},
        [slopes] * outputs, [0.0] * outputs, **more
    )

    return path


def expected_items(
    frame: pd.DataFrame, slopes: list[float], shifts: list[int],
    first: int, last: int
) -> dict:
    """
    期間の中で出した予測の絶対誤差の和を, 1 行ずつ数えて返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        sales の表
    slopes: list[float]
        x, z の傾き
    shifts: list[int]
        予測する期
    first: int
        期間の最初の日
    last: int
        期間の最後の日

    Returns
    ----------
    values: dict
        予測を出した行の位置から [分子, 分母]
    """
    truth = {(row.day, row.shop): row.y for row in frame.itertuples()}
    values = {}
    for place, row in enumerate(frame.itertuples()):
        number = (pd.Timestamp(row.day) - FIRST).days
        if not first <= number <= last:
            continue
        guess = slopes[0] * row.x + (
            slopes[1] * row.z if len(slopes) > 1 else 0.0
        )
        values[str(place)] = [
            sum(abs(guess - truth[day_name(number + shift)[:10], row.shop])
                for shift in shifts), float(len(shifts))
        ]

    return values


@pytest.mark.parametrize("mode, shifts", [("point", [3]),
                                          ("range", [1, 2, 3])])
def test_same_period_for_old_and_new(
    tmp_path: Path, mode: str, shifts: list[int]
) -> None:
    """
    データが増えて列も足した新しいモデルと前のモデルを, どちらも学習に使って
    いない同じ期間の, 同じ予測どうしで測ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mode: str
        point か range
    shifts: list[int]
        予測する期

    Returns
    ----------
    None
    """
    # 前のモデルは 103 日分. 予測を出せる 100 日のうち, 後ろの 15 日がテスト
    # 用で, 学習に使った最後の正解は 84 日目
    old = ahead_bundle(tmp_path, "old", sales(103).drop(columns="z"), mode,
                       3, [2.0])
    # 新しいモデルは 143 日分. 140 日のうち後ろの 21 日がテスト用で, 学習に
    # 使った最後の正解は 118 日目
    frame = sales(143, seed=1)
    new = ahead_bundle(tmp_path, "new", frame, mode, 3, [2.0, 1.0])
    source = tmp_path / "grown.csv"
    frame.to_csv(source, index=False)
    period = recent_period([old, new], source)
    version = period.pop("data_version")
    assert period == {
        "start": day_name(119), "end": day_name(139), "blocks": 3, "days": 7,
        "narrow": False, "learned_until": [day_name(84), day_name(118)],
        "horizon": 3, "mode": mode, "freq": "P1DT0H0M0S", "targets": ["y"],
        "series": {"columns": ["shop"], "count": 2},
    }
    period["data_version"] = version

    # 1 件は予測を出した行で, まとまりは 1 週間
    for path, slopes in [(old, [2.0]), (new, [2.0, 1.0])]:
        result = measure_bundle(path, source, ["mae", "rmse"], period=period)
        want = expected_items(frame, slopes, shifts, 119, 139)
        found = {item["id"]: item["values"]["mae"]
                 for item in result["items"]}
        assert len(want) == 42 and list(found) == list(want)
        for name, pair in found.items():
            assert pair == pytest.approx(want[name], abs=1e-3)
        assert result["left_out"] == {"failed": 0, "unlabeled": 0,
                                      "learned": 0}
        assert result["data_version"] == version
        assert result["learned_checked"] is True
        for item in result["items"]:
            number = (pd.Timestamp(frame["day"][int(item["id"])])
                      - FIRST).days
            assert item["at"] == day_name(number)
            assert item["groups"] == {
                "period": day_name(125 + (number - 119) // 7 * 7)
            }

    # 表で渡しても同じ
    assert recent_period([old, new], frame) == period


def test_records_for_other_period(tmp_path: Path) -> None:
    """
    違う期間で測った結果と切りそろえられるように, まとまり 1 つに足りずに
    外した日の件と, 日ごとの数えなかった行と系列を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 143 日分で学習し, 学習に使った最後の正解は 118 日目. 5 日増えたので, 正解
    # の分かる 119 日目から 144 日目のうち, 古い側の 5 日が 1 週間に足りない
    path = ahead_bundle(tmp_path, "model", sales(143), "point", 3,
                        [2.0, 1.0])
    frame = sales(148, seed=1)
    days = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    east = frame["shop"] == "東"
    # 東は 120 日目と 130 日目に予測できない. 西の 135 日目の正解は無く, 141 日目
    # に閉めたので, 138 日目からの正解も無い
    frame.loc[days.isin([120, 130]) & east, "z"] = np.nan
    frame.loc[(days == 138) & ~east, "y"] = np.nan
    frame = frame[(days < 141) | east].reset_index(drop=True)
    period = recent_period([path], frame)
    assert (period["start"], period["end"], period["blocks"]) == (
        day_name(124), day_name(144), 3
    )
    result = measure_bundle(path, frame, "mae", period=period)
    recut = result["recut"]

    # 外した 5 日の件
    want = expected_items(frame, [2.0, 1.0], [3], 119, 123)
    lost = {str(place) for place in frame.index[frame["z"].isna()]}
    found = {item["id"]: item["values"]["mae"] for item in recut["items"]}
    assert list(found) == [name for name in want if name not in lost]
    assert len(found) == 9
    for name, pair in found.items():
        assert pair == pytest.approx(want[name], abs=1e-3)
    assert all(item["groups"] == {} for item in recut["items"])

    # 日ごとの記録. 系列の番号は, 店ごとに 1 つ
    times = {(pd.Timestamp(one["at"]) - FIRST).days: one
             for one in recut["times"]}
    assert list(times) == list(range(119, 145))
    assert {day for day, one in times.items() if one["failed"]} == {120, 130}
    assert {day: one["unlabeled"] for day, one in times.items()
            if one["unlabeled"]} == {135: 1, 138: 1, 139: 1, 140: 1}
    assert all(len(one["series"]) == (1 if day >= 138 or day == 135 else 2)
               for day, one in times.items())
    assert result["left_out"] == {"failed": 1, "unlabeled": 4, "learned": 0}

    # 期間を渡さなければ, 記録も無い
    assert "recut" not in measure_bundle(path, frame, "mae")


def test_other_writing_of_data(tmp_path: Path) -> None:
    """
    日付の書き方やファイルの形式が学習のときと違っても, 学習に使った行を
    見つけて同じ期間を選ぶことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = ahead_bundle(tmp_path, "old", sales(103), "range", 3, [2.0, 0.0])
    frame = sales(130)
    days = pd.to_datetime(frame["day"])
    want = recent_period([path], frame)
    frame.assign(day=days.dt.strftime("%Y/%m/%d")).to_csv(
        tmp_path / "slash.csv", index=False
    )
    frame.assign(day=days).to_parquet(tmp_path / "typed.parquet")
    for name in ("slash.csv", "typed.parquet"):
        period = recent_period([path], tmp_path / name)
        assert {**period, "data_version": ""} == {**want, "data_version": ""}
        result = measure_bundle(path, tmp_path / name, "mae", period=period)
        assert len(result["items"]) == 2 * 7 * period["blocks"]


def test_boundary_rows_are_not_new(tmp_path: Path) -> None:
    """
    分割の境目で学習から外した行を, 学習に使っていない期間とみなさないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 67〜69 日目と 82〜84 日目は, 正解が後の分割に届くので学習に使って
    # いない. 半端な 85 日目も使わない
    frame = sales(103)
    path = ahead_bundle(tmp_path, "old", frame, "range", 3, [2.0, 0.0])
    period = recent_period([path], frame)
    assert (period["start"], period["end"], period["blocks"]) == (
        day_name(86), day_name(99), 2
    )
    result = measure_bundle(path, frame, "mae", period=period)
    assert min(item["at"] for item in result["items"]) == day_name(86)
    assert len(result["items"]) == 28


def test_missing_truth_and_input(tmp_path: Path) -> None:
    """
    先の期のどれかの正解が無い予測と, 予測できない行を数えず, 期間の外の行は
    数えなかった件にも入れないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 95 日目の東は行が無く, 90 日目の西は y が空, 88 日目の西は x が空.
    # 100 日目の x も空だが, 正解が揃わないので期間に入らない
    path = ahead_bundle(tmp_path, "old", sales(103), "range", 3, [2.0, 0.0])
    frame = sales(103)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    west = frame["shop"] == "西"
    frame.loc[(number == 90) & west, "y"] = np.nan
    frame.loc[(number == 88) & west, "x"] = np.nan
    frame.loc[(number == 100) & west, "x"] = np.nan
    frame = frame[~((number == 95) & ~west)].reset_index(drop=True)
    period = recent_period([path], frame)
    assert period["start"] == day_name(86)
    result = measure_bundle(path, frame, "mae", period=period)

    # 正解の無い件は, 90 日目の前の 3 日 (うち 88 日目は予測もできない) と,
    # 95 日目の前の 3 日
    assert result["left_out"] == {"failed": 1, "unlabeled": 5, "learned": 0}
    assert len(result["items"]) == 27 - 6


@pytest.mark.parametrize("mode, shifts", [("point", [1]),
                                          ("range", [1, 2])])
def test_closed_days_are_not_truth(
    tmp_path: Path, mode: str, shifts: list[int]
) -> None:
    """
    休業日の行を除いて学習した推論パッケージを, 休業日の売上の 0 と比べない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    mode: str
        point か range
    shifts: list[int]
        予測する期

    Returns
    ----------
    None
    """
    # 水曜日が休業日. 測るデータでは, 130 日目 (月曜日) の売上が分からない
    frame = sales(143)
    days = pd.to_datetime(frame["day"])
    frame["open"] = (days.dt.day_of_week != 2).astype(int)
    frame.loc[frame["open"] == 0, "y"] = 0.0
    path = ahead_bundle(
        tmp_path, "open", frame, mode, len(shifts), [2.0, 0.0], steps=[
            {"op": "filter_rows", "column": "open", "compare": "==",
             "value": 1},
            {"op": "lead", "mode": mode, "horizon": len(shifts),
             "by": ["shop"], "time": "day", "freq": "1D"},
            {**DROP, "columns": ["day", "shop", "open"]},
        ]
    )
    frame.loc[frame["day"] == day_name(130)[:10], "y"] = np.nan
    period = recent_period([path], frame)

    # 予測を出した日と, 予測した全ての日が営業日の件だけを, 1 行ずつ数える
    truth = {(row.day, row.shop): row.y for row in frame.itertuples()
             if row.open and not np.isnan(row.y)}
    want = {}
    for place, row in enumerate(frame.itertuples()):
        ahead = [
            truth.get(((pd.Timestamp(row.day) + pd.Timedelta(days=shift))
                       .strftime("%Y-%m-%d"), row.shop)) for shift in shifts
        ]
        inside = period["start"] <= pd.Timestamp(row.day).isoformat() <= (
            period["end"]
        )
        if inside and row.open and None not in ahead:
            want[str(place)] = [
                sum(abs(2.0 * row.x - value) for value in ahead),
                float(len(shifts))
            ]
    result = measure_bundle(path, frame, "mae", period=period)
    found = {item["id"]: item["values"]["mae"] for item in result["items"]}
    assert list(found) == list(want) and len(want) >= 20
    for name, pair in found.items():
        assert pair == pytest.approx(want[name], abs=1e-3)

    # 売上の分からない日に出した予測も, 先の売上が分かれば数える (2 日先は
    # 休業日)
    assert any(frame["day"][int(name)] == day_name(130)[:10]
               for name in found) == (mode == "point")

    # 期間を渡さずに測るときも, 休業日の行は正解にしない
    if mode == "point":
        whole = measure_bundle(path, frame, "mae")
        assert all(frame["open"][int(item["id"])] == 1
                   for item in whole["items"])


def test_dropped_rows_are_not_truth(tmp_path: Path) -> None:
    """
    前処理で除く重なった行と返品の行があっても, 除いた後の行だけで正解を
    決めて, きれいな表と同じ値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    clean = sales(143)
    number = (pd.to_datetime(clean["day"]) - FIRST).dt.days
    twins = clean[number.isin([20, 125])]
    returned = clean[number.isin([60, 128])].assign(y=-5.0)
    blank = clean[number == 131].assign(y=np.nan)
    frame = pd.concat([blank, clean, returned, twins], ignore_index=True)
    lead = {"op": "lead", "mode": "range", "horizon": 3, "by": ["shop"],
            "time": "day", "freq": "1D"}
    names = [("clean", clean, [lead, DROP]), ("messy", frame, [
        {"op": "filter_rows", "column": "y", "compare": ">", "value": 0},
        {"op": "drop_duplicates", "columns": ["day", "shop"]}, lead, DROP,
    ])]
    values = []
    for name, table, steps in names:
        path = ahead_bundle(tmp_path, name, table, "range", 3, [2.0, 0.0],
                            steps=steps)
        period = recent_period([path], table)
        assert (period["start"], period["end"]) == (day_name(119),
                                                    day_name(139))
        items = measure_bundle(path, table, "mae", period=period)["items"]
        values.append({
            (table["day"][int(item["id"])], table["shop"][int(item["id"])]):
            item["values"]["mae"] for item in items
        })
        assert len(items) == len(values[-1]) == 42
    assert values[0] == values[1]

    # 除く手順が無ければ, どの行が正解かが決まらないので断る
    good = ahead_bundle(tmp_path, "good", clean, "range", 3, [2.0, 0.0])
    with pytest.raises(NoRecentPeriod, match="同じ系列に同じ時刻の行") as (
        caught
    ):
        recent_period([good], frame)
    assert caught.value.place == 0


def test_period_starts_at_counted_row(tmp_path: Path) -> None:
    """
    記録の間隔が 1 期の長さと違っても, 期間の最初と最後が実際に数えた行の
    時刻になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日ごとの記録で, 7 日後だけを予測する
    frame = sales(143)
    path = ahead_bundle(tmp_path, "week", frame, "point", 1, [2.0, 0.0],
                        steps=[{"op": "lead", "horizon": 1, "by": ["shop"],
                                "time": "day", "freq": "7D"}, DROP])
    period = recent_period([path], frame)
    items = measure_bundle(path, frame, "mae", period=period)["items"]
    times = [item["at"] for item in items]
    assert (period["start"], period["end"]) == (min(times), max(times))
    assert len(items) == 2 * 7 * period["blocks"]
    assert len({item["groups"]["period"] for item in items}) == (
        period["blocks"]
    )


def test_rows_from_learning_period(tmp_path: Path) -> None:
    """
    学習に使った期間のいちばん新しい行が 1 行でも見つからなければ測らず, 古い
    行だけが無いデータは測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = ahead_bundle(tmp_path, "old", sales(103), "range", 3, [2.0, 0.0])
    frame = sales(130)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    whole = recent_period([path], frame)

    # 直近の 100 日だけを書き出したデータ
    recent = frame[number >= 30].reset_index(drop=True)
    found = recent_period([path], recent)
    for name in ("start", "end", "blocks", "learned_until"):
        assert found[name] == whole[name]

    # 検証用の最後の日の 1 行の値を直したデータと, 新しい行だけのデータ
    fixed = frame.copy()
    fixed.loc[(number == 81) & (frame["shop"] == "東"), "x"] += 1
    fresh = frame[number >= 90].reset_index(drop=True)
    for changed, count in [(fixed, "1 行"), (fresh, "24 行")]:
        with pytest.raises(NoRecentPeriod, match=(
            f"新しい側の {count}が、渡されたデータに見つかりません。いつまでの"
            "データで学習したかが分からないので、測りません。.*入れたファイルを"
            "渡してください"
        )) as caught:
            recent_period([path], changed)
        assert caught.value.place == 0

    # 学習のときの列が無いデータ
    with pytest.raises(NoRecentPeriod, match="学習のときにあった列 .z."):
        recent_period([path], frame.drop(columns="z"))


def test_refused_bundles(tmp_path: Path) -> None:
    """
    いつまでのデータで学習したかが分からない推論パッケージと, 時刻の順に先の
    数を予測しない推論パッケージを, どれの理由かが分かる形で断ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = sales(103)
    good = ahead_bundle(tmp_path, "good", frame, "range", 3, [2.0, 0.0])
    lead = {"op": "lead", "mode": "point", "horizon": 3, "by": ["shop"]}
    fill = {"op": "fill_dates", "by": ["shop"], "time": "day",
            "columns": ["x", "y", "z"]}
    timed = {**lead, "time": "day", "freq": "1D"}
    cases = {
        "random": ("時刻の順に分けずに学習している", {"split": {
            "method": "random", "valid": 0.2, "test": 0.1, "seed": 0
        }}),
        "same_day": ("何期か先の数を予測する", {"steps": [DROP]}),
        "rows": ("何期か先の数を予測する", {
            "steps": [lead, DROP], "load": {"time_column": "day"}
        }),
        "filled": ("日付を埋めるか行をまとめている", {
            "steps": [fill, timed, DROP]
        }),
        "unrecorded": ("学習に使った行の記録がありません", {}),
        "after": ("先へずらした後に、目的変数の値で行を絞っています", {
            "steps": [timed, {"op": "filter_rows", "column": "y",
                              "compare": ">", "value": 0}, DROP]
        }),
    }
    for name, (reason, more) in cases.items():
        mode = "range" if name == "unrecorded" else "point"
        path = ahead_bundle(tmp_path, name, frame, mode, 3, [2.0, 0.0],
                            **more)
        if name == "unrecorded":
            (path / "dataset" / "learned.npz").unlink()
        with pytest.raises(NoRecentPeriod, match=reason) as caught:
            recent_period([good, path], frame)
        assert caught.value.place == 1

    # 予測するものの違う 2 つと, 推論パッケージが無い場合
    for name, mode, horizon in [("point", "point", 3), ("long", "range", 4)]:
        path = ahead_bundle(tmp_path, name, frame, mode, horizon, [2.0, 0.0])
        with pytest.raises(NoRecentPeriod, match="何期先を予測するかが違う"
                           ) as caught:
            recent_period([good, path], frame)
        assert caught.value.place is None
    with pytest.raises(ValueError, match="1 つ以上渡して"):
        recent_period([], frame)


def test_too_short_period(tmp_path: Path) -> None:
    """
    学習に使っていない期間が 1 つのまとまりに足りなければ, 何日分が要るかを
    示して断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 予測を出せる 34 日のうち, テスト用は 5 日
    path = ahead_bundle(tmp_path, "short", sales(37), "range", 3, [2.0, 0.0])
    with pytest.raises(NoRecentPeriod, match="5 日分しかありません。測るには "
                       "7 日分以上"):
        recent_period([path], sales(37))
    assert recent_period([path], sales(39))["blocks"] == 1

    # テスト用の分割が無くても, 新しい行が増えれば測れる
    path = ahead_bundle(tmp_path, "whole", sales(37), "range", 3, [2.0, 0.0],
                        split={"method": "time", "valid": 0.2, "test": 0.0})
    with pytest.raises(NoRecentPeriod, match="0 日分しかありません"):
        recent_period([path], sales(37))
    period = recent_period([path], sales(60))
    assert period["learned_until"] == [day_name(36)]
    assert (period["start"], period["blocks"]) == (day_name(43), 2)


def test_period_belongs_to_data(tmp_path: Path) -> None:
    """
    期間を選んだときと違うデータ, 期間を学習に使った推論パッケージ, 予測する
    ものの違う推論パッケージ, まとまりの列を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = sales(143)
    old = ahead_bundle(tmp_path, "old", sales(103), "range", 3, [2.0, 0.0])
    new = ahead_bundle(tmp_path, "new", frame, "range", 3, [2.0, 0.0])
    other = ahead_bundle(tmp_path, "other", sales(103), "point", 3,
                         [2.0, 0.0])
    period = recent_period([old], frame)
    assert len(measure_bundle(old, frame, "mae", target="y",
                              period=period)["items"]) == 98
    with pytest.raises(NoRecentPeriod, match="一部を学習に使っています"):
        measure_bundle(new, frame, "mae", period=period)
    with pytest.raises(NoRecentPeriod, match="何期先を予測するかが違う"):
        measure_bundle(other, frame, "mae", period=period)
    with pytest.raises(ValueError, match="データの中身が違います"):
        measure_bundle(old, sales(144), "mae", period=period)
    with pytest.raises(ValueError, match="まとまりの列は選べません"):
        measure_bundle(old, frame, "mae", group_column="shop", period=period)
    with pytest.raises(ValueError, match="目的変数ではありません.*y から"):
        measure_bundle(old, frame, "mae", target="x", period=period)

    # 全ての先の期を予測する推論パッケージは, 期間を選ばずには測らない (1 行
    # ずつを別々の件として数えると, 差の幅が狭くなりすぎるため)
    with pytest.raises(ValueError, match="1 つの期を"):
        measure_bundle(old, frame, "mae")


@pytest.mark.parametrize("step, horizon, days", [
    ("1D", 1, 7), ("1D", 7, 7), ("1D", 8, 14), ("1D", 28, 28),
    ("1h", 1, 1), ("1h", 23, 1), ("1h", 24, 7), ("30min", 49, 7),
    ("1h", 169, 14), ("7D", 1, 7), ("7D", 4, 28), ("30D", 2, 60),
])
def test_block_length(step: str, horizon: int, days: int) -> None:
    """
    まとまりが, 予測する最も先の期より短くならず, 1 日以上先を予測するなら
    記録の細かさによらず週の単位に切り上がることを確かめる関数

    Parameters
    ----------
    step: str
        1 期の長さ
    horizon: int
        何期先か
    days: int
        まとまりの日数

    Returns
    ----------
    None
    """
    form = Ahead("day", pd.Timedelta(step), horizon, "range", ("y",))
    assert block_length(form) == pd.Timedelta(days=days)
