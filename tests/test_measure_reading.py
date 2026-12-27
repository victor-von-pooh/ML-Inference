"""
評価のデータの読み方や書き方の違いで, 測った数が変わらないことのテスト
"""
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import linear_spec
from ml_eda import export_dataset, load_data, load_dataset
from test_measure import (
    ALL_TRAIN, check_shape, class_bundle, fixed_bundle, line_bundle,
    shuffled_days, values_of
)
from test_rank_bundle import ITEMS, USERS, two_tower_spec, write_run
from test_targets import two_targets

from ml_inference import (
    infer, load_bundle, make_bundle, make_rank_bundle, measure_answers,
    measure_bundle, read_source
)
from ml_inference.class_labels import class_names, rewriting_steps
from ml_inference.evaluation import plain_column
from ml_inference.learned_types import distinct_forms, form_choices

# 分類のレシピと, x が正なら 2 つ目のクラスを答える重み
CLASSIFY = {"target": "y", "task": "classification"}
SIGNED = [[0.0], [1.0]]


def data_forms(
    root: Path, name: str, frame: pd.DataFrame, days: list[str]
) -> dict:
    """
    同じ中身の表を, 渡し方ごとに用意する関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    name: str
        ファイルの名前
    frame: pd.DataFrame
        日付を文字で持つ表
    days: list[str]
        日付の列

    Returns
    ----------
    forms: dict
        渡し方の名前から, ファイルの場所か表
    """
    timed = frame.assign(**{day: pd.to_datetime(frame[day]) for day in days})
    forms = {
        "csv": root / f"{name}.csv", "timed_file": root / f"{name}.parquet",
        "text_file": root / f"{name}_text.parquet", "text": frame,
        "timed": timed,
    }
    frame.to_csv(forms["csv"], index=False)
    timed.to_parquet(forms["timed_file"])
    frame.to_parquet(forms["text_file"])

    return forms


def test_truth_is_used_as_written(tmp_path: Path) -> None:
    """
    条件で 2 つに分けて学習した推論パッケージも, 評価のデータに書いてある
    正解と比べ, 答えを渡したときと同じ数になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # x が正なら多い, 負なら少ないと答えるように重みを決める
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5],
                          "y": [80.0, 10.0, 70.0, 20.0]})
    steps = [{"op": "condition", "column": "y", "compare": ">=",
              "value": 60, "positive": "多い", "negative": "少ない"}]
    recipe = {**CLASSIFY, "steps": steps}
    first = fixed_bundle(tmp_path, "first", train, recipe, SIGNED, [0.0, 0.0])
    path = first if load_bundle(first).classes[1] == "多い" else fixed_bundle(
        tmp_path, "second", train, recipe, SIGNED[::-1], [0.0, 0.0]
    )

    # 予測は順に 多い, 少ない, 多い
    frame = pd.DataFrame({"x": [1.0, -1.0, 2.0],
                          "y": ["多い", "少ない", "少ない"]})
    result = measure_bundle(path, frame, "accuracy")
    assert values_of(result, "accuracy") == {
        "0": [1.0, 1.0], "1": [1.0, 1.0], "2": [0.0, 1.0]
    }
    answers = measure_answers(frame, ["多い", "少ない", "多い"], "accuracy",
                              "y")
    assert answers["items"] == result["items"]
    assert result["split_target"] is False

    # 分ける前の数なら, 何を入れればよいかを伝えて止まる
    before = frame.assign(y=[90.0, 30.0, 75.0])
    with pytest.raises(ValueError, match="直す前の値 \\(90、30.*同じ名前を"):
        measure_bundle(path, before, "accuracy")
    with pytest.raises(ValueError, match="列 y がありません.*同じ名前を入れた"):
        measure_bundle(path, frame[["x"]], "accuracy")


@pytest.mark.parametrize("value, truth, told", [
    # 0 なら 1. 分ける前の値でも分けた後の値でも同じ印
    (0, [0, 1, 0, 1], True), (0, [1, 0, 1, 0], True),
    (0, ["0", "1", "0", "1"], True),
    # 1 なら 1 は, どちらと読んでも同じ (文字の 0 と 1 でも)
    (1, [1, 0, 1, 0], False), (1, ["1", "0", "1", "0"], False),
    # 「解約」と比べる条件に, 0 と 1 は分ける前の値ではない
    ("解約", [1, 0, 1, 0], False),
])
def test_split_target_is_told(
    tmp_path: Path, value: Any, truth: list, told: bool
) -> None:
    """
    条件で 2 つに分けた目的変数の正解が, 分ける前の値とも分けた後の値とも
    読めるときだけ印を付け, 書いてあるとおりに読むことを確かめる関数. 書き
    出した分割では, 陽性のクラスがどちらとも読めるときに印を付ける

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    value: Any
        1 にする値
    truth: list
        評価のデータの正解
    told: bool
        印が付くか

    Returns
    ----------
    None
    """
    # x が正なら 1 と答えるので, 予測は 1, 0, 1, 0
    other = "継続" if isinstance(value, str) else 1 - value
    path = fixed_bundle(
        tmp_path, "split",
        pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5],
                      "y": [value, other, value, other]}),
        {**CLASSIFY, "steps": [{"op": "condition", "column": "y",
                                "compare": "==", "value": value}]},
        SIGNED, [0.0, 0.0]
    )
    frame = pd.DataFrame({"x": [1.0, -1.0, 2.0, -2.0], "y": truth})
    result = measure_bundle(path, frame, "accuracy")
    assert result["split_target"] is told
    assert [top for top, _ in values_of(result, "accuracy").values()] == [
        float(int(name) == guess) for name, guess in zip(truth, [1, 0, 1, 0])
    ]

    # 書き出した分割の正解は分けた後の値と決まっているので, 陽性のクラスを
    # 使う指標のときだけ. 答えには分け方が無い
    source = {"dataset": tmp_path / "split_dataset", "split": "train"}
    split = measure_bundle(path, source, "accuracy")
    chosen = measure_bundle(path, source, "recall", positive="1")
    answers = measure_answers(frame, truth, "accuracy", "y")
    assert split["split_target"] is False
    assert chosen["split_target"] is told
    assert answers["split_target"] is False


@pytest.mark.parametrize("compare, value, truth, saved, refused", [
    # 5 以上なら 1 に, 分ける前の数と「不明」
    (">=", 5, ["7", "0", "9", "1", "不明"], True, True),
    # 1 未満なら 1 に, 分ける前の 0 と 1 と, 数にできない文字か空の文字
    ("<", 1, ["0", "1", "0", "1", "不明"], True, False),
    ("<", 1, ["0", "1", "0", "1", ""], False, False),
])
def test_split_target_with_words(
    tmp_path: Path, compare: str, value: int, truth: list[str],
    saved: bool, refused: bool
) -> None:
    """
    数の条件で分けた目的変数の正解に, 数にできない文字が混ざっていても,
    分ける前の数を断るか, 分けた後の値として読んだ印を付けることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    compare: str
        条件の比べ方
    value: int
        条件の数
    truth: list[str]
        評価のデータの正解
    saved: bool
        CSV に書いて渡すか (表のままなら文字の列)
    refused: bool
        断るか

    Returns
    ----------
    None
    """
    # x が正なら 1 と答える. 正しい予測は 1, 0, 1, 0
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5],
                          "y": [0, 9, 0, 9] if compare == "<"
                          else [9, 0, 9, 0]})
    path = fixed_bundle(
        tmp_path, "split", train,
        {**CLASSIFY, "steps": [{"op": "condition", "column": "y",
                                "compare": compare, "value": value}]},
        SIGNED, [0.0, 0.0]
    )
    frame = pd.DataFrame({"x": [1.0, -1.0, 2.0, -2.0, 3.0], "y": truth})
    source: Any = frame
    if saved:
        source = tmp_path / "truth.csv"
        frame.to_csv(source, index=False)
    if refused:
        with pytest.raises(ValueError, match="直す前の値"):
            measure_bundle(path, source, "accuracy")
    else:
        result = measure_bundle(path, source, "accuracy")
        assert result["split_target"] is True


def test_encoded_classes_keep_their_names(tmp_path: Path) -> None:
    """
    目的変数を番号に変えて学習した推論パッケージの答えを, 元の名前に戻して
    比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 名前の順に いぬ が 0, ねこ が 1
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5],
                          "y": ["ねこ", "いぬ", "ねこ", "いぬ"]})
    path = fixed_bundle(
        tmp_path, "encoded", train,
        {**CLASSIFY, "steps": [{"op": "label_encode", "columns": ["y"]}]},
        SIGNED, [0.0, 0.0]
    )
    assert load_bundle(path).classes == ["0", "1"]
    frame = pd.DataFrame({"x": [1.0, 2.0, -2.0],
                          "y": ["ねこ", "いぬ", "いぬ"]})
    result = measure_bundle(path, frame, ["accuracy", "recall"],
                            positive="ねこ")
    assert values_of(result, "accuracy") == {
        "0": [1.0, 1.0], "1": [0.0, 1.0], "2": [1.0, 1.0]
    }
    assert values_of(result, "recall")["0"] == [1.0, 1.0]


def on_target(op: str, **params: Any) -> dict:
    """
    目的変数にかける手順を作る関数

    Parameters
    ----------
    op: str
        手順の名前
    **params: Any
        手順の設定

    Returns
    ----------
    spec: dict
        レシピの手順
    """
    spec = {"op": op, "columns": ["y"], **params}

    return spec


ENCODE = on_target("label_encode")


@pytest.mark.parametrize("values, steps", [
    # 番号に変えた後に, 番号の型や書き方を変える手順
    ((1, 2), [ENCODE]), ((1, 2), [ENCODE, on_target("cast", to="float")]),
    ((1, 2), [ENCODE, on_target("cast", to="category")]),
    ((1, 2), [ENCODE, on_target("cast", to="datetime")]),
    ((1, 2), [ENCODE, on_target("cast", to="float"),
              on_target("cast", to="str")]),
    ((1, 2), [ENCODE, on_target("cast", to="str"),
              on_target("normalize_text")]),
    ((1, 2), [ENCODE, on_target("cast", to="str"), ENCODE]),
    (("いぬ", "ねこ"), [ENCODE, on_target("cast", to="str")]),
    # 目盛りを変える手順 (番号に変える前, 後, 番号に変えない場合)
    ((1, 2), [on_target("minmax")]), ((1, 2), [on_target("standardize")]),
    ((1, 2), [on_target("log")]), ((0.1, 0.3), [on_target("standardize")]),
    ((1, 2), [on_target("minmax"), ENCODE]),
    ((1, 2), [ENCODE, on_target("standardize")]),
    ((1, 2), [on_target("minmax"), on_target("log"), ENCODE,
              on_target("cast", to="float")]),
    ((1, 2), [on_target("clip")]),
    # 目盛りを変えた後に, 数を変えない型の変換をする手順
    ((1, 2), [on_target("minmax"), on_target("cast", to="float")]),
    ((1, 2), [on_target("minmax"), on_target("cast", to="int"), ENCODE]),
    ((1, 2), [on_target("cast", to="float"), on_target("minmax"),
              on_target("cast", to="int"), on_target("standardize")]),
    ((1, 2), [on_target("standardize"), on_target("cast", to="str"), ENCODE]),
    ((0.1, 0.3), [on_target("log"), on_target("cast", to="category")]),
    # ほかの列と一緒にかけた手順
    ((1, 2), [on_target("label_encode", columns=["z", "y"]),
              on_target("cast", to="float", columns=["z", "y"])]),
])
def test_classes_are_measured_as_written(
    tmp_path: Path, values: tuple, steps: list
) -> None:
    """
    目的変数を書き換えて学習した推論パッケージも, 正解と陽性のクラスを
    データに書いてある値で受け取り, 書き出した分割でも同じ値で数えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    values: tuple
        x が負の行と正の行の, 目的変数の値
    steps: list
        前処理の手順

    Returns
    ----------
    None
    """
    x = np.array([side * (index + 1) for index in range(20)
                  for side in (-1.0, 1.0)])
    train = pd.DataFrame({"x": x, "z": ["a", "b"] * 20,
                          "y": [values[int(value > 0)] for value in x]})
    path = fixed_bundle(tmp_path, "steps", train, {
        **CLASSIFY, "steps": [
            *map(dict, steps), {"op": "drop_columns", "columns": ["z"]}
        ],
        "split": {"method": "random", "valid": 0.2, "test": 0.4, "seed": 0},
    }, SIGNED, [0.0, 0.0])

    # 3 件のうち 2 件が正の行. 正解の 1 件だけを逆に書く
    frame = pd.DataFrame({"x": [100.0, 101.0, -102.0], "z": ["a", "b", "a"],
                          "y": [values[1], values[1], values[1]]})
    metrics = ["accuracy", "recall"]
    result = measure_bundle(path, frame, metrics, positive=values[1])
    assert result["unknown_classes"] == {}
    assert values_of(result, "accuracy") == {
        "0": [1.0, 1.0], "1": [1.0, 1.0], "2": [0.0, 1.0]
    }
    assert list(values_of(result, "recall").values()) == [
        [1.0, 1.0], [1.0, 1.0], [0.0, 1.0]
    ]

    # 書き出した分割. 正の行と負の行の数は違う
    dataset = tmp_path / "steps_dataset"
    rows = load_dataset(dataset).frames["test"]["x"]
    sides = {values[0]: int((rows < 0).sum()), values[1]: int(
        (rows > 0).sum()
    )}
    assert len(set(sides.values())) == 2
    for positive, count in sides.items():
        result = measure_bundle(path, {"dataset": dataset, "split": "test"},
                                metrics, positive=positive)
        recall = values_of(result, "recall").values()
        assert sum(total for _, total in recall) == count
        assert sum(top for top, _ in recall) == count


def test_numbers_of_classes_are_refused(tmp_path: Path) -> None:
    """
    正解に番号に変えた後の値を渡すと, 書いてある値として数えずに止まり, 入れる
    値を言うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5], "y": [2, 1, 2, 1]})
    path = fixed_bundle(tmp_path, "numbers", train, {
        **CLASSIFY, "steps": [ENCODE, on_target("cast", to="float")]
    }, SIGNED, [0.0, 0.0])
    frame = pd.DataFrame({"x": [1.0, 2.0, -2.0], "y": [1, 1, 0]})
    with pytest.raises(ValueError, match="後の値 \\(0 など\\).*1、2 のどれか"):
        measure_bundle(path, frame, "accuracy")

    # 元の値が番号と同じ文字でも, 分ける前の値ならそう言う
    path = fixed_bundle(tmp_path, "named", train.assign(y=[1, 0, 1, 0]), {
        **CLASSIFY, "steps": [
            {"op": "condition", "column": "y", "compare": "==", "value": 1,
             "positive": "解約", "negative": "継続"}, ENCODE
        ]
    }, SIGNED, [0.0, 0.0])
    with pytest.raises(ValueError, match="前の値.*継続、解約 のどれか"):
        measure_bundle(path, frame, "accuracy")


def test_cut_numbers_are_not_restored(tmp_path: Path) -> None:
    """
    標準化した値を整数にしたクラスは, 端数が無くなって元の値が分からないので,
    別の値の名前を付けず, 元の値の正解を渡すと止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    x = [-1.0] * 8 + [1.0] * 22
    train = pd.DataFrame({"x": x, "y": [1 if value < 0 else 2
                                        for value in x]})
    path = fixed_bundle(tmp_path, "cut", train, {**CLASSIFY, "steps": [
        on_target("standardize"), on_target("cast", to="int")
    ]}, SIGNED, [0.0, 0.0])
    bundle = load_bundle(path)
    assert class_names(bundle) == bundle.classes == ["-1", "0"]
    assert rewriting_steps(bundle) == []
    with pytest.raises(ValueError, match="前の値.*-1、0 のどれか"):
        measure_bundle(path, train.assign(x=train["x"] * 3), "accuracy")


def test_unlearned_class_after_steps(tmp_path: Path) -> None:
    """
    番号に変えて学習していても, 学習に無いクラスが正解に混ざっているだけなら
    止まらず, 外れとして数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    train = pd.DataFrame({"x": [0.5, -0.5, 1.5, -1.5], "y": [2, 1, 2, 1]})
    path = fixed_bundle(tmp_path, "unknown", train, {
        **CLASSIFY, "steps": [ENCODE, on_target("cast", to="float")]
    }, SIGNED, [0.0, 0.0])
    frame = pd.DataFrame({"x": [1.0, 2.0, -2.0], "y": [1, 1, 0]})
    result = measure_bundle(path, frame.assign(y=[2, 0, 1]), "accuracy")
    assert result["unknown_classes"] == {"0": 1}


@pytest.mark.parametrize("y, steps, names", [
    # 条件で 2 つに分けたら, 分けた後の値を正解に書く
    ([1, 2, 1, 2, 1, 2, 1, 2], [ENCODE, {
        "op": "condition", "column": "y", "compare": "==", "value": 0
    }], ["0", "1"]),
    ([1, 2, 1, 2, 1, 2, 1, 2], [on_target("minmax"), {
        "op": "condition", "column": "y", "compare": "==", "value": 0
    }, ENCODE], ["0", "1"]),
    # 切り詰めて 1 と 2 が同じクラスになったら, どちらの名前も付けない
    ([1, 2, 3, 3, 3, 3, 3, 3], [ENCODE, on_target("clip", factor=0)],
     ["1.75", "3"]),
])
def test_names_that_cannot_be_undone(
    tmp_path: Path, y: list, steps: list, names: list
) -> None:
    """
    元の値と 1 つずつ対応しない手順の後のクラスは, 元の値の名前にしないこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    y: list
        学習のデータの目的変数
    steps: list
        前処理の手順
    names: list
        クラスの名前

    Returns
    ----------
    None
    """
    train = pd.DataFrame({"x": np.arange(8.0), "y": y})
    path = fixed_bundle(tmp_path, "names", train, {
        **CLASSIFY, "steps": [dict(spec) for spec in steps]
    }, SIGNED, [0.0, 0.0])
    assert class_names(load_bundle(path)) == names


def test_clipped_truth_is_refused(tmp_path: Path) -> None:
    """
    切り詰めて学習した推論パッケージに切り詰める前の値を渡すと, 外れとして
    数えずに止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    train = pd.DataFrame({"x": np.arange(8.0),
                          "y": [1, 2, 3, 3, 3, 3, 3, 3]})
    path = fixed_bundle(tmp_path, "clipped", train, {
        **CLASSIFY, "steps": [on_target("clip", factor=0)]
    }, SIGNED, [0.0, 0.0])
    frame = pd.DataFrame({"x": [10.0, 11.0], "y": [1, 3]})
    with pytest.raises(ValueError, match="前の値 \\(1 など"):
        measure_bundle(path, frame, "accuracy")


def test_learned_rows_with_dates(tmp_path: Path) -> None:
    """
    日付が学習では文字, 評価では日時の型でも, その逆でも, 学習に使った件が
    外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付の列が 2 つ. 後ろの 2 行が学習に使った行
    train = pd.DataFrame({
        "day": [f"2026-01-{day:02d}" for day in range(1, 21)],
        "signup": [f"2024-03-{day:02d}" for day in range(20, 0, -1)],
        "x": np.arange(20.0), "y": np.arange(20.0) * 2,
    })
    fresh = train.iloc[:2].assign(day=["2026-02-01", "2026-02-02"])
    frame = pd.concat([fresh, train.iloc[4:6]], ignore_index=True)
    forms = data_forms(tmp_path, "evaluation", frame, ["day", "signup"])
    drop = {"op": "drop_columns", "columns": ["day", "signup"]}
    recipe = {"target": "y", "task": "regression", "steps": [drop]}
    timed = train.assign(day=pd.to_datetime(train["day"]),
                         signup=pd.to_datetime(train["signup"]))

    # 学習では, 全て文字, day だけ日時, 全て日時 (CSV と parquet)
    learned = {
        "words": (train, {"kind": "table"}, "csv"),
        "one": (train, {"time_column": "day"}, "csv"),
        "all": (train, {}, "csv"), "file": (timed, {}, "parquet"),
    }
    for name, (rows, load, suffix) in learned.items():
        path = fixed_bundle(tmp_path, name, rows, recipe, [[2.0]], [0.0],
                            load, suffix)
        for form, given in forms.items():
            result = measure_bundle(path, given, "mae")
            assert result["left_out"]["learned"] == 2, (name, form)
            assert result["learned_checked"] is True, (name, form)
            assert [item["id"] for item in result["items"]] == ["0", "1"]


def test_forms_are_tried_from_likely_ones() -> None:
    """
    試す型の組み合わせが上限を超えると, 数の日付だけが混ざった表, 日時の型と
    文字が混ざった表の順に試すのをやめ, 後のものをやめたときだけ照らし合わ
    せたことにしないのを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    days = pd.Series(pd.date_range("2025-01-01", periods=3))
    kinds = {"time": days, "word": days.dt.strftime("%Y-%m-%d"),
             "number": days.dt.strftime("%Y%m%d").astype(int)}
    names = {id(form): name for name, form in kinds.items()}
    forms = {"a": list(kinds.values()), "b": list(kinds.values()),
             "c": [days], "x": [pd.Series([1.0, 2.0, 3.0])]}

    def tried(limit: int) -> tuple[set, bool]:
        choices, whole = form_choices([{}], forms, ["a", "b", "c"], limit)
        assert len(choices) <= limit
        return {(names[id(a)], names[id(b)])
                for _, a, b, _, _ in choices}, whole

    mixed = {(a, b) for a in ("time", "word") for b in ("time", "word")}
    assert tried(9) == ({(a, b) for a in kinds for b in kinds}, True)
    assert tried(8) == (mixed | {("number", "number")}, True)
    assert tried(4) == ({(name, name) for name in kinds}, False)

    # 文字の 10001 と数の 10001 は, 同じ指紋なので 1 つだけ試す
    words = pd.Series(["10001", "10002"])
    assert len(distinct_forms([words, words.astype(int)])) == 1
    assert len(distinct_forms([words.str.zfill(6), words.astype(int)])) == 2


def test_unknown_types_are_not_checked(tmp_path: Path) -> None:
    """
    学習のときの値の書き方に戻せず, 学習に使った件かを照らせないときは,
    照らし合わせたことにしないのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2026/1/5 の書き方で学習した文字の日付は, 日時の型からは戻せない
    train = pd.DataFrame({"day": [f"2026/1/{day}" for day in range(1, 7)],
                          "x": np.arange(6.0), "y": np.arange(6.0) * 2})
    drop = {"op": "drop_columns", "columns": ["day"]}
    path = line_bundle(tmp_path, "slash", train, [drop], {"kind": "table"})
    result = measure_bundle(path, train, "mae")
    assert result["left_out"]["learned"] == 6
    assert result["learned_checked"] is True
    result = measure_bundle(
        path, train.assign(day=pd.to_datetime(train["day"])), "mae"
    )
    assert result["learned_checked"] is False

    # 001 の番号. CSV からは書かれた文字が分かり, 整数の表からは分からない
    codes = pd.DataFrame({"code": [f"{code:03d}" for code in range(6)],
                          "x": np.arange(6.0), "y": np.arange(6.0) * 2})
    source = tmp_path / "codes.csv"
    codes.to_csv(source, index=False)
    recipe = {"target": "y", "task": "regression", "steps": [
        {"op": "drop_columns", "columns": ["code"]}
    ]}
    words = fixed_bundle(tmp_path, "words", codes, recipe, [[2.0]], [0.0],
                         suffix="parquet")
    numbers = fixed_bundle(tmp_path, "numbers", codes, recipe, [[2.0]],
                           [0.0])
    for path, given in [(words, source), (words, codes), (numbers, source),
                        (numbers, codes)]:
        result = measure_bundle(path, given, "mae")
        assert result["left_out"]["learned"] == 6
        assert result["learned_checked"] is True
    result = measure_bundle(words, codes.assign(code=range(6)), "mae")
    assert result["learned_checked"] is False


def test_learned_rows_with_long_decimals(tmp_path: Path) -> None:
    """
    桁の多い小数を CSV で学習しても, 同じ値の CSV, parquet, 表のどれで
    測っても学習に使った件が外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # pandas 3.0 までは, CSV から読むと約 1 割の値の最後の桁がずれる
    x = np.random.default_rng(0).random(200) * 100
    train = pd.DataFrame({"x": x, "y": 2 * x})
    path = line_bundle(tmp_path, "long", train, [])
    forms = data_forms(tmp_path, "evaluation", train, [])
    versions = set()
    for given in forms.values():
        result = measure_bundle(path, given, "mae")
        assert result["left_out"]["learned"] == 200
        assert result["learned_checked"] is True
        versions.add(result["data_version"])
    assert len(versions) == 1


def test_learned_rows_with_numbered_days(tmp_path: Path) -> None:
    """
    20250101 の形の数で学習した日付を評価で日時の型にしても, その逆でも,
    学習に使った件が外れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付の列が 2 つ. signup は数で学習したときも日付の書き方
    days = pd.date_range("2025-01-01", periods=12)
    timed = pd.DataFrame({"day": days, "signup": days[::-1],
                          "x": np.arange(12.0), "y": np.arange(12.0) * 2})
    numbered = timed.assign(
        day=[int(day) for day in days.strftime("%Y%m%d")],
        signup=days[::-1].strftime("%Y-%m-%d")
    )
    numbered.to_csv(tmp_path / "numbered.csv", index=False)
    timed.to_parquet(tmp_path / "timed.parquet")
    recipe = {"target": "y", "task": "regression", "steps": [
        {"op": "drop_columns", "columns": ["day", "signup"]}
    ]}
    for name, train, load, suffix in [
        ("csv", numbered, {}, "csv"),
        ("words", numbered, {"kind": "table"}, "csv"),
        ("file", timed, {}, "parquet"),
    ]:
        path = fixed_bundle(tmp_path, name, train, recipe, [[2.0]], [0.0],
                            load, suffix)
        for given in (timed, numbered, tmp_path / "timed.parquet",
                      tmp_path / "numbered.csv"):
            result = measure_bundle(path, given, "mae")
            assert result["left_out"]["learned"] == 12, name
            assert result["learned_checked"] is True, name

    # 時刻のある日時は, 日付だけの数だったことが無い
    later = timed.assign(day=days + pd.Timedelta(hours=9))
    assert measure_bundle(tmp_path / "csv", later, "mae")[
        "left_out"
    ]["learned"] == 0


def test_learned_rows_with_float32(tmp_path: Path) -> None:
    """
    評価の側だけが小数を float32 で持っていても学習に使った件が外れ, 落ちた
    桁を戻せない行が残るときは照らし合わせたことにしないのを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 0.1 刻みの値は, float32 にしても元の小数に戻せる
    x = np.array([round(0.1 * place, 1) for place in range(1, 21)])
    train = pd.DataFrame({"x": x, "y": 2 * x})
    path = line_bundle(tmp_path, "short", train, [])
    narrow = train.assign(x=train["x"].astype(np.float32))
    result = measure_bundle(path, narrow, "mae")
    assert result["left_out"]["learned"] == 20
    assert result["learned_checked"] is True

    # 桁の多い値は戻せない. 0.5 のように桁の落ちない行だけが合う
    long = pd.DataFrame({"x": [0.5, 1 / 3, 2 / 3], "y": [1.0, 2 / 3, 4 / 3]})
    path = line_bundle(tmp_path, "long", long, [])
    result = measure_bundle(
        path, long.assign(x=long["x"].astype(np.float32)), "mae"
    )
    assert result["left_out"]["learned"] == 1
    assert result["learned_checked"] is False

    # float32 で学習した列は, 評価が float64 でも合う
    path = fixed_bundle(tmp_path, "narrow", narrow, {
        "target": "y", "task": "regression"
    }, [[2.0]], [0.0], suffix="parquet")
    for given in (narrow, train):
        result = measure_bundle(path, given, "mae")
        assert result["left_out"]["learned"] == 20
        assert result["learned_checked"] is True


def test_classes_starting_with_zero(tmp_path: Path) -> None:
    """
    01 のようなクラスは, 評価の CSV が数だけでも書かれた文字で比べ, 整数に
    なった表では止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習には A もあるので文字のクラス. 重みは x が正なら 02 を答える
    train = pd.DataFrame({"x": [-1.5, -0.5, 1.5, 0.5],
                          "y": ["01", "01", "02", "A"]})
    path = fixed_bundle(tmp_path, "led", train, CLASSIFY,
                        [[-1.0], [1.0], [0.0]], [0.0, 0.0, -9.0])
    assert load_bundle(path).classes == ["01", "02", "A"]
    frame = pd.DataFrame({"x": [-1.0, 1.0, 2.0], "y": ["01", "02", "01"]})
    source = tmp_path / "evaluation.csv"
    frame.to_csv(source, index=False)
    expected = {"0": [1.0, 1.0], "1": [1.0, 1.0], "2": [0.0, 1.0]}
    for given in (source, frame):
        result = measure_bundle(path, given, "accuracy")
        assert values_of(result, "accuracy") == expected
        assert result["unknown_classes"] == {}
        answers = measure_answers(given, ["01", "02", "02"], "accuracy", "y")
        assert values_of(answers, "accuracy") == expected

    # 整数の 1 が 01 だったかは決められない
    with pytest.raises(ValueError, match="0 で始まるクラス.*文字のまま"):
        measure_bundle(path, frame.assign(y=[1, 2, 1]), "accuracy")

    # 数だけの CSV で学習するとクラスは 1 と 2 になり, 01 は 1 と同じ
    plain = fixed_bundle(tmp_path, "plain", train.assign(
        y=["01", "01", "02", "02"]
    ), CLASSIFY, SIGNED, [0.0, 0.0])
    assert load_bundle(plain).classes == ["1", "2"]
    for given in (source, frame, frame.assign(y=[1, 2, 1])):
        result = measure_bundle(plain, given, "accuracy")
        assert values_of(result, "accuracy") == expected


def test_texts_made_of_digits(tmp_path: Path) -> None:
    """
    数字だけの正解の文を, CSV に書かれている文字のまま比べることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 空があると, CSV の数の列は 123.0 のような小数で読まれる
    source = tmp_path / "digits.csv"
    source.write_text("truth,old\n123,123\n0045,0046\n,7\n6.50,6.5\n",
                      "utf-8")
    expected = {"0": [0.0, 3.0], "1": [1.0, 4.0], "3": [1.0, 4.0]}
    for answers in ("old", ["123", "0046", "7", "6.5"]):
        result = measure_answers(source, answers, "cer", "truth")
        assert values_of(result, "cer") == expected
        assert result["left_out"]["unlabeled"] == 1

    # 数になった表では, 0045 だったかを決められない
    frame = pd.DataFrame({"truth": [123, 45]})
    result = measure_answers(frame, ["123", "46"], "cer", "truth")
    assert values_of(result, "cer") == {"0": [0.0, 3.0], "1": [1.0, 2.0]}
    with pytest.raises(ValueError, match="0 で始まる答え"):
        measure_answers(frame, ["123", "0045"], "cer", "truth")


def test_row_lags_follow_time(tmp_path: Path) -> None:
    """
    前の行の値を使う推論パッケージでは, 日付の順でない表も時刻の順に直して
    予測し, 識別子は渡した表の位置のままにすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 前の行の x をそのまま答えるモデル
    train = pd.DataFrame({
        "day": pd.date_range("2025-01-01", periods=8).strftime("%Y-%m-%d"),
        "x": 900.0 + np.arange(8), "y": np.arange(8.0),
    })
    path = fixed_bundle(tmp_path, "lag", train, {
        "target": "y", "task": "regression", "steps": [
            {"op": "lag", "columns": ["x"], "lags": [1]},
            {"op": "drop_columns", "columns": ["day", "x"]},
        ]
    }, [[1.0]], [0.0], {"time_column": "day"})

    # 正解は前の日の x に, 行の位置を足した値. 最初の日は予測できない
    frame = pd.DataFrame({
        "day": ["2026-01-03", "2026-01-01", "2026-01-02", "2026-01-04"],
        "x": [30.0, 10.0, 20.0, 40.0], "y": [20.0, 0.0, 12.0, 33.0],
    })
    forms = data_forms(tmp_path, "evaluation", frame, ["day"])
    forms["read"] = load_data(forms["csv"], kind="table")
    for form, given in forms.items():
        result = measure_bundle(path, given, "mae", time_column="day")
        assert values_of(result, "mae") == {
            "0": [0.0, 1.0], "2": [2.0, 1.0], "3": [3.0, 1.0]
        }, form
        assert result["left_out"]["failed"] == 1
        assert result["items"][0]["at"] == "2026-01-03T00:00:00"

    # 時刻の列が分からなければ, 渡した順のまま予測せずに止まる
    with pytest.raises(ValueError, match="時刻の列が分からない"):
        measure_bundle(path, frame.drop(columns="day"), "mae")


def test_unknown_classes_are_counted(tmp_path: Path) -> None:
    """
    答えに無いクラスが正解だった件を, 外れとして数えたうえで, 正解の名前ごと
    の件数を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 大文字と空白の違い. 予測できない件と正解の無い件は数えない
    path = class_bundle(tmp_path)
    frame = pd.DataFrame({
        "x": [1.0, -1.0, -2.0, -3.0, -1.0, np.nan, 2.0],
        "label": ["yes", "No", "no ", "No", "no", "No", None],
    })
    result = measure_bundle(path, frame, ["accuracy", "loss"])
    check_shape(result, ["accuracy", "loss"])
    assert result["unknown_classes"] == {"No": 2, "no ": 1}
    assert [top for top, _ in values_of(result, "accuracy").values()] == [
        1.0, 0.0, 0.0, 0.0, 1.0
    ]

    # 確率の表からは分かり, 答えの並びからは分からない
    chance = pd.DataFrame({"yes": [0.75] * 7, "no": [0.25] * 7})
    answers = measure_answers(frame, chance, "loss", "label")
    assert answers["unknown_classes"] == {"No": 3, "no ": 1}
    assert values_of(answers, "loss")["4"][0] == pytest.approx(math.log(4))
    listed = measure_answers(frame, ["no"] * 7, "accuracy", "label")
    assert listed["unknown_classes"] is None


def test_target_is_a_target(tmp_path: Path) -> None:
    """
    正解の列を選ぶとその列の予測と比べ, 目的変数でない列は断ることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # a = x, b = 2x + 1 を当てるモデル
    path = two_targets(tmp_path)
    frame = pd.DataFrame({"x": [20.0, 30.0], "a": [21.0, 30.0],
                          "b": [44.0, 61.0], "c": [20.0, 30.0]})
    for target, wrong in [("a", [1.0, 0.0]), ("b", [3.0, 0.0])]:
        result = measure_bundle(path, frame, "mae", target=target)
        assert [top for top, _ in values_of(result, "mae").values()] == (
            pytest.approx(wrong, abs=1e-3)
        )
    with pytest.raises(ValueError, match="c は、.*目的変数では.* a、b から"):
        measure_bundle(path, frame, "mae", target="c")


def test_date_keys_are_the_same(tmp_path: Path) -> None:
    """
    日付の列を識別子やまとまりにしても, CSV と parquet と表で同じ値になる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付だけの列と, 時刻もある列
    frame = pd.DataFrame({
        "day": ["2026-01-02", "2026-01-01", "2026-01-01"],
        "seen": ["2026-01-01 09:30:00", "2026-01-01 00:00:00",
                 "2026-01-01 18:00:00"],
        "y": [1.0, 2.0, 3.0],
    })
    forms = data_forms(tmp_path, "evaluation", frame, ["day", "seen"])
    results = {}
    for form, given in forms.items():
        results[form] = measure_answers(
            given, [1.0, 2.0, 4.0], "mae", "y", id_column=["day", "seen"],
            group_column="day", time_column="seen"
        )
        assert results[form] == results["csv"], form
    items = results["csv"]["items"]
    assert [item["id"] for item in items] == [
        "2026-01-02 / 2026-01-01T09:30:00", "2026-01-01 / 2026-01-01",
        "2026-01-01 / 2026-01-01T18:00:00",
    ]
    assert [item["groups"]["day"] for item in items] == frame["day"].tolist()
    assert items[2]["at"] == "2026-01-01T18:00:00"


def test_version_does_not_move_with_the_date() -> None:
    """
    時刻だけの文字の列に, 読んだ日の日付を付けない (日によって中身の印が
    変わらない) ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    clock = pd.Series(["10:30", "9:05"])
    assert plain_column(clock).tolist() == ["10:30", "9:05"]
    days = pd.Series(["2026/1/5", "2026-01-06 08:00", None])
    assert plain_column(days).tolist() == [
        "2026-01-05", "2026-01-06T08:00:00", None
    ]


def test_ranking_is_refused(tmp_path: Path) -> None:
    """
    ランキングの推論パッケージは, できない渡し方を案内せずに断ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run = write_run(tmp_path / "run", two_tower_spec(len(USERS), len(ITEMS)))
    make_rank_bundle(tmp_path / "bundle", run, k=3)
    with pytest.raises(ValueError, match="まだ評価で測れません") as caught:
        measure_bundle(tmp_path / "bundle", shuffled_days(), "accuracy")
    assert "答えの並び" not in str(caught.value)


def test_table_file_of_another_format(tmp_path: Path) -> None:
    """
    CSV で学習した推論パッケージに parquet を渡しても, CSV として崩れた表に
    ならないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 小さな parquet は CSV としても読めてしまうことがある
    train = pd.DataFrame({
        "day": pd.date_range("2026-01-01", periods=20).strftime("%Y-%m-%d"),
        "signup": pd.date_range("2024-03-01", periods=20)[::-1].strftime(
            "%Y-%m-%d"
        ),
        "x": np.arange(20.0), "y": np.arange(20.0) * 2,
    })
    path = line_bundle(tmp_path, "plain", train, [
        {"op": "drop_columns", "columns": ["day", "signup"]}
    ])
    forms = data_forms(tmp_path, "evaluation", train, ["day", "signup"])
    for name in ("csv", "timed_file", "text_file"):
        data = read_source(load_bundle(path), forms[name])
        assert list(data.frame.columns) == list(train.columns)


@pytest.mark.parametrize("name", ["table.txt", "table", "table.json"])
def test_tables_with_other_names(tmp_path: Path, name: str) -> None:
    """
    中身は表なのに, 名前からは文や別の形式に見えるファイルも, 学習のときの
    読み込みで読んで予測し, 評価でも測れることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        表のファイルの名前

    Returns
    ----------
    None
    """
    # 値の中にカンマがある表と, 列が 1 つだけの表 (正解の列は無い)
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0], "memo": ["あ", "い,う", "え"],
                          "y": [2.0, 4.0, 6.0]})
    drop = {"op": "drop_columns", "columns": ["memo"]}
    path = line_bundle(tmp_path, "plain", train, [drop])
    source = tmp_path / name
    frame = train.assign(x=[1.5, 2.5, 3.5])
    frame.to_csv(source, index=False)
    table = infer(path, source)["frame"]
    assert table["prediction"].tolist() == pytest.approx([3.0, 5.0, 7.0])
    result = measure_bundle(path, source, "mae")
    assert values_of(result, "mae") == {
        str(place): pytest.approx([1.0, 1.0]) for place in range(3)
    }
    narrow = line_bundle(tmp_path, "narrow", train[["x", "y"]], [])
    frame[["x"]].to_csv(source, index=False)
    table = infer(narrow, source)["frame"]
    assert table["prediction"].tolist() == pytest.approx([3.0, 5.0, 7.0])

    # 1 行に 1 件ずつ書いた JSON の配列は, CSV にも見える
    rows = json.loads(train.to_json(orient="records"))
    origin = tmp_path / "train.json"
    origin.write_text(json.dumps(rows), "utf-8")
    export_dataset(load_data(origin), {
        "format_version": 1, "target": "y", "task": "regression",
        "steps": [drop], "split": ALL_TRAIN
    }, tmp_path / "json_dataset")
    make_bundle(tmp_path / "json", linear_spec(1, 1),
                tmp_path / "json_dataset", tmp_path / "plain.pt")
    source.write_text(
        "[" + ",\n".join(json.dumps(row) for row in rows) + "]", "utf-8"
    )
    table = infer(tmp_path / "json", source)["frame"]
    assert table["prediction"].tolist() == pytest.approx([2.0, 4.0, 6.0])
