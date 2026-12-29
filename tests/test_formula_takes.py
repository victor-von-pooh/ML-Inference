"""
途中の名前に測ったデータを渡す式 (受けた電波から向きを求めるモデルなど) の推論
パッケージのテスト
"""
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_modelcontrol import measure_seen
from test_formula_bundles import write_run
from test_formulas import (
    counted_items, formula_spec, layer, save_formula
)

from ml_inference import (
    describe_bundle, infer, load_bundle, make_bundle, make_formula_bundles,
    predict, read_result, write_result
)
from ml_inference.formula_takes import SAMPLE_FILE
from ml_inference.formulas import CHECKED_ITEMS

# アンテナの数
WIDTH = 8

# 受けた電波から数を 1 つ求めるモデルと式
WAVE = {"A": {"spec": layer((WIDTH,), (1,), "complex64", "complex.Linear"),
              "inputs": ["波"]}}
DIRECTION = "abs(A(波))"

# 実数の値と条件を受け取るモデル
PAIR = {"A": {"spec": layer((2, 3), (4,)), "inputs": ["圧"]},
        "B": {"spec": layer((1,), (4,)), "inputs": ["温度"]}}


def make_waves(count: int, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """
    向きの違う電波を, 並んだアンテナで受けた値を作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int = 0
        乱数の種
    scale: float = 1.0
        値に掛ける数

    Returns
    ----------
    waves: np.ndarray
        (件数, アンテナの数) の複素数
    """
    rng = np.random.default_rng(seed)
    turn = np.pi * np.sin(rng.uniform(-1.0, 1.0, (count, 1)))
    noise = rng.normal(size=(2, count, WIDTH)) * 0.05
    waves = np.exp(1j * turn * np.arange(WIDTH)) + noise[0] + 1j * noise[1]

    return (scale * waves).astype(np.complex64)


def seen_item(values: np.ndarray) -> dict:
    """
    学習で見た値から, 定義の入力の行を作る関数

    Parameters
    ----------
    values: np.ndarray
        (件数, 1 件の形) の値

    Returns
    ----------
    item: dict
        shape, dtype, seen
    """
    item = {"shape": [2, *values.shape[1:]], "dtype": str(values.dtype),
            "seen": measure_seen([torch.from_numpy(values)])}

    return item


def takes_bundle(
    root: Path, formula: str = DIRECTION, shape: Optional[list] = None,
    values: Optional[dict] = None, models: Optional[dict] = None,
    sample: bool = True, **more: Any
) -> tuple[Path, torch.nn.Module]:
    """
    測ったデータを渡す式の推論パッケージを, 実験から作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ (made/1 に作る)
    formula: str = DIRECTION
        式
    shape: Optional[list] = None
        式の値の形 (省くと 1 件に 1 つの数)
    values: Optional[dict] = None
        渡す名前から, 学習で見た値 (省くと電波)
    models: Optional[dict] = None
        使えるモデル (省くと WAVE)
    sample: bool = True
        実験が見本を残したか
    **more: Any
        定義に足す項目

    Returns
    ----------
    bundle: Path
        推論パッケージ
    model: torch.nn.Module
        同じ重みのモデル
    """
    values = values or {"波": make_waves(200)}
    spec = formula_spec(
        formula, shape or [2, 1],
        {name: seen_item(value) for name, value in values.items()},
        models or WAVE, **more
    )
    model = save_formula(root, spec)
    run = write_run(root, [spec])
    if sample:
        np.savez(run / "formulas" / "1_takes.npz",
                 **{name: value[:8] for name, value in values.items()})
    rows = make_formula_bundles(root / "made", run)
    assert rows[0]["bundle"] == "1", rows[0]["reason"]

    return root / "made" / "1", model


def value_of(model: torch.nn.Module, *arrays: np.ndarray) -> np.ndarray:
    """
    モデルを直接計算した値を返す関数

    Parameters
    ----------
    model: torch.nn.Module
        モデル
    *arrays: np.ndarray
        定義の順の値

    Returns
    ----------
    value: np.ndarray
        件ごとに 1 行の値
    """
    with torch.no_grad():
        value = model(*map(torch.from_numpy, arrays)).numpy()

    return value.reshape(len(value), -1)


def wave_table(waves: np.ndarray, **more: Any) -> pd.DataFrame:
    """
    電波を, アンテナごとに実部と虚部の列に並べた表を作る関数

    Parameters
    ----------
    waves: np.ndarray
        (件数, アンテナの数) の複素数
    **more: Any
        足す列

    Returns
    ----------
    table: pd.DataFrame
        1 行が 1 件の表
    """
    table = pd.DataFrame({
        f"波 {place + 1} {part}": getattr(waves[:, place], kind)
        for place in range(waves.shape[1])
        for part, kind in (("実部", "real"), ("虚部", "imag"))
    }).assign(**more)

    return table


def test_measured_files(tmp_path: Path) -> None:
    """
    測った電波を, 配列のファイル, 名前ごとの配列, 表, そのままの配列のどれで渡し
    ても, 直接の計算と同じ答えになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = takes_bundle(tmp_path)
    waves = make_waves(5, 1)
    expected = value_of(model, waves)[:, 0]
    np.save(tmp_path / "a.npy", waves)
    np.savez(tmp_path / "b.npz", 波=waves, ほか=np.zeros(3))
    np.savez(tmp_path / "c.npz", x=waves)
    table = wave_table(waves, 場所=[*"あいうえお"])
    table.to_csv(tmp_path / "d.csv", index=False)
    for source in (*(tmp_path / name for name in (
        "a.npy", "b.npz", "c.npz", "d.csv"
    )), str(tmp_path / "a.npy"), waves, {"波": waves}, table):
        rows = predict(bundle, source)
        assert [*rows["status"]] == ["ok"] * 5, [*rows["reason"]]
        assert np.allclose(rows["求めた値"], expected, atol=1e-5)
        assert [*rows["outside"]] == [""] * 5

    # 表の列は残り, 配列には件の名前が付く
    rows = predict(bundle, tmp_path / "d.csv")
    assert [*rows.columns[:len(table.columns)]] == [*table.columns]
    assert [*rows["場所"]] == [*"あいうえお"]
    assert [*predict(bundle, waves)["path"]][:2] == ["波[0]", "波[1]"]

    # 1 件だけでも, 小分けにしても同じ
    assert np.allclose(predict(bundle, waves[0])["求めた値"], expected[:1],
                       atol=1e-5)
    assert np.allclose(predict(bundle, waves, batch_size=2)["求めた値"],
                       expected, atol=1e-5)


def test_two_names(tmp_path: Path) -> None:
    """
    縦横のある値と 1 つの数の 2 つの名前を, 配列でも表でも渡せることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    values = {"圧": rng.normal(size=(50, 2, 3)).astype(np.float32),
              "温度": rng.uniform(size=(50, 1)).astype(np.float32)}
    bundle, model = takes_bundle(
        tmp_path, "A(圧) * B(温度)", [2, 4], values, PAIR
    )
    expected = value_of(model, values["圧"][:6], values["温度"][:6])
    names = [f"求めた値 {place}" for place in range(1, 5)]
    given = {"圧": values["圧"][:6], "温度": values["温度"][:6, 0]}
    rows = predict(bundle, given)
    assert np.allclose(rows[names], expected, atol=1e-5)

    # 表では, 後ろの軸から先に進む順の番号
    table = pd.DataFrame({
        f"圧 {place + 1}": given["圧"].reshape(6, -1)[:, place]
        for place in range(6)
    }).assign(温度=given["温度"])
    rows = predict(bundle, table)
    assert np.allclose(rows[names], expected, atol=1e-5)

    # 決まった名前でない列は, 順に選ぶ
    other = table.rename(columns={"圧 1": "左上", "温度": "t"})
    chosen = {"圧": ["左上", *[f"圧 {place}" for place in range(2, 7)]],
              "温度": "t"}
    rows = predict(bundle, other, {"takes": chosen})
    assert np.allclose(rows[names], expected, atol=1e-5)


@pytest.mark.parametrize("change, messages", [
    (lambda waves: np.repeat(waves, 2, axis=1),
     ["波 は、1 件が 8 個の数です", "(5, 16) で、1 件が 16 個の数です",
      "(件数, 8) の形で保存"]),
    (lambda waves: waves.T, ["行と列を入れ替えると合います"]),
    (lambda waves: waves.reshape(5, 2, 4), ["(件数, 8) に並べ直すと合います"]),
    (lambda waves: np.stack([waves.real, waves.imag], axis=-1),
     ["実部と虚部なら、1 つの複素数にまとめて"]),
    (lambda waves: waves[:, 0], ["(5,) です"]),
    (lambda waves: waves[:0], ["1 件も入っていません"]),
    (lambda waves: waves.astype(str), ["数の配列ではありません"]),
    (lambda waves: {"a": waves, "b": waves},
     ["波 という名前の配列がありません。入っている配列は a、b です"]),
    (lambda waves: wave_table(waves).rename(columns=lambda name: name[2:]),
     ["波 の列 (波 1 実部、波 1 虚部、", "、…) がありません", "の順に選んで"]),
    (lambda waves: "無い.npy", ["はファイルではありません"]),
    (lambda waves: {"count": 3, "seed": 0}, ["入っている配列は count、seed"]),
    (lambda waves: None, ["数の配列ではありません"]),
])
def test_wrong_shapes(
    tmp_path: Path, change: Any, messages: list[str]
) -> None:
    """
    形や名前の合わないデータを, 違いと直し方を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Any
        正しい電波から, 渡すものを作る関数
    messages: list[str]
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = takes_bundle(tmp_path)
    with pytest.raises(ValueError) as caught:
        predict(bundle, change(make_waves(5, 1)))
    for message in messages:
        assert message in str(caught.value)


def test_wrong_pairs(tmp_path: Path) -> None:
    """
    2 つの名前の件数の違い, 名前の無い配列, 列の選び間違い, 複素数を断ることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    values = {"圧": np.ones((9, 2, 3), np.float32),
              "温度": np.ones((9, 1), np.float32)}
    bundle, _ = takes_bundle(
        tmp_path, "A(圧) * B(温度)", [2, 4], values, PAIR
    )
    short = {"圧": values["圧"], "温度": values["温度"][:4]}
    turned = {"圧": np.moveaxis(values["圧"], 0, -1), "温度": values["温度"]}
    table = pd.DataFrame({"温度": [1.0]})
    np.save(tmp_path / "a.npy", values["圧"])
    for source, chosen, message in (
        (short, None, "件数が違います (圧 は 9 件、温度 は 4 件)"),
        (turned, None, "最後の軸を先頭に移すと合います"),
        ({**values, "圧": values["圧"] * 1j}, None, "圧 は実数ですが"),
        (values["圧"], None, "渡した配列は 1 つだけです"),
        (tmp_path / "a.npy", None, "渡した配列は 1 つだけです"),
        (table, {"気圧": ["温度"]}, "気圧 は、この式に渡す名前ではありません"),
        (table, {"圧": ["温度"]}, "使う列を 6 つ、圧 1、圧 2、圧 3、圧 4、…"),
        (values, {"圧": ["温度"]}, "表を渡すときだけ使えます"),
    ):
        with pytest.raises(ValueError) as caught:
            predict(bundle, source, chosen and {"takes": chosen})
        assert message in str(caught.value)


def test_skipped_items(tmp_path: Path) -> None:
    """
    空や無限大のある件だけを飛ばして理由を残し, ほかの件は計算することを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = takes_bundle(tmp_path)
    waves = make_waves(4, 1)
    expected = value_of(model, waves)[:, 0]
    broken = waves.copy()
    broken[1, 3], broken[2, 0] = np.nan, np.inf
    rows = predict(bundle, broken)
    assert [*rows["status"]] == ["ok", "skipped", "skipped", "ok"]
    assert rows["reason"][1] == "波 に、空か数でない値があります。"
    assert np.allclose(rows["求めた値"][[0, 3]], expected[[0, 3]], atol=1e-5)
    assert [*rows["outside"]] == [""] * 4

    # 表では, どの列かも伝える
    table = wave_table(waves).astype(object)
    table.loc[1, "波 2 虚部"], table.loc[2, "波 1 実部"] = None, "強い"
    rows = predict(bundle, table)
    assert [*rows["status"]] == ["ok", "skipped", "skipped", "ok"]
    assert "波 の列「波 2 虚部」が空です" in rows["reason"][1]
    assert "波 の列「波 1 実部」の値「強い」は" in rows["reason"][2]

    # 全ての件を飛ばしても止まらない
    result = infer(bundle, np.full((2, WIDTH), np.nan))
    assert result["summary"]["outside"] == 0
    assert {*result["frame"]["status"]} == {"skipped"}


def test_outside_told(tmp_path: Path) -> None:
    """
    学習で見た値の範囲の外の件も計算し, 行ごとと結果の先頭で伝えることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = takes_bundle(tmp_path)
    waves = make_waves(10, 1)
    result = infer(bundle, waves)
    assert result["summary"]["outside"] == 0
    assert result["sentences"][0] == (
        "渡した 波 は、全て学習で見た値の範囲の中です。"
    )
    assert result["outside_sentences"] == []

    # 1 件だけ大きい
    waves[3] *= 20
    result = infer(bundle, waves)
    frame = result["frame"]
    assert result["summary"]["outside"] == 1
    assert [*frame["outside"]] == ["", "", "", "波 (大きさが学習の約 20 倍)"] + (
        [""] * 6
    )
    assert np.allclose(frame["求めた値"], value_of(model, waves)[:, 0],
                       atol=1e-4)
    first = result["sentences"][0]
    assert first.startswith("渡した 波 のうち 1 件は、学習で見た値の範囲の外です。")
    assert "1 件の大きさ (二乗平均の平方根) は" in first
    assert result["outside_sentences"] == [first]

    # 書き出して読み直しても残る
    write_result(result, tmp_path / "result")
    again = read_result(tmp_path / "result")
    assert again["frame"]["outside"][3] == "波 (大きさが学習の約 20 倍)"
    assert again["sentences"][0] == first
    assert again["outside_sentences"] == [first]


@pytest.mark.parametrize("scale, told", [(1000, "約 1,000 倍"),
                                         (0.001, "約 1,000 分の 1")])
def test_whole_shift(tmp_path: Path, scale: float, told: str) -> None:
    """
    単位違いのように, 全体の大きさがずれていることを先頭で伝えることを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    scale: float
        値に掛ける数
    told: str
        ずれの倍率の文

    Returns
    ----------
    None
    """
    # どの件も, 学習で見た電波と同じ大きさ
    waves = np.exp(1j * np.arange(80.0)).reshape(10, WIDTH)
    bundle, _ = takes_bundle(tmp_path, values={
        "波": np.tile(waves, (3, 1)).astype(np.complex64)
    })
    result = infer(bundle, scale * waves)
    assert result["sentences"][0] == (
        f"渡した 波 の大きさは、学習で見た値の{told}です。単位が違う可能性があり"
        "ます。"
    )
    assert result["outside_sentences"] == result["sentences"][:2]
    assert result["summary"]["outside"] == 10
    assert {*result["frame"]["outside"]} == {f"波 (大きさが学習の{told})"}


def test_real_for_complex(tmp_path: Path) -> None:
    """
    複素数を受け取る所に実数を渡すと, 虚部を 0 として計算し, そう伝えることを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, model = takes_bundle(tmp_path)
    waves = make_waves(3, 1).real
    result = infer(bundle, waves)
    expected = value_of(model, waves.astype(np.complex64))[:, 0]
    assert np.allclose(result["frame"]["求めた値"], expected, atol=1e-5)
    told = [text for text in result["sentences"] if "虚部を 0 とみな" in text]
    assert told and not {*told} & {*result["outside_sentences"]}


def test_takes_described(tmp_path: Path) -> None:
    """
    渡す名前, 列の名前, 範囲, 見本を画面に渡し, データセットを持たないことを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    place, model = takes_bundle(tmp_path)
    bundle = load_bundle(place)
    assert bundle.kind == "takes" and bundle.info["dataset"] is None
    assert bundle.info["format_version"] == 27
    assert bundle.info["model"]["whole"] is False
    described = describe_bundle(bundle)["formula"]
    seen = bundle.spec["inputs"]["波"]["seen"]
    assert described["takes"] == [{
        "name": "波", "shape": [WIDTH], "complex": True,
        "columns": [*wave_table(make_waves(1)).columns],
        **{key: seen[key] for key in ("low", "high", "size_low", "size_high")}
    }]
    assert "points" not in described

    # 見本は, そのまま渡せる
    assert described["sample"] == SAMPLE_FILE
    rows = predict(bundle, place / described["sample"])
    assert np.allclose(rows["求めた値"],
                       value_of(model, make_waves(200)[:8])[:, 0], atol=1e-5)


def test_many_columns(tmp_path: Path) -> None:
    """
    列が多すぎる値では, 画面に列の名前を並べないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    images = np.random.default_rng(0).uniform(size=(9, 11, 11))
    bundle, model = takes_bundle(
        tmp_path, "C(像)", [2, 3], {"像": images.astype(np.float32)},
        {"C": {"spec": layer((11, 11), (3,)), "inputs": ["像"]}}, sample=False
    )
    described = describe_bundle(load_bundle(bundle))["formula"]
    assert described["takes"][0]["columns"] == []
    assert described["sample"] is None
    rows = predict(bundle, images)
    assert np.allclose(rows[[f"求めた値 {place}" for place in (1, 2, 3)]],
                       value_of(model, images.astype(np.float32)), atol=1e-5)


@pytest.mark.parametrize("formula, sample, whole", [
    (DIRECTION, False, False),
    ("abs(A(波)) / max(abs(A(波)))", False, True),
    ("abs(A(波)) / max(abs(A(波)))", True, True),
    ("log(abs(A(波)) - 1000000)", False, True),
])
def test_whole_checked(
    tmp_path: Path, formula: str, sample: bool, whole: bool
) -> None:
    """
    件どうしで計算する式と, 見本が無くて確かめられない式は, 全ての件を一度に計算
    することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    sample: bool
        見本があるか
    whole: bool
        一度に計算するか

    Returns
    ----------
    None
    """
    bundle, _ = takes_bundle(tmp_path, formula, sample=sample)
    assert load_bundle(bundle).info["model"]["whole"] is whole


@pytest.mark.parametrize("formula, whole", [
    ("B(cat(温度, one_hot(材質[:, 0], 3), dim=1))", False),
    ("B(cat(温度, one_hot(材質[:, 0], 3), dim=1)) - mean(温度)", True)
])
def test_kinds_are_made_as_whole_numbers(
    tmp_path: Path, formula: str, whole: bool
) -> None:
    """
    種類の番号を渡す式でも, 件どうしで計算するかを見分けることを確かめる関数

    見本の無い式では, 範囲の中の乱数を渡して確かめる. 小数の番号では計算できない
    ので, 番号は整数にして渡す

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    formula: str
        式
    whole: bool
        件どうしで計算するか

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(0)
    values = {"温度": rng.uniform(0.1, 0.9, (60, 1)).astype(np.float32),
              "材質": np.arange(60).reshape(-1, 1).astype(np.float32) % 3}
    bundle, model = takes_bundle(
        tmp_path, formula, [2, 4], values,
        {"B": {"spec": layer((4,), (4,)), "inputs": ["温度"]}}, sample=False
    )
    assert load_bundle(bundle).info["model"]["whole"] is whole
    rows = predict(bundle, pd.DataFrame(
        {name: value[:9, 0] for name, value in values.items()}
    ))
    expected = value_of(model, *(value[:9] for value in values.values()))
    assert np.allclose(rows[[f"求めた値 {place}" for place in (1, 2, 3, 4)]],
                       expected, atol=1e-5)


def test_few_takes_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習が残した見本が多くても, 推論パッケージを作るときに一度に計算しないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    counts = counted_items(monkeypatch)
    takes_bundle(tmp_path)
    assert max(counts) == CHECKED_ITEMS > 1


def test_answer_forms(tmp_path: Path) -> None:
    """
    縦横のある答えは配列になり, 整数を受け取る式には整数だけを渡せることを確かめ
    る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    codes = np.random.default_rng(0).integers(0, 5, (40, 3))
    bundle, _ = takes_bundle(tmp_path, "one_hot(番号, 5)", [2, 3, 5],
                             {"番号": codes})
    result = infer(bundle, codes[:4].astype(float))
    assert result["form"] == "array"
    assert np.allclose(np.stack([*result["frame"]["output"]]).reshape(4, 3, 5),
                       np.eye(5)[codes[:4]])
    rows = predict(bundle, codes[:2] + np.array([[0.0], [0.5]]))
    assert [*rows["reason"]] == ["", "番号 に、整数でない値があります。"]


@pytest.mark.parametrize("change, message", [
    ({"format_version": 26}, "(バージョン 27) だけに書けます"),
    ({"format_version": 26, "inputs": {}}, "バージョン 27 にしてください"),
    ({"inputs": {"波": {"source": "items"}}}, "測ったデータだけを渡す式"),
    ({"inputs": {}}, "inputs が、式の定義と合いません"),
])
def test_takes_checked(tmp_path: Path, change: dict, message: str) -> None:
    """
    書き換えた inference.yaml を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: dict
        書き換える項目
    message: str
        エラーの文の一部

    Returns
    ----------
    None
    """
    bundle, _ = takes_bundle(tmp_path)
    file = bundle / "inference.yaml"
    info = {**yaml.safe_load(file.read_text("utf-8")), **change}
    file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
    with pytest.raises(ValueError) as caught:
        load_bundle(bundle)
    assert message in str(caught.value)


def test_wrong_sample(tmp_path: Path) -> None:
    """
    定義と合わない見本を, 推論パッケージに入れずに伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = formula_spec(DIRECTION, [2, 1], {"波": seen_item(make_waves(20))},
                        WAVE)
    save_formula(tmp_path, spec)
    run = write_run(tmp_path, [spec])
    np.savez(run / "formulas" / "1_takes.npz", 波=make_waves(8)[:, :5])
    file = run / "formulas" / "1.yaml"
    with pytest.raises(ValueError, match="波 は、1 件が 8 個の数です"):
        make_bundle(tmp_path / "bundle", file, None, run)
