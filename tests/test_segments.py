"""
時間の区間の出力 (segments) の, 区間への戻し方, 区間で数える 1 件ごとの数,
クラスごとの秒の合計, 推論パッケージのテスト
"""
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from ml_eda import export_dataset, load_data

from ml_inference import (
    conclude_segments, describe_bundle, infer, load_bundle, make_bundle,
    predict, read_result, segment_error, segment_seconds,
    segments_from_logits, write_result
)

# 区間にする刻みとしない刻みの logits
ON, OFF = 10.0, -10.0

# 推論パッケージのテストの標本化の周波数, 音声の秒, 1 刻みの標本の数
RATE = 8000
SECONDS = 0.4
HOP = 80

# 推論パッケージのテストの音声の刻みの数 (1 刻みは 0.01 秒)
STEPS = int(RATE * SECONDS) // HOP


def frames(length: int, classes: int, spans: dict) -> np.ndarray:
    """
    クラスごとに決めた刻みの範囲だけ区間になる logits を作る関数

    Parameters
    ----------
    length: int
        刻みの数
    classes: int
        クラスの数
    spans: dict
        クラスの番号ごとの (始まりの刻み, 終わりの刻みの次) の並び

    Returns
    ----------
    logits: np.ndarray
        (刻みの数, クラスの数) の logits
    """
    # 全て区間の外にしてから, 範囲だけ区間に
    logits = np.full((length, classes), OFF)
    for index, ranges in spans.items():
        for start, end in ranges:
            logits[start:end, index] = ON

    return logits


def spans_of(segments: list[dict]) -> list[tuple]:
    """
    区間の並びを, 比べやすい (start, end, label) の並びにする関数

    Parameters
    ----------
    segments: list[dict]
        区間の辞書の並び

    Returns
    ----------
    spans: list[tuple]
        (start, end, label) の並び
    """
    # 確率の平均は別に見る
    spans = [(s["start"], s["end"], s["label"]) for s in segments]

    return spans


def test_threshold_border() -> None:
    """
    境目ちょうどの確率の刻みは区間に入り, わずかに下の刻みは入らないこと
    を確かめる関数

    Returns
    ----------
    None
    """
    # logit 0 は確率 0.5 ちょうどで, 境目 0.5 の区間に入る
    logits = np.full((10, 1), OFF)
    logits[2:5, 0] = 0.0
    logits[6:9, 0] = -1e-6
    found = segments_from_logits(logits, ["a"], 0.1, 0.5, 0.0)
    assert spans_of(found) == [(0.2, 0.5, "a")]
    assert found[0]["score"] == pytest.approx(0.5)

    # わずかに上なら入り, 境目を上げると外れる
    logits[6:9, 0] = 1e-6
    found = segments_from_logits(logits, ["a"], 0.1, 0.5, 0.0)
    assert spans_of(found) == [(0.2, 0.5, "a"), (0.6, 0.9, "a")]
    assert segments_from_logits(logits, ["a"], 0.1, 0.6, 0.0) == []


def test_gaps_then_short_segments() -> None:
    """
    短い隙間を埋めてから短い区間を除くこと, ちょうど min_seconds の隙間
    と区間は短いとしないことを確かめる関数

    Returns
    ----------
    None
    """
    # 2 刻みずつの区間が 1 刻みの隙間で割れたもの. 先に除くと消えるが,
    # 先に埋めると 5 刻み (0.1 秒) の 1 つの区間として残る
    logits = frames(20, 1, {0: [(3, 5), (6, 8)]})
    found = segments_from_logits(logits, ["a"], 0.02, 0.5, 0.1)
    assert spans_of(found) == [(0.06, 0.16, "a")]

    # 埋めた隙間の刻みも確率の平均に入る
    probability = 1 / (1 + np.exp(-logits[3:8, 0]))
    assert found[0]["score"] == pytest.approx(probability.mean())

    # 3 刻み (0.06 秒) の隙間は min_seconds 0.06 では埋めず, 2 刻みは埋める
    logits = frames(20, 1, {0: [(0, 4), (7, 11), (13, 17)]})
    found = segments_from_logits(logits, ["a"], 0.02, 0.5, 0.06)
    assert spans_of(found) == [(0.0, 0.08, "a"), (0.14, 0.34, "a")]

    # ちょうど 0.06 秒の区間は残し, 0.04 秒の区間は除く
    logits = frames(20, 1, {0: [(0, 3), (10, 12)]})
    found = segments_from_logits(logits, ["a"], 0.02, 0.5, 0.06)
    assert spans_of(found) == [(0.0, 0.06, "a")]

    # 両端の外は隙間ではないので埋めない
    logits = frames(10, 1, {0: [(1, 9)]})
    found = segments_from_logits(logits, ["a"], 0.1, 0.5, 0.5)
    assert spans_of(found) == [(0.1, 0.9, "a")]

    # min_seconds 0 なら何も除かない
    logits = frames(10, 1, {0: [(1, 2), (3, 4)]})
    found = segments_from_logits(logits, ["a"], 0.1, 0.5, 0.0)
    assert spans_of(found) == [(0.1, 0.2, "a"), (0.3, 0.4, "a")]


def test_overlap_edges_and_empty() -> None:
    """
    重なるクラス, 端までかかる区間, 区間の無い件を確かめる関数

    Returns
    ----------
    None
    """
    # 2 つのクラスが重なる区間は別々に出し, start の順 (同じなら classes
    # の順) に並べる. 終わりまでかかる区間の end は刻みの数 × step
    logits = frames(10, 2, {0: [(4, 10)], 1: [(0, 6), (8, 10)]})
    found = segments_from_logits(logits, ["speech", "music"], 0.25, 0.5, 0.0)
    assert spans_of(found) == [
        (0.0, 1.5, "music"), (1.0, 2.5, "speech"), (2.0, 2.5, "music")
    ]
    logits = frames(4, 2, {0: [(0, 4)], 1: [(0, 4)]})
    found = segments_from_logits(logits, ["b", "a"], 0.5, 0.5, 0.0)
    assert spans_of(found) == [(0.0, 2.0, "b"), (0.0, 2.0, "a")]

    # 区間の無い件は空の並び
    assert segments_from_logits(frames(10, 2, {}), ["a", "b"], 0.1) == []

    # 秒は小数 6 桁に丸める (0.1 × 3 の丸めの差を残さない)
    found = segments_from_logits(frames(10, 1, {0: [(3, 7)]}), ["a"], 0.1,
                                 0.5, 0.0)
    assert spans_of(found) == [(0.3, 0.7, "a")]

    # tensor も受ける (計算の記録があっても)
    tensor = torch.tensor(frames(5, 1, {0: [(1, 3)]}), requires_grad=True)
    assert spans_of(segments_from_logits(tensor, ["a"], 0.1, 0.5, 0.0)) == [
        (0.1, 0.3, "a")
    ]


def test_logits_checks() -> None:
    """
    区間に戻す設定と logits の形のエラーを確かめる関数

    Returns
    ----------
    None
    """
    # 形, 有限でない値, 設定の値
    good = frames(5, 2, {})
    cases = [
        (good[None], ["a", "b"], 0.1, 0.5, 0.1, "刻みの数, クラスの数"),
        (good, ["a"], 0.1, 0.5, 0.1, "クラスの数は 1"),
        (np.full((5, 1), np.nan), ["a"], 0.1, 0.5, 0.1, "有限でない"),
        (good, ["a", "a"], 0.1, 0.5, 0.1, "classes"),
        (good, [], 0.1, 0.5, 0.1, "classes"),
        (good, ["a", 1], 0.1, 0.5, 0.1, "classes"),
        (good, ["a", "b"], 0, 0.5, 0.1, "step"),
        (good, ["a", "b"], True, 0.5, 0.1, "step"),
        (good, ["a", "b"], 0.1, 1.0, 0.1, "threshold"),
        (good, ["a", "b"], 0.1, 0.0, 0.1, "threshold"),
        (good, ["a", "b"], 0.1, 0.5, -0.1, "min_seconds"),
        (good, ["a", "b"], 0.1, 0.5, float("inf"), "min_seconds"),
    ]
    for logits, classes, step, threshold, least, message in cases:
        with pytest.raises(ValueError, match=message):
            segments_from_logits(logits, classes, step, threshold, least)


def segment(start: float, end: float, label: str) -> dict:
    """
    1 つの区間の辞書を作る関数

    Parameters
    ----------
    start: float
        始まりの秒
    end: float
        終わりの秒
    label: str
        クラスの名前

    Returns
    ----------
    item: dict
        start, end, label の辞書
    """
    # 区間の表の 1 行と同じ形
    item = {"start": start, "end": end, "label": label}

    return item


def test_segment_error() -> None:
    """
    区間の誤った秒と正解の区間の秒を, クラスごとに区間で数えることを確かめ
    る関数

    Returns
    ----------
    None
    """
    predictions = [
        # 一致
        [segment(0.0, 1.0, "a")],
        # 0.5 秒遅れて出した (0.5 秒の見逃しと 0.5 秒の余分)
        [segment(0.5, 1.5, "a")],
        # ラベルの取り違え (a の見逃しと b の余分の両方を数える)
        [segment(0.0, 1.0, "b")],
        # 区間の無い件を正しく出さなかった件と, 正解の無い件に出した件
        [],
        [segment(1.0, 3.0, "a")],
        # 違うクラスの重なりはクラスごとに数える
        [segment(0.0, 2.0, "a"), segment(1.0, 2.0, "b")],
    ]
    targets = [
        [segment(0.0, 1.0, "a")],
        [segment(0.0, 1.0, "a")],
        [segment(0.0, 1.0, "a")],
        [],
        [],
        [segment(0.0, 2.0, "a"), segment(0.0, 2.0, "b")],
    ]
    errors, totals = segment_error(predictions, targets)
    assert errors.dtype == np.float64 and totals.dtype == np.float64
    assert errors.tolist() == pytest.approx([0.0, 1.0, 2.0, 0.0, 2.0, 1.0])
    assert totals.tolist() == pytest.approx([1.0, 1.0, 1.0, 0.0, 0.0, 4.0])

    # 1 件を表で渡してもよく, 正解の重なる同じクラスの区間と接する区間は
    # つないだ長さで数える (重ねて書いても秒を 2 度数えない)
    table = pd.DataFrame([segment(0.0, 1.0, "a"), segment(0.5, 1.5, "a"),
                          segment(1.5, 2.0, "a")])
    errors, totals = segment_error([[segment(0.0, 2.0, "a")]], [table])
    assert errors.tolist() == [0.0] and totals.tolist() == [2.0]
    errors, totals = segment_error(
        [[segment(0.0, 1.0, "a"), segment(0.2, 0.6, "a")]],
        [[segment(0.0, 0.5, "a")]]
    )
    assert errors.tolist() == pytest.approx([0.5])
    assert totals.tolist() == pytest.approx([0.5])

    # 刻みの細かさによらない (同じ時刻の区間を 0.02 秒と 0.01 秒の刻みで
    # 戻しても同じ値)
    coarse = segments_from_logits(frames(50, 1, {0: [(10, 30)]}), ["a"],
                                  0.02, 0.5, 0.0)
    fine = segments_from_logits(frames(100, 1, {0: [(20, 60)]}), ["a"],
                                0.01, 0.5, 0.0)
    truth = [[segment(0.1, 0.5, "a")]]
    assert segment_error([coarse], truth)[0] == pytest.approx(
        segment_error([fine], truth)[0]
    )


def test_segment_error_checks() -> None:
    """
    区間の数え方のエラーを確かめる関数

    Returns
    ----------
    None
    """
    # 件数の違い, 件の並びでない値, 形の違う区間
    one = [segment(0.0, 1.0, "a")]
    cases = [
        ([one], [one, one], "件数"),
        (one, one, "件目が区間の並びではありません"),
        (pd.DataFrame(one), [one], "1 つの表"),
        ("a", [one], "件の数だけ"),
        ([[segment(1.0, 1.0, "a")]], [one], "1 個目の区間"),
        ([[segment(-0.1, 1.0, "a")]], [one], "1 個目の区間"),
        ([[segment(0.0, float("nan"), "a")]], [one], "1 個目の区間"),
        ([one], [[*one, segment(0.0, 1.0, None)]], "正解の 1 件目の 2 個目"),
        ([[(0.0, 1.0, "a")]], [one], "辞書"),
    ]
    for predictions, targets, message in cases:
        with pytest.raises(ValueError, match=message):
            segment_error(predictions, targets)


def test_segment_seconds() -> None:
    """
    クラスごとの秒の合計を, 件ごとに同じクラスの重なりをつないで数えること
    を確かめる関数

    Returns
    ----------
    None
    """
    # 同じクラスの重なりと接する区間はつなぎ, 違うクラスと違う件は足す
    items = [
        [segment(0.0, 1.0, "a"), segment(0.5, 1.5, "a"),
         segment(1.5, 2.0, "a"), segment(0.0, 1.0, "b")],
        [segment(0.0, 0.25, "a")],
        [],
    ]
    assert segment_seconds(items) == pytest.approx({"a": 2.25, "b": 1.0})

    # classes の順で, 区間の無いクラスは 0 秒
    seconds = segment_seconds(items, ["c", "b", "a"])
    assert list(seconds) == ["c", "b", "a"]
    assert seconds == pytest.approx({"c": 0.0, "b": 1.0, "a": 2.25})
    assert segment_seconds([], ["a"]) == {"a": 0.0}

    # classes に無いクラスはエラー
    with pytest.raises(ValueError, match="classes に無いクラスの区間があります: b"):
        segment_seconds(items, ["a"])


def write_level(path: Path, levels: list[float]) -> None:
    """
    1 刻みごとに決めた一定の振幅を並べた, 1 チャンネルの音声を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    levels: list[float]
        刻みごとの振幅 (0 から 1)

    Returns
    ----------
    None
    """
    # 16 bit の整数にして, 標準ライブラリの wave で書く
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.repeat(np.asarray(levels, dtype=float), HOP)
    numbers = np.round(samples * 32768).clip(-32768, 32767)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(numbers.astype("<i2").tobytes())


def level_spec() -> dict:
    """
    刻みごとの振幅の平均から 2 つのクラスの logits を出すモデルの定義を返す
    関数

    Returns
    ----------
    spec: dict
        ML-ModelControl の定義 ((件数, 1, 標本の数) から (件数, 刻みの数,
        2) の logits)
    """
    # 1 刻みの標本を 1 回で畳み込み, (件数, クラス, 刻み) を入れ替える
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 1, int(RATE * SECONDS)]}},
        "nodes": {
            "conv": {"unit": "nn.Conv1d",
                     "params": {"in_channels": 1, "out_channels": 2,
                                "kernel_size": HOP, "stride": HOP},
                     "inputs": "x"},
            "swap": {"unit": "op.Transpose",
                     "params": {"dim0": 1, "dim1": 2}, "inputs": "conv"},
        },
        "outputs": {"logits": "swap"},
    }

    return spec


def level_weights(path: Path) -> Path:
    """
    振幅が 0.5 の刻みでクラス loud, 0 の刻みでクラス quiet の logits が
    大きくなる重みを保存する関数

    Parameters
    ----------
    path: Path
        保存先

    Returns
    ----------
    path: Path
        保存先
    """
    # 平均の振幅 m から loud は 40 m − 10, quiet は 10 − 40 m
    state = {
        "nodes.conv.weight": torch.stack([
            torch.full((1, HOP), 40.0 / HOP),
            torch.full((1, HOP), -40.0 / HOP),
        ]),
        "nodes.conv.bias": torch.tensor([-10.0, 10.0]),
    }
    torch.save(state, path)

    return path


def level_dataset(root: Path) -> Path:
    """
    音声の小さなデータセットを書き出す関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    dataset: Path
        書き出したデータセット
    """
    # 推論パッケージを作る確かめに使う見本の音声 (正解はクラスのフォルダ)
    for index in range(4):
        write_level(root / "sounds" / "loud" / f"l{index}.wav",
                    [0.5] * STEPS)
        write_level(root / "sounds" / "quiet" / f"q{index}.wav",
                    [0.0] * STEPS)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "resample", "rate": RATE},
                       {"op": "mix_channels", "channels": 1},
                       {"op": "fix_length", "seconds": SECONDS}],
        "split": {"method": "stratified", "valid": 0.25, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(root / "sounds"), recipe, dataset)

    return dataset


def test_segments_bundle(tmp_path: Path) -> None:
    """
    時間の区間の推論パッケージを作り, 推論の結果が 1 行 1 区間の表になり,
    区間の無い件と推論できない件も 1 行で残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 省いた除く秒は既定を書き, バージョン 21 で書く
    dataset = level_dataset(tmp_path)
    path = tmp_path / "bundle"
    info = make_bundle(
        path, level_spec(), dataset, level_weights(tmp_path / "w.pt"),
        form="segments",
        output_options={"classes": ["loud", "quiet"], "step": 0.01,
                        "threshold": 0.9}
    )
    assert info["format_version"] == 21
    assert info["output"] == {
        "form": "segments", "classes": ["loud", "quiet"], "step": 0.01,
        "threshold": 0.9, "min_seconds": 0.1,
    }
    assert info["procedure"] is None and info["check"] is None
    described = describe_bundle(path)
    assert described["classes"] == ["loud", "quiet"]
    assert described["column_output"] is False

    # 前半が大きい音の件, 全て無音の件, 推論できない件, 区間の無い件
    # (どちらのクラスも確率 0.5 で境目 0.9 より下)
    fresh = tmp_path / "fresh"
    write_level(fresh / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    write_level(fresh / "b.wav", [0.0] * STEPS)
    (fresh / "c.wav").write_bytes(b"RIFF....WAVEjunk")
    write_level(fresh / "d.wav", [0.25] * STEPS)
    result = predict(path, fresh)
    names = [Path(p).name for p in result["path"]]
    assert names == ["a.wav", "a.wav", "b.wav", "c.wav", "d.wav"]
    assert result["item"].tolist() == [0, 0, 1, 2, 3]
    assert result["status"].tolist() == ["ok", "ok", "ok", "skipped", "ok"]
    assert result["reason"][3]
    assert result["label"].tolist()[:3] == ["loud", "quiet", "quiet"]
    assert result["start"].tolist()[:3] == pytest.approx([0.0, 0.15, 0.0])
    assert result["end"].tolist()[:3] == pytest.approx([0.15, 0.4, 0.4])
    assert result["score"][:3].gt(0.99).all()
    segment_columns = ["start", "end", "label", "score"]
    assert result[segment_columns].iloc[3:].isna().all().all()

    # 区間の列と同じ名前の元の列 (クラスのフォルダの label) は残す
    labeled = predict(path, tmp_path / "sounds")
    assert {"label (入力)", "label"} <= set(labeled.columns)
    assert len(labeled) == 8 and labeled["item"].tolist() == list(range(8))

    # 書き出して読み直しても区間の列が同じ
    write_result(infer(path, fresh), tmp_path / "result")
    back = read_result(tmp_path / "result")["frame"]
    assert back["item"].tolist() == [0, 0, 1, 2, 3]
    assert back["label"].tolist()[:3] == ["loud", "quiet", "quiet"]
    assert back["end"].tolist()[:3] == pytest.approx([0.15, 0.4, 0.4])


def test_segments_conclusion(tmp_path: Path) -> None:
    """
    時間の区間の結論が, 区間の行でなく件で数え, クラスごとの秒の合計を
    出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 つの区間を持つ件, 1 つの区間の件, 推論できない件, 区間の無い件
    # (どちらのクラスも確率 0.5 で境目 0.9 より下)
    dataset = level_dataset(tmp_path)
    path = tmp_path / "bundle"
    make_bundle(
        path, level_spec(), dataset, level_weights(tmp_path / "w.pt"),
        form="segments",
        output_options={"classes": ["loud", "quiet"], "step": 0.01,
                        "threshold": 0.9, "min_seconds": 0.02}
    )
    fresh = tmp_path / "fresh"
    write_level(fresh / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    write_level(fresh / "b.wav", [0.0] * STEPS)
    (fresh / "c.wav").write_bytes(b"RIFF....WAVEjunk")
    write_level(fresh / "d.wav", [0.25] * STEPS)
    result = infer(path, fresh)
    assert result["form"] == "segments"
    summary = result["summary"]
    assert {k: summary[k] for k in ("rows", "predicted", "skipped")} == {
        "rows": 4, "predicted": 3, "skipped": 1
    }
    assert summary["segments"] == 3 and summary["empty"] == 1
    assert summary["seconds"] == pytest.approx({"loud": 0.15, "quiet": 0.65})
    assert result["sentences"][0] == "4 件のうち 3 件を推論 (1 件は推論できず)。"
    assert "loud 0.15 秒、quiet 0.65 秒" in result["sentences"][1]
    assert result["sentences"][2] == "区間が 1 つも無かった件は 1 件。"
    assert result["frame"]["decision"].tolist() == [
        "", "", "", "予測なし", ""
    ]

    # 予測の表から同じ結論. 区間の無い件だけなら, 区間の無い件の数を
    # 別の文にしない
    again = conclude_segments(predict(path, fresh), ["loud", "quiet"])
    assert {**again["summary"], "outside": 0} == summary
    none = conclude_segments(predict(path, fresh / "d.wav"), ["loud", "quiet"])
    assert none["summary"]["empty"] == 1 and none["summary"]["segments"] == 0
    assert none["sentences"] == [
        "1 件のうち 1 件を推論。", "推論した件に区間は 1 つも無かった。"
    ]


def test_segments_bundle_checks(tmp_path: Path) -> None:
    """
    時間の区間の推論パッケージを作るときと読むときのエラーを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 作るとき: 設定の値, クラスの数とモデルの出力の違い, 手順, データセット無し
    dataset = level_dataset(tmp_path)
    spec = level_spec()
    weights = level_weights(tmp_path / "w.pt")
    cases = [
        ({"step": 0.01}, None, "classes"),
        ({"classes": ["loud", "quiet"]}, None, "step"),
        ({"classes": ["loud", "quiet"], "step": 0.01, "threshold": 2},
         None, "threshold"),
        ({"classes": ["a", "b", "c"], "step": 0.01}, None, "クラスの数は 3"),
        ({"classes": ["loud", "quiet"], "step": 0.01},
         {"name": "greedy", "steps": 2, "seed": 0}, "procedure"),
    ]
    for options, procedure, message in cases:
        with pytest.raises(ValueError, match=message):
            make_bundle(tmp_path / "bad", spec, dataset, weights,
                        form="segments", output_options=options,
                        procedure=procedure)
        assert not (tmp_path / "bad").exists()
    with pytest.raises(ValueError, match="segments"):
        make_bundle(tmp_path / "bad", spec, None, weights, form="segments",
                    output_options={"classes": ["a", "b"], "step": 0.01},
                    procedure={"name": "ddim", "steps": 2, "seed": 0})

    # 読むとき: バージョンと出力の形の組, 設定の欠け, 他の形の区間の設定
    path = tmp_path / "bundle"
    info = make_bundle(
        path, spec, dataset, weights, form="segments",
        output_options={"classes": ["loud", "quiet"], "step": 0.01}
    )
    assert info["output"]["threshold"] == 0.5
    file = path / "inference.yaml"
    original = yaml.safe_load(file.read_text("utf-8"))
    output = original["output"]
    without = {k: v for k, v in output.items() if k != "min_seconds"}
    cases = [
        ({"format_version": 20}, "segments はバージョン 21"),
        ({"output": without}, "min_seconds"),
        ({"output": {**output, "classes": "loud"}}, "classes"),
        ({"output": {**output, "form": "mask"}}, "segments はバージョン 21"),
        ({"format_version": 3, "output": {"form": "mask", "step": 0.01}},
         "segments だけに使えます"),
        ({"model": {**original["model"], "kind": "probabilities"}},
         "model.kind"),
    ]
    for change, message in cases:
        info = {**original, **change}
        file.write_text(yaml.safe_dump(info, allow_unicode=True), "utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(path)
