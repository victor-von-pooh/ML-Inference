"""
文と時間の区間の予測を, 推論に渡したデータの正解と比べる truth_metric の
テスト
"""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from conftest import save_weights
from ml_eda import export_dataset, load_data, load_dataset, textunits
from test_inference import table_bundle
from test_segments import (
    RATE, SECONDS, STEPS, level_dataset, level_spec, level_weights,
    write_level
)
from test_text_outputs import (
    PAIRS, pair_spec, save_tiny_ctc_model, save_tiny_pair_model,
    write_ctc_sounds
)

from ml_inference import (
    infer, load_bundle, make_bundle, predict, read_result,
    segment_error, segments_from_logits, text_errors, truth_metric,
    write_result
)
from ml_inference.texts import pretrained_text
from ml_inference.truth import truth_step


def write_segments(folder: Path, rows: list[tuple]) -> None:
    """
    音声のフォルダに区間の表 segments.csv を書く関数

    Parameters
    ----------
    folder: Path
        音声のフォルダ
    rows: list[tuple]
        (file_name, start, end, label) の並び

    Returns
    ----------
    None
    """
    # ML-EDA の区間の表の列
    frame = pd.DataFrame(rows, columns=["file_name", "start", "end", "label"])
    frame.to_csv(folder / "segments.csv", index=False)


def segment_bundle(root: Path) -> tuple[Path, Path]:
    """
    区間の表を正解にした音声のデータセットと, 時間の区間の推論パッケージを
    作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    made: tuple[Path, Path]
        推論パッケージとデータセットのディレクトリ
    """
    # 音ごとに大きい音の長さと振幅を変え (学習に使った件の指紋が重ならない
    # ように), 正解の区間は大きい音より 0.01 秒長くする
    sounds = root / "sounds"
    rows = []
    for index in range(8):
        loud = 12 + 2 * index
        write_level(sounds / f"s{index}.wav",
                    [0.5 + 0.01 * index] * loud + [0.0] * (STEPS - loud))
        rows.append((f"s{index}.wav", 0.0, (loud + 1) / 100, "loud"))
        rows.append((f"s{index}.wav", (loud + 1) / 100, SECONDS, "quiet"))
    write_segments(sounds, rows)
    recipe = {
        "format_version": 1, "target": "segments", "task": "none",
        "item_steps": [{"op": "resample", "rate": RATE},
                       {"op": "mix_channels", "channels": 1},
                       {"op": "fix_length", "seconds": SECONDS,
                        "align": "start"}],
        "target_steps": [{"op": "segment_frames", "step": 0.01}],
        "split": {"method": "random", "valid": 0.25, "test": 0.25,
                  "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(sounds), recipe, dataset)

    # 確率の境目を 0.9 にし, 振幅 0.25 の刻みはどちらのクラスにもしない
    path = root / "bundle"
    make_bundle(
        path, level_spec(), dataset, level_weights(root / "w.pt"),
        form="segments",
        output_options={"classes": ["loud", "quiet"], "step": 0.01,
                        "threshold": 0.9}
    )
    made = (path, dataset)

    return made


def counted_target(segments: list[list[dict]], seconds: float) -> list:
    """
    ML-Quest の count_target (区間の出力の部品が正解を作る関数) を写した
    関数

    Parameters
    ----------
    segments: list[list[dict]]
        分割の表の区間の列を読んだ, 件ごとの区間の並び
    seconds: float
        そろえた秒

    Returns
    ----------
    target: list
        0 秒からそろえた秒までに切った件ごとの区間の並び
    """
    # 雛形と同じ切り方
    target = [
        [{"start": max(float(item["start"]), 0.0),
          "end": min(float(item["end"]), seconds),
          "label": str(item["label"])}
         for item in found
         if min(float(item["end"]), seconds) > max(float(item["start"]), 0.0)]
        for found in segments
    ]

    return target


def test_segments_match_training(tmp_path: Path) -> None:
    """
    学習に使った件を外して比べた値が, 学習のスクリプトがテスト用の分割で
    数える値と同じになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習用と検証用は外し, テスト用の件だけを比べる
    path, dataset = segment_bundle(tmp_path)
    result = infer(path, tmp_path / "sounds")
    metric = result["truth_metric"]
    frames = load_dataset(dataset).frames
    assert metric["column"] == "segments (入力)"
    assert metric["learned"] == len(frames["train"]) + len(frames["valid"])
    assert metric["rows"] == len(frames["test"])
    assert metric["skipped"] == 0 and metric["missing"] == 0

    # 学習のスクリプトの数え方: テスト用の分割の中身の配列をモデルに通して
    # 区間に戻し, 分割の表の区間をそろえた秒で切って比べる
    bundle = load_bundle(path)
    items = np.load(dataset / "test_items.npy")
    with torch.no_grad():
        logits = bundle.model()(torch.from_numpy(items).float())
    output = bundle.output_info
    guesses = [
        segments_from_logits(row, output["classes"], output["step"],
                             output["threshold"], output["min_seconds"])
        for row in logits.numpy()
    ]
    truth = counted_target(
        [json.loads(v) for v in frames["test"]["segments"]], SECONDS
    )
    errors, totals = segment_error(guesses, truth)
    assert metric["numerator"] == pytest.approx(float(errors.sum()))
    assert metric["denominator"] == pytest.approx(float(totals.sum()))
    assert metric["value"] == pytest.approx(
        float(errors.sum()) / float(totals.sum())
    )
    assert metric["value"] > 0 and metric["reason"] is None


def test_segments_cases(tmp_path: Path) -> None:
    """
    予測できなかった件, 区間の無い件, 長い音声, 区間の表に無い音声, 学習に
    使った件を, 決まりどおりに数えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # a は大きい音の区間が正解より 0.05 秒短い. b は区間が出ない (どちらの
    # クラスも確率 0.5). c は読めない. d は 0.6 秒の無音で, 正解の区間の
    # 0.4 秒より後ろは切る. e は区間の表に無い (正解は区間無し). f は学習に
    # 使った件と同じ中身
    path, _ = segment_bundle(tmp_path)
    fresh = tmp_path / "fresh"
    write_level(fresh / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    write_level(fresh / "b.wav", [0.25] * STEPS)
    (fresh / "c.wav").write_bytes(b"RIFF....WAVEjunk")
    write_level(fresh / "d.wav", [0.0] * (STEPS + 20))
    write_level(fresh / "e.wav", [0.0] * STEPS)
    shutil.copy(tmp_path / "sounds" / "s0.wav", fresh / "f.wav")
    write_segments(fresh, [
        ("a.wav", 0.0, 0.2, "loud"), ("a.wav", 0.2, 0.4, "quiet"),
        ("b.wav", 0.0, 0.1, "loud"), ("d.wav", 0.3, 0.6, "quiet"),
        ("f.wav", 0.0, 0.13, "loud"),
    ])
    result = infer(path, fresh)
    metric = result["truth_metric"]
    learned = predict(path, fresh).drop_duplicates("item")["learned"]
    assert learned.tolist()[:5] == [""] * 5
    assert learned.tolist()[5] in ("train", "valid")

    # 誤った秒: a 0.05 + 0.05, b 0.1, d 0.3 (無音の 0 から 0.3 秒), e 0.4.
    # 正解の秒: a 0.4, b 0.1, d 0.1 (切った後), e 0
    assert metric == {
        "metric": "segment_error", "column": "segments (入力)", "rows": 4,
        "skipped": 1, "missing": 0, "learned": 1,
        "numerator": pytest.approx(0.9), "denominator": pytest.approx(0.6),
        "value": pytest.approx(1.5), "reason": None,
    }
    assert truth_metric(path, predict(path, fresh)) == metric

    # 書き出して読み直しても同じ (result.yaml に残る)
    write_result(result, tmp_path / "result")
    back = read_result(tmp_path / "result")
    assert back["truth_metric"] == metric
    assert truth_metric(path, back["frame"]) == metric


def test_segments_without_values(tmp_path: Path) -> None:
    """
    比べる値を出せないときに, 値を空にして理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 区間の表の無いフォルダ: 予測した件は全て正解が無い件
    path, _ = segment_bundle(tmp_path)
    plain = tmp_path / "plain"
    write_level(plain / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    (plain / "b.wav").write_bytes(b"RIFF....WAVEjunk")
    metric = infer(path, plain)["truth_metric"]
    assert metric == {
        "metric": "segment_error", "column": None, "rows": 0,
        "skipped": 1, "missing": 1, "learned": 0, "numerator": None,
        "denominator": None, "value": None,
        "reason": "渡したデータに区間の表 segments.csv が無いので、正解と"
                  "比べていません。",
    }

    # 全て学習に使った件, 全て予測できなかった件
    used = tmp_path / "used"
    used.mkdir()
    shutil.copy(tmp_path / "sounds" / "s0.wav", used / "s0.wav")
    write_segments(used, [("s0.wav", 0.0, 0.13, "loud")])
    metric = infer(path, used)["truth_metric"]
    assert metric["rows"] == 0 and metric["learned"] == 1
    assert metric["value"] is None and metric["numerator"] is None
    assert metric["reason"] == (
        "正解のある件は全て学習に使った件なので、正解と比べていません。"
    )
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "c.wav").write_bytes(b"RIFF....WAVEjunk")
    write_segments(broken, [("c.wav", 0.0, 0.1, "loud")])
    metric = infer(path, broken)["truth_metric"]
    assert metric["skipped"] == 1 and metric["value"] is None
    assert metric["reason"] == "予測できた件が無いので、正解と比べていません。"

    # 正解の区間が 1 つも無い: 誤った秒は数えるが比は決めない
    frame = predict(path, plain)
    frame["segments (入力)"] = "[]"
    metric = truth_metric(path, frame)
    assert metric["rows"] == 1 and metric["value"] is None
    assert metric["numerator"] == pytest.approx(0.4)
    assert metric["denominator"] == 0.0
    assert metric["reason"] == (
        "正解の区間が 1 つも無いので、区間の誤り率を出せません。"
    )

    # learned の列が無い表は外さずに比べ, learned は None
    frame = predict(path, plain).drop(columns="learned")
    frame["segments (入力)"] = json.dumps(
        [{"start": 0.0, "end": 0.15, "label": "loud"}]
    )
    metric = truth_metric(path, frame)
    assert metric["learned"] is None and metric["rows"] == 1

    # 読めない正解の区間は止めずに理由だけ (正解の表の列 segments など)
    frame["segments (入力)"] = "メモ"
    metric = truth_metric(path, frame)
    assert metric["rows"] == 0 and metric["value"] is None
    assert metric["numerator"] is None
    assert metric["reason"] == (
        "列 segments (入力) を区間の並びとして読めないので、正解と比べて"
        "いません。"
    )

    # 空白だけの正解は正解の無い件
    frame["segments (入力)"] = "  "
    metric = truth_metric(path, frame)
    assert metric["missing"] == 1 and metric["rows"] == 0


def test_segments_without_step(tmp_path: Path) -> None:
    """
    区間の正解の手順の無いデータセットの推論パッケージは, 区間の表があっても
    比べないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスのフォルダを正解にしたデータセット (区間の正解が無い)
    dataset = level_dataset(tmp_path)
    path = tmp_path / "bundle"
    make_bundle(
        path, level_spec(), dataset, level_weights(tmp_path / "w.pt"),
        form="segments",
        output_options={"classes": ["loud", "quiet"], "step": 0.01}
    )
    fresh = tmp_path / "fresh"
    write_level(fresh / "a.wav", [0.5] * 15 + [0.0] * (STEPS - 15))
    write_segments(fresh, [("a.wav", 0.0, 0.15, "loud")])
    metric = infer(path, fresh)["truth_metric"]
    assert metric["column"] == "segments (入力)"
    assert metric["rows"] == 0 and metric["value"] is None
    assert metric["reason"] == (
        "学習のデータセットに区間の正解の手順が無いので、学習のときと同じ"
        "比べ方ができません。"
    )


def ctc_bundle(root: Path) -> tuple[Path, Path, Path]:
    """
    正解の文の表を置いた音声のデータセットと, CTC の文字起こしの推論
    パッケージを作る関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ

    Returns
    ----------
    made: tuple[Path, Path, Path]
        推論パッケージ, データセット, 既製のモデルのディレクトリ
    """
    # 学習用, 検証用, テスト用に分ける
    saved = save_tiny_ctc_model(root)
    texts = ["abc", "bad cab", "face", "dog", "egg", "fig", "hop", "ink"]
    write_ctc_sounds(root / "sounds", texts)
    recipe = {
        "format_version": 1, "target": "text",
        "item_steps": [{"op": "resample", "rate": 16000},
                       {"op": "pretrained_feature_extractor",
                        "model": str(saved), "seconds": 0.25}],
        "target_steps": [{"op": "pretrained_tokenizer",
                          "model": str(saved), "length": 8}],
        "split": {"method": "random", "valid": 0.25, "test": 0.25,
                  "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(root / "sounds"), recipe, dataset)

    # 刻みごとの logits を出す CTC のモデル
    spec = {
        "format_version": 1,
        "inputs": {"input_values": {"shape": [2, 4000],
                                    "dtype": "float32"}},
        "nodes": {"ctc": {
            "unit": "hf.AutoModelForCTC",
            "params": {"model_name": str(saved), "local_files_only": True},
            "inputs": {"input_values": "input_values"},
        }},
        "outputs": {"logits": "ctc:logits"},
    }
    path = root / "bundle"
    make_bundle(path, spec, dataset, save_weights(spec, root / "w.pt"),
                form="text", role="predict", pretrained={},
                output_options={"blank": 0})
    made = (path, dataset, saved)

    return made


def test_ctc_match_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    CTC の文字起こしで, 学習に使った件を外して比べた値が, 学習のスクリプト
    がテスト用の分割で数える値と同じになり, 正解の文を番号から戻して比べる
    ことを確かめる関数 (transformers が無ければ飛ばす. ネットワークを使わ
    ない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 学習用と検証用は外し, テスト用の件だけを比べる
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer

    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    path, dataset, saved = ctc_bundle(tmp_path)
    result = infer(path, tmp_path / "sounds")
    metric = result["truth_metric"]
    frames = load_dataset(dataset).frames
    assert metric["column"] == "text"
    assert metric["learned"] == len(frames["train"]) + len(frames["valid"])
    assert metric["rows"] == len(frames["test"])

    # 学習のスクリプトの数え方: テスト用の中身の配列の予測を空白の番号で
    # 縮めて戻し, 正解の番号の並びはマスクが 1 の番号を縮めずに戻す
    tokenizer = AutoTokenizer.from_pretrained(saved)
    items = np.load(dataset / "test_items.npy")
    with torch.no_grad():
        logits = load_bundle(path).model()(torch.from_numpy(items).float())
    guesses = [pretrained_text(row.tolist(), tokenizer, blank=0)
               for row in logits.argmax(dim=2)]
    pairs = np.load(dataset / "test_target_items.npy")
    truth = [pretrained_text(row[mask > 0].tolist(), tokenizer)
             for row, mask in zip(pairs[:, 0], pairs[:, 1])]
    errors, lengths = text_errors(guesses, truth)
    assert metric["numerator"] == float(errors.sum())
    assert metric["denominator"] == float(lengths.sum())
    assert metric["value"] == pytest.approx(
        float(errors.sum()) / float(lengths.sum())
    )

    # 語彙に無い文字 (x) は番号にすると消えるので, 消した文と比べる. 空と
    # 空白だけの正解は外す. 学習に使った件の目印を消して全てを比べる
    frame = predict(path, tmp_path / "sounds")
    frame["learned"] = ""
    frame["text"] = ["fox", None, " ", *frame["text"][3:]]
    metric = truth_metric(path, frame)
    assert metric["rows"] == len(frame) - 2 and metric["missing"] == 2
    expected = text_errors(
        [frame["prediction"][0], *frame["prediction"][3:]],
        ["fo", *frame["text"][3:]]
    )
    assert metric["numerator"] == float(expected[0].sum())
    assert metric["denominator"] == float(expected[1].sum())

    # 書き出して読み直した表でも同じ (空の正解は読み直すと欠損になる)
    frame["text"] = ["fox", "", " ", *frame["text"][3:]]
    write_result({"frame": frame, "form": "text"}, tmp_path / "result")
    back = read_result(tmp_path / "result")["frame"]
    assert truth_metric(path, back) == truth_metric(path, frame) == metric

    # 語彙に無い文字だけの正解は戻すと空になるので, 比は出さない
    only = frame.iloc[[0]].copy()
    only["text"] = "xyz"
    metric = truth_metric(path, only)
    assert metric["rows"] == 1 and metric["denominator"] == 0.0
    assert metric["value"] is None
    assert metric["reason"] == (
        "正解の文を番号にして戻すと全て空になるので (モデルの語彙に無い文字"
        "だけの文など)、文字の誤り率 (CER) を出せません。"
    )

    # 表の手順で正解の列を書き換えたデータセットは比べない (auto は目的
    # 変数を選ばないので比べる)
    bundle = load_bundle(path)
    bundle.dataset.recipe["steps"] = [
        {"op": "normalize_text", "columns": "auto", "lowercase": True}
    ]
    assert truth_metric(bundle, frame)["value"] is not None
    bundle.dataset.recipe["steps"] = [
        {"op": "normalize_text", "columns": ["text"], "lowercase": True}
    ]
    metric = truth_metric(bundle, frame)
    assert metric["rows"] == 0 and metric["value"] is None
    assert metric["reason"] == (
        "学習のデータセットで正解の列 text を前処理の手順で書き換えている"
        "ので、学習のときと同じ比べ方ができません。"
    )

    # 正解の文の列が無ければ比べない
    metric = truth_metric(path, frame.drop(columns="text"))
    assert metric["column"] is None and metric["value"] is None
    assert metric["reason"] == (
        "渡したデータに正解の文の列 text が無いので、正解と比べていません。"
    )


def test_text_to_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    文から文の推論パッケージで, 正解の文を始まりの番号と終わりの番号の
    決まりで戻して比べ, 予測できなかった件, 正解の無い件, 学習に使った件を
    外すことを確かめる関数 (transformers が無ければ飛ばす. ネットワークを
    使わない)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    # 手元に保存した小さな BART で, 入力の文と正解の文を番号にする
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pytest.importorskip("transformers")
    from ml_eda.targetprep import encode_target
    from transformers import AutoTokenizer

    monkeypatch.setattr(textunits, "PRETRAINED_CACHE", {})
    saved = save_tiny_pair_model(tmp_path)
    source = tmp_path / "pairs.csv"
    pd.DataFrame(PAIRS, columns=["text", "translation"]).to_csv(
        source, index=False
    )
    recipe = {
        "format_version": 1, "target": "translation", "task": "none",
        "steps": [],
        "item_steps": [{"op": "pretrained_tokenizer", "model": str(saved),
                        "length": 6}],
        "target_steps": [{"op": "pretrained_tokenizer",
                          "model": str(saved), "length": 6}],
        "split": {"method": "random", "valid": 0.25, "test": 0.0, "seed": 0},
    }
    dataset = tmp_path / "dataset"
    export_dataset(load_data(source, text_column="text"), recipe, dataset)
    step = yaml.safe_load((dataset / "recipe.yaml").read_text("utf-8"))[
        "target_steps"
    ][-1]
    state = step["state"]
    spec = pair_spec(saved, 6, 6)
    path = tmp_path / "bundle"
    make_bundle(
        path, spec, dataset, save_weights(spec, tmp_path / "w.pt"),
        form="text", role="predict", pretrained={},
        inputs={
            "input_ids": {"source": "items", "row": 0},
            "attention_mask": {"source": "items", "row": 1},
            "decoder_input_ids": {"source": "state",
                                  "prepend": list(state["prefix"])},
        },
        procedure={"name": "greedy", "steps": 4, "seed": 0,
                   "options": {"eos": 2}}
    )

    # 学習に使った文, 正解の無い件, 空の文 (予測しない), 語彙に無い語
    # (dog) を含む正解
    frame = pd.DataFrame({
        "text": ["good morning", "morning cat", "you good", "",
                 "cat thank"],
        "translation": ["morning good", "cat dog morning", None, "cat",
                        "thank cat"],
    })
    result = infer(path, frame)
    metric = result["truth_metric"]
    learned = result["frame"]["learned"].tolist()
    assert learned[0] in ("train", "valid") and learned[1:] == [""] * 4
    assert {k: metric[k] for k in ("column", "rows", "skipped", "missing",
                                   "learned")} == {
        "column": "translation", "rows": 2, "skipped": 1, "missing": 1,
        "learned": 1,
    }

    # 学習のスクリプトと同じ戻し方: ML-EDA の番号の付け方の並びから,
    # 始まりの番号を除き, 終わりの番号で切る
    tokenizer = AutoTokenizer.from_pretrained(saved)
    truth = [
        pretrained_text(
            encode_target(text, step, state)[0].tolist(), tokenizer,
            start=len(state["prefix"]), eos=state["eos"]
        )
        for text in ("cat dog morning", "thank cat")
    ]
    assert truth == ["cat morning", "thank cat"]
    errors, lengths = text_errors(
        result["frame"]["prediction"][[1, 4]].tolist(), truth
    )
    assert metric["numerator"] == float(errors.sum())
    assert metric["denominator"] == float(lengths.sum())


def test_truth_step() -> None:
    """
    渡した番号の並びの続きを書く推論パッケージの文は, 学習のときと同じ
    比べ方ができない理由を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 正解の文の手順を持つレシピ
    step = {"op": "pretrained_tokenizer", "model": "m",
            "state": {"model": "m"}}
    dataset = SimpleNamespace(recipe={"target_steps": [step]},
                              target="text")
    found = truth_step(SimpleNamespace(form="text", state_start=None,
                                       dataset=dataset))
    assert found == (step, None)
    found = truth_step(SimpleNamespace(form="text", state_start="items",
                                       dataset=dataset))
    assert found[0] is None and found[1] == (
        "渡した番号の並びの続きを書く推論パッケージは、正解の文の tokenizer"
        " で文に戻さないので、学習のときと同じ比べ方ができません。"
    )


def test_other_forms(tmp_path: Path, table_dataset: Path) -> None:
    """
    文, 時間の区間, 音声でない推論パッケージには使えず, infer の結果にも
    項目を足さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    table_dataset: Path
        表の分類のデータセット

    Returns
    ----------
    None
    """
    # 分類の推論パッケージ
    path = table_bundle(tmp_path, table_dataset)
    frame = pd.DataFrame({"id": [1], "a": [0.1], "b": [9.5],
                          "color": ["赤"], "label": ["犬"]})
    assert "truth_metric" not in infer(path, frame)
    with pytest.raises(ValueError, match="text、segments、audio のどれか"):
        truth_metric(path, predict(path, frame))
