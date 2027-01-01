import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import ml_modelcontrol
import yaml
from conftest import SUBMISSIONS, add_submission
from ml_modelcontrol import (
    UNKNOWN_REASON_NAMES, UNKNOWN_REASON_STEPS, register_unit
)
from torch import nn

from ml_inference import (
    READY_LIBRARIES, artifact_path, decide, describe_bundle, infer,
    load_bundle, make_ready_bundle, predict, read_result, weight_licenses,
    write_result
)
from ml_inference.predict import empty_output
from ml_inference.ready import (
    ReadyEmbedding, check_head, prepare_ready, ready_license
)
from ml_inference.weights import UNKNOWN_STEPS

# 出どころの重みの倍率 (入れ替わった出どころを試すため変える)
SOURCE = {"scale": 1.0}

# ダミーの種類の名前の表と前処理
CLASSES = ["cat", "dog", "bird"]
PREPROCESS = {
    "resize": 10, "crop": 8, "interpolation": "bilinear",
    "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
}

# ダミーのライセンスの情報 (ネットワークを使わない)
LICENSE = {
    "unit": "test.ReadyNet", "model": "tiny", "hub_id": None,
    "revision": None, "pinned_revision": None, "license": None,
    "status": "unknown", "redistributable": False, "gated": False,
    "alert": True, "message": "ライセンスを確かめてください",
    "source": "テストの情報", "url": None,
}


class ReadyNet(nn.Module):
    def __init__(self, name: str = "tiny", weights: str = "V1"):
        # 親クラスのコンストラクタを呼び出す
        super(ReadyNet, self).__init__()

        # 出どころの重み (チャンネルの平均をそのまま種類の logit に)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(3, 3)
        with torch.no_grad():
            self.fc.weight.copy_(torch.eye(3) * SOURCE["scale"])
            self.fc.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        チャンネルの平均から種類の logit を求める関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, 3, 高さ, 幅) の画像

        Returns
        ----------
        out: torch.Tensor
            (件数, 3) の logit
        """
        # 平均して全結合
        out = self.fc(self.flatten(self.pool(x)))

        return out


register_unit(ReadyNet, name="test.ReadyNet", overwrite=True)


def tiny_weights(model: str, weights: str) -> dict:
    """
    ダミーの出どころの重みの説明を返す関数

    Parameters
    ----------
    model: str
        モデルの名前
    weights: str
        重みの名前

    Returns
    ----------
    found: dict
        READY_LIBRARIES の関数の結果の形
    """
    # 名前は 1 つだけ
    if model != "tiny" or weights != "V1":
        raise ValueError(f"{model} の {weights} はありません")
    found = {
        "unit": "test.ReadyNet",
        "params": {"name": model, "weights": weights},
        "classes": list(CLASSES), "input": "image",
        "preprocess": dict(PREPROCESS),
        "url": "https://example.com/tiny-0123abcd.pth",
        "file": "tiny-0123abcd.pth",
    }

    return found


@pytest.fixture
def ready_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    ダミーの出どころの学習済みのモデルの推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころの差し替え

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    # ダミーの出どころを足して作る
    monkeypatch.setitem(READY_LIBRARIES, "test", tiny_weights)
    path = tmp_path / "tiny"
    make_ready_bundle(path, "tiny", "V1", library="test", license=LICENSE,
                      conclusion={"min_confidence": 0.5})

    return path


def write_images(folder: Path) -> Path:
    """
    赤, 緑, 青の画像と読めないファイルを書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    # 大きさの違う 3 枚と, 壊れた 1 枚
    image = pytest.importorskip("PIL.Image")
    folder.mkdir()
    for index, (name, size) in enumerate(
        [("a_red", (20, 12)), ("b_green", (9, 30)), ("c_blue", (10, 10))]
    ):
        array = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        array[:, :, index] = 255
        image.fromarray(array).save(folder / f"{name}.png")
    (folder / "d_broken.png").write_bytes(b"not an image")

    return folder


def test_ready_bundle_pins_weights(ready_bundle: Path) -> None:
    """
    重みを写さずにバージョンと hash を固定し, 説明が種類の名前を返すことを
    確かめる関数

    Parameters
    ----------
    ready_bundle: Path
        学習済みのモデルの推論パッケージ

    Returns
    ----------
    None
    """
    # バージョン 6. 重みは空で, 出どころから読む記録
    info = yaml.safe_load((ready_bundle / "inference.yaml").read_text("utf-8"))
    assert info["format_version"] == 6 and info["dataset"] is None
    assert info["output"] == {"form": "class", "classes": CLASSES}
    record = info["model"]["pretrained"][0]
    assert record["place"] == "source" and record["pinned_revision"] == "V1"
    assert len(record["sha256"]) == 64 and record["keys"] == 2
    assert torch.load(ready_bundle / "final_model.pt",
                      weights_only=True) == {}
    assert info["ready"]["preprocess"] == PREPROCESS
    assert info["ready"]["license"]["alert"] is True
    assert any("商用で使う前に" in n for n in info["notes"])

    # 説明は種類の名前の表と, 出どころと保存場所
    description = describe_bundle(ready_bundle)
    assert description["kind"] == "ready"
    assert description["task"] == "classification"
    assert description["classes"] == CLASSES
    assert description["ready"]["weights"] == "V1"
    assert description["ready"]["weights_file"].endswith("tiny-0123abcd.pth")
    assert description["ready"]["weights_cached"] is False
    assert description["pretrained"][0]["sha256"] == record["sha256"]

    # ライセンスのまとめは学習済みの重みの 1 つ. unknown_reason の無い情報は
    # 読めなかったものとし, クレジットの例は ML-ModelControl の値のまま
    assert info["ready"]["license"]["unknown_reason"] == "not_read"
    assert info["ready"]["license"]["basis"] == "source"
    [entry] = description["licenses"]
    assert entry["trained"] is False and entry["node"] is None
    assert entry["status"] == "unknown"
    assert entry["reason"] == UNKNOWN_REASON_NAMES["not_read"]
    assert entry["steps"] == UNKNOWN_REASON_STEPS["not_read"]
    assert entry["name"] == "test の tiny (重み V1)"
    assert entry["credit"] is None


def test_unreadable_license_gets_alert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ライセンスを読めない学習済みのモデルの推論パッケージにも警告が付くことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころと pretrained_info の差し替え

    Returns
    ----------
    None
    """
    # pretrained_info がエラーになる (ネットワークが無いなど)
    def broken(unit: str, params: Any = None, fetch: bool = True) -> dict:
        raise OSError("つながらない")

    monkeypatch.setitem(READY_LIBRARIES, "test", tiny_weights)
    monkeypatch.setattr(ml_modelcontrol, "pretrained_info", broken)
    info = make_ready_bundle(tmp_path / "unread", "tiny", "V1",
                             library="test")
    license = info["ready"]["license"]
    assert license["alert"] is True and license["status"] == "unknown"
    assert license["message"].startswith("ライセンス: 不明")
    assert UNKNOWN_REASON_STEPS["not_read"] in license["message"]
    assert license["unknown_reason"] == "not_read"
    assert "つながらない" in license["source"]

    # 画面が渡した情報に alert が無くても, 商用で使えなければ警告
    given = {"status": "noncommercial", "license": "cc-by-nc-4.0"}
    info = make_ready_bundle(tmp_path / "given", "tiny", "V1",
                             library="test", license=given)
    license = info["ready"]["license"]
    assert license["alert"] is True
    assert "cc-by-nc-4.0 (商用で使えない)" in license["message"]
    given = {"status": "commercial", "license": "mit",
             "unknown_reason": "not_read", "credit": "org の tiny"}
    info = make_ready_bundle(tmp_path / "free", "tiny", "V1",
                             library="test", license=given)
    license = info["ready"]["license"]
    assert license["alert"] is False and license["unknown_reason"] is None
    assert license["basis"] == "source" and license["credit"] == "org の tiny"
    [entry] = weight_licenses(info)
    assert entry["reason"] is None and entry["steps"] is None
    assert entry["credit"] == "org の tiny"


def test_weight_licenses_of_trained_records() -> None:
    """
    学習した推論パッケージの記録から, 元の重みのライセンスのまとめを作ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # unknown_reason のある記録は理由の文と手順, 無い古い記録は配布元で
    # 確認する手順
    records = [
        {"node": "base", "unit": "test.ReadyNet", "hub_id": "org/demo",
         "license": "other", "status": "unknown",
         "unknown_reason": "not_in_table", "basis": "source",
         "url": "https://example.com/org/demo",
         "credit": "org の org/demo, https://example.com/org/demo"},
        {"node": "head", "unit": "test.ReadyNet", "model": "tiny",
         "status": "unknown"},
        {"node": "tail", "unit": "test.ReadyNet", "status": "commercial",
         "license": "mit"}
    ]
    entries = weight_licenses({"model": {"pretrained": records}})
    assert [e["name"] for e in entries] == [
        "org/demo", "tiny", "test.ReadyNet"
    ]
    assert all(e["trained"] for e in entries)
    assert entries[0]["reason"] == UNKNOWN_REASON_NAMES["not_in_table"]
    assert entries[0]["steps"] == UNKNOWN_REASON_STEPS["not_in_table"]
    assert entries[0]["url"] == "https://example.com/org/demo"
    assert entries[0]["credit"].startswith("org の org/demo")
    assert entries[1]["reason"] is None
    assert entries[1]["steps"] == UNKNOWN_STEPS
    assert entries[1]["basis"] == "source"
    assert entries[2]["steps"] is None and entries[2]["credit"] is None

    # 学習済みの重みを使わない推論パッケージは空
    assert weight_licenses({"model": {}}) == []


def test_licenses_with_old_modelcontrol(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    理由の表を持たない古い ML-ModelControl でも, ml_inference を読み込め,
    理由の文を出さずに配布元で確認する手順を返すことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        ML-ModelControl の表を消す

    Returns
    ----------
    None
    """
    # 表を消した ML-ModelControl で, 別のプロセスから読み込む
    script = (
        "import ml_modelcontrol\n"
        "del ml_modelcontrol.UNKNOWN_REASON_NAMES\n"
        "del ml_modelcontrol.UNKNOWN_REASON_STEPS\n"
        "import ml_inference.predict, ml_inference.ready\n"
        "from ml_inference import weight_licenses\n"
        "[entry] = weight_licenses({'model': {'pretrained': [{'node': 'a',"
        " 'status': 'unknown', 'unknown_reason': 'not_written'}]}})\n"
        "print(entry['reason'], entry['steps'])\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(Path(__file__).parents[1] / "src"),
         os.environ.get("PYTHONPATH", "")]
    )}
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True,
        env=env, check=False
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == f"None {UNKNOWN_STEPS}"

    # 同じプロセスでも, 表が無ければ理由を出さず, 警告の文は確認する手順
    monkeypatch.delattr(ml_modelcontrol, "UNKNOWN_REASON_NAMES")
    monkeypatch.delattr(ml_modelcontrol, "UNKNOWN_REASON_STEPS")
    [entry] = weight_licenses({"model": {"pretrained": [
        {"node": "a", "status": "unknown", "unknown_reason": "not_written"}
    ]}})
    assert entry["reason"] is None and entry["unknown_reason"] is None
    assert entry["steps"] == UNKNOWN_STEPS
    license = ready_license({"status": "unknown"})
    assert license["message"] == (
        f"ライセンス: 不明 (商用で使えるか分からない)。{UNKNOWN_STEPS}"
    )


def test_ready_bundle_predicts_class_names(
    ready_bundle: Path, tmp_path: Path
) -> None:
    """
    画像を推論パッケージの前処理で読み, 種類の名前を予測することを確かめる関数

    Parameters
    ----------
    ready_bundle: Path
        学習済みのモデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 色ごとの種類と, 読めない画像の理由
    folder = write_images(tmp_path / "images")
    result = predict(ready_bundle, folder)
    rows = result.set_index("path")
    assert list(rows.loc[["a_red.png", "b_green.png", "c_blue.png"],
                         "prediction"]) == CLASSES
    assert rows.loc["d_broken.png", "status"] == "skipped"
    assert "画像を読めません" in rows.loc["d_broken.png", "reason"]
    assert {f"p:{c}" for c in CLASSES} <= set(result.columns)

    # 結論の既定値も使え, 意思決定は使えない
    concluded = infer(ready_bundle, folder)
    assert concluded["summary"]["rows"] == 4
    assert concluded["rules"] == {"min_confidence": 0.5}
    with pytest.raises(ValueError, match="学習済みのモデルの推論パッケージ"):
        decide(load_bundle(ready_bundle), result,
               {"type": "triage", "positive": "cat"})
    with pytest.raises(ValueError, match="options"):
        predict(ready_bundle, folder, options={"x": 1})


@pytest.mark.parametrize("table", SUBMISSIONS)
def test_ready_bundle_ignores_folder_table(
    ready_bundle: Path, tmp_path: Path, table: str
) -> None:
    """
    画像のディレクトリに置いた表をラベルに使わず, 2 段下の画像も含めて全て
    の画像を推論することを確かめる関数

    Parameters
    ----------
    ready_bundle: Path
        学習済みのモデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    table: str
        置く提出の見本の表の種類

    Returns
    ----------
    None
    """
    # 表に無い画像も落ちず, 2 段下の画像は同じ中身の画像と同じ予測
    folder = write_images(tmp_path / "images")
    deep = add_submission(folder, table)
    rows = predict(ready_bundle, folder).set_index("path")
    assert len(rows) == 5
    assert list(rows.loc[["a_red.png", "b_green.png", "c_blue.png"],
                         "prediction"]) == CLASSES
    assert rows.loc[deep, "prediction"] == CLASSES[0]
    assert rows.loc["d_broken.png", "status"] == "skipped"


def test_ready_bundle_stops_on_other_weights(
    ready_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    出どころの重みの hash が違えば, 推論と推論パッケージづくりを止めることを
    確かめる関数

    Parameters
    ----------
    ready_bundle: Path
        学習済みのモデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころの差し替え

    Returns
    ----------
    None
    """
    # 入れ替わった出どころはエラー
    folder = write_images(tmp_path / "images")
    info = yaml.safe_load((ready_bundle / "inference.yaml").read_text("utf-8"))
    pinned = info["model"]["pretrained"][0]["sha256"]
    monkeypatch.setitem(SOURCE, "scale", 2.0)
    with pytest.raises(ValueError, match="hash が推論パッケージと違います"):
        predict(ready_bundle, folder)

    # 決めておいた hash と違えば作らない
    monkeypatch.setitem(READY_LIBRARIES, "test", tiny_weights)
    with pytest.raises(ValueError, match="決めておいたもの"):
        make_ready_bundle(tmp_path / "other", "tiny", "V1", library="test",
                          sha256=pinned, license=LICENSE)
    assert not (tmp_path / "other").exists()


def test_ready_bundle_checks(
    ready_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    出どころの名前のエラーと, バージョン 6 の形のエラーを確かめる関数

    Parameters
    ----------
    ready_bundle: Path
        学習済みのモデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころの差し替え

    Returns
    ----------
    None
    """
    # 無い出どころと重みの名前
    with pytest.raises(ValueError, match="出どころ nothing"):
        make_ready_bundle(tmp_path / "x", "tiny", "V1", library="nothing")
    monkeypatch.setitem(READY_LIBRARIES, "test", tiny_weights)
    with pytest.raises(ValueError, match="V2"):
        make_ready_bundle(tmp_path / "x", "tiny", "V2", library="test",
                          license=LICENSE)

    # ready の無いバージョン 6, 前処理のエラー, バージョン 5 の ready
    file = ready_bundle / "inference.yaml"
    info = yaml.safe_load(file.read_text("utf-8"))
    cases: list[tuple[dict, str]] = [
        ({**info, "ready": None}, "ready"),
        ({**info, "ready": {**info["ready"], "preprocess": {
            **PREPROCESS, "crop": 12}}}, "crop は resize 以下"),
        ({**info, "format_version": 5}, "バージョン 6 にしてください"),
        ({**info, "output": {"form": "class", "classes": ["a", "a"]}},
         "重ならない"),
        ({**info, "ready": {**info["ready"], "file": "../evil.pth"}},
         "ready.file"),
        ({**info, "ready": {**info["ready"], "url": 1}}, "ready.url"),
        ({**info, "ready": {**info["ready"], "library": "nothing"}},
         "ready.library"),
        ({**info, "ready": {**info["ready"], "weights": "V2"}},
         "ready.weights の V2"),
        ({**info, "ready": {**info["ready"], "model": "other"}},
         "ready.model の other"),
    ]
    for changed, message in cases:
        file.write_text(yaml.safe_dump(changed, allow_unicode=True),
                        encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(ready_bundle)


def test_prepare_ready_matches_definition() -> None:
    """
    前処理が短い辺をそろえ, 真ん中を切り出して正規化することを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 横長の画像の左右の端の色は切り出しで落ちる
    pytest.importorskip("PIL.Image")
    image = np.full((20, 60, 3), 51, dtype=np.uint8)
    image[:, :10] = 255
    image[:, -10:] = 255
    array = prepare_ready(image, PREPROCESS)
    assert array.shape == (3, 8, 8) and array.dtype == np.float32
    np.testing.assert_allclose(array, (51 / 255 - 0.5) / 0.5, atol=1e-6)

    # 灰色と透明度の付いた画像も RGB に
    gray = prepare_ready(np.full((8, 8), 255, dtype=np.uint8), PREPROCESS)
    np.testing.assert_allclose(gray, 1.0, atol=1e-6)
    rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    assert prepare_ready(rgba, PREPROCESS).shape == (3, 8, 8)


def test_torchvision_weights_reads_categories() -> None:
    """
    torchvision の ResNet18 の重みの説明から, 1000 の種類の名前と前処理を
    読むことを確かめる関数 (重みのファイルは取りに行かない)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # torchvision が入っている場合だけ
    pytest.importorskip("torchvision")
    found: Any = READY_LIBRARIES["torchvision"]("resnet18", "DEFAULT")
    assert found["params"] == {"name": "resnet18", "weights": "IMAGENET1K_V1"}
    assert len(found["classes"]) == 1000 and found["classes"][0] == "tench"
    assert found["preprocess"]["resize"] == 256
    assert found["preprocess"]["crop"] == 224
    assert found["file"] == "resnet18-f37072fd.pth"


class ScaledNet(ReadyNet):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        最後の全結合の層の後に倍率を掛ける関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, 3, 高さ, 幅) の画像

        Returns
        ----------
        out: torch.Tensor
            (件数, 3) の 2 倍の logit
        """
        # 最後の層の後の倍率
        out = 2.0 * super().forward(x)

        return out


class PoolNet(nn.Module):
    def __init__(self, name: str = "tiny", weights: str = "V1"):
        # 親クラスのコンストラクタを呼び出す
        super(PoolNet, self).__init__()

        # 全結合の層の無いモデル
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        チャンネルの平均を返す関数

        Parameters
        ----------
        x: torch.Tensor
            (件数, 3, 高さ, 幅) の画像

        Returns
        ----------
        out: torch.Tensor
            (件数, 3) の平均
        """
        # 平均だけ
        out = self.flatten(self.pool(x))

        return out


register_unit(ScaledNet, name="test.ScaledNet", overwrite=True)
register_unit(PoolNet, name="test.PoolNet", overwrite=True)


def other_weights(unit: str) -> Any:
    """
    部品だけを変えたダミーの出どころの重みの説明を返す関数を作る関数

    Parameters
    ----------
    unit: str
        部品の名前

    Returns
    ----------
    library: Any
        READY_LIBRARIES の関数
    """
    def library(model: str, weights: str) -> dict:
        """
        部品を変えた重みの説明を返す関数

        Parameters
        ----------
        model: str
            モデルの名前
        weights: str
            重みの名前

        Returns
        ----------
        found: dict
            READY_LIBRARIES の関数の結果の形
        """
        # 部品の他は tiny と同じ説明
        found = {**tiny_weights(model, weights), "unit": unit}

        return found

    return library


@pytest.fixture
def embedding_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    ダミーの出どころの学習済みのモデルの埋め込みの推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころの差し替え

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    # 出力の形が vector の推論パッケージ
    monkeypatch.setitem(READY_LIBRARIES, "test", tiny_weights)
    path = tmp_path / "tiny_embedding"
    make_ready_bundle(path, "tiny", "V1", library="test", license=LICENSE,
                      form="vector")

    return path


def test_embedding_bundle_returns_penultimate(
    embedding_bundle: Path, tmp_path: Path
) -> None:
    """
    埋め込みの推論パッケージが, 分類の最後の層の手前の出力を返すことを確かめる関数

    Parameters
    ----------
    embedding_bundle: Path
        学習済みのモデルの埋め込みの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # バージョン 6. 出力は幅 3 の埋め込みで, 種類の名前の表は無い
    file = embedding_bundle / "inference.yaml"
    info = yaml.safe_load(file.read_text("utf-8"))
    assert info["format_version"] == 6
    assert info["output"] == {"form": "vector", "shape": [3]}
    assert info["model"]["kind"] == "value"
    assert info["model"]["pretrained"][0]["place"] == "source"
    description = describe_bundle(embedding_bundle)
    assert description["kind"] == "ready" and description["task"] == ""
    assert description["classes"] == []

    # 埋め込みは前処理した画像のチャンネルの平均 (ダミーの最後の層の入力)
    folder = write_images(tmp_path / "images")
    result = predict(embedding_bundle, folder)
    rows = result.set_index("path")
    red = rows.loc["a_red.png", "output"]
    assert red.shape == (3,) and red.dtype == np.float32
    np.testing.assert_allclose(red, [1.0, -1.0, -1.0], atol=1e-5)
    assert rows.loc["d_broken.png", "status"] == "skipped"

    # 件数だけの結論と, artifacts に書き出した埋め込みの読み直し
    concluded = infer(embedding_bundle, folder)
    assert concluded["summary"]["predicted"] == 3
    out = tmp_path / "result"
    write_result(concluded, out)
    again = read_result(out)["frame"].set_index("path")
    np.testing.assert_allclose(
        np.load(artifact_path(out, again.loc["a_red.png", "artifact"])), red
    )


def test_embedding_bundle_checks(
    embedding_bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    埋め込みを取り出せないモデルと, 形のエラーで止まることを確かめる関数

    Parameters
    ----------
    embedding_bundle: Path
        学習済みのモデルの埋め込みの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        出どころの差し替え

    Returns
    ----------
    None
    """
    # 最後の層の後にも処理がある, 全結合の層が無い, 知らない形, 結論
    monkeypatch.setitem(READY_LIBRARIES, "scaled",
                        other_weights("test.ScaledNet"))
    monkeypatch.setitem(READY_LIBRARIES, "pool",
                        other_weights("test.PoolNet"))
    with pytest.raises(ValueError, match="後にも処理がある"):
        make_ready_bundle(tmp_path / "x", "tiny", "V1", library="scaled",
                          license=LICENSE, form="vector")
    with pytest.raises(ValueError, match="全結合の層が無い"):
        make_ready_bundle(tmp_path / "x", "tiny", "V1", library="pool",
                          license=LICENSE, form="vector")
    with pytest.raises(ValueError, match="出力の形 mask"):
        make_ready_bundle(tmp_path / "x", "tiny", "V1", library="pool",
                          license=LICENSE, form="mask")
    with pytest.raises(ValueError, match="結論の決め方"):
        make_ready_bundle(tmp_path / "x", "tiny", "V1", library="scaled",
                          license=LICENSE, form="vector",
                          conclusion={"min_confidence": 0.5})
    assert not (tmp_path / "x").exists()

    # 推論パッケージの形のエラー (幅, 種類の名前の表, 結論の決め方)
    file = embedding_bundle / "inference.yaml"
    info = yaml.safe_load(file.read_text("utf-8"))
    cases: list[tuple[dict, str]] = [
        ({**info, "output": {"form": "vector", "shape": [0]}},
         "output.shape"),
        ({**info, "output": {"form": "vector", "shape": [3],
                             "classes": CLASSES}}, "output.classes"),
        ({**info, "conclusion": {"min_confidence": 0.5}}, "結論の決め方"),
    ]
    for changed, message in cases:
        file.write_text(yaml.safe_dump(changed, allow_unicode=True),
                        encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_bundle(embedding_bundle)

    # 0 件の出力は (0, 幅). hook を外した後は埋め込みを取り出せない
    file.write_text(yaml.safe_dump(info, allow_unicode=True),
                    encoding="utf-8")
    loaded = load_bundle(embedding_bundle)
    assert empty_output(loaded).shape == (0, 3)
    embedder = ReadyEmbedding(loaded.model().model)
    embedder.release()
    with pytest.raises(ValueError, match="0 回通りました"):
        embedder(torch.zeros(1, 3, 8, 8))

    # 最後の層の入力と違う幅は, 組み立てるときのエラー
    changed = {**info, "output": {"form": "vector", "shape": [4]}}
    file.write_text(yaml.safe_dump(changed, allow_unicode=True),
                    encoding="utf-8")
    with pytest.raises(ValueError, match="幅 3 が、推論パッケージの埋め込みの幅 4"):
        load_bundle(embedding_bundle).model()


def test_torchvision_heads_give_embeddings() -> None:
    """
    torchvision の画像の分類のモデルの最後の層の手前を取り出せることを
    確かめる関数 (重みは読まない)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 最後の層が fc のもの, classifier の中のもの, 全結合の層の無いもの
    pytest.importorskip("torchvision")
    from torchvision import models

    for name, width in (("resnet18", 512), ("mobilenet_v3_small", 1024)):
        model = models.get_model(name, weights=None).eval()
        assert check_head(ReadyEmbedding(model), 64) == width
    with pytest.raises(ValueError, match="全結合の層が無い"):
        ReadyEmbedding(models.get_model("squeezenet1_0", weights=None))
