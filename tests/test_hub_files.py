"""
公開のモデル (Hugging Face) の設定を推論パッケージに写し, 配布元に届かない PC で
も同じ答えになることのテスト. ネットワークは使わず, 重みが乱数の小さなモデルを保
存場所に置き, 推論パッケージを作った後に消す
"""
import json
import shutil
from pathlib import Path

import pytest
import torch
from ml_modelcontrol import build_model, save_hub_settings
from test_formulas import (
    PICTURE, RESIZE, close, formula_spec, picture_dataset, picture_tensor,
    save_formula, values_of, write_pictures
)

from ml_inference import load_bundle, make_bundle
from ml_inference.hub_files import copy_hub_settings, has_hub_settings

transformers = pytest.importorskip("transformers")

# 公開のモデルの名前とコミットの例, 画像の 1 辺
NAME, COMMIT = "lab/eyes", "0123456789abcdef0123456789abcdef01234567"
SIDE = PICTURE[-1]


def kept_model(place: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """
    小さな画像のモデルを, 配布元から読んだ後と同じ形で保存場所に置く関数

    Parameters
    ----------
    place: Path
        保存場所のディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    spec: dict
        画像全体の特徴を返す, 配布元の名前で書いた定義
    """
    root = place / f"models--{NAME.replace('/', '--')}"
    folder = root / "snapshots" / COMMIT
    torch.manual_seed(0)
    transformers.Dinov2Model(transformers.Dinov2Config(
        image_size=SIDE, patch_size=4, hidden_size=8, mlp_ratio=2,
        num_hidden_layers=1, num_attention_heads=2
    )).save_pretrained(folder)
    transformers.BitImageProcessor(
        size={"shortest_edge": SIDE},
        crop_size={"height": SIDE, "width": SIDE},
        image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5]
    ).save_pretrained(folder)
    (root / "refs").mkdir()
    (root / "refs/main").write_text(COMMIT, encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(place))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    spec = {
        "format_version": 1, "name": "eyes",
        "inputs": {"image": {"shape": [2, *PICTURE]}},
        "nodes": {"eyes": {
            "unit": "hf.ImageFeatures",
            "params": {"model_name": NAME, "local_files_only": True},
            "inputs": {"image": "image"}
        }},
        "outputs": {"summary": "eyes:summary"}
    }

    return spec


def joined_spec(spec: dict) -> dict:
    """
    公開のモデルを使う, 式でつないだモデルの定義を返す関数

    Parameters
    ----------
    spec: dict
        公開のモデルの定義

    Returns
    ----------
    joined: dict
        式の定義
    """
    joined = formula_spec("2 * E(image)", [2, 8], models={
        "E": {"spec": spec, "inputs": ["image"], "outputs": ["summary"]}
    })

    return joined


def index_of(place: Path) -> dict:
    """
    写した設定の一覧を読む関数

    Parameters
    ----------
    place: Path
        推論パッケージか, 学習した実験の中のディレクトリ

    Returns
    ----------
    index: dict
        一覧
    """
    path = place / "hub_settings/index.json"
    index = json.loads(path.read_text(encoding="utf-8"))

    return index


@pytest.mark.parametrize("joined", [False, True])
def test_used_without_origin(
    joined: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    元のモデルが無い PC でも, 学習した重みと同じ答えになることを確かめる関数

    Parameters
    ----------
    joined: bool
        式でつないだモデルか
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    spec = kept_model(tmp_path / "cache", monkeypatch)
    spec = joined_spec(spec) if joined else spec
    path = tmp_path / "bundle"
    dataset = picture_dataset(tmp_path, [RESIZE])
    model = save_formula(tmp_path, spec)
    given = {} if joined else {"form": "vector"}
    info = make_bundle(path, spec, dataset, tmp_path / "w.pt",
                       pretrained={}, **given)
    assert not [note for note in info["notes"] if "公開のモデル" in note]
    assert [row["model_name"] for row in index_of(path)["models"]] == [NAME]

    # 保存場所を消しても, 推論パッケージだけで答えられる
    shutil.rmtree(tmp_path / "cache")
    fresh = write_pictures(tmp_path / "fresh", 3, 7)
    assert close(values_of(path, fresh), model,
                 picture_tensor(fresh, dataset))


def test_settings_of_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習した実験が設定を残していれば, この PC の保存場所でなく, それを写すこと
    を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    spec = joined_spec(kept_model(tmp_path / "cache", monkeypatch))
    run, path = tmp_path / "formulas", tmp_path / "bundle"
    assert save_hub_settings(spec, run) == []
    index = {**index_of(run), "印": "学習のとき"}
    (run / "hub_settings/index.json").write_text(
        json.dumps(index), encoding="utf-8"
    )
    torch.save(build_model(spec, seed=0).state_dict(), run / "w.pt")
    make_bundle(path, spec, picture_dataset(tmp_path, [RESIZE]),
                run / "w.pt", pretrained={})
    assert index_of(path) == index


def test_weights_keep_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    組み立てた直後の型が学習のときと違っても, 学習した重みが丸められないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    spec = joined_spec(kept_model(tmp_path / "cache", monkeypatch))
    model, path = save_formula(tmp_path, spec), tmp_path / "bundle"
    make_bundle(path, spec, picture_dataset(tmp_path, [RESIZE]),
                tmp_path / "w.pt", pretrained={})
    monkeypatch.setattr(
        "ml_inference.bundle.build_model",
        lambda *args, **options: build_model(*args, **options).half()
    )
    state = load_bundle(path).model().state_dict()
    for name, value in model.state_dict().items():
        assert torch.equal(state[name], value)


def test_settings_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定がこの PC に無いときは, 写せなかったモデルの名前を伝えることを確かめる関
    数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    spec = kept_model(tmp_path / "cache", monkeypatch)
    shutil.rmtree(tmp_path / "cache")
    [note] = copy_hub_settings(spec, None, tmp_path)
    assert f"「{NAME}」" in note and "ネットワーク" in note
    assert not has_hub_settings(tmp_path)
