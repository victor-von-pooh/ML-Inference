from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch
from torch import nn

from ml_inference import (
    make_group_bundle, make_rank_bundle, make_search_bundle, predict
)
from ml_inference.bundle import Bundle
from test_group_bundle import customer_rows, write_group_run
from test_rank_bundle import ITEMS, USERS, two_tower_spec, write_run
from test_ready import LICENSE
from test_search_bundle import write_artifacts
from test_text_outputs import NoDoubleTensor


class GpuLikeModel(nn.Module):
    """
    出力を, cpu に移すまで float64 に変換できない tensor にするモデル.
    Apple の GPU (mps) が無い計算機でも, GPU で止まる書き方を見つけるため
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.inner(*args, **kwargs)
        if isinstance(out, dict):
            return {
                name: value.as_subclass(NoDoubleTensor)
                for name, value in out.items()
            }
        return out.as_subclass(NoDoubleTensor)


def make_case(
    kind: str, root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Any]:
    """
    組分け, 並べ替え, 検索の推論パッケージと, 渡すデータを作る関数

    Parameters
    ----------
    kind: str
        group, rank, search のどれか
    root: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        学習済みのモデルの出どころの差し替え

    Returns
    ----------
    case: tuple[Path, Any]
        推論パッケージのディレクトリと, predict に渡すデータ
    """
    bundle = root / "bundle"
    if kind == "group":
        make_group_bundle(bundle, write_group_run(root / "run",
                                                  customer_rows()))
        source = customer_rows()
    elif kind == "rank":
        spec = two_tower_spec(len(USERS), len(ITEMS))
        make_rank_bundle(bundle, write_run(root / "run", spec), k=3)
        source = ["u0", "u2", "103"]
    else:
        found = write_artifacts(root, monkeypatch)
        make_search_bundle(bundle, found["artifacts"], license=LICENSE)
        source = found["photos"]

    return bundle, source


def assert_same(found: pd.DataFrame, expected: pd.DataFrame) -> None:
    """
    2 つの予測の表が同じかを確かめる関数

    Parameters
    ----------
    found: pd.DataFrame
        調べる予測
    expected: pd.DataFrame
        cpu での予測 (待ち時間の列は比べない)

    Returns
    ----------
    None
    """
    # 小数だけは, 計算する場所の違いの分のわずかな差を許す
    assert (expected["status"] == "ok").all()
    pd.testing.assert_frame_equal(
        found.drop(columns="latency_ms", errors="ignore"),
        expected.drop(columns="latency_ms", errors="ignore"),
        check_exact=False, rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("kind", ["group", "rank", "search"])
def test_outputs_convert_after_moving_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    組分け, 並べ替え, 検索が, モデルの出力を cpu に移してから float64 に
    変換することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        モデルの差し替え
    kind: str
        計算の種類

    Returns
    ----------
    None
    """
    bundle, source = make_case(kind, tmp_path, monkeypatch)
    expected = predict(bundle, source)
    original = Bundle.model
    monkeypatch.setattr(
        Bundle, "model", lambda self: GpuLikeModel(original(self))
    )
    assert_same(predict(bundle, source), expected)


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="Apple の GPU (mps) が無い"
)
@pytest.mark.parametrize("kind", ["group", "rank", "search"])
def test_outputs_on_mps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    組分け, 並べ替え, 検索が, Apple の GPU (mps) でも cpu と同じ結果になる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        学習済みのモデルの出どころの差し替え
    kind: str
        計算の種類

    Returns
    ----------
    None
    """
    bundle, source = make_case(kind, tmp_path, monkeypatch)
    expected = predict(bundle, source)
    assert_same(predict(bundle, source, device="mps"), expected)
