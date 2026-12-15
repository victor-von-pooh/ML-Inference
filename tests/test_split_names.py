import subprocess
import sys
import types

import pytest

import ml_inference
from ml_inference import anomaly, decision, demand, price, uplift
from ml_inference.bundle import FORMS
from ml_inference.names import FORM_NAMES, SCORE_NAMES, SPLIT_NAMES

# 分割の名前を文に使うモジュール
MODULES = (anomaly, decision, demand, price, uplift)


def test_split_names_in_one_place() -> None:
    """
    分割の名前を各モジュールが写して持たず, 1 つの表から読むことを確かめる関数

    Returns
    ----------
    None
    """
    for module in MODULES:
        assert module.SPLIT_NAMES is SPLIT_NAMES
    assert anomaly.SCORE_NAMES is SCORE_NAMES
    # 文献で普通に使う言い方 (reconstruction error は「再構成誤差」)
    assert SCORE_NAMES["autoencoder"] == "オートエンコーダーの再構成誤差"


def test_split_names_cover_evaluations() -> None:
    """
    評価を読む分割が全て名前の表にあることを確かめる関数

    Returns
    ----------
    None
    """
    for module in (anomaly, demand, price, uplift):
        assert set(module.EVALUATION_SPLITS) <= set(SPLIT_NAMES)


def test_names_are_public() -> None:
    """
    分割, 異常の度合いの決め方, 出力の形の名前の表を, 公開の名前として
    読めることを確かめる関数

    Returns
    ----------
    None
    """
    assert ml_inference.SPLIT_NAMES is SPLIT_NAMES
    assert ml_inference.FORM_NAMES is FORM_NAMES
    assert "SPLIT_NAMES" in ml_inference.__all__
    assert "FORM_NAMES" in ml_inference.__all__
    assert ml_inference.SCORE_NAMES is SCORE_NAMES
    assert "SCORE_NAMES" in ml_inference.__all__


def test_every_form_has_a_name() -> None:
    """
    推論パッケージの出力の形の全てに名前があることを確かめる関数

    Returns
    ----------
    None
    """
    assert list(FORM_NAMES) == list(FORMS)
    assert all(FORM_NAMES.values())


@pytest.mark.parametrize("hide_torch", [False, True])
def test_names_without_torch(hide_torch: bool) -> None:
    """
    パッケージと名前の表を読むだけでは PyTorch を読み込まず, PyTorch が
    無い環境でも読めることを確かめる関数

    Parameters
    ----------
    hide_torch: bool
        真なら, torch を読めない環境にしてから読む

    Returns
    ----------
    None
    """
    # 名前の表だけを使う画面 (ML-Dashboard) の読み方を新しいプロセスで試す.
    # sys.modules に None を置くと, その名前の import は ImportError になる
    hide = "sys.modules['torch'] = None; " if hide_torch else ""
    code = (
        f"import sys; {hide}"
        "import ml_inference; "
        "from ml_inference.names import SCORE_NAMES, SPLIT_NAMES; "
        "print(sys.modules.get('torch') is not None, "
        "bool(SCORE_NAMES and SPLIT_NAMES))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["False", "True"]


def test_functions_named_like_modules() -> None:
    """
    関数と同じ名前のサブモジュールを読んだ後も, パッケージの名前で関数を
    返すことを確かめる関数

    Returns
    ----------
    None
    """
    import ml_inference.predict

    for name in ("conclude", "explain", "forecast", "predict", "remeasure"):
        value = getattr(ml_inference, name)
        assert not isinstance(value, types.ModuleType), name
        assert callable(value), name
