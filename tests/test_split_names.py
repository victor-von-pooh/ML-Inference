from pathlib import Path
import re
import subprocess
import sys
import types
from unittest import mock

import pytest
from ml_eda import KIND_NAMES

import ml_inference
from ml_inference import anomaly, decision, demand, price, uplift
from ml_inference.bundle import FORMS
from ml_inference.names import (
    BUNDLE_KIND_NAMES, FORM_NAMES, NAME_ONLY_FORMS, SCORE_NAMES, SPLIT_NAMES
)

# 推論パッケージの種類のうち, タスクの名前 (ML-Quest の TASK_NAMES) で出す
# もの
TASK_KINDS = ("anomaly", "uplift", "price", "demand", "group", "rank")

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
    assert ml_inference.BUNDLE_KIND_NAMES is BUNDLE_KIND_NAMES
    assert "BUNDLE_KIND_NAMES" in ml_inference.__all__


def test_every_form_has_a_name() -> None:
    """
    推論パッケージの出力の形の全てに名前があることを確かめる関数

    Returns
    ----------
    None
    """
    assert list(FORM_NAMES) == list(FORMS) + list(NAME_ONLY_FORMS)
    assert not set(FORMS) & set(NAME_ONLY_FORMS)
    assert all(FORM_NAMES.values())


@pytest.mark.parametrize("hide_torch", [False, True])
def test_names_without_torch(hide_torch: bool) -> None:
    """
    パッケージと名前の表を読むだけでは PyTorch と ML-EDA を読み込まず,
    PyTorch が無い環境でも読めることを確かめる関数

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
        "bool(SCORE_NAMES and SPLIT_NAMES), 'ml_eda' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    # 推論パッケージの種類の名前を使うまでは, ML-EDA (pandas など) も読まない
    assert result.stdout.split() == ["False", "True", "False"]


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


def test_patch_functions_named_like_modules(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    関数と同じ名前のサブモジュールを読んだ後も, パッケージの上で関数を
    差し替えられることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替えの道具

    Returns
    ----------
    None
    """
    import ml_inference.predict

    def fake(*args: object) -> None:
        """
        差し替える関数

        Parameters
        ----------
        args: object
            受け取る引数

        Returns
        ----------
        None
        """
        return None

    original = ml_inference.predict
    with mock.patch("ml_inference.predict", fake):
        assert ml_inference.predict is fake
    assert ml_inference.predict is original

    monkeypatch.setattr(ml_inference, "explain", fake)
    assert ml_inference.explain is fake


def test_submodule_as_attribute() -> None:
    """
    公開の名前に無いサブモジュールを, パッケージの属性として読めることを
    確かめる関数

    Returns
    ----------
    None
    """
    code = (
        "import ml_inference; "
        "print(ml_inference.ranking.__name__, "
        "hasattr(ml_inference, 'no_such_name'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["ml_inference.ranking", "False"]


def test_bundle_kind_names() -> None:
    """
    推論パッケージの種類 (Bundle.kind が返す値) の全てに, データの種類,
    タスク, 推論パッケージの種類のどれかの名前があり, 推論パッケージの種類の
    名前の表がデータの種類と重ならないことを確かめる関数

    Returns
    ----------
    None
    """
    # Bundle.kind が書く値 (kind = "..." の文字) と, データの種類から写す値
    source = Path(ml_inference.bundle.__file__).read_text(encoding="utf-8")
    kinds = set(re.findall(r'kind = "(\w+)"', source))
    assert {"items", "noise", "ready", "search"} <= kinds
    named = set(KIND_NAMES) | set(TASK_KINDS) | set(BUNDLE_KIND_NAMES)
    assert kinds <= named, kinds - named

    assert set(BUNDLE_KIND_NAMES) == {"items", "noise", "points", "ready",
                                      "search", "takes"}
    assert not set(BUNDLE_KIND_NAMES) & set(KIND_NAMES)
    assert all(BUNDLE_KIND_NAMES.values())
