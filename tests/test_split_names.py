import ml_inference
from ml_inference import anomaly, decision, demand, price, uplift
from ml_inference.bundle import FORMS
from ml_inference.names import FORM_NAMES, SPLIT_NAMES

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
    分割と出力の形の名前の表を, 公開の名前として読めることを確かめる関数

    Returns
    ----------
    None
    """
    assert ml_inference.SPLIT_NAMES is SPLIT_NAMES
    assert ml_inference.FORM_NAMES is FORM_NAMES
    assert "SPLIT_NAMES" in ml_inference.__all__
    assert "FORM_NAMES" in ml_inference.__all__


def test_every_form_has_a_name() -> None:
    """
    推論パッケージの出力の形の全てに名前があることを確かめる関数

    Returns
    ----------
    None
    """
    assert list(FORM_NAMES) == list(FORMS)
    assert all(FORM_NAMES.values())
