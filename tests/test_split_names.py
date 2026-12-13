from ml_inference import anomaly, decision, demand, price, uplift
from ml_inference.names import SPLIT_NAMES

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
