"""
前処理の手順で落ちた行の理由の文
"""
from ml_eda import STEPS

# 行を落とす手順ごとの理由 (利用者に分かる言い方. 予測の表の理由に出る)
DROP_REASONS = {
    "drop_missing": "欠損のある行なので、前処理で除きます (学習でも使わない行)",
    "filter_rows": "前処理の条件に合わない行なので除きます (学習でも使わない行)",
}


def dropped_reason(op: str) -> str:
    """
    前処理の手順で落ちた行の理由の文を返す関数

    手順の名前 (レシピの op) は利用者に通じないので, 手順の働きで言う

    Parameters
    ----------
    op: str
        行を落とした手順の名前

    Returns
    ----------
    reason: str
        理由の文 (知らない手順は ML-EDA の手順の説明から作る)
    """
    # 決めた文, 無ければ登録簿の説明, それも無ければ働きを言わない文
    if op in DROP_REASONS:
        return DROP_REASONS[op]
    step = STEPS.get(op)
    if step is not None and step.description:
        reason = (f"前処理 ({step.description}) で除く行です "
                  "(学習でも使わない行)")
        return reason
    reason = "前処理で除く行です (学習でも使わない行)"

    return reason
