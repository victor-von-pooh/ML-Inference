import re
from pathlib import Path

from ml_eda import STEP_NAMES

# このライブラリのコードの場所
SOURCE = Path(__file__).parents[1] / "src" / "ml_inference"


def test_no_step_name_copied_into_messages() -> None:
    """
    文に前処理の手順の名前を「」で書き写していないかを確かめる関数

    名前は ML-EDA の STEP_NAMES から読む. 書き写すと, ML-EDA の表を直した
    ときに, この文だけが古い名前のまま残るため

    Returns
    ----------
    None
    """
    copied = []
    for path in sorted(SOURCE.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in STEP_NAMES.values():
            if re.search(f"「{re.escape(name)}」", text):
                copied.append(f"{path.name}: {name}")

    assert copied == []
