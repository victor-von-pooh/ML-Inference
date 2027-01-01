"""
公開のモデル (Hugging Face) の設定を推論パッケージに写す部分

層の数や前処理の決まりは, 組み立てるたびに配布元の設定のファイルから読む. その
設定も隣に写し, 配布元に届かない PC でも使えるようにする
"""
import shutil
from pathlib import Path
from typing import Optional

from ml_modelcontrol import save_hub_settings

# 写した設定の置き場所 (推論パッケージでも学習した実験でも同じ)
HUB_SETTINGS = "hub_settings"


def copy_hub_settings(
    spec: dict, weights: Optional[Path], writing: Path
) -> list[str]:
    """
    モデルが使う公開のモデルの設定を, 推論パッケージに写す関数

    学習のときと同じ設定にするため, 実験が残した設定を先に写す. 無ければこの PC
    の保存場所から写す (ネットワークは使わない)

    Parameters
    ----------
    spec: dict
        モデルの定義
    weights: Optional[Path]
        学習した重みのファイル (要らない式なら None)
    writing: Path
        作っている推論パッケージのディレクトリ

    Returns
    ----------
    notes: list[str]
        写せなかったモデルがあるときの注意の文
    """
    kept = None if weights is None else weights.parent / HUB_SETTINGS
    if kept is not None and kept.is_dir():
        shutil.copytree(kept, writing / HUB_SETTINGS)
        return []
    try:
        missing = save_hub_settings(spec, writing)
    except ImportError:
        # ライブラリが無くても組み立てられたので, 写すものは無い
        return []
    notes = [
        f"公開のモデル「{'」「'.join(missing)}」の設定がこの PC に無く、推論"
        "パッケージに写せませんでした。使うときに配布元から読むので、ネットワーク"
        "につながる PC で使ってください。"
    ] if missing else []

    return notes


def has_hub_settings(path: Path) -> bool:
    """
    推論パッケージが, 公開のモデルの設定を持つかを返す関数

    Parameters
    ----------
    path: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    held: bool
        写した設定があれば True
    """
    held = (path / HUB_SETTINGS).is_dir()

    return held
