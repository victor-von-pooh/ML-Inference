"""
推論に渡した HDF5 を, 同じ中身の .npz に広げた場所に替える部品

広げるのは ML-EDA. 広げた後は, .npz を渡したときと同じ所で読む
"""
from importlib.util import find_spec
from pathlib import Path

# HDF5 を, 同じ中身の .npz に広げて読める ML-EDA か
READS_HDF5 = find_spec("ml_eda.hdf5files") is not None


def opened_place(path: Path) -> Path:
    """
    HDF5 なら, 同じ中身の .npz に広げた場所を返す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ

    Returns
    ----------
    place: Path
        広げた .npz か, .npz を並べたフォルダ (HDF5 でないか, HDF5 を広げない ML-EDA
        なら, 渡した場所)

    Raises
    ----------
    ValueError
        HDF5 を読めない場合
    """
    if not READS_HDF5:
        return path

    # 広げない ML-EDA でも, このモジュールを読み込めるように, ここで読む
    from ml_eda import open_hdf5
    place, _ = open_hdf5(path)

    return place
