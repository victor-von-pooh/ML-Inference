"""
録音を区間に分けて計算した答えの音を, 録音ごとに 1 本の WAV につなぐ

区間に分けて学習したモデルは渡した録音も区間に分けて計算するので, 答えも区間ごとの
WAV になる. 渡した長さのまま聞けるように 1 本につなぐ

- つなぐ所は区間の始まりの秒から決める (番号と秒数の積にはならない)
- 新しい録音は隣の区間と重ねて分ける (lap_options). 端は値が崩れるので, 重なりの
  真ん中で切り替え, そこで 2 つの答えを混ぜる
- つないだ音の長さは渡した録音の秒数を, 答えの周波数で数えたサンプルの数にする
"""
import math
import wave
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np
import pandas as pd

from ml_inference.audio import WAV_WIDTH
from ml_inference.formula_sounds import GAIN
from ml_inference.runs import RUN_COLUMN, START_COLUMN, WHOLE_COLUMN

if TYPE_CHECKING:
    from ml_inference.bundle import Bundle

# 推論の表の attrs に置く, 録音を分けた記録
SPLIT_RECORD = "sound_split"

# 隣の区間と重ねる, 読み込みの設定の名前と, 分ける長さに対する割合. 畳み込みのモデル
# では 2 秒の区間を 0.1 秒重ねると境目の誤差が消えたので, 余裕を見て計算の量が 3 割
# 増えるだけの長さにする
OVERLAP_OPTION, LAP_SHARE = "split_overlap", 0.25

# 隣の値で埋める隙間の幅 (サンプルの数. 四捨五入で隙間ができることがある)
SPARE = 2

# 次の区間へ切り替えるときに, 2 つの答えを混ぜる長さ (秒)
FADE_SECONDS = 0.02


class Piece(NamedTuple):
    # 答えの番号と, つないだ音の中で受け持つ所 (last は含まない). fade は 1 つ前の
    # 区間の答えと混ぜる長さ
    index: int
    first: int
    last: int
    fade: int = 0


def sample_count(seconds: float, rate: int) -> int:
    """
    秒を, いちばん近いサンプルの数にする関数

    Parameters
    ----------
    seconds: float
        秒
    rate: int
        サンプリング周波数

    Returns
    ----------
    count: int
        サンプルの数 (ちょうど真ん中なら大きいほう)
    """
    count = math.floor(seconds * rate + 0.5)

    return count


def sound_pieces(
    starts: Sequence[int], lengths: Sequence[int], total: int,
    fade: int = 0
) -> list[Piece]:
    """
    区間ごとに, つないだ音のどこを受け持つかを決める関数

    Parameters
    ----------
    starts: Sequence[int]
        答えのある区間の始まりの番号 (小さい順)
    lengths: Sequence[int]
        区間ごとの答えの長さ
    total: int
        つないだ音の長さ
    fade: int = 0
        隣の区間の答えと混ぜる, いちばん長い長さ (重なりの半分までにする)

    Returns
    ----------
    pieces: list[Piece]
        受け持つ所 (混ぜる所は 2 つの区間が受け持つ)
    """
    ends = [start + length for start, length in zip(starts, lengths)]

    # 隣との境目. 重なる所と, 四捨五入でできた隙間は真ん中で分ける
    left, right = list(starts), list(ends)
    laps = [end - start for end, start in zip(ends, starts[1:])]
    for index, lap in enumerate(laps):
        if lap >= -SPARE:
            middle = (ends[index] + starts[index + 1]) // 2
            right[index] = left[index + 1] = middle
    if ends and total - ends[-1] <= SPARE:
        right[-1] = total

    # 混ぜる長さは両隣の受け持つ所より長くしない (3 つの区間を同時に混ぜない)
    widths = [last - first for first, last in zip(left, right)]
    fades = [0, *(max(min(fade, lap // 2, *widths[index:index + 2]), 0)
                  for index, lap in enumerate(laps))]
    pieces = [
        Piece(index, max(first - before // 2, 0),
              min(last + after - after // 2, total), before)
        for index, (first, last, before, after) in enumerate(zip(
            left, right, fades, [*fades[1:], 0]
        ))
    ]

    return pieces


def write_sound(rows: pd.DataFrame, files: Sequence, place: Path) -> None:
    """
    1 本の録音の区間ごとの答えを, 1 つの WAV に書く関数

    1 つの区間ずつ写すので, 録音の全体をメモリに置かない

    Parameters
    ----------
    rows: pd.DataFrame
        1 本の録音の, 区間ごとの推論の表 (番号の順)
    files: Sequence
        区間ごとの答えの WAV (答えが無ければ None. 1 つ以上はある)
    place: Path
        書くファイル (答えの無い区間は無音にする)

    Returns
    ----------
    None
    """
    held = [index for index, file in enumerate(files) if file is not None]
    heads = [sound_head(files[index]) for index in held]
    channels, rate = heads[0][1:]
    total = sample_count(float(rows[WHOLE_COLUMN].iloc[0]), rate)
    starts = [sample_count(float(rows[START_COLUMN].iloc[index]), rate)
              for index in held]
    pieces = sound_pieces(starts, [head[0] for head in heads], total,
                          sample_count(FADE_SECONDS, rate))

    # 音が割れないように区間ごとに小さくした音は, 録音の中で同じ倍率にそろえる
    gains = np.ones(len(held)) if GAIN not in rows.columns else (
        pd.to_numeric(rows[GAIN].iloc[held]).to_numpy(np.float64)
    )
    scales = gains.min() / gains

    with wave.open(str(place), "wb") as target:
        target.setnchannels(channels)
        target.setsampwidth(WAV_WIDTH)
        target.setframerate(rate)
        done, kept = 0, np.zeros((0, channels))
        for piece, after in zip(pieces, [*pieces[1:], None]):
            write_silence(target, piece.first - done, channels)
            values = read_samples(files[held[piece.index]], channels)
            near = np.arange(piece.first, piece.last) - starts[piece.index]
            values = values[near.clip(0, len(values) - 1)] * (
                scales[piece.index]
            )

            # 初めは 1 つ前の答えと混ぜ, 終わりは次の答えと混ぜるまで書かない
            share = (np.arange(piece.fade)[:, None] + 0.5) / max(piece.fade, 1)
            values[:piece.fade] = (
                kept * (1 - share) + values[:piece.fade] * share
            )
            size = len(values) - (0 if after is None else after.fade)
            target.writeframes(np.round(values[:size]).astype("<i2").tobytes())
            done, kept = piece.first + size, values[size:]
        write_silence(target, total - done, channels)


def sound_head(file: Path) -> tuple[int, int, int]:
    """
    答えの WAV の, 長さ, チャンネルの数, 周波数を読む関数

    Parameters
    ----------
    file: Path
        WAV のファイル

    Returns
    ----------
    head: tuple[int, int, int]
        サンプルの数, チャンネルの数, サンプリング周波数
    """
    with wave.open(str(file), "rb") as source:
        head = (source.getnframes(), source.getnchannels(),
                source.getframerate())

    return head


def read_samples(file: Path, channels: int) -> np.ndarray:
    """
    答えの WAV の値を, 整数のまま読む関数

    Parameters
    ----------
    file: Path
        WAV のファイル
    channels: int
        チャンネルの数

    Returns
    ----------
    values: np.ndarray
        (サンプル, チャンネル) の 16 bit の整数
    """
    with wave.open(str(file), "rb") as source:
        raw = source.readframes(source.getnframes())
    values = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)

    return values


def write_silence(
    target: wave.Wave_write, count: int, channels: int
) -> None:
    """
    無音を書き足す関数

    Parameters
    ----------
    target: wave.Wave_write
        書いている WAV
    count: int
        サンプルの数 (0 なら何も書かない)
    channels: int
        チャンネルの数

    Returns
    ----------
    None
    """
    # 長い無音も, 1 度に作らずに少しずつ書く
    block = 1 << 20
    while count > 0:
        size = min(count, block)
        target.writeframes(bytes(size * channels * WAV_WIDTH))
        count -= size


def lap_options(bundle: "Bundle") -> dict:
    """
    録音を分けるときに隣の区間と重ねる, 読み込みの設定を返す関数

    学習の件は重ねなくてよい (端の崩れる所は学習の誤差にほとんど効かない)

    Parameters
    ----------
    bundle: Bundle
        推論パッケージ

    Returns
    ----------
    options: dict
        読み込みの設定 (録音を分けて学習していないか, 答えが音でなければ空)
    """
    source = bundle.dataset.info.get("source") if (
        bundle.dataset is not None and bundle.form == "audio"
    ) else None
    record = (source or {}).get(SPLIT_RECORD) or {}
    options = {OVERLAP_OPTION: record["seconds"] * LAP_SHARE} if (
        record
    ) else {}

    return options


def learned_recordings(
    frame: pd.DataFrame, record: dict, learned: list[str],
    sounds: Sequence[Sequence[np.ndarray]]
) -> list[str]:
    """
    学習に使った録音を, 重ねて分けた区間の全てに示す関数

    重ねると区間の始まりがずれ, 指紋は始まりの同じ区間でしか一致しないので, 1 つ
    でも一致した録音は学習に使った録音とみなす

    Parameters
    ----------
    frame: pd.DataFrame
        区間ごとの表 (録音の名前の列を持つ)
    record: dict
        録音を分けた記録
    learned: list[str]
        区間ごとの, 指紋の一致した分割の名前 (一致しなければ空)
    sounds: Sequence[Sequence[np.ndarray]]
        モデルに渡す音ごとの, 区間ごとの値

    Returns
    ----------
    splits: list[str]
        区間ごとの分割の名前 (重ねていなければ, 渡したまま)
    """
    if not record.get("overlap"):
        return learned
    names = frame[RUN_COLUMN].astype(str).tolist()
    used: dict[str, str] = {}
    for index, (name, split) in enumerate(zip(names, learned)):
        if split and any(np.ptp(values[index]) > 0 for values in sounds):
            used.setdefault(name, split)
    splits = [used.get(name, split) for name, split in zip(names, learned)]

    return splits


def fits_parts(prediction: pd.DataFrame) -> bool:
    """
    答えの音の長さが, 分けた区間の長さと同じかを返す関数

    Parameters
    ----------
    prediction: pd.DataFrame
        推論の表 (答えの秒 seconds と, 区間の秒 duration の列を持つ)

    Returns
    ----------
    same: bool
        答えのある全ての区間で同じなら True (違えばつなげない)
    """
    held = prediction["output"].notna()
    gaps = (
        pd.to_numeric(prediction.loc[held, "seconds"])
        - pd.to_numeric(prediction.loc[held, "duration"])
    ).abs()
    same = bool((gaps < 1e-3).all())

    return same


def joined_sentences(prediction: pd.DataFrame, joined: bool) -> list[str]:
    """
    録音を分けて計算したことを伝える文を返す関数

    Parameters
    ----------
    prediction: pd.DataFrame
        推論の表 (attrs に録音を分けた記録を持つ)
    joined: bool
        答えを 1 本の音につなげるか

    Returns
    ----------
    sentences: list[str]
        分けた長さと件数, つなげるか, 無音になる所の文
    """
    record = prediction.attrs[SPLIT_RECORD]
    text = (
        f"録音 {record['files']:,} 本を、学習のときと同じ {record['seconds']:g} "
        f"秒の区間に分けて計算しました (全部で {len(prediction):,} 件)。"
    )
    if not joined:
        sentences = [text + (
            "答えの音の長さが区間の長さと違うので、録音ごとに 1 本の音につなぐこと"
            "はできません。"
        )]
        return sentences
    sentences = [text + "答えは録音ごとに 1 本の音につなげて受け取れます。"]
    empty = int(prediction["output"].isna().sum())
    if empty:
        sentences.append(
            f"答えの無い {empty:,} 件の所はつないだ音では無音になります。"
        )
    if record.get("uneven"):
        sentences.append(
            f"組の音の長さが違う録音が {record['uneven']:,} 本あります。短いほうが"
            "終わった後は計算していないので、つないだ音では無音になります。"
        )

    return sentences
