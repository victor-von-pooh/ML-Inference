"""
公開のモデルで 1 件ごとの特徴を取り出し, ファイルに保存する

音声, 画像, 文のどれでも, 1 件を 1 つの特徴にする. 曲の数が多いと時間がかかるので,
決まった件数ごとに保存する. 途中で止めても続きから始まり, 件を足したときは足した分
だけを計算する
"""
import hashlib
import json
import operator
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from ml_eda import Data

from ml_inference.layers import FEATURE_UNITS, PublicModel, passed_layers

# 保存するファイルの形のバージョン
FEATURES_FORMAT_VERSION = 1

# 途中の結果を 1 つのファイルに保存する件数
SAVE_EVERY = 64

# 前に保存した特徴を使い回せるかを比べる設定 (commit を比べるのは組み立てた後)
SAME_KEYS = (
    "format_version", "name", "revision", "files", "kind", "wanted", "seconds"
)


@dataclass
class ItemFeatures:
    # 件ごとの特徴 (件数, 特徴). 読めなかった件は NaN
    values: np.ndarray
    # 件ごとの, 読めなかった理由 (読めた件は空の文字)
    reasons: list[str]
    # 件ごとの, 場所と中身が前と同じかを見分ける印
    marks: list[str]
    # モデル, 層, 読んだ長さの記録
    settings: dict


class ItemSource:
    def __init__(self, data: Data, seconds: Optional[float] = None):
        # 読んだデータと, 音の真ん中から読む長さ (None は全て) を保存
        if data.kind not in FEATURE_UNITS:
            raise ValueError(
                "特徴を取り出せるのは画像、音声、文のデータだけです。表の文の列を"
                "使うときは、読み込みの設定で文の列を選んでください。"
            )
        if seconds is not None and data.kind != "audio":
            raise ValueError("読む長さ (seconds) を選べるのは音声だけです。")
        if data.kind != "text" and "path" not in data.roles:
            raise ValueError("ファイルの場所の列が無いデータからは、特徴を取り出せません。")
        self.data, self.seconds = data, seconds

    def place(self, index: int) -> str:
        """
        1 件の, ファイルの場所を返す関数

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        place: str
            場所 (読み込んだフォルダから)
        """
        place = str(self.data.frame[self.data.roles["path"]].iloc[index])

        return place

    def mark(self, index: int) -> str:
        """
        場所と中身が前と同じかを見分ける印を返す関数

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        mark: str
            印 (ファイルは場所, 大きさ, 更新の時刻から, 文は中身から作る)
        """
        if self.data.kind == "text":
            try:
                parts = [str(self.data.load_item(index))]
            except Exception:
                # 読めない理由は, 中身を読むときに 1 件ずつ残る
                parts = ["unread", str(index)]
        else:
            place = self.place(index)
            root = self.data.source.get("root") or self.data.source.get("path")
            parts = [place, *file_stamp(Path(root or "") / place)]
        mark = digest_of(parts)

        return mark

    def load(self, index: int) -> Any:
        """
        1 件の中身を読む関数

        曲の始まりには無音や前奏が多いので, 長さを選んだ音は先頭でなく真ん中を読む

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        item: Any
            中身

        Raises
        ----------
        ValueError
            読めない場合
        """
        part = self.middle_part(index)
        if part is not None:
            item = self.data.file_loader(part)
            return item
        item = self.data.load_item(index)
        if self.seconds is not None:
            # 長さが分からないファイルと, 録音の区間の切り出し
            count = round(self.seconds * item["sample_rate"])
            first = max((len(item["samples"]) - count) // 2, 0)
            item = {**item, "samples": item["samples"][first:first + count]}

        return item

    def middle_part(self, index: int) -> Optional[str]:
        """
        音の真ん中だけを読む場所を返す関数

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        part: Optional[str]
            区間を指す場所 (全体を読むときは None)
        """
        if self.seconds is None:
            return None
        place, found = self.place(index), self.data.frame.get("duration")
        if ("#t=" in place or self.data.file_loader is None or found is None
                or pd.isna(found.iloc[index])):
            return None
        length = float(found.iloc[index])
        if length <= self.seconds:
            return None

        # どの件も標本の数がそろうように, 始まりは 1 秒の単位
        start = round((length - self.seconds) / 2)
        part = f"{place}#t={start},{start + self.seconds:.6f}"

        return part


def digest_of(parts: Sequence[str]) -> str:
    """
    文字の並びから, 見分けるための短い印を作る関数

    Parameters
    ----------
    parts: Sequence[str]
        文字の並び

    Returns
    ----------
    digest: str
        印
    """
    told = "\n".join(parts).encode("utf-8", "surrogatepass")
    digest = hashlib.sha256(told).hexdigest()[:32]

    return digest


def file_stamp(path: Path) -> list[str]:
    """
    ファイルの大きさと更新の時刻を返す関数

    Parameters
    ----------
    path: Path
        ファイルの場所

    Returns
    ----------
    stamp: list[str]
        大きさと時刻 (無いファイルは空)
    """
    # parquet の中の画像や録音の区間は, 「#」の前がファイルの場所
    for place in (path, path.with_name(path.name.split("#")[0] or "-")):
        try:
            found = place.stat()
        except (OSError, ValueError):
            continue
        stamp = [str(found.st_size), str(found.st_mtime_ns)]
        return stamp

    return []


def model_files(name: str) -> Optional[str]:
    """
    手元のフォルダに置いたモデルの, ファイルが前と同じかを見分ける印を返す関数

    Parameters
    ----------
    name: str
        モデルの名前かフォルダの場所

    Returns
    ----------
    mark: Optional[str]
        印 (配布元の名前なら None)
    """
    folder = Path(name).expanduser()
    if not folder.is_dir():
        return None
    parts = [
        ":".join([file.name, *file_stamp(file)])
        for file in sorted(folder.iterdir()) if file.is_file()
    ]
    mark = digest_of(parts)

    return mark


def features_file(path: Union[str, Path]) -> Path:
    """
    特徴を保存するファイルの場所を返す関数

    Parameters
    ----------
    path: Union[str, Path]
        渡された場所

    Returns
    ----------
    file: Path
        名前の終わりが .npz の場所
    """
    file = Path(path)
    if file.suffix != ".npz":
        # 名前の中の点を残すため, 置き換えずに足す
        file = file.with_name(f"{file.name}.npz")

    return file


def write_features(path: Path, features: ItemFeatures) -> None:
    """
    特徴を 1 つのファイルに書く関数

    書いている途中のファイルを残さないように, 隣に書いてから名前を替える

    Parameters
    ----------
    path: Path
        書くファイル (.npz)
    features: ItemFeatures
        特徴

    Returns
    ----------
    None
    """
    path.parent.mkdir(exist_ok=True)
    writing = path.with_name(f".{path.name}.writing")
    with writing.open("wb") as file:
        np.savez(
            file, values=features.values,
            reasons=np.array(features.reasons, dtype=str),
            marks=np.array(features.marks, dtype=str),
            settings=np.array(json.dumps(features.settings,
                                         ensure_ascii=False))
        )
    os.replace(writing, path)


def read_features(path: Union[str, Path]) -> ItemFeatures:
    """
    extract_features が保存した特徴を読む関数

    Parameters
    ----------
    path: Union[str, Path]
        extract_features に渡した場所

    Returns
    ----------
    features: ItemFeatures
        特徴

    Raises
    ----------
    ValueError
        ファイルが無い場合と, 特徴のファイルでない場合
    """
    path = features_file(path)
    try:
        with np.load(path, allow_pickle=False) as found:
            features = ItemFeatures(
                found["values"], found["reasons"].tolist(),
                found["marks"].tolist(), json.loads(str(found["settings"]))
            )
    except FileNotFoundError as error:
        raise ValueError(f"特徴のファイル {path.name} がありません。") from error
    except Exception as error:
        raise ValueError(
            f"{path.name} を特徴のファイルとして読めません。壊れているか、別の形式"
            "のファイルです。"
        ) from error

    return features


def kept_features(path: Path, settings: dict) -> tuple[dict, Optional[dict]]:
    """
    前に保存した特徴のうち, 同じ設定で取り出したものを返す関数

    Parameters
    ----------
    path: Path
        保存するファイル (途中の結果は隣の .parts のフォルダ)
    settings: dict
        今の設定

    Returns
    ----------
    kept: tuple[dict, Optional[dict]]
        件の印から特徴と, 前の設定 (使い回せるものが無ければ None)
    """
    values: dict[str, np.ndarray] = {}
    earlier: Optional[dict] = None

    # 途中の結果は, 保存し終えたファイルより新しい
    for file in [*part_files(path), path]:
        try:
            found = read_features(file)
        except ValueError:
            # 無いファイルと壊れたファイルの分は取り出し直し
            continue
        if any(found.settings.get(key) != settings[key] for key in SAME_KEYS):
            continue
        if earlier is not None and found.settings != earlier:
            continue
        earlier = found.settings
        values.update({
            mark: row for mark, row, reason
            in zip(found.marks, found.values, found.reasons) if not reason
        })

    return values, earlier


def part_files(path: Path) -> list[Path]:
    """
    途中の結果のファイルを返す関数

    Parameters
    ----------
    path: Path
        保存するファイル

    Returns
    ----------
    files: list[Path]
        ファイル (番号の順)
    """
    files = sorted(path.with_suffix(".parts").glob("[0-9]*.npz"))

    return files


def drop_parts(path: Path) -> None:
    """
    途中の結果を消す関数

    Parameters
    ----------
    path: Path
        保存するファイル

    Returns
    ----------
    None
    """
    for file in part_files(path):
        file.unlink()
    folder = path.with_suffix(".parts")
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()


def chosen_layer(
    wanted: Optional[int], numbers: Sequence[int], kind: str
) -> int:
    """
    特徴を取り出す層の番号を決める関数

    Parameters
    ----------
    wanted: Optional[int]
        選んだ番号 (None は種類ごとの決まり)
    numbers: Sequence[int]
        選べる番号
    kind: str
        データの種類

    Returns
    ----------
    layer: int
        番号

    Raises
    ----------
    ValueError
        選べない番号の場合
    """
    if wanted is None:
        # 音のモデルの最後の層は, 学習のときの問題 (隠した音を当てるなど) に寄りや
        # すいので, 真ん中の層
        layer = numbers[len(numbers) // 2] if kind == "audio" else numbers[-1]
        return layer
    if wanted not in numbers:
        raise ValueError(
            f"層の番号 {wanted} はこのモデルにありません。{numbers[0]} から "
            f"{numbers[-1]} の間で選んでください。"
        )

    return wanted


def asked_settings(
    model: dict, data: Data, seconds: Optional[float]
) -> dict:
    """
    頼まれた取り出し方を, 保存する設定の形にする関数

    Parameters
    ----------
    model: dict
        公開のモデル (name, revision, layer)
    data: Data
        読んだデータ
    seconds: Optional[float]
        音の真ん中から読む秒

    Returns
    ----------
    settings: dict
        SAME_KEYS の設定

    Raises
    ----------
    ValueError
        モデルの名前が無い場合と, 数で書く設定が数でない場合
    """
    name = model.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("公開のモデルの名前 (name) を書いてください。")
    layer = model.get("layer")
    try:
        layer = None if layer is None else operator.index(layer)
    except TypeError as error:
        raise ValueError("層の番号 (layer) は整数で書いてください。") from error
    if seconds is not None:
        if isinstance(seconds, str) or not 0 < seconds < float("inf"):
            raise ValueError("読む長さ (seconds) は 0 より大きい数にしてください。")
        seconds = float(seconds)
    settings = {
        "format_version": FEATURES_FORMAT_VERSION, "name": name,
        "revision": str(model.get("revision") or "main"),
        "files": model_files(name), "kind": data.kind, "wanted": layer,
        "seconds": seconds,
    }

    return settings


def asked_places(places: Optional[Sequence[int]], count: int) -> list[int]:
    """
    取り出す件の位置を確かめる関数

    Parameters
    ----------
    places: Optional[Sequence[int]]
        位置 (None は全ての件)
    count: int
        データの件数

    Returns
    ----------
    checked: list[int]
        位置

    Raises
    ----------
    ValueError
        件が無い場合と, データに無い位置の場合
    """
    found = np.asarray(range(count) if places is None else places)
    if not found.size:
        raise ValueError("特徴を取り出す件がありません。")
    if (not np.issubdtype(found.dtype, np.integer)
            or found.min() < 0 or found.max() >= count):
        raise ValueError(
            f"件の位置 (places) は 0 から {count - 1} の整数で書いてください。"
        )
    checked = found.tolist()

    return checked


def extract_features(
    model: dict, data: Data, path: Union[str, Path],
    seconds: Optional[float] = None, places: Optional[Sequence[int]] = None,
    batch_size: int = 8, device: str = "cpu",
    progress: Optional[Callable[[int, int], None]] = None
) -> ItemFeatures:
    """
    公開のモデルで 1 件ごとの特徴を取り出し, 保存する関数

    前に同じ設定で取り出した件は計算し直さない. 同じ件かは, 読み込んだフォルダからの
    場所, 大きさ, 更新の時刻で見分けるので, 別のフォルダのデータは別のファイルに保存
    する. ファイルに残るのは places の件だけなので, 一部の件で試すときも別のファイルに
    する

    Parameters
    ----------
    model: dict
        公開のモデル (name, revision, layer. layer を省くと, 音は真ん中の層, 画像
        と文は最後の層)
    data: Data
        ML-EDA で読んだデータ (画像, 音声, 文)
    path: Union[str, Path]
        保存するファイル (名前の終わりに .npz が無ければ足す)
    seconds: Optional[float] = None
        音の真ん中から読む秒 (None は全て)
    places: Optional[Sequence[int]] = None
        取り出す件の位置 (None は全ての件)
    batch_size: int = 8
        1 回に渡す件数の上限
    device: str = "cpu"
        使うデバイス
    progress: Optional[Callable[[int, int], None]] = None
        終わった件数と全ての件数を受け取る関数

    Returns
    ----------
    features: ItemFeatures
        places の順の特徴と読めなかった理由

    Raises
    ----------
    ValueError
        設定が正しくない場合と, 1 件も取り出せない場合
    LayerError
        途中の層を選べないモデルの場合
    """
    settings = asked_settings(model, data, seconds)
    source = ItemSource(data, settings["seconds"])
    places = asked_places(places, len(data.frame))
    path = features_file(path)
    try:
        # 長い計算の後で保存できないと分かるのを避ける
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ValueError(
            f"{path.name} を保存するフォルダを作れません。別の場所にしてください。"
        ) from error

    # 前に取り出した件を除いた, 残りの件. 同じファイルの行は 1 度だけ計算
    marks = [source.mark(place) for place in places]
    kept, earlier = kept_features(path, settings)
    waiting = waiting_items(marks, places, kept)
    reasons: dict[str, str] = {}
    if waiting:
        public = PublicModel(settings["name"], data.kind,
                             settings["revision"])
        module = public.build().to(device)
        layer = chosen_layer(
            settings["wanted"], public.layer_numbers(module), public.kind
        )
        settings |= {"commit": public.commit, "rate": public.rate,
                     "layer": layer}
        if earlier != settings:
            # 配布元のモデルが新しくなったときは, 全ての件の取り出し直し
            kept = {}
            waiting = waiting_items(marks, places, kept)
            drop_parts(path)
        reasons = fill_features(
            path, public, module, source, settings, waiting, kept,
            len(set(marks)), batch_size, device, progress
        )
    else:
        settings = earlier or settings
        if progress is not None:
            progress(len(set(marks)), len(set(marks)))

    # 渡された順に並べて 1 つのファイルに保存
    if not kept or not set(marks) & set(kept):
        told = Counter(reasons.values()).most_common(1)[0][0].rstrip("。")
        raise ValueError(
            f"特徴を取り出せた件がありません。一番多い理由は「{told}」です。"
        )
    empty = np.full(len(next(iter(kept.values()))), np.nan, np.float32)
    features = ItemFeatures(
        np.stack([kept.get(mark, empty) for mark in marks]),
        [reasons.get(mark, "") for mark in marks], marks, settings
    )
    write_features(path, features)
    drop_parts(path)

    return features


def waiting_items(
    marks: Sequence[str], places: Sequence[int], kept: dict
) -> dict[str, int]:
    """
    まだ取り出していない件を返す関数

    Parameters
    ----------
    marks: Sequence[str]
        件ごとの印
    places: Sequence[int]
        件の位置
    kept: dict
        取り出し済みの, 印から特徴

    Returns
    ----------
    waiting: dict[str, int]
        印から件の位置 (同じ印の件は始めの 1 つ)
    """
    waiting: dict[str, int] = {}
    for mark, place in zip(marks, places):
        if mark not in kept:
            waiting.setdefault(mark, place)

    return waiting


def fill_features(
    path: Path, public: PublicModel, module: Any, source: ItemSource,
    settings: dict, waiting: dict[str, int], kept: dict, count: int,
    batch_size: int, device: str,
    progress: Optional[Callable[[int, int], None]]
) -> dict[str, str]:
    """
    残りの件を決まった件数ごとに計算し, 途中の結果を保存する関数

    Parameters
    ----------
    path: Path
        保存するファイル
    public: PublicModel
        公開のモデル
    module: Any
        組み立てた部品
    source: ItemSource
        中身を読む部品
    settings: dict
        設定 (途中の結果にも書く)
    waiting: dict[str, int]
        残りの件の, 印から位置
    kept: dict
        取り出し済みの, 印から特徴 (ここに足す)
    count: int
        全ての件数
    batch_size: int
        1 回に渡す件数の上限
    device: str
        使うデバイス
    progress: Optional[Callable[[int, int], None]]
        終わった件数と全ての件数を受け取る関数

    Returns
    ----------
    reasons: dict[str, str]
        読めなかった件の, 印から理由
    """
    reasons: dict[str, str] = {}
    marks = list(waiting)
    number = len(part_files(path))
    for first in range(0, len(marks), SAVE_EVERY):
        group = marks[first:first + SAVE_EVERY]
        done = count - len(marks) + first
        found = passed_layers(
            public, [module], source.load, [waiting[mark] for mark in group],
            settings["layer"], batch_size, device,
            None if progress is None
            else lambda part, _, done=done: progress(done + part, count)
        )
        reasons.update({
            mark: reason for mark, reason in zip(group, found.reasons)
            if reason
        })
        fine = [row for row, reason in enumerate(found.reasons) if not reason]
        if not fine:
            continue
        values = next(iter(found.trained.values()))[fine]
        kept.update({group[row]: value for row, value in zip(fine, values)})
        write_features(
            path.with_suffix(".parts") / f"{number:06d}.npz", ItemFeatures(
                values, [""] * len(fine), [group[row] for row in fine],
                settings
            )
        )
        number += 1

    return reasons
