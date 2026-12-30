"""
画像を塗り分けるモデルを, 画像と正解の領域のファイルの組で測る

画像と領域は, ML-EDA の書き出し (export_image_masks) と同じく, 拡張子を除いた
名前で組にする. 1 件ごとに IoU の分子 (重なりの画素数) と分母 (和の画素数) を
数えるので, 分子の和を分母の和で割ると, 学習の段階と同じ IoU になる
"""
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from ml_eda import ITEMS_FORMAT_VERSIONS, Data, load_data, transform_entry

from ml_inference.bundle import Bundle
from ml_inference.evaluation import EvaluationRows
from ml_inference.items import mask_counts, restore_size
from ml_inference.learned import (
    file_digest, item_digest, original_inputs, read_learned, stepped_image
)
from ml_inference.predict import ItemReader, infer_arrays, prepared
from ml_inference.ready import IMAGE_LOADER
from ml_inference.sentences import inner
from ml_inference.truth import is_blank
from ml_inference.written import group_key

# 画像と領域を並べて置くときの, 2 つのフォルダの名前
IMAGES, MASKS = "images", "masks"

# 読み込みの設定の名前. 領域のフォルダの場所, 領域の名前の終わりに付く文字
# (_mask など), 画像の名前からまとまり (同じ人など) への辞書
PAIR_OPTIONS = ("masks", "mask_suffix", "groups")

# まとまりを入れる列の名前
GROUP = "group"

# ML-EDA の書き出しが画像と領域を探す深さ (選んだフォルダの直下が 1)
PAIR_LEVELS = 2

# 1 度に推論する画像の数の上限 (大きな画像の領域を溜めないため)
READ_IMAGES = 16

# 領域の値を, 手順をかけずに読むための説明
PLAIN_MASK = {
    "format_version": min(ITEMS_FORMAT_VERSIONS),
    "entries": {"mask": {"kind": "mask", "dtype": "int64"}},
}

# 画像の向きを書いた EXIF の欄の番号
ORIENTATION = 0x0112

# 組のデータを読めないときの文
NO_FOLDERS = (
    "画像と領域のフォルダが分かりません。画像の images と領域の masks を並べて"
    "置いたフォルダを選ぶか、領域のフォルダの場所 (options の masks) も渡して"
    "ください。"
)
EXPORTED = (
    "学習用に書き出した後のデータセットです。書き出す前の、画像と領域の"
    "フォルダを選んでください。"
)
NO_PAIRS = (
    "拡張子を除いた名前が同じ画像と領域がありません。領域の名前の終わりに"
    "「_mask」などが付くなら、付く文字 (options の mask_suffix) を渡して"
    "ください。"
)


@dataclass
class MaskPairs:
    # 画像の名前の順の表. id (拡張子を除いた名前), path (画像の場所), mask
    # (領域の場所. 無ければ None) と, まとまりを渡されたときの group の列
    rows: EvaluationRows
    # ML-EDA で読んだ画像のデータと, 件ごとの, その中の位置
    images: Data
    places: list[int]
    # 画像と領域のフォルダ
    folders: tuple[Path, Path]
    # 件ごとの, 画像と領域のファイルの中身の指紋 (領域が無ければ None)
    contents: list[tuple[bytes, Optional[bytes]]]
    # 使わなかった画像と領域の数 (画像の無い領域と, フォルダの外を指すリンク.
    # 名前が同じものは 1 つに数える)
    unused: int
    # その場所と, 探す深さより深いフォルダにあるファイルの場所 (フォルダの名前
    # から)
    spare: list[str]

    def image_path(self, index: int) -> Path:
        """
        1 件の画像の場所を返すメソッド

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        path: Path
            画像のファイル
        """
        path = self.folders[0] / self.rows.frame["path"].iloc[index]

        return path

    def mask_path(self, index: int) -> Optional[Path]:
        """
        1 件の領域の場所を返すメソッド

        Parameters
        ----------
        index: int
            件の位置

        Returns
        ----------
        path: Optional[Path]
            領域のファイル (無ければ None)
        """
        name = self.rows.frame["mask"].iloc[index]
        path = None if name is None else self.folders[1] / name

        return path


@dataclass
class PairItem:
    # モデルに渡す画像 (予測できなければ None)
    array: Optional[np.ndarray]
    # 予測できない理由 (予測できれば空の文字)
    reason: str
    # 前処理の手順をかけた後の画素の指紋 (画像を読めなければ None)
    pixels: Optional[bytes]
    # 正解の領域の値 (高さ, 幅). 領域が無ければ None
    truth: Optional[np.ndarray]


def mask_names(bundle: Bundle) -> dict[int, str]:
    """
    IoU を測れるクラスの, 領域の値から名前への辞書を返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ

    Returns
    ----------
    names: dict[int, str]
        背景 (値 0) を除くクラス. 学習の段階の IoU も背景を除く
    """
    values = bundle.mask_values or []
    labels = bundle.output_info.get("classes") or values
    names = {int(value): str(label) for value, label in zip(values, labels)
             if int(value) != 0}

    return names


def mask_metrics(bundle: Bundle) -> tuple[str, ...]:
    """
    領域の推論パッケージを評価で測れる指標の名前を返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ

    Returns
    ----------
    names: tuple[str, ...]
        iou. 背景のほかのクラスが 1 つなら, 平均しても同じ値の miou も
    """
    names = ("iou", "miou") if len(mask_names(bundle)) == 1 else ("iou",)

    return names


def mask_value(bundle: Bundle, positive: Any) -> int:
    """
    IoU を測るクラスの, 領域の値を返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    positive: Any
        クラスの名前か領域の値. 背景のほかのクラスが 1 つなら省ける

    Returns
    ----------
    value: int
        領域の値

    Raises
    ----------
    ValueError
        クラスを選んでいないか, 選べないクラスの場合
    """
    names = mask_names(bundle)
    choices = "、".join(
        name if name == str(value) else f"{name} (領域の値 {value})"
        for value, name in names.items()
    )
    if is_blank(positive):
        if len(names) == 1:
            value = next(iter(names))
            return value
        raise ValueError(
            "クラスが 2 つ以上あるので、IoU を測るクラス (positive) を 1 つ"
            f"選んでください。選べるのは {choices} です。"
        )

    # 名前を先に見る (値の数字が別のクラスの名前になっていることがある)
    key = group_key(positive)
    found = [value for value, name in names.items() if name == key] or [
        value for value in names if str(value) == key
    ]
    if len(found) != 1:
        raise ValueError(
            f"{key} の IoU は測れません。選べるのは {choices} です。"
        )

    return found[0]


def pair_options(options: Optional[dict]) -> dict:
    """
    組の読み込みの設定を確かめ, 空の値を除いて返す関数

    Parameters
    ----------
    options: Optional[dict]
        読み込みの設定

    Returns
    ----------
    given: dict
        値のある設定

    Raises
    ----------
    ValueError
        知らない設定か, まとまりが辞書でない場合
    """
    given = {key: value for key, value in (options or {}).items()
             if value not in (None, "", [])}
    unknown = [str(key) for key in given if key not in PAIR_OPTIONS]
    if unknown:
        raise ValueError(
            f"画像と領域の組では使えない設定があります ({'、'.join(unknown)})。"
            f"使えるのは {'、'.join(PAIR_OPTIONS)} です。"
        )
    if not isinstance(given.get("groups", {}), dict):
        raise ValueError(
            "まとまり (options の groups) は、画像の名前からまとまりの名前への"
            "辞書で渡してください。"
        )

    return given


def pair_folders(source: Any, options: dict) -> tuple[Path, Path]:
    """
    画像のフォルダと領域のフォルダを決める関数

    Parameters
    ----------
    source: Any
        images と masks を並べたフォルダか, 画像のフォルダの場所
    options: dict
        pair_options の結果

    Returns
    ----------
    folders: tuple[Path, Path]
        画像のフォルダと領域のフォルダ (絶対パス)

    Raises
    ----------
    ValueError
        2 つのフォルダが決まらない場合
    """
    if not isinstance(source, (str, Path)):
        raise ValueError(NO_FOLDERS)
    path = Path(os.path.abspath(Path(source).expanduser()))
    if not path.exists():
        raise ValueError(f"{path} がありません。")
    if (path / "dataset.yaml").is_file():
        raise ValueError(EXPORTED)

    # 領域のフォルダは, 渡された場所, 中の masks, 隣の masks の順
    chosen = options.get("masks")
    inside = (path / IMAGES).is_dir() and (
        chosen is not None or (path / MASKS).is_dir()
    )
    images = path / IMAGES if inside else path
    masks = Path(os.path.abspath(Path(chosen).expanduser())) if (
        chosen is not None
    ) else images.parent / MASKS
    known = chosen is not None or images.name == IMAGES
    if not (known and images.is_dir() and masks.is_dir()):
        raise ValueError(NO_FOLDERS)

    return images, masks


def listed_images(
    folder: Path
) -> tuple[Data, dict[str, int], list[str], list[str]]:
    """
    フォルダの画像のファイルを, 学習用の書き出しと同じ範囲で並べる関数

    Parameters
    ----------
    folder: Path
        画像か領域のフォルダ

    Returns
    ----------
    listed: tuple[Data, dict[str, int], list[str], list[str]]
        ML-EDA で読んだデータ, フォルダからの場所からデータの中の位置への
        辞書, フォルダの外を指すリンクの場所, 探す深さより深い画像の場所

    Raises
    ----------
    ValueError
        画像が無い場合
    """
    data = load_data(folder, loader=IMAGE_LOADER, label_table=False,
                     digest=False)
    frame = data.frame
    outside = ~frame["error"].map(is_blank) if "error" in frame.columns else (
        pd.Series(False, index=frame.index)
    )
    inside, links, deep = {}, [], []
    for place, (path, linked) in enumerate(zip(frame["path"], outside)):
        if path.count("/") >= PAIR_LEVELS:
            deep.append(path)
        elif linked:
            links.append(path)
        else:
            inside[path] = place

    return data, inside, links, deep


def stem_of(path: str, suffix: str) -> str:
    """
    組にする名前を返す関数

    Parameters
    ----------
    path: str
        ファイルの場所
    suffix: str
        名前の終わりから除く文字

    Returns
    ----------
    stem: str
        拡張子と suffix を除いた名前 (suffix が付いていなければそのまま)
    """
    stem = Path(path).stem
    if suffix and stem.endswith(suffix) and len(stem) > len(suffix):
        stem = stem[:-len(suffix)]

    return stem


def by_stem(paths: Any, what: str, suffix: str = "") -> dict[str, str]:
    """
    組にする名前からファイルの場所への辞書を返す関数

    Parameters
    ----------
    paths: Any
        ファイルの場所の並び
    what: str
        エラーの文に出す, ファイルの呼び名
    suffix: str = ""
        名前の終わりから除く文字

    Returns
    ----------
    found: dict[str, str]
        名前から場所への辞書

    Raises
    ----------
    ValueError
        同じ名前のファイルが 2 つある場合
    """
    found: dict[str, str] = {}
    for path in paths:
        stem = stem_of(path, suffix)
        if stem in found:
            raise ValueError(
                f"{what}に、組にする名前 ({stem}) が同じファイルが 2 つあり"
                f"ます ({found[stem]} と {path})。どちらを組にするか決まら"
                "ないので、名前を変えてください。"
            )
        found[stem] = path

    return found


def recorded_suffix(bundle: Bundle, options: dict) -> str:
    """
    領域の名前の終わりから除く文字を返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    options: dict
        pair_options の結果

    Returns
    ----------
    suffix: str
        渡された文字. 無ければ学習のデータを書き出したときの文字
    """
    source = bundle.dataset.info.get("source") or {}
    suffix = str(options.get("mask_suffix") or source.get("mask_suffix")
                 or "")

    return suffix


def digest_of(folder: Path, path: str) -> bytes:
    """
    組のファイルの中身の指紋を返す関数

    Parameters
    ----------
    folder: Path
        画像か領域のフォルダ
    path: str
        フォルダからの場所

    Returns
    ----------
    digest: bytes
        中身の指紋

    Raises
    ----------
    ValueError
        読めない場合
    """
    try:
        digest = file_digest(folder / path)
    except OSError as error:
        raise ValueError(f"{path} を読めません ({inner(error)})。") from error

    return digest


def read_pairs(
    bundle: Bundle, source: Any, options: Optional[dict]
) -> MaskPairs:
    """
    画像と領域のファイルを組にする関数 (画素はまだ読まない)

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    source: Any
        images と masks を並べたフォルダか, 画像のフォルダの場所
    options: Optional[dict]
        読み込みの設定 (PAIR_OPTIONS)

    Returns
    ----------
    pairs: MaskPairs
        名前の順の画像と, 組になる領域

    Raises
    ----------
    ValueError
        フォルダが決まらない場合, 組が無い場合, 同じ名前のファイルが 2 つ
        ある場合, 読めないファイルがある場合
    """
    given = pair_options(options)
    folders = pair_folders(source, given)
    suffix = recorded_suffix(bundle, given)
    data, inside, links, deep = listed_images(folders[0])
    _, mask_places, mask_links, mask_deep = listed_images(folders[1])
    images = by_stem(inside, "画像")
    masks = by_stem(mask_places, "領域", suffix)
    if not images.keys() & masks.keys():
        raise ValueError(NO_PAIRS)
    stems = sorted(images)
    frame = pd.DataFrame({
        "id": stems, "path": [images[stem] for stem in stems],
        "mask": pd.Series([masks.get(stem) for stem in stems], dtype=object),
    })
    if "groups" in given:
        names = {str(key): value for key, value in given["groups"].items()}
        frame[GROUP] = pd.Series([
            None if is_blank(names.get(stem)) else str(names[stem])
            for stem in stems
        ], dtype=object)

    # データの中身の印は, 測る画像と領域だけから (置き場所や, 組になる前の
    # 領域の名前が違っても, 同じ組なら同じ印)
    contents = [
        (digest_of(folders[0], path),
         None if mask is None else digest_of(folders[1], mask))
        for path, mask in zip(frame["path"], frame["mask"])
    ]
    written = [
        [stem, image.hex(), None if mask is None else mask.hex()]
        for stem, (image, mask) in zip(stems, contents)
    ]
    version = hashlib.sha256(
        json.dumps(written, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    apart = {
        **{stem_of(path, suffix): f"{folders[1].name}/{path}"
           for path in (*mask_links, *masks.values())},
        **{stem_of(path, ""): f"{folders[0].name}/{path}" for path in links}
    }
    spare = [apart[stem] for stem in sorted(apart.keys() - images.keys())]
    pairs = MaskPairs(
        EvaluationRows(frame, "件", version), data,
        [inside[path] for path in frame["path"]], folders, contents,
        len(spare), [*spare, *(
            f"{folder.name}/{path}"
            for folder, paths in zip(folders, (deep, mask_deep))
            for path in paths
        )]
    )

    return pairs


def check_upright(path: Path) -> None:
    """
    画像に, 見るときに回す向きの記録が付いていないことを確かめる関数

    Parameters
    ----------
    path: Path
        画像のファイル (読めるもの)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        向きの記録がある場合. 画像だけが回り, 領域と画素がずれる
    """
    from PIL import Image

    with Image.open(path) as image:
        turn = image.getexif().get(ORIENTATION, 1) or 1
    if turn != 1:
        raise ValueError(
            f"{path.name} には、見るときに回す向きの記録 (EXIF) が付いていて、"
            "領域と画素がずれます。向きを直して保存した画像と、それに合わせた"
            "領域に置き換えてください。"
        )


def read_truth(
    image: Optional[np.ndarray], path: Path, mask: Path
) -> np.ndarray:
    """
    正解の領域を読み, 画像と大きさが合うことを確かめる関数

    Parameters
    ----------
    image: Optional[np.ndarray]
        画像 (読めなければ None. 大きさは比べない)
    path: Path
        画像のファイル
    mask: Path
        領域のファイル

    Returns
    ----------
    truth: np.ndarray
        領域の値 (高さ, 幅)

    Raises
    ----------
    ValueError
        領域を読めないか, カラーの画像の場合と, 画像と画素が合わない場合
    """
    try:
        truth = transform_entry(PLAIN_MASK, "mask", mask)
    except ValueError:
        # カラーの領域などの, 直し方を書いた文
        raise
    except Exception as error:
        raise ValueError(f"{mask.name} を読めません ({inner(error)})。"
                         ) from error
    if image is None:
        return truth
    check_upright(path)
    if truth.shape != image.shape[:2]:
        raise ValueError(
            f"画像 {path.name} ({image.shape[0]} x {image.shape[1]}) と領域 "
            f"{mask.name} ({truth.shape[0]} x {truth.shape[1]}) の大きさが"
            "違います。同じ大きさの組に直してください。"
        )

    return truth


def read_pair(bundle: Bundle, pairs: MaskPairs, index: int) -> PairItem:
    """
    1 件の画像と領域を読み, 画像に学習のときと同じ前処理をかける関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    pairs: MaskPairs
        画像と領域の組
    index: int
        件の位置

    Returns
    ----------
    item: PairItem
        モデルに渡す画像と正解

    Raises
    ----------
    ValueError
        領域を読めないか, 画像と画素が合わない場合
    """
    info, name = bundle.dataset.info, bundle.info["items"]["input"]
    path, mask = pairs.image_path(index), pairs.mask_path(index)
    image, pixels, array = None, None, None
    try:
        image = pairs.images.load_item(pairs.places[index])
        pixels = item_digest(transform_entry(info, name, image))
    except Exception as error:
        reason = f"中身を読めません ({inner(error)})。"
    else:
        # 推論と同じ読み方 (読んだ画像を渡し, ファイルを 2 度読まない)
        once = replace(pairs.images, item_loader=lambda _: image)
        array, reason = prepared(bundle, ItemReader(once, info, name), index)
    truth = None if mask is None else read_truth(image, path, mask)
    item = PairItem(array, reason, pixels, truth)

    return item


def used_marks(bundle: Bundle) -> Optional[set[bytes]]:
    """
    学習か検証に使った画像の指紋を返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ

    Returns
    ----------
    marks: Optional[set[bytes]]
        compared_mark の指紋の集合 (記録が無いか, 画像 1 つでは比べられなければ
        None)
    """
    info = bundle.dataset.info
    known = read_learned(bundle.dataset.path)
    names = original_inputs(info) or [stepped_image(info)]
    if known is None or names != [bundle.info["items"]["input"]]:
        return None
    marks = set().union(*known.values())

    return marks


def compared_mark(
    bundle: Bundle, pairs: MaskPairs, item: PairItem, index: int
) -> Optional[bytes]:
    """
    1 件の画像の, 学習に使った件の記録と比べる指紋を返す関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    pairs: MaskPairs
        画像と領域の組
    item: PairItem
        読んだ件
    index: int
        件の位置

    Returns
    ----------
    mark: Optional[bytes]
        大きさをそろえるなどの手順をかけて学習したなら手順の後の画素の指紋,
        ほかは元のファイルの中身の指紋 (画像を読めなければ None)
    """
    mark = pairs.contents[index][0] if (
        stepped_image(bundle.dataset.info) is None
    ) else item.pixels

    return mark


def overlap_counts(
    bundle: Bundle, pairs: MaskPairs, value: int, names: list[str],
    batch_size: int, device: str
) -> tuple[dict, dict[str, int]]:
    """
    件ごとに, 選んだクラスの重なりと和の画素数を数える関数

    Parameters
    ----------
    bundle: Bundle
        領域の推論パッケージ
    pairs: MaskPairs
        画像と領域の組
    value: int
        選んだクラスの領域の値
    names: list[str]
        指標の名前
    batch_size: int
        1 回に渡す件数
    device: str
        使うデバイス

    Returns
    ----------
    counts: tuple[dict, dict[str, int]]
        行ごとの真偽値 ok (予測できたか), has (正解があるか), learned (学習か
        検証に使ったか) と, 数える件の pairs と, 推論パッケージの答えに無い
        正解の領域の値ごとの画像の数

    Raises
    ----------
    ValueError
        領域を読めないか, 画像と画素が合わない場合
    """
    used = used_marks(bundle)
    values = [int(known) for known in bundle.mask_values]
    column = values.index(value)
    total = len(pairs.places)
    ok, has, learned = np.zeros((3, total), dtype=bool)
    sums = np.zeros((2, total))
    unknown: Counter = Counter()
    size = max(1, min(batch_size, READ_IMAGES))
    for start in range(0, total, size):
        waiting = []
        for index in range(start, min(total, start + size)):
            item = read_pair(bundle, pairs, index)
            ok[index], has[index] = not item.reason, item.truth is not None
            learned[index] = used is not None and (
                compared_mark(bundle, pairs, item, index) in used
            )

            # 数えない件は推論しない
            if ok[index] and has[index] and not learned[index]:
                waiting.append((index, item))
        if not waiting:
            continue
        outputs, finite = infer_arrays(
            bundle, [item.array for _, item in waiting], batch_size, device
        )
        for (index, item), output, good in zip(waiting, outputs, finite):
            if not good:
                ok[index] = False
                continue

            # 大きさをそろえて予測した領域は, 元の画像の大きさに戻す
            truth = item.truth
            if output.shape != truth.shape:
                output = restore_size(output, truth.shape)
            sums[:, index] = mask_counts(output, truth, values)[:2, column]
            unknown.update(
                str(other) for other in np.unique(truth) if other not in values
            )
    kept = ok & has & ~learned
    counts = {
        "ok": ok, "has": has, "learned": learned, "unknown": [],
        "checked": used is not None,
        "pairs": {name: (sums[0][kept], sums[1][kept]) for name in names},
    }

    return counts, dict(unknown.most_common())
