"""
書いた式で学習した実験から, 学習の後に使う値ごとの推論パッケージをまとめて作る

ML-Found は, 使う値の定義と重みと一覧を実験の formulas/ に残す. 1 つの値を推論
パッケージ 1 つにし, 作れなかった値の理由も一覧に残す. 式の中で調整した言語モデ
ルも, 同じ一覧に 1 行ずつ並べる
"""
import json
from pathlib import Path
import shutil
from typing import Any, Optional, Union

from ml_inference.bundle import make_bundle
from ml_inference.formulas import FORMULA_DIR, read_index, run_index
from ml_inference.language import make_language_bundle
from ml_inference.sentences import inner

# 作った推論パッケージの一覧のファイルと, その形のバージョン
LIST_FILE, LIST_VERSION = "formulas.json", 1


def make_formula_bundles(
    path: Union[str, Path], run: Union[str, Path],
    dataset: Union[str, Path, None] = None, copy_weights: bool = True,
    overwrite: bool = False
) -> list[dict]:
    """
    書いた式で学習した実験から, 使う値ごとの推論パッケージを作る関数

    作れない値があっても, ほかの値は作る. 理由は一覧に残し, 画面で伝える

    Parameters
    ----------
    path: Union[str, Path]
        作るディレクトリ (値ごとのディレクトリと, 一覧の formulas.json を置く)
    run: Union[str, Path]
        ML-Found の実験のディレクトリ (formulas/ を持つもの)
    dataset: Union[str, Path, None] = None
        学習に使ったデータセットのディレクトリ (データを使わずに学習したなら省く)
    copy_weights: bool = True
        重みを推論パッケージに写すか (写さなければ, 実験の重みを読む)
    overwrite: bool = False
        前に作ったものがあれば, 全て作り直すか

    Returns
    ----------
    rows: list[dict]
        値ごとの name (名前), formula (式), bundle (path の下のディレクトリの
        名前. 作れなかった値は None), reason (作れなかった理由. 作れた値は None)

    Raises
    ----------
    FileExistsError
        ディレクトリが既にあり, overwrite が False の場合と, この関数が作った
        ものではない場合
    ValueError
        実験に値の一覧が無いか, 読めないバージョンの場合
    """
    final = Path(path).expanduser().resolve()
    if final.exists():
        if not overwrite:
            raise FileExistsError(f"{final} は既にあります。")
        if not (final / LIST_FILE).is_file():
            raise FileExistsError(
                f"{final} は、式の推論パッケージをまとめたディレクトリではない"
                "ので、上書きしません。"
            )
    source = Path(run).expanduser().resolve()
    index = run_index(source)

    # 途中で止まったものを残さないように, 別の名前で作ってから置き換える
    writing = final.with_name(f".{final.name}.writing")
    shutil.rmtree(writing, ignore_errors=True)
    writing.mkdir(parents=True)
    try:
        rows = [
            formula_row(writing, source, item, dataset, copy_weights)
            for item in index["formulas"]
        ]
        write_list(writing, rows)
    except Exception:
        shutil.rmtree(writing, ignore_errors=True)
        raise
    if final.exists():
        shutil.rmtree(final)
    writing.rename(final)

    return rows


def formula_row(
    place: Path, run: Path, item: dict, dataset: Union[str, Path, None],
    copy_weights: bool
) -> dict:
    """
    使う値 1 つの推論パッケージを作り, 一覧の 1 行を返す関数

    Parameters
    ----------
    place: Path
        値ごとのディレクトリを置く場所
    run: Path
        実験のディレクトリ
    item: dict
        実験の一覧の 1 行 (name, formula, spec, reason と, 音の値と音のデータ
        の決まりの sound と rates)
    dataset: Union[str, Path, None]
        データセットのディレクトリ
    copy_weights: bool
        重みを推論パッケージに写すか

    Returns
    ----------
    row: dict
        name, formula, bundle, reason
    """
    row = {"name": item["name"], "formula": item["formula"], "bundle": None,
           "reason": item.get("reason")}
    if item.get("spec") is None:
        return row

    # ディレクトリの名前は定義のファイルと同じ番号 (値の名前には, ディレクトリ
    # の名前に使えない文字も入る)
    name = Path(item["spec"]).stem
    try:
        make_bundle(
            place / name, run / FORMULA_DIR / item["spec"], dataset, run,
            name=item["name"], copy_weights=copy_weights,
            sound=item.get("sound"), rates=item.get("rates")
        )
        row["bundle"] = name
    except Exception as error:
        # 1 つの値のエラーで, ほかの値を使えなくしない
        row["reason"] = failed_reason(error)

    return row


def failed_reason(error: Exception) -> str:
    """
    推論パッケージを作れなかった理由の文を返す関数

    Parameters
    ----------
    error: Exception
        作るときのエラー

    Returns
    ----------
    reason: str
        画面の文 (直し方を書いてあるエラーは, その文のまま)
    """
    reason = str(error) if isinstance(error, ValueError) else (
        f"推論パッケージを作れませんでした ({type(error).__name__}: "
        f"{inner(error)})。"
    )

    return reason


def write_list(place: Path, rows: list[dict]) -> None:
    """
    推論パッケージの一覧を書く関数

    Parameters
    ----------
    place: Path
        一覧を置くディレクトリ
    rows: list[dict]
        値ごとの name, formula, bundle, reason

    Returns
    ----------
    None
    """
    content = {"format_version": LIST_VERSION, "formulas": rows}
    (place / LIST_FILE).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )


def add_language_bundle(
    path: Union[str, Path], name: str, formula: str, **settings: Any
) -> dict:
    """
    調整した言語モデルの推論パッケージを作り, 実験の一覧に 1 行足す関数

    作れなくても, 終わった学習の結果とほかの値は使える. 理由を一覧に残し, 画面
    で伝える

    Parameters
    ----------
    path: Union[str, Path]
        実験の推論パッケージをまとめるディレクトリ (無ければ作る.
        make_formula_bundles で作ったものにも足せる)
    name: str
        一覧に出す名前 (一覧の中で 1 つだけ)
    formula: str
        式の中の, モデルの名前
    **settings: Any
        make_language_bundle に渡すもの (path と name を除く)

    Returns
    ----------
    row: dict
        足した行 (name, formula, bundle, reason. make_formula_bundles の値と同
        じ)

    Raises
    ----------
    ValueError
        同じ名前の行が既にあるか, 一覧を読めない場合
    """
    place = Path(path).expanduser().resolve()
    rows = read_index(place / LIST_FILE, LIST_VERSION)["formulas"] if (
        (place / LIST_FILE).exists()
    ) else []
    if any(item["name"] == name for item in rows):
        raise ValueError(f"「{name}」は、推論パッケージの一覧に既にあります。")
    place.mkdir(parents=True, exist_ok=True)

    # ディレクトリの名前は, 値ごとのものと同じく番号にする
    row = {"name": name, "formula": formula,
           "bundle": f"text_{len(rows) + 1}", "reason": None}
    try:
        make_language_bundle(place / row["bundle"], name=name, **settings)
    except Exception as error:
        row.update(bundle=None, reason=failed_reason(error))
    write_list(place, [*rows, row])

    return row


def read_formula_bundles(path: Union[str, Path]) -> list[dict]:
    """
    make_formula_bundles が作った推論パッケージの一覧を読む関数

    Parameters
    ----------
    path: Union[str, Path]
        make_formula_bundles で作ったディレクトリ

    Returns
    ----------
    rows: list[dict]
        値ごとの name, formula, bundle (推論パッケージのディレクトリ. 作れな
        かった値は None), reason (作れなかった理由. 作れた値は None)

    Raises
    ----------
    ValueError
        一覧が無いか, 読めないバージョンか, 推論パッケージがディレクトリの外に
        ある場合
    """
    place = Path(path).expanduser().resolve()
    content = read_index(place / LIST_FILE, LIST_VERSION)
    rows = []
    for item in content["formulas"]:
        name = item.get("bundle")
        if name is not None and Path(name).name != name:
            raise ValueError(
                f"{place / LIST_FILE} の推論パッケージの名前 {name} が、"
                "ディレクトリの名前ではありません。"
            )
        rows.append({
            "name": item["name"], "formula": item["formula"],
            "bundle": None if name is None else str(place / name),
            "reason": item.get("reason"),
        })

    return rows
