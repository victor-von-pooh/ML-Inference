"""
文字のまま読む列 (読み込みの設定の as_written) を使って学習した推論パッケージ
が, 新しいデータと取り分けた行も同じ読み方で読むことのテスト
"""
import json
from importlib import import_module
from pathlib import Path

import pandas as pd
import pytest
from ml_eda import load_data
from test_set_aside import bundle_from

from ml_inference import load_bundle, predict, set_aside_rows
from ml_inference.predict import load_source, written_names

# 数として読むと「001」と「1」が同じ値になる番号
CODES = ("001", "1", "None")

# 番号ごとの列を読んで, 「001」だけに 01 と答える重み (クラスは 01, 1 の順)
WEIGHT = [[5.0, 0.0, 0.0], [0.0, 5.0, 5.0]]
RECIPE = {"target": "label", "task": "classification", "steps": [
    {"op": "one_hot", "columns": ["code"]}
]}
WRITTEN = {"as_written": ["code", "label"]}

# 予測に使わない, 行の番号の列と, それを外すレシピ
NUMBERS = [f"{row:03}" for row in range(60)]
NUMBERED = {**RECIPE, "steps": [
    *RECIPE["steps"], {"op": "drop_columns", "columns": ["row"]}
]}


def coded_table() -> pd.DataFrame:
    """
    番号の列と, 番号で決まる正解の列だけの表を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    frame: pd.DataFrame
        文字の表 (60 行)
    """
    codes = [CODES[row % 3] for row in range(60)]
    frame = pd.DataFrame({
        "code": codes,
        "label": ["01" if code == "001" else "1" for code in codes]
    })

    return frame


def write_table(frame: pd.DataFrame, path: Path) -> Path:
    """
    表を, 名前の終わりの形式で書く関数

    Parameters
    ----------
    frame: pd.DataFrame
        文字の表
    path: Path
        書く場所 (.csv か .parquet か .json)

    Returns
    ----------
    path: Path
        渡した場所
    """
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    elif path.suffix == ".parquet":
        frame.to_parquet(path)
    else:
        path.write_text(json.dumps(frame.to_dict("records")),
                        encoding="utf-8")

    return path


@pytest.fixture
def coded(tmp_path: Path) -> Path:
    """
    番号と正解の列を文字のまま読んで学習した推論パッケージを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    path: Path
        推論パッケージ
    """
    source = write_table(coded_table(), tmp_path / "data.csv")
    path = bundle_from(tmp_path, "coded", source, RECIPE, WEIGHT, WRITTEN)
    assert load_bundle(path).dataset.info["classes"] == ["01", "1"]

    return path


@pytest.mark.parametrize("suffix", ["csv", "parquet", "json"])
def test_new_data_without_answers(
    coded: Path, tmp_path: Path, suffix: str
) -> None:
    """
    正解の列の無い新しいデータも, 入力の番号は文字のまま読んで予測する
    """
    frame = coded_table()
    path = write_table(frame.drop(columns="label"),
                       tmp_path / f"new.{suffix}")
    result = predict(coded, path)
    assert list(result["code"]) == list(frame["code"])
    assert list(result["prediction"]) == list(frame["label"])


def test_missing_input_is_told(coded: Path, tmp_path: Path) -> None:
    """
    入力の列が無ければ, その名前だけを足りない列として伝えて止まる
    """
    frame = coded_table()
    path = write_table(pd.DataFrame({"number": frame["code"]}),
                       tmp_path / "new.csv")
    with pytest.raises(ValueError, match="列がありません: code。"):
        predict(coded, path)


def test_answers_in_the_table_stay_words(coded: Path, tmp_path: Path) -> None:
    """
    正解の列の一部だけがある表では, ある列は文字のまま読む
    """
    bundle = load_bundle(coded)
    bundle.dataset.info["targets"] = ["label", "grade"]
    bundle.dataset.info["source"]["options"] = {
        "as_written": ["code", "label", "grade"]
    }
    path = write_table(coded_table(), tmp_path / "new.csv")
    frame = load_source(bundle, path).frame
    assert set(frame["code"]) == set(CODES)
    assert set(frame["label"]) == {"01", "1"}


@pytest.mark.parametrize("answered", [True, False])
def test_new_data_without_unused_column(
    tmp_path: Path, answered: bool
) -> None:
    """
    予測に使わない列が文字のまま読む列にあっても, その列の無い新しいデータを予
    測する
    """
    frame = coded_table()
    source = write_table(frame.assign(row=NUMBERS), tmp_path / "data.csv")
    bundle = bundle_from(tmp_path, "coded", source, NUMBERED, WEIGHT,
                         {"as_written": ["code", "label", "row"]})
    given = frame if answered else frame.drop(columns="label")
    result = predict(bundle, write_table(given, tmp_path / "new.csv"))
    assert list(result["code"]) == list(frame["code"])
    assert list(result["prediction"]) == list(frame["label"])


def test_readable_table_is_read_once(
    coded: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    文字のまま読む列が全てある表は, 1 回だけ読む
    """
    counted = []

    def counting(*args: object, **options: object) -> object:
        """
        読んだ回数を数えて, 元の読み込みで読む関数

        Parameters
        ----------
        *args: object
            読む場所
        **options: object
            読み込みの設定

        Returns
        ----------
        data: object
            読んだデータ
        """
        counted.append(options)
        return load_data(*args, **options)

    monkeypatch.setattr(import_module("ml_inference.predict"), "load_data",
                        counting)
    load_source(load_bundle(coded),
                write_table(coded_table(), tmp_path / "new.csv"))
    assert len(counted) == 1


@pytest.mark.parametrize(("value", "names"), [
    (["code", "label"], ["code", "label"]), ("code, label", ["code", "label"]),
    ("code", ["code"]), ("a, b", ["a, b"])
])
def test_written_names(value: object, names: list[str]) -> None:
    """
    画面の欄に書いた文字は, 1 つの列の名前か, カンマで区切った名前として読む
    """
    assert written_names(value, ["code", "a, b"]) == names


@pytest.mark.parametrize("suffix", ["csv", "parquet", "json"])
def test_rows_set_aside_stay_words(tmp_path: Path, suffix: str) -> None:
    """
    評価に使う行を取り分けた CSV と, 残りの行の CSV を, 返す設定で読めば, 番
    号は元の文字のまま
    """
    frame = coded_table().assign(row=NUMBERS)
    source = write_table(frame, tmp_path / f"data.{suffix}")
    written = {"as_written": ["code", "label", "row"]}
    bundle = bundle_from(tmp_path, "coded", source, NUMBERED, WEIGHT, written)
    result = set_aside_rows(bundle, source, tmp_path / "aside")
    for side in ("evaluation", "rest"):
        given = result[side]
        assert given["options"]["as_written"] == written["as_written"]
        read = load_data(given["path"], **given["options"]).frame
        known = frame.set_index("row").loc[read["row"]]
        assert list(read["code"]) == list(known["code"])
        assert list(read["label"]) == list(known["label"])
