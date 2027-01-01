"""
文の出力の番号の並びを, データセットのレシピの語彙で文字の文に戻す

語彙と分け方 (語, 文字, 部分語) は ML-EDA のレシピの最後の vocabulary の
手順が当てはめた状態 (state.vocabulary か, 部分語の区切りの JSON) と設定
(unit, length) から読む. 学習済みのモデルの tokenizer で戻す関数と, CTC の
出力を縮める関数も置く
"""
import inspect
import json
import re
from typing import Any, Iterable, Optional

# 埋め草の番号 (ML-EDA の語彙の 0)
PAD = 0

# 並びの長さの既定 (ML-EDA の vocabulary の length の既定)
DEFAULT_LENGTH = 128

# 部分語の空白の目印 (ML-EDA の部分語の区切りの Metaspace)
METASPACE = "\u2581"

# 語の分け方で, 空白を挟んで並べる語 (かなと漢字を除く文字と数字の並び.
# ML-EDA の語の分け方と同じ文字の組) と, 語彙の外の目印
SPACED = re.compile(r"[^\W_\u3040-\u30ff\u3400-\u9fff]+|<[^<>]+>")

# 後ろの語との間に空白を入れる記号と, 前の語との間に空白を入れる記号
AFTER_SPACE = (",", ".", "!", "?", ";", ":", ")")
BEFORE_SPACE = ("(",)


def subword_pieces(serialized: Any) -> Optional[list[str]]:
    """
    部分語の区切りの JSON から, 番号の順の部分語を返す関数

    Parameters
    ----------
    serialized: Any
        区切りの JSON (tokenizers の Tokenizer.to_str の文字)

    Returns
    ----------
    pieces: Optional[list[str]]
        番号の順の部分語 (読めなければ None)
    """
    # BPE の model.vocab (部分語から番号) を番号の順に (tokenizers は不要)
    try:
        vocab = json.loads(str(serialized))["model"]["vocab"]
        ordered = sorted(vocab.items(), key=lambda item: int(item[1]))
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    pieces = [str(piece) for piece, _ in ordered]

    return pieces


def text_vocabulary(recipe: dict) -> Optional[dict]:
    """
    レシピの最後の vocabulary の手順から, 語彙と分け方を返す関数

    Parameters
    ----------
    recipe: dict
        当てはめたレシピ

    Returns
    ----------
    decoding: Optional[dict]
        vocabulary (番号の順の語), unit (word, char, subword), length
        (並びの長さ). 最後の手順に当てはめた語彙が無ければ None
    """
    # 前処理がかける最後の vocabulary の手順だけを見る
    steps = [
        step for step in recipe.get("item_steps") or []
        if isinstance(step, dict) and step.get("op") == "vocabulary"
    ]
    if not steps:
        return None
    step = steps[-1]
    state = step.get("state") or {}
    unit = str(step.get("unit", "word"))

    # 語彙の並び (部分語で並びの無い古いレシピは区切りの JSON から)
    vocabulary = state.get("vocabulary")
    if not vocabulary and unit == "subword" and state.get("tokenizer"):
        vocabulary = subword_pieces(state["tokenizer"])
    if not vocabulary:
        return None
    decoding = {
        "vocabulary": [str(v) for v in vocabulary],
        "unit": unit,
        "length": int(step.get("length", DEFAULT_LENGTH)),
    }

    return decoding


def trim_ids(
    ids: list[int], prepend: list[int], start: int, eos: Any
) -> list[int]:
    """
    番号の並びから, 先頭に足した番号, 終わりの番号の後, 埋め草を除く関数

    Parameters
    ----------
    ids: list[int]
        1 件の番号の並び
    prepend: list[int]
        前処理の外で先頭に足した番号 (無ければ空)
    start: int
        先頭に足した番号の後の, 渡した文の番号の並びの長さ (終わりの
        番号はこれより後ろでだけ探す)
    eos: Any
        終わりの番号 (None なら切らない)

    Returns
    ----------
    kept: list[int]
        文に戻す番号
    """
    # 先頭に足した番号は語彙の外なので除く
    if prepend and ids[:len(prepend)] == prepend:
        ids = ids[len(prepend):]

    # 終わりの番号は足した番号の中だけで探す (渡した文や埋め草では切らない)
    if eos is not None and int(eos) in ids[start:]:
        ids = ids[:start + ids[start:].index(int(eos))]
    kept = [v for v in ids if v != PAD]

    return kept


def spaced(before: str, after: str, earlier: Optional[str]) -> bool:
    """
    語の分け方で, 2 つの語の間に空白を入れるかを返す関数

    Parameters
    ----------
    before: str
        前の語
    after: str
        後ろの語
    earlier: Optional[str]
        前の語のさらに前の語 (無ければ None)

    Returns
    ----------
    result: bool
        文字と数字の並びどうし, 区切りの記号の後ろの語と開き括弧, 語の後ろ
        の開き括弧なら True. ただし数字の間の区切りの記号 (3.5, 10:30,
        1,000) の後ろは False
    """
    # 数字に挟まれた区切りの記号は数の書き方
    if before in AFTER_SPACE and after.isdigit() and (
        earlier is not None and earlier.isdigit()
    ):
        return False

    # 英語のような書き方の空白だけを戻す
    word_before = bool(SPACED.fullmatch(before))
    word_after = bool(SPACED.fullmatch(after))
    result = (word_before and word_after) or (
        before in AFTER_SPACE and (word_after or after in BEFORE_SPACE)
    ) or (word_before and after in BEFORE_SPACE)

    return result


def join_tokens(tokens: list[str], unit: str) -> str:
    """
    語の並びを, 分け方に合わせて文字の文にする関数

    Parameters
    ----------
    tokens: list[str]
        語の並び
    unit: str
        分け方 (word, char, subword)

    Returns
    ----------
    text: str
        文
    """
    # 文字はそのまま, 部分語は空白の目印を空白に
    if unit == "char":
        text = "".join(tokens)
        return text
    if unit == "subword":
        text = "".join(tokens).replace(METASPACE, " ").strip()
        return text

    # 語は決まった組の間だけに空白
    parts: list[str] = []
    for index, token in enumerate(tokens):
        earlier = tokens[index - 2] if index >= 2 else None
        if index and spaced(tokens[index - 1], token, earlier):
            parts.append(" ")
        parts.append(token)
    text = "".join(parts)

    return text


def ids_to_text(
    ids: list[int], decoding: dict, prepend: list[int], eos: Any
) -> str:
    """
    1 件の番号の並びを, 語彙で文字の文に戻す関数

    Parameters
    ----------
    ids: list[int]
        番号の並び
    decoding: dict
        語彙, 分け方, 並びの長さ (text_vocabulary の結果)
    prepend: list[int]
        前処理の外で先頭に足した番号
    eos: Any
        終わりの番号

    Returns
    ----------
    text: str
        文 (語彙の外の番号は <番号>)
    """
    # 番号から語へ (語彙の外は番号を見せる)
    vocabulary = decoding["vocabulary"]
    start = int(decoding.get("length", DEFAULT_LENGTH))
    tokens = [
        vocabulary[v] if 0 <= v < len(vocabulary) else f"<{v}>"
        for v in trim_ids(ids, prepend, start, eos)
    ]
    text = join_tokens(tokens, decoding["unit"])

    return text


def ctc_collapse(ids: Iterable[Any], blank: int) -> list[int]:
    """
    CTC の出力の番号の並びを縮める関数 (続く同じ番号を 1 つにし, 空白の
    番号を除く)

    学習のスクリプトと推論で同じ縮め方にするため, 両方がこの関数を使う.
    正解の文の番号の並びには使わない (続く同じ文字が 1 つになるため)

    Parameters
    ----------
    ids: Iterable[Any]
        1 件の, 刻みごとの番号の並び (整数の並びか 1 次元の配列)
    blank: int
        空白の番号 (ML-EDA の正解の文の手順の state の blank)

    Returns
    ----------
    kept: list[int]
        縮めた番号の並び (空白を挟んだ同じ番号は 2 つ残る)

    Raises
    ----------
    ValueError
        blank が 0 以上の整数でない場合
    """
    # 空白の番号は 0 以上の整数だけ
    if isinstance(blank, bool) or not isinstance(blank, int) or blank < 0:
        raise ValueError("空白の番号 blank は 0 以上の整数にしてください。")

    # 先に続く同じ番号をまとめ, 後で空白を除く (a 空白 a は a a のまま)
    kept: list[int] = []
    previous = None
    for number in (int(v) for v in ids):
        if number != previous and number != blank:
            kept.append(number)
        previous = number

    return kept


def plain_decode(tokenizer: Any, ids: list[int]) -> str:
    """
    番号の並びを, tokenizer の縮め方を効かせずに文にする関数

    Parameters
    ----------
    tokenizer: Any
        decode を持つ tokenizer
    ids: list[int]
        番号の並び

    Returns
    ----------
    text: str
        特別な番号を除いた文 (前後の空白はそのまま)
    """
    # Wav2Vec2CTCTokenizer の decode は既定で続く同じ番号を 1 つにする
    # (group_tokens). 縮めるかは ctc_collapse で決めるので, この引数を
    # 持つ tokenizer には常に止めて渡す
    options: dict = {"skip_special_tokens": True}
    inner = getattr(type(tokenizer), "_decode", None)
    try:
        names = inspect.signature(inner).parameters if inner else {}
    except (TypeError, ValueError):
        names = {}
    if "group_tokens" in names:
        options["group_tokens"] = False
    text = str(tokenizer.decode(ids, **options))

    return text


def pretrained_text(
    ids: list[int], tokenizer: Any, start: int = 0, eos: Any = None,
    blank: Optional[int] = None
) -> str:
    """
    1 件の番号の並びを, 学習済みのモデルの tokenizer で文に戻す関数

    tokenizer は transformers の tokenizer のように decode を持つもの.
    ML-Inference は transformers を読み込まず, 呼ぶ側が読んだものを渡す
    (学習のスクリプトと推論で同じ tokenizer を使うため). tokenizer の
    縮め方 (group_tokens) は効かせない. 正解の文は blank を渡さずに呼ぶ

    Parameters
    ----------
    ids: list[int]
        番号の並び
    tokenizer: Any
        decode(ids, skip_special_tokens=True) で文を返すもの
    start: int = 0
        先頭の始まりの番号の数 (文に入れない)
    eos: Any = None
        終わりの番号 (始まりの番号の後で最初に出た所から後ろを除く.
        None なら切らない)
    blank: Optional[int] = None
        CTC の空白の番号. 渡すと, 切った後の並びを ctc_collapse で縮めて
        から文にする. None なら縮めない

    Returns
    ----------
    text: str
        前後の空白を除いた文 (特別な番号は除く)

    Raises
    ----------
    ValueError
        start が 0 以上の整数でない場合と, blank が 0 以上の整数でない場合
    """
    # 始まりの番号を除き, 終わりの番号から後ろを切る
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("始まりの番号の数 start は 0 以上の整数にしてください。")
    kept = [int(v) for v in list(ids)[start:]]
    if eos is not None and int(eos) in kept:
        kept = kept[:kept.index(int(eos))]
    if blank is not None:
        kept = ctc_collapse(kept, blank)
    text = plain_decode(tokenizer, kept).strip()

    return text


def target_tokenizer_step(recipe: dict) -> Optional[dict]:
    """
    レシピの正解の文の手順 (target_steps の pretrained_tokenizer) を返す関数

    Parameters
    ----------
    recipe: dict
        当てはめたレシピ

    Returns
    ----------
    step: Optional[dict]
        当てはめた状態 (state の model) を持つ最後の手順 (無ければ None)
    """
    # 当てはめた状態のある手順だけ
    steps = [
        step for step in recipe.get("target_steps") or []
        if isinstance(step, dict) and step.get("op") == "pretrained_tokenizer"
        and isinstance(step.get("state"), dict) and step["state"].get("model")
    ]
    step = steps[-1] if steps else None

    return step


def step_tokenizer(step: dict) -> Any:
    """
    正解の文の手順と同じ tokenizer を読む関数

    Parameters
    ----------
    step: dict
        正解の文の手順 (target_tokenizer_step の結果)

    Returns
    ----------
    tokenizer: Any
        ML-EDA の target_tokenizer が返す tokenizer (言語と課題があれば
        先頭の番号を付けたもの)
    """
    # tokenizer の読み込みと言語と課題の番号の付け方は ML-EDA と同じにする
    # (学習のデータセットを書き出したときと同じ番号の付け方にするため).
    # 言語と課題は当てはめた値. 当てはめた値に無い古いレシピでは手順の引数
    from ml_eda import target_tokenizer

    state = step["state"]
    params = {
        "language": state.get("language", step.get("language")),
        "task": state.get("task", step.get("task")),
    }
    tokenizer = target_tokenizer(state["model"], state.get("revision"), params)

    return tokenizer


def truth_texts(texts: list[Any], step: dict) -> list[str]:
    """
    正解の文を正解の文の手順で番号にし, 学習のスクリプトと同じ決まりで
    文に戻す関数

    学習のスクリプト (ML-Quest の出力の部品「文」) は, 書き出した正解の
    番号の並びを文に戻してから予測と比べる. tokenizer が表せない文字は
    番号にすると消えるので, 渡したデータの文のまま比べると学習のときと
    値が変わる. そのため同じ番号の付け方 (ML-EDA の正解の文の手順) で
    番号にしてから戻す

    Parameters
    ----------
    texts: list[Any]
        正解の文の並び (文でない値は文字にする)
    step: dict
        正解の文の手順 (target_tokenizer_step の結果)

    Returns
    ----------
    found: list[str]
        件ごとの戻した文. CTC (state の decoding が ctc) は全ての番号を
        縮めずに戻し, 他は先頭の始まりの番号 (state の prefix) を除いて
        終わりの番号 (state の eos) で切ってから戻す
    """
    # 番号の付け方は ML-EDA の正解の文の手順と同じ (正解の側の語彙を使う
    # text_target で渡し, 当てはめた始まりと終わりの番号を前後に足す)
    state = step["state"]
    tokenizer = step_tokenizer(step)
    begin, end = state.get("start"), state.get("end")
    ctc = state.get("decoding") == "ctc"
    prefix = list(state.get("prefix") or [])
    found = []
    for text in texts:
        ids = [int(number)
               for number in tokenizer(text_target=str(text))["input_ids"]]
        if begin is not None:
            ids = [int(begin), *ids]
        if end is not None:
            ids = [*ids, int(end)]
        found.append(
            pretrained_text(ids, tokenizer) if ctc else pretrained_text(
                ids, tokenizer, start=len(prefix), eos=state.get("eos")
            )
        )

    return found


def target_texts(
    rows: list[list[int]], step: dict, prepend: list[int], eos: Any,
    blank: Optional[int] = None
) -> list[str]:
    """
    生成した番号の並びを, 正解の文の手順と同じ tokenizer で文に戻す関数

    Parameters
    ----------
    rows: list[list[int]]
        件ごとの番号の並び (始まりの番号を含む)
    step: dict
        正解の文の手順 (target_tokenizer_step の結果)
    prepend: list[int]
        生成の始まりの番号 (先頭が合えば除く)
    eos: Any
        終わりの番号 (None なら手順の状態の eos. CTC の状態の eos は None)
    blank: Optional[int] = None
        CTC の空白の番号 (渡すと縮めてから文にする)

    Returns
    ----------
    texts: list[str]
        件ごとの文
    """
    # 正解の文の手順と同じ tokenizer で, 始まりの番号を除いて文に
    state = step["state"]
    tokenizer = step_tokenizer(step)
    stop = state.get("eos") if eos is None else eos
    texts = [
        pretrained_text(
            row, tokenizer,
            start=len(prepend) if row[:len(prepend)] == prepend else 0,
            eos=stop, blank=blank
        )
        for row in rows
    ]

    return texts

