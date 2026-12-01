"""Checks of a translation, whatever engine made it, and the repairs they
allow. Engines retry what they find; they do not ask a model anything.

- **Numbers, signs and codes.** In a technical document a number, a unit
  sign or a code carries the fact; a wrong word is a style problem, a wrong
  number is a wrong instruction ("192.168.8.140" became "190.168.8.140",
  "100Ω" became "100<tool_call>"). What is still wrong after the retry is
  repaired here, the same way for every engine.
- **A translation's problems**: an odd length, left untranslated (whole,
  in part, a compound's part, an English possessive), profanity the
  original does not have, a word repeated; `check` ranks them
  (`severity`, `rank`) and says why (`problems`).
- **Its meaning**, against the fast engine's translation of the same text:
  `drifted` when it says something else, `copied_words` it left as
  written, `as_faithful` to choose between two.
"""

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

from ..languages import EN_PT_BR, LanguagePair
from ..spelling import Spelling
from .base import PROTECTED, Glossary

NUMBER = re.compile(r"\d+(?:[.,/:]\d+)*")
# Signs that carry a value (units, legal marks): a translation keeps them.
SYMBOLS = frozenset("\u2126\u03a9®™©°\u00b5\u03bc±×≤≥≈∞")
# One sign, two characters: the OHM SIGN and the MICRO SIGN look like the
# Greek letters a translation writes ("100Ω" in the manual is U+2126).
SAME_SIGN = {"\u2126": "\u03a9", "\u00b5": "\u03bc"}
# Control tokens of chat models, leaked into an answer.
MODEL_TOKEN = re.compile(r"<\|[^<>|]*\|>|</?(?:tool_call|tool_response|think)>")
# A number written right before a sign ("100Ω", "25 °"), so the sign can be
# put back after the same number.
NUMBER_SYMBOL = re.compile(r"(\d+(?:[.,]\d+)*)\s?([" + "".join(SYMBOLS) + "])")
# A code: letters and digits in one word, maybe joined by "_-." ("RJ45",
# "CR2032", "fc_release-2-19-b1", "802.3u"). It has no translation; a
# changed letter ("RG45") is as wrong as a changed digit. Not "/": it joins
# words in formulas ("pos/10000/dmodel") and alternatives ("RS-232/RS-422").
CODE = re.compile(
    r"(?<![\w.\-])(?=[\w.\-]*[A-Za-z])(?=[\w.\-]*\d)[A-Za-z0-9]+(?:[_\-.][A-Za-z0-9]+)*"
)
ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)", re.IGNORECASE)
# A word typed against a number ("up to10 minutes") is a typo, not a code.
GLUED = re.compile(r"([a-z]+)\d+|\d+([a-z]+)")


def _digits(number: str) -> str:
    return re.sub(r"[.,]", "", number)


def numbers(text: str) -> set[str]:
    """Digits of each number, ignoring separators: "2.5" and "2,5" (pt-BR
    decimal comma), "1,000" and "1.000" are the same number; "½" is "1/2"."""
    plain = unicodedata.normalize("NFKC", text).replace("\u2044", "/")
    return {_digits(n) for n in NUMBER.findall(plain)}


def lost_numbers(source: str, translation: str) -> set[str]:
    """Numbers of `source` missing from `translation`."""
    return numbers(source) - numbers(translation)


def added_numbers(source: str, translation: str) -> set[str]:
    """Numbers of `translation` that `source` doesn't have."""
    return numbers(translation) - numbers(source)


def _signs(text: str) -> set[str]:
    return {SAME_SIGN.get(c, c) for c in text if c in SYMBOLS}


def lost_symbols(source: str, translation: str) -> set[str]:
    return _signs(source) - _signs(translation)


def codes(text: str, stopwords: frozenset[str] = EN_PT_BR.source_stopwords) -> list[str]:
    return [c for c in CODE.findall(text) if not ORDINAL.fullmatch(c) and not _glued(c, stopwords)]


def _glued(code: str, stopwords: frozenset[str]) -> bool:
    match = GLUED.fullmatch(code)
    return bool(match) and (match.group(1) or match.group(2)) in stopwords


def _plain(text: str) -> str:
    """Without the spacing a translation may change: "3V" is "3 V" in pt-BR,
    "RJ-45" is "RJ45", "2.5mm" is "2,5 mm"."""
    return re.sub(r"[\s\-]", "", text).replace(",", ".").lower()


def lost_codes(source: str, translation: str) -> list[str]:
    """Codes of `source` not found, as written, in `translation`."""
    plain = _plain(unicodedata.normalize("NFKC", translation))
    return [c for c in dict.fromkeys(codes(source)) if _plain(c) not in plain]


def missing_tokens(source: str, translation: str) -> list[str]:
    """What the translation dropped or changed, as the source writes it, to
    name it to the engine: the codes, then numbers that are not part of a
    lost code ("45" of "RJ45")."""
    lost = lost_codes(source, translation)
    digits = lost_numbers(source, translation)
    in_codes = {_digits(n) for c in lost for n in NUMBER.findall(c)}
    numbers = [n for n in dict.fromkeys(NUMBER.findall(source)) if _digits(n) in digits - in_codes]
    return lost + numbers


# All-capital words of 3 letters or more, standing alone ("BNC", "FEC";
# "ISN" of "ISN'T" is no word;
# "DVB-S" is a code).
CAPITALS = re.compile(r"(?<![\w\-/'’])[A-Z]{3,}(?![\w\-/'’])")


def lost_abbreviations(
    source: str, translation: str, known: "Vocabulary | None", languages=EN_PT_BR
) -> list[str]:
    """Abbreviations of `source` missing from `translation`: dropped ("BNC
    Female" -> "Conector fêmea") or spelled out ("FEC" -> "CORREÇÃO DE
    ERRO"). Abbreviations are capital words that are not words of the
    source language ("NOTE", "STANDARD" are), nor of the target ("CA" for
    "AC" is not checked: two letters)."""
    if known is None:
        return []
    found = [w for w in CAPITALS.findall(source) if w.lower() not in known.ordinary]
    own = dict(languages.translated_abbreviations)
    return [
        w
        for w in dict.fromkeys(found)
        if not any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", translation) for form in (w, own.get(w, w)))
    ]


def model_tokens(source: str, translation: str) -> list[str]:
    return [t for t in MODEL_TOKEN.findall(translation) if t not in source]


def token_problems(source: str, translation: str) -> list[str]:
    """What a translation changed that it must keep as written."""
    problems = []
    if lost := lost_numbers(source, translation):
        problems.append("numbers changed: " + ", ".join(sorted(lost)))
    if lost := lost_codes(source, translation):
        problems.append("codes changed: " + ", ".join(lost))
    if added := added_numbers(source, translation):
        problems.append("numbers added: " + ", ".join(sorted(added)))
    if lost := lost_symbols(source, translation):
        problems.append("symbols lost: " + "".join(sorted(lost)))
    if tokens := model_tokens(source, translation):
        problems.append("model tokens: " + ", ".join(tokens))
    return problems


def repair_tokens(source: str, translation: str) -> str:
    """`translation` with model tokens removed, numbers the engine altered
    put back and lost signs written again after their number.

    Only unambiguous repairs: a number of the translation is replaced only
    if the source doesn't have it and the source's number in its place is
    missing from the translation (a reordered sentence is left alone)."""
    text = MODEL_TOKEN.sub(lambda m: "" if m.group(0) not in source else m.group(0), translation)
    text = _repair_numbers(source, _repair_glued(source, text))
    lost = lost_symbols(source, text)
    for match in NUMBER_SYMBOL.finditer(source):
        number, symbol = match.groups()
        if SAME_SIGN.get(symbol, symbol) not in lost:
            continue
        text = _put_sign(source[: match.start()], number, symbol, text, source)
    return re.sub(r"  +", " ", text).strip() if text != translation else translation


def _put_sign(before: str, number: str, symbol: str, text: str, source: str) -> str:
    """`symbol` written again after the same occurrence of `number` (the
    third "100" of the source is the third of the translation: "100Base-TX
    (100 Mbps) ... 100Ω"). Letters the engine glued in its place, which the
    source doesn't have, go ("100ósito")."""
    standalone = re.compile(rf"(?<![\d.,]){re.escape(number)}(?![\d.,]*\d)")
    found = list(standalone.finditer(text))
    if not found:
        return text
    spot = found[min(len(standalone.findall(before)), len(found) - 1)]
    glued = re.match(r"[^\W\d_]+", text[spot.end() :])
    end = spot.end() + (len(glued.group(0)) if glued and glued.group(0) not in source else 0)
    return text[: spot.end()] + symbol + text[end:]


def _repair_numbers(source: str, translation: str) -> str:
    wanted = NUMBER.findall(source)
    found = list(NUMBER.finditer(translation))
    in_source = {_digits(n) for n in wanted}
    in_translation = {_digits(m.group(0)) for m in found}
    matcher = SequenceMatcher(
        a=[_digits(n) for n in wanted], b=[_digits(m.group(0)) for m in found], autojunk=False
    )
    edits: list[tuple[int, int, str]] = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "replace" and i2 - i1 == j2 - j1:
            for i, j in zip(range(i1, i2), range(j1, j2)):
                novel = _digits(found[j].group(0)) not in in_source
                missing = _digits(wanted[i]) not in in_translation
                if novel and missing:
                    edits.append((found[j].start(), found[j].end(), wanted[i]))
    for start, end, replacement in sorted(edits, reverse=True):
        translation = translation[:start] + replacement + translation[end:]
    return translation


def _repair_glued(source: str, translation: str) -> str:
    """Numbers the engine split or stuttered with a hyphen: "258B" written
    "25-8B" is joined back; "255.255.255.0" written "25-255.255.255.0" loses
    the stray piece. A hyphen between two numbers of the source ("10-20")
    is left alone."""
    in_source = numbers(source)

    def fix(match: re.Match) -> str:
        first, second = match.group(1), match.group(2)
        if _digits(first) in in_source:
            return match.group(0)
        joined = _digits(first) + _digits(second)
        if joined in in_source and _digits(second) not in in_source:
            return next(n for n in NUMBER.findall(source) if _digits(n) == joined)
        if _digits(second) in in_source:
            return second
        return match.group(0)

    return re.sub(r"(?<![\d.,])(\d+)[-–](\d+(?:[.,]\d+)*)", fix, translation)


# A word of the source returned as written: letters only, two or more.
WORD = re.compile(r"[^\W\d_]{2,}")
# All-capital words this short are abbreviations ("GND", "LED"), kept.
ABBREVIATION_LETTERS = 4
# Below this many words a text is a label, not a sentence.
SENTENCE_WORDS = 4


# Formulas are written in letters too ("PE(pos,2i) = sin(...)", "√dk").
FORMULA = re.compile(r"[=∑∏∫√∈≤≥]")


# Below this many words a text is a label or a cell, not running text.
PROSE_WORDS = 8


@dataclass(frozen=True)
class Vocabulary:
    """What a document tells about its words, for the checks of one text."""

    # Words of its language: those its running text writes in lowercase,
    # and those the language's dictionary has in lowercase ("blue", though
    # only written "Blue" in a table). Other words written capitalized are
    # names ("Vaswani", "Ethernet"); formulas are left out ("dmodel", "dk").
    ordinary: frozenset[str] = frozenset()
    # Names it shows on screens or keeps ("Netmask", "login"), lowercase: a
    # text that is one of them, whole, is a reference to it.
    names: frozenset[str] = frozenset()
    # Its words the target language has too, lowercase ("flash", "status",
    # "software"): kept, they are not left untranslated.
    shared: frozenset[str] = frozenset()
    # Every word it writes, lowercase: a translation may take one as it is
    # ("jumpers", "broadcast"), and it is no invented word.
    source_words: frozenset[str] = frozenset()


def vocabulary(units, dictionary=None, target=None) -> Vocabulary:
    """`dictionary`: the source language's (spelling.source_spelling);
    `target`: the target language's (spelling.spelling)."""
    from ..terms import kept_terms

    # Addresses are not words: "kokusai-denki.com.br" does not make
    # "KOKUSAI DENKI" ordinary words.
    prose = [
        PROTECTED.sub(" ", u.text) for u in units if len(u.text.split()) >= PROSE_WORDS and not FORMULA.search(u.text)
    ]
    names = [n for u in units for n in u.names] + kept_terms(units).kept()
    ordinary = {w for text in prose for w in WORD.findall(text) if w.islower()}
    written = {w.lower() for u in units if not FORMULA.search(u.text) for w in WORD.findall(PROTECTED.sub(" ", u.text))}
    if dictionary is not None:
        ordinary |= {w for w in written - ordinary if w.isalpha() and dictionary.has(w)}
    shared = {w for w in ordinary if target.has(w)} if target is not None else set()
    return Vocabulary(
        ordinary=frozenset(ordinary),
        shared=frozenset(shared),
        names=frozenset(n.lower() for n in names),
        source_words=frozenset(w.lower() for u in units for w in WORD.findall(u.text)),
    )


def unchanged_words(
    source: str, translation: str, kept: re.Pattern | None, known: Vocabulary | None = None
) -> list[str]:
    """Ordinary words of a short text the engine returned exactly as
    written ("Voltage:", "Ribbon Cable"): not kept terms (`kept` matches
    them), codes, abbreviations, dates or formulas. With what the document
    tells (`known`), only words it also writes as ordinary words count, and
    a text that is a name it shows ("Gateway") is a name. Longer texts are
    checked by the share of their words left in the source language."""
    if translation.strip() != source.strip() or FORMULA.search(source):
        return []
    if known and source.strip(" :.#").lower() in known.names:
        return []
    text = kept.sub(" ", source) if kept else source
    # Note marks are digits: "rate³" is "rate".
    text = CODE.sub(" ", _without_marks(text))
    text = re.sub(r"\b[A-Z][a-z]{2,3}\.?(?=\s*\d)", " ", text)  # "Aug 01": see localize_dates
    words = [w for w in WORD.findall(text) if not (w.isupper() and len(w) <= ABBREVIATION_LETTERS)]
    if known is None:
        return words
    # A name among the words makes the text a name ("Google Brain", "EVERTZ
    # 7700FC"): "Brain" is a word, said of the lab.
    if any(w.lower() not in known.ordinary for w in words):
        return []
    # Words of both languages ("64 MB Flash") are not left in English.
    return [w for w in words if w.lower() not in known.shared]


def _without_marks(text: str) -> str:
    """Superscript and subscript digits (note marks: "access³") as spaces."""
    return re.sub(r"[\u00b2\u00b3\u00b9\u2070-\u209f]", " ", text)


def leading_source_word(
    source: str, translation: str, kept: re.Pattern | None, starts: frozenset[str] = EN_PT_BR.source_only_starts
) -> str:
    """The first word of a sentence left in the source language before a
    translated rest ("The 7700FC controlador...", "Press W se você...")."""
    words, translated = source.split(), translation.split()
    if len(words) < SENTENCE_WORDS or not translated or translation.strip() == source.strip():
        return ""
    first = words[0]
    if translated[0] != first or first.lower() not in starts:
        return ""
    if kept and (match := kept.match(source)) and match.end() >= len(first):
        return ""
    return first


# -- a translation's problems ----------------------------------------------

# A translation this much longer/shorter than the source is probably not a
# translation (an explanation, a refusal, a truncated answer).
MAX_LENGTH_RATIO = 2.5
MIN_LENGTH_RATIO = 0.3


# Short texts (headings, labels) vary more in length, but not by a sentence:
# a heading answered with a whole sentence is an answer shifted in the batch.
SHORT_TEXT = 20
SHORT_TEXT_SLACK = 25


def plausible(source: str, translation: str) -> bool:
    if not translation:
        return False
    if len(source) < SHORT_TEXT:
        return len(translation) <= len(source) * MAX_LENGTH_RATIO + SHORT_TEXT_SLACK
    ratio = len(translation) / max(1, len(source))
    return MIN_LENGTH_RATIO <= ratio <= MAX_LENGTH_RATIO


# A word with the English possessive ("AMERICA'S"): Portuguese has none.
POSSESSIVE = re.compile(r"[^\W\d_][\w-]*['’][sS]\b")


def english_possessives(source: str, translation: str) -> list[str]:
    """Words of the translation with an English "'s" that the source does
    not have as they are: a translated word given the source's ending
    ("AMÉRICA'S", "MUNDO'S" for "AMERICA'S", "WORLD'S")."""
    kept = {m.group(0).lower() for m in POSSESSIVE.finditer(source)}
    return [m.group(0) for m in POSSESSIVE.finditer(translation) if m.group(0).lower() not in kept]


def compound_parts_left(
    source: str, translation: str, kept: re.Pattern | None = None, dictionary: Spelling | None = None
) -> list[str]:
    """Words of the translation that are a part of a hyphenated word of the
    source and no word of the target language ("VILLAIN" of "SUPER-VILLAIN"
    beside "SUPER-HERÓI"): the compound translated in part."""
    if dictionary is None:
        return []
    names = kept.sub(" ", source) if kept else source
    whole = {w.lower() for w in re.findall(r"(?<![\w-])[^\W\d_]+(?:['’][^\W\d_]+)?(?![\w-])", names)}
    parts = {
        part.lower()
        for compound in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)+", names)
        for part in compound.split("-")
    }
    words = re.findall(r"(?<![\w-])[^\W\d_]+(?![\w-])", translation)
    return [w for w in words if w.lower() in parts and w.lower() not in whole and len(w) > 2 and not dictionary.has(w.lower())]


def repeated_words(source: str, translation: str) -> list[str]:
    """A word written twice in a row with only a space between, alone or as
    the end of the next ("HERÓI SUPER-HERÓI", "O O"), when the source does
    not repeat one."""
    def repeats(text: str) -> list[str]:
        # Only spaces between: "NÃO! NÃO!", "VAI, VAI!" repeat on purpose.
        tokens = list(re.finditer(r"[^\W\d_]+(?:-[^\W\d_]+)*", text.lower()))
        return [
            a.group(0)
            for a, b in zip(tokens, tokens[1:])
            if not text[a.end() : b.start()].strip()
            and (a.group(0) == b.group(0) or b.group(0).endswith("-" + a.group(0)) or a.group(0).endswith("-" + b.group(0)))
        ]

    return [] if repeats(source) else repeats(translation)


def added_profanity(source: str, translation: str, languages: LanguagePair = EN_PT_BR) -> list[str]:
    """Profane words of the translation when the source has none: the
    register changed ("BIG DEAL!" -> "QUE BOSTA!")."""
    def found(text: str, words: tuple[str, ...]) -> list[str]:
        return [m.group(0) for w in words for m in re.finditer(rf"\b(?:{w})\b", text, re.IGNORECASE)]

    return [] if found(source, languages.source_profanity) else found(translation, languages.target_profanity)


# A text with this many ordinary words (lowercase, 3+ letters) whose words
# mostly come back unchanged was not translated, in whole or in part.
UNTRANSLATED_WORDS = 6
UNTRANSLATED_SHARE = 0.6


def _ordinary_words(text: str) -> list[str]:
    """Lowercase words of letters only: not names, codes, URLs or commands."""
    words = (token.strip(".,;:!?()[]\"'“”‘’«»") for token in text.split())
    return [w for w in words if len(w) >= 3 and w.isalpha() and w.islower()]


def untranslated(source: str, translation: str) -> bool:
    """Names, codes and numbers stay as they are; sentences must not."""
    words = _ordinary_words(source)
    if len(words) < UNTRANSLATED_WORDS:
        return False
    kept = set(_ordinary_words(translation))
    return sum(w in kept for w in words) > UNTRANSLATED_SHARE * len(words)


def check(
    source: str,
    translation: str,
    glossary: Glossary | None,
    known: Vocabulary | None = None,
    dictionary: Spelling | None = None,
) -> tuple[int, str]:
    if not plausible(source, translation):
        return 4, "empty or unexpected length"
    if untranslated(source, translation):
        return 3, "left untranslated"
    kept = Glossary(keep=glossary.keep, exact=glossary.exact, quoted=glossary.quoted).pattern() if glossary else None
    if words := unchanged_words(source, translation, kept, known):
        return 3, "left untranslated: " + ", ".join(words)
    if word := leading_source_word(source, translation, kept):
        return 3, f"first word left untranslated: {word}"
    if possessives := english_possessives(source, translation):
        return 3, "English possessive left: " + ", ".join(possessives)
    if profanity := added_profanity(source, translation):
        return 3, "profanity the original does not have: " + ", ".join(profanity)
    if parts := compound_parts_left(source, translation, kept, dictionary):
        return 3, "part of a compound left untranslated: " + ", ".join(parts)
    if repeated := repeated_words(source, translation):
        return 3, "word repeated: " + ", ".join(repeated)
    # Small models sometimes alter numbers ("RS-232" -> "RS-230") or signs
    # ("100Ω" -> "100<tool_call>"): in a technical document that is worse
    # than an awkward sentence.
    if found := token_problems(source, translation):
        return 2, "; ".join(found)
    if lost := lost_abbreviations(source, translation, known):
        return 2, "abbreviations dropped or spelled out: " + ", ".join(lost)
    # Invented words ("RETIFOS", "reinsertado"): as wrong as a changed number.
    source_words = known.source_words if known else frozenset()
    if dictionary and (unknown := dictionary.unknown(source, translation, source_words)):
        return 2, "not words of the language: " + ", ".join(unknown)
    if glossary and (terms := glossary.violations(source, translation)):
        return 1, "terminology not followed: " + ", ".join(terms)
    return 0, ""


def problems(
    source: str,
    translation: str,
    glossary: Glossary | None = None,
    known: Vocabulary | None = None,
    words: Spelling | None = None,
) -> str:
    """Why a translation can't be trusted, or "" if it looks fine."""
    return check(source, translation, glossary, known, words)[1]


def rank(
    source: str,
    translation: str,
    glossary: Glossary | None = None,
    known: Vocabulary | None = None,
    words: Spelling | None = None,
) -> tuple[int, bool]:
    """For choosing between two translations: the severity, then, at the
    same severity, a lost number or code is worse than an invented word.
    A batch answer shifted to another item ("The IP address..." given the
    previous item's translation) loses the item's codes; its retry may
    only have an odd word ("subrede"), and on a tie the batch answer won."""
    return severity(source, translation, glossary, known, words), bool(
        token_problems(source, translation) or lost_abbreviations(source, translation, known)
    )


def severity(
    source: str,
    translation: str,
    glossary: Glossary | None = None,
    known: Vocabulary | None = None,
    words: Spelling | None = None,
) -> int:
    """0 for a translation that looks fine; higher is worse."""
    return check(source, translation, glossary, known, words)[0]


# -- its meaning, by the fast engine's translation ------------------------

# A translation sharing less than this share of the words of the fast
# engine's (folded, their first STEM letters, function words left out) says
# something else. On the comic, the two that did shared 0% and 20%; good
# translations, 29% or more. Checked on references of this many words.
REFERENCE_SHARE = 0.25
REFERENCE_WORDS = 3
STEM = 4


def fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def _content_words(text: str, function_words: frozenset[str]) -> set[str]:
    return {w[:STEM] for w in re.findall(r"[a-z]{3,}", fold(text)) if w not in function_words}


def shared_share(translation: str, reference: str, function_words: frozenset[str] = frozenset()) -> float:
    """The share of the reference's content words the translation has."""
    expected = _content_words(reference, function_words)
    return len(expected & _content_words(translation, function_words)) / len(expected) if expected else 1.0


def copied_words(source: str, translation: str) -> set[str]:
    """Words of `translation` (three letters or more) written as in
    `source`: names, and words left untranslated."""
    written = {w for w in re.findall(r"[^\W\d_]{3,}", source.lower())}
    return {w for w in re.findall(r"[^\W\d_]{3,}", translation.lower()) if w in written}


def drifted(translation: str, reference: str, function_words: frozenset[str] = frozenset()) -> bool:
    """Whether `translation` says something else than the fast engine's
    `reference` translation of the same text."""
    if len(_content_words(reference, function_words)) < REFERENCE_WORDS:
        return False
    return shared_share(translation, reference, function_words) < REFERENCE_SHARE


def as_faithful(candidate: str, translation: str, reference: str, stop: frozenset[str]) -> bool:
    """`candidate` says what the source says (by the fast engine's
    `reference`) at least as well as `translation`: not drifted, or sharing
    as much with the reference."""
    return not reference or not drifted(candidate, reference, stop) or shared_share(candidate, reference, stop) >= shared_share(translation, reference, stop)
