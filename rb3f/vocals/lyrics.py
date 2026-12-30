"""Lyric text handling: reading a user's lyrics.txt, word normalisation, and the RB3 lyric
token rules (authoring reference §5.2):

* a word sung over several syllables: every piece but the last ends in `-` (`hel-` `lo`);
  a literal hyphen inside a word becomes `=` (`ex=` `girl-` `friend`);
* extra notes that continue a syllable (melisma / slides) carry the lyric `+`;
* talkies carry `#` (or `^` lenient) *after* the hyphen (`hel-#`); the chart model stores the
  lyric without that suffix and puts it in the note's flags (see rb3f/model.py);
* first syllable of every phrase capitalised, plus "I" and its contractions;
* no commas, periods, quotes or other punctuation except `?`, `!` and apostrophes;
* Latin-1 only (curly quotes and dashes folded, other characters transliterated or dropped);
* digits spelled out.

Nothing here logs lyric text.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

_FOLD = {"‘": "'", "’": "'", "‛": "'", "ʼ": "'", "`": "'", "´": "'",
         "“": '"', "”": '"', "–": "-", "—": " ", "‐": "-", "‑": "-",
         "…": " ", " ": " "}

_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " \
        "sixteen seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + number_words(rest))
    if n < 10000:
        rest = n % 1000
        return _ONES[n // 1000] + " thousand" + ("" if rest == 0 else " " + number_words(rest))
    return " ".join(_ONES[int(d)] for d in str(n))


# Letters that do not decompose to ASCII under NFKD, and two common non-Latin alphabets, so that
# lyrics in other languages keep a readable Latin-1 form (and the aligner gets letters).
_TRANSLIT = {"œ": "oe", "Œ": "Oe", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ı": "i", "ŋ": "ng", "Ŋ": "Ng",
             "ħ": "h", "Ħ": "H", "ŧ": "t", "ĸ": "k", "ſ": "s", "ʻ": "'", "ʿ": "'", "ʾ": "'", "ˈ": "'",
             "ə": "e", "Ə": "E", "ɛ": "e", "ɔ": "o", "ƒ": "f", "ǝ": "e"}
_CYR = dict(zip("абвгдезийклмнопрстуфцыэ", "abvgdezijklmnoprstufcye"))
_CYR.update({"ж": "zh", "х": "kh", "ч": "ch", "ш": "sh", "щ": "shch", "ю": "yu", "я": "ya", "ё": "yo",
             "ь": "", "ъ": "", "є": "ye", "і": "i", "ї": "yi", "ґ": "g", "ў": "u", "ј": "j", "љ": "lj",
             "њ": "nj", "ћ": "c", "ђ": "dj", "џ": "dz"})
_GRK = dict(zip("αβγδεζηικλμνξοπρστυφωςάέήίόύώϊϋΐΰ", "avgdeziiklmnxoprstifosaeiiouoiiii"))
_GRK.update({"θ": "th", "χ": "ch", "ψ": "ps"})
for _t in (_CYR, _GRK):
    for _k, _v in list(_t.items()):
        _TRANSLIT.setdefault(_k, _v)
        _TRANSLIT.setdefault(_k.upper(), _v[:1].upper() + _v[1:])
# Latin-1 letters the English CTC vocabulary (A-Z ') lacks
_CTC_EXTRA = {"ß": "ss", "æ": "ae", "Æ": "AE", "ø": "o", "Ø": "O", "ð": "d", "Ð": "D", "þ": "th", "Þ": "TH"}


def to_latin1(s: str) -> str:
    s = "".join(_FOLD.get(c, c) for c in s)
    out = []
    for c in s:
        try:
            c.encode("latin-1")
            out.append(c)
        except UnicodeEncodeError:
            if c in _TRANSLIT:
                out.append(_TRANSLIT[c])
                continue
            d = unicodedata.normalize("NFKD", c)
            out.append("".join(x for x in d if x.isascii() and (x.isalnum() or x in "'-")))
    return "".join(out)


_KEEP = re.compile(r"[^0-9A-Za-zÀ-ÿ'\-?!]")
MAX_CORE = 24            # longest lyric core (before trailing - = # ^ $ marks); Magma rejects > 255


def collapse_repeats(s: str, max_core: int = MAX_CORE) -> str:
    """Held shouts transcribed as one huge token ("wooooo...", "ahahah..."): a character repeated
    3+ times in a row becomes 3, a 2-4 character unit repeated 3+ times becomes 2 repeats, and the
    result is capped at `max_core` characters."""
    s = re.sub(r"(.)\1{3,}", r"\1\1\1", s)
    for n in (2, 3, 4):
        s = re.sub(r"(.{%d})\1{2,}" % n, r"\1\1", s)
    s = re.sub(r"(.)\1{3,}", r"\1\1\1", s)
    return s[:max_core]


def clean_word(raw: str) -> str:
    """One word as it may appear in a lyric: Latin-1, no , . " etc. Keeps ' - ? !
    Run-on repeats are collapsed and the word is capped at MAX_CORE characters."""
    w = to_latin1(raw.strip())
    w = collapse_repeats(_KEEP.sub("", w), 4 * MAX_CORE)
    w = re.sub(r"-{2,}", "-", w).strip("-")
    w = re.sub(r"^'+(?=[A-Za-z]{0,1}$)", "", w)              # stray quote marks
    if w.startswith("'") and not re.match(r"^'(cause|til|bout|em|round|s|n|twas)", w.lower()):
        w = w.lstrip("'")
    w = w.rstrip("'") if not re.search(r"in'$", w.lower()) else w
    # ? and ! only at the end
    tail = ""
    m = re.search(r"[?!]+$", w)
    if m:
        tail = m.group(0)[:1]
        w = w[: m.start()]
    w = w.replace("?", "").replace("!", "")
    if not re.search(r"[A-Za-zÀ-ÿ0-9]", w):
        return ""
    w = w[:MAX_CORE]                       # a run-on / non-lexical token keeps a short sung form
    low = w.lower()
    if low == "i" or re.match(r"^i'(m|ll|d|ve|s)$", low):
        w = "I" + w[1:]
    return w + tail


def expand_numbers(words: list[str]) -> list[str]:
    out = []
    for w in words:
        m = re.fullmatch(r"(\d+)([?!]?)", w)
        if m:
            n = int(m.group(1))
            if 1100 <= n <= 2099 and n % 100 != 0 and len(m.group(1)) == 4:
                txt = number_words(n // 100) + " " + (("oh-" + _ONES[n % 100]) if n % 100 < 10 else number_words(n % 100))
            else:
                txt = number_words(n)
            parts = txt.split()
            parts[-1] += m.group(2)
            out.extend(parts)
        else:
            out.append(re.sub(r"\d", "", w) if re.search(r"[A-Za-z]", w) else w)
    return [w for w in out if w]


def split_words(text: str) -> list[str]:
    raw = re.split(r"\s+", to_latin1(text).replace("/", " "))
    return expand_numbers([w for w in (clean_word(r) for r in raw) if w])


SINGER_TAG = re.compile(r"^(A|B|AB|BA)\s*:\s*", re.I)

LYRICS_TEMPLATE = """# lyrics.txt for {slug} - the exact words, which rb3f aligns to the vocals instead of guessing them.
# Lines starting with # are comments and are ignored.
#
# * one SUNG line per text line (a line usually becomes one or two phrases in the chart);
# * a blank line between sections (verse, chorus...); [Chorus]-style lines are ignored too;
# * write the words as sung: repeated choruses in full, "ooh" / "yeah" where they are sung;
# * numbers are spelled out automatically; punctuation is dropped (? and ! are kept);
# * a line that is spoken rather than sung: start it with >
# * duets (two singers trading lines): start a line with A: (the lead singer) or B: (the second
#   singer); AB: for a line both sing. Untagged lines belong to A.
#
# Then run:  rb3f vocals {slug} --chart
"""


_LABEL = re.compile(r"^[\(\[{]?\s*(intro|verse|pre[- ]?chorus|post[- ]?chorus|chorus|bridge|hook|outro|refrain|"
                    r"interlude|break|instrumental|solo|coda|tag|breakdown|drop|vamp|spoken|ad[- ]?libs?)"
                    r"\b[\s\d:.#\-]*[\)\]}]?\s*:?\s*$", re.I)
# repeat marks at the end of a line: x2, 2x, (x2), [x3], (repeat), [repeat 2x]
_REPEAT = re.compile(r"(?:^|\s)(?:[\(\[]\s*(?:x\s*\d+|\d+\s*x|repeat(?:\s*\d+\s*x?)?)\s*[\)\]]|x\d+|\d+x)\s*$", re.I)


def _plain(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", to_latin1(s).lower())


def read_lyrics_txt(path: str | Path, artist: str | None = None, title: str | None = None,
                    report: dict | None = None) -> list[dict]:
    """lyrics.txt -> [{"words": [...], "stanza_start": bool, "spoken", "singer", "dropped_tokens"}],
    one entry per non-empty line. `#` lines are comments; lines in [brackets] are annotations and
    start a new stanza; a line starting with `>` marks a spoken line; `A:` / `B:` / `AB:` at the
    start names the singer in a duet (`singer` None when untagged)."""
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    out, new_stanza = [], True
    rep = report if report is not None else {}
    for k in ("section_labels", "name_lines", "repeat_marks"):
        rep.setdefault(k, 0)
    names = {_plain(x) for x in (artist, title) if x}
    if artist and title:
        names |= {_plain(f"{title} {artist}"), _plain(f"{title} by {artist}"), _plain(f"{artist} {title}")}
    for ln in lines:
        s = ln.strip()
        if s.startswith("#"):
            continue
        if not s:
            new_stanza = True
            continue
        if re.fullmatch(r"\[.*\]", s) or _LABEL.match(s):
            rep["section_labels"] += 0 if re.fullmatch(r"\[.*\]", s) else 1
            new_stanza = True                 # pasted section labels (Chorus:, (Verse 2), Bridge ...)
            continue
        if names and _plain(s) in names:
            rep["name_lines"] += 1            # a pasted artist / title line, not sung
            continue
        m_rep = _REPEAT.search(s)
        if m_rep:
            rep["repeat_marks"] += 1          # "x2" etc. are not expanded: write the repeat out
            s = s[:m_rep.start()].strip()
            if not s:
                continue
        singer = None
        m = SINGER_TAG.match(s)
        if m:
            singer = "AB" if m.group(1).upper() in ("AB", "BA") else m.group(1).upper()
            s = s[m.end():]
        spoken = s.startswith(">")
        s = s.lstrip(">").strip()
        words = split_words(s)
        # tokens with letters but no Latin-1 form (scripts we cannot transliterate): counted, not kept
        dropped = sum(1 for r in re.split(r"\s+", s) if r and any(c.isalpha() for c in r) and not split_words(r))
        if words or dropped:
            out.append({"words": words, "stanza_start": new_stanza, "spoken": spoken, "dropped_tokens": dropped,
                        "singer": singer})
            new_stanza = False
    return out


def ctc_text(word: str) -> str:
    """Upper-case letters and apostrophes only (the wav2vec2 960h vocabulary)."""
    s = "".join(_CTC_EXTRA.get(c, _TRANSLIT.get(c, c)) for c in word)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if c.isascii())
    return re.sub(r"[^A-Z']", "", s.upper())


# ----------------------------------------------------------------------------- RB3 tokens
def capitalize_first(tok: str) -> str:
    for i, c in enumerate(tok):
        if c.isalpha():
            return tok[:i] + c.upper() + tok[i + 1:]
    return tok


def syllable_tokens(pieces: list[tuple[str, str]]) -> list[str]:
    """[(piece, joiner)] from syllables.word_pieces -> lyric tokens without talky suffixes."""
    return [p + j for p, j in pieces]


def strip_for_compare(tok: str) -> str:
    """Normalised core of a lyric token (for comparisons in evaluation, never printed)."""
    return re.sub(r"[^a-z']", "", (tok or "").lower())


def decapitalize_sentence_starts(words: list[str], sentence_start: list[bool]) -> list[str]:
    """ASR capitalises sentence starts; RB3 phrases do not follow ASR sentences. Lower-case a
    capitalised word at an ASR sentence start when the same word also occurs in lower case
    elsewhere (so proper nouns, which never appear lower-cased, keep their capital)."""
    lower_seen = {w for w in words if w and w[0].islower()}
    out = []
    for w, st in zip(words, sentence_start):
        if st and w[:1].isupper() and not re.match(r"^I('|$|\?|!)", w):
            lw = w[0].lower() + w[1:]
            letters = re.sub(r"[^A-Za-z]", "", w)
            if lw in lower_seen or (letters[1:].islower() and len(letters) <= 3) or not letters[1:]:
                w = lw
            elif letters[1:].islower() and lw.rstrip("?!") in {x.rstrip("?!") for x in lower_seen}:
                w = lw
        out.append(w)
    return out
