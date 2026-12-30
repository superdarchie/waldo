"""Split words into sung syllables.

* syllable **count** from CMUdict 0.7b (vowel phones; the copy shipped with Onyx), falling back
  to a vowel-group heuristic for out-of-vocabulary words;
* **where** to break the spelling from pyphen (Hunspell en_US patterns, left=1/right=1),
  reconciled with the count: extra pyphen pieces are merged, missing breaks are added
  between vowel groups (V.CV / VC.CV rule).

`split_word("hello") -> ["hel", "lo"]`. Apostrophes and literal hyphens are kept inside pieces.
"""
from __future__ import annotations

import functools
import re
import unicodedata

from rb3f.vocals.common import CMUDICT

VOWELS = "aeiouy"
_word_re = re.compile(r"[^a-z']")


@functools.lru_cache(maxsize=1)
def cmudict() -> dict[str, int]:
    """WORD (upper case) -> syllable count of its first pronunciation."""
    out: dict[str, int] = {}
    try:
        with open(CMUDICT, encoding="latin-1") as f:
            for line in f:
                if not line or line.startswith(";;;"):
                    continue
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                w = parts[0]
                if w.endswith(")"):
                    continue
                out[w] = sum(1 for ph in parts[1:] if ph[-1].isdigit())
    except FileNotFoundError:
        pass
    return out


@functools.lru_cache(maxsize=16)
def _pyphen(lang: str = "en_US"):
    try:
        import pyphen

        if lang not in pyphen.LANGUAGES:
            return None
        return pyphen.Pyphen(lang=lang, left=1, right=1)
    except Exception:
        return None


def is_english(lang: str | None) -> bool:
    return not lang or lang.lower().startswith("en")


def _fold(s: str) -> str:
    """Same-length accent fold (é -> e) so vowel positions stay valid indices into the word."""
    out = []
    for c in s:
        d = unicodedata.normalize("NFKD", c)[:1]
        out.append(d if d and d.isascii() else c)
    return "".join(out)


def heuristic_count(w: str) -> int:
    w = _word_re.sub("", w.lower()).replace("'", "")
    if not w:
        return 0
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if n > 1 and w.endswith("e") and not w.endswith(("le", "ee", "ye")) and not re.search(r"[aeiouy]e$", w[:-1] + "e"[:0]):
        n -= 1                      # silent final e (make, time); keep "able", "free"
    if n > 1 and re.search(r"[^aeiouy]es$|[^aeiouy]ed$", w) and not re.search(r"(t|d)ed$|(s|z|x|ch|sh|c|g)es$", w):
        n -= 1                      # "makes", "liked"
    return max(1, n)


def syllable_count(word: str, lang: str | None = None) -> int:
    if not is_english(lang):
        # other languages: one syllable per vowel group (CMUdict / English silent-e rules would be
        # wrong). Approximate, like the recognised text it is applied to.
        return max(1, len(re.findall(r"[aeiouy]+", _fold(word).lower()))) if re.search(r"[A-Za-z]", _fold(word)) else 0
    key = re.sub(r"[^A-Za-z']", "", word).upper()
    if not key:
        return 0
    d = cmudict()
    if key in d:
        return max(1, d[key])
    if key.replace("'", "") in d:
        return max(1, d[key.replace("'", "")])
    # common sung contractions / -in' forms
    if key.endswith("IN'") and key[:-1] + "G" in d:
        return max(1, d[key[:-1] + "G"])
    return heuristic_count(word)


def _vowel_groups(s: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in re.finditer(r"[aeiouy]+", _fold(s).lower())]


def _split_by_rule(piece: str, k: int) -> list[str]:
    """Split one spelling piece into k parts between vowel groups (V.CV, VC.CV)."""
    g = _vowel_groups(piece)
    if len(g) < 2 or k < 2:
        return [piece]
    cuts = []
    for (a0, a1), (b0, _b1) in zip(g, g[1:]):
        cons = b0 - a1
        if cons <= 1:
            cuts.append(a1)                 # V.CV (or V.V hiatus)
        else:
            cuts.append(a1 + cons // 2)     # VC.CV
    # choose k-1 cuts spread evenly over the candidate list
    if len(cuts) > k - 1:
        step = len(cuts) / (k - 1)
        cuts = [cuts[min(len(cuts) - 1, int(i * step + step / 2))] for i in range(k - 1)]
        cuts = sorted(set(cuts))
    out, prev = [], 0
    for c in cuts:
        if 0 < c < len(piece) and c > prev:
            out.append(piece[prev:c])
            prev = c
    out.append(piece[prev:])
    return [o for o in out if o]


def _has_vowel(s: str) -> bool:
    return bool(re.search(r"[aeiouyAEIOUY]", _fold(s)))


def split_word(word: str, count: int | None = None, lang: str | None = None) -> list[str]:
    """Spelling pieces of one word (no hyphen marks added). Literal hyphens are split points
    handled by the caller; here they stay inside the piece they follow."""
    if not word:
        return []
    k = count if count is not None else syllable_count(word, lang)
    if k <= 1 or len(re.sub(r"[^A-Za-z]", "", _fold(word))) <= 2:
        return [word]
    pieces = [word]
    py = _pyphen("en_US" if is_english(lang) else lang.split("_")[0].lower())
    if py is not None:
        pieces = [p for p in py.inserted(word, hyphen="\x00").split("\x00") if p]
    # merge pieces without a vowel into a neighbour ("rhythm" -> rhy thm)
    i = 0
    while len(pieces) > 1 and i < len(pieces):
        if not _has_vowel(pieces[i]):
            j = i - 1 if i > 0 else i + 1
            a, b = sorted((i, j))
            pieces[a:b + 1] = [pieces[a] + pieces[b]]
            i = 0
            continue
        i += 1
    # too many pieces: merge the pair whose join has the fewest vowel groups (e.g. silent -e)
    while len(pieces) > k:
        best, best_cost = 0, None
        for j in range(len(pieces) - 1):
            cost = len(_vowel_groups(pieces[j] + pieces[j + 1])) * 10 + len(pieces[j] + pieces[j + 1])
            if best_cost is None or cost < best_cost:
                best, best_cost = j, cost
        pieces[best:best + 2] = [pieces[best] + pieces[best + 1]]
    # contractions sung on their own syllable (Rock Band: "Should- n't", "It- 'd", "Could- n't- 've")
    if len(pieces) < k and "'" in word:
        for m in re.finditer(r"(n't|'d|'ve|'ll|'re)(?=($|n't|'d|'ve|'ll|'re))", word, re.I):
            if len(pieces) >= k:
                break
            cut = m.start()
            pos = 0
            for pi, pc in enumerate(pieces):
                if pos < cut < pos + len(pc):
                    pieces[pi:pi + 1] = [pc[:cut - pos], pc[cut - pos:]]
                    break
                pos += len(pc)
    # too few: split the piece with most vowel groups
    guard = 0
    while len(pieces) < k and guard < 10:
        guard += 1
        j = max(range(len(pieces)), key=lambda q: (len(_vowel_groups(pieces[q])), len(pieces[q])))
        if len(_vowel_groups(pieces[j])) < 2:
            break
        sub = _split_by_rule(pieces[j], 2)
        if len(sub) < 2:
            break
        pieces[j:j + 1] = sub
    return pieces


def word_pieces(word: str, lang: str | None = None) -> list[tuple[str, str]]:
    """[(piece, joiner)]: joiner is '-' (sung syllable join), '=' (literal hyphen) or '' (end)."""
    parts = [x for x in word.split("-") if x]
    out: list[tuple[str, str]] = []
    for pi, part in enumerate(parts):
        sub = split_word(part, lang=lang)
        for si, s in enumerate(sub):
            last_sub = si == len(sub) - 1
            last_part = pi == len(parts) - 1
            out.append((s, "" if (last_sub and last_part) else ("=" if last_sub else "-")))
    return out
