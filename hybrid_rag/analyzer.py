"""Text analysis: tokenization, stopword removal, and lightweight stemming.

The whole engine is stdlib-only on purpose -- the retrieval math is the point of
the project, so there is nothing to install and nothing to download at import
time. Every index in this package consumes the token stream produced here, which
keeps the query side and the document side analyzed identically.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be because
    been before being below between both but by can cannot could couldn't did didn't
    do does doesn't doing don't down during each few for from further had hadn't has
    hasn't have haven't having he her here hers herself him himself his how i if in
    into is isn't it its itself let's me more most mustn't my myself no nor not of
    off on once only or other ought our ours ourselves out over own same shan't she
    should shouldn't so some such than that the their theirs them themselves then
    there these they this those through to too under until up very was wasn't we
    were weren't what when where which while who whom why with won't would wouldn't
    you your yours yourself yourselves
    """.split()
)

# Suffix rules applied longest-first. This is a deliberately conservative
# Porter-style trim: it collapses the plural/tense variants that hurt lexical
# recall without the aggressive stem collisions of a full stemmer.
_SUFFIX_RULES: Sequence[tuple[str, str, int]] = (
    ("ational", "ate", 3),
    ("iveness", "ive", 3),
    ("fulness", "ful", 3),
    ("ousness", "ous", 3),
    ("ization", "ize", 3),
    ("tional", "tion", 3),
    ("ations", "ate", 3),
    ("ingly", "", 4),
    ("edly", "", 4),
    ("ness", "", 3),
    ("ing", "", 4),
    ("ies", "y", 3),
    ("ied", "y", 3),
    ("ses", "s", 3),
    ("ers", "", 4),
    ("er", "", 4),
    ("est", "", 4),
    ("ed", "", 4),
    ("es", "", 4),
    ("s", "", 3),
)

# Suffixes stack ("rankings" -> "ranking" -> "rank"), so rules are re-applied
# until the token stops changing; three passes is well past any real word.
_MAX_STEM_PASSES = 3


def _stem_once(token: str) -> str:
    """Apply at most one suffix rule to ``token``."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix, replacement, min_stem in _SUFFIX_RULES:
        if suffix == "s" and token.endswith("ss"):
            # "less", "process", "access" are not plurals.
            return token
        if token.endswith(suffix):
            stem_part = token[: len(token) - len(suffix)]
            if len(stem_part) >= min_stem:
                candidate = stem_part + replacement
                # Collapse a doubled consonant left by "-ed"/"-ing" removal
                # ("shipped" -> "shipp" -> "ship") but keep real doubles ("less").
                if (
                    len(candidate) > 2
                    and candidate[-1] == candidate[-2]
                    and candidate[-1] not in "sl"
                ):
                    candidate = candidate[:-1]
                return candidate
    return token


def stem(token: str) -> str:
    """Trim inflectional suffixes from ``token`` until nothing more applies.

    ``min_stem`` in each rule is the shortest stem we are willing to leave
    behind, so short words ("is", "bus", "ties") are not mangled into noise.

    The rule set is inflectional on purpose and rules are applied to a fixpoint,
    which makes the result idempotent: ``stem(stem(word)) == stem(word)``. That
    property matters because a word that stemmed differently on a second pass
    ("rankings" -> "ranking" -> "rank") would split a single term across the
    query and document sides of the index and silently lose matches.
    """
    for _ in range(_MAX_STEM_PASSES):
        stemmed = _stem_once(token)
        if stemmed == token:
            return token
        token = stemmed
    return token


def tokenize(text: str) -> List[str]:
    """Lowercase ``text`` and split it into word tokens."""
    return TOKEN_RE.findall(text.lower())


def analyze(
    text: str,
    *,
    remove_stopwords: bool = True,
    use_stemming: bool = True,
) -> List[str]:
    """Turn raw text into the token stream the indexes are built from."""
    tokens = tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if use_stemming:
        tokens = [stem(t) for t in tokens]
    return tokens


def analyze_all(texts: Iterable[str], **kwargs) -> List[List[str]]:
    """Analyze a batch of texts, preserving order."""
    return [analyze(text, **kwargs) for text in texts]


def split_sentences(text: str) -> List[str]:
    """Split ``text`` into sentences on terminal punctuation and newlines."""
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip())
    return [p.strip() for p in parts if p and p.strip()]
