"""A per-question passage corpus with BM25 search, and the search/read tools over it.

The benchmarks use fixed corpora so runs are reproducible: for HotpotQA each
question comes with ten paragraphs (two gold, eight distractors), and the
researcher has to find and combine the right ones. Search is Okapi BM25 over
title plus text, implemented here because the corpora are tiny (tens of
passages) and the scoring rules matter enough to pin down in tests.

IDF uses the Lucene form, ``log(1 + (N - n + 0.5) / (n + 0.5))``, not the
classic Robertson form ``log((N - n + 0.5) / (n + 0.5))``. With N = 10
passages the classic form goes negative for any term in six or more of them,
so a query word that is common in the corpus would push the matching passages
below ones that don't contain it at all. The Lucene form is always positive
and shrinks towards zero for terms found everywhere.

Tokenization is deliberately plain (NFKC, lowercase, runs of letters and
digits, a short stopword list, no stemming), so a hit can always be explained
by looking at the words.
"""

# No `from __future__ import annotations` here: the tools below are defined inside
# `corpus_tools` and their Annotated hints close over `max_k`, which string
# annotations could not resolve.

import difflib
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mas.errors import ToolError
from mas.tools.base import Tool, tool

_TOKEN_RE = re.compile(r"[^\W_]+")
# Split after ., ! or ? followed by whitespace and an uppercase letter, digit or quote.
# Good enough for encyclopedic text; HotpotQA ships its own sentence splits anyway.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")

_STOPWORD_TEXT = """a an and are as at be been being but by did do does for from had has have he
her his how i if in into is it its of on or she so than that the their them then there these
they this those to was we were what when where which who whom whose why will with would you"""
STOPWORDS: frozenset[str] = frozenset(_STOPWORD_TEXT.split())

SNIPPET_CHARS = 240


def tokenize(text: str) -> list[str]:
    """Lowercased word and number tokens with stopwords removed."""
    norm = unicodedata.normalize("NFKC", text).casefold()
    return [t for t in _TOKEN_RE.findall(norm) if t not in STOPWORDS]


def split_sentences(text: str) -> tuple[str, ...]:
    """A simple sentence splitter for passages that don't come with their own."""
    parts = (s.strip() for s in _SENTENCE_RE.split(text.strip()))
    return tuple(s for s in parts if s)


class Passage(BaseModel):
    """One searchable unit: a paragraph with a title, split into sentences.

    `sentences` defaults to a split of `text`. When a dataset provides its own
    split (HotpotQA does, and its supporting facts are sentence indices), pass
    it so sentence numbers in the read tool match the gold labels.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[\w.:-]+$")
    title: str = ""
    text: str = ""
    sentences: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _fill(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        sentences = data.get("sentences")
        text = data.get("text")
        if sentences and not text:
            data["text"] = " ".join(s.strip() for s in sentences)
        elif text and not sentences:
            data["sentences"] = split_sentences(text)
        return data

    @field_validator("sentences")
    @classmethod
    def _clean_sentences(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(s.strip() for s in v)

    @model_validator(mode="after")
    def _not_empty(self) -> "Passage":
        if not (self.title.strip() or self.text.strip()):
            raise ValueError(f"passage {self.id!r} has neither a title nor text")
        return self


class SearchHit(BaseModel):
    """A ranked search result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: int
    passage_id: str
    title: str
    score: float
    snippet: str
    matched_terms: tuple[str, ...]


class Corpus:
    """An in-memory BM25 index over a small set of passages.

    Args:
        passages: The passages; ids must be unique.
        k1: Term-frequency saturation. 1.2 is the Lucene default.
        b: Length normalisation, 0 (none) to 1 (full). 0.75 is the Lucene default.
    """

    def __init__(self, passages: Iterable[Passage], *, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1}")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be in [0, 1], got {b}")
        self.k1 = k1
        self.b = b
        self.passages: tuple[Passage, ...] = tuple(passages)
        if not self.passages:
            raise ValueError("a corpus needs at least one passage")
        self._by_id: dict[str, int] = {}
        for i, p in enumerate(self.passages):
            if p.id in self._by_id:
                raise ValueError(f"duplicate passage id {p.id!r}")
            self._by_id[p.id] = i
        self._tf: list[Counter[str]] = [
            Counter(tokenize(f"{p.title} {p.text}")) for p in self.passages
        ]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg_len = (sum(self._len) / len(self._len)) or 1.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(self.passages)
        self._idf = {t: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return len(self.passages)

    def idf(self, term: str) -> float:
        """IDF of an already-tokenized term; 0.0 for a term not in the corpus."""
        return self._idf.get(term, 0.0)

    def scores(self, query: str) -> list[float]:
        """BM25 score of every passage, in corpus order. Repeated query words count once."""
        terms = list(dict.fromkeys(tokenize(query)))
        out = []
        for tf, length in zip(self._tf, self._len, strict=True):
            norm = self.k1 * (1.0 - self.b + self.b * length / self._avg_len)
            s = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1.0) / (f + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """The top `k` passages with a positive score, best first; ties keep corpus order."""
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        scores = self.scores(query)
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
        terms = set(tokenize(query))
        hits = []
        for rank, i in enumerate(order[:k], start=1):
            p = self.passages[i]
            hits.append(
                SearchHit(
                    rank=rank,
                    passage_id=p.id,
                    title=p.title,
                    score=round(scores[i], 4),
                    snippet=self._snippet(p, terms),
                    matched_terms=tuple(sorted(terms & self._tf[i].keys())),
                )
            )
        return hits

    def get(self, ref: str) -> Passage:
        """Look a passage up by id, then by title (case and spacing ignored).

        Raises `KeyError` with up to three close matches in the message.
        """
        if ref in self._by_id:
            return self.passages[self._by_id[ref]]
        key = _norm_title(ref)
        for p in self.passages:
            if p.title and _norm_title(p.title) == key:
                return p
        names = [p.id for p in self.passages] + [p.title for p in self.passages if p.title]
        close = difflib.get_close_matches(ref, names, n=3, cutoff=0.5)
        hint = f" Did you mean: {', '.join(repr(c) for c in close)}?" if close else ""
        raise KeyError(f"no passage with id or title {ref!r}.{hint}")

    def _snippet(self, p: Passage, terms: set[str]) -> str:
        # The sentence whose query terms carry the most IDF; the first sentence if none match.
        sentences = p.sentences or (p.text,)
        best, best_score = sentences[0], 0.0
        for s in sentences:
            score = sum(self.idf(t) for t in terms & set(tokenize(s)))
            if score > best_score:
                best, best_score = s, score
        return _shorten(best, SNIPPET_CHARS)


def _norm_title(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def _shorten(s: str, limit: int) -> str:
    if len(s) <= limit:
        return s
    cut = s[: limit - 3].rsplit(" ", 1)[0]
    return cut + "..."


def format_hits(query: str, hits: Sequence[SearchHit]) -> str:
    """Search results as compact text for the model (cheaper in tokens than JSON)."""
    if not hits:
        return f"No passages matched {query!r}. Try other keywords, such as names or key nouns."
    lines = []
    for h in hits:
        title = f" {h.title}" if h.title else ""
        lines.append(f"{h.rank}. [{h.passage_id}]{title} (score {h.score:.2f})\n   {h.snippet}")
    return "\n".join(lines)


def format_passage(p: Passage) -> str:
    """A passage with numbered sentences, so answers can cite ``[id] sentence n``."""
    head = f"[{p.id}] {p.title}".rstrip()
    body = "\n".join(f"({i}) {s}" for i, s in enumerate(p.sentences)) or p.text
    return f"{head}\n{body}"


def corpus_tools(corpus: Corpus, *, max_k: int = 10) -> list[Tool]:
    """The `search` and `read` tools over one corpus.

    Built per question: each HotpotQA item gets its own corpus and its own pair
    of tools, so nothing leaks between items.
    """
    if max_k < 1:
        raise ValueError(f"max_k must be >= 1, got {max_k}")

    @tool
    def search(
        query: Annotated[str, Field(min_length=1, max_length=500)],
        k: Annotated[int, Field(ge=1, le=max_k)] = 3,
    ) -> str:
        """Search the passages for a question's evidence. Returns ranked passage ids,
        titles and the best-matching sentence of each. Use `read` to see a whole passage.

        Args:
            query: Keywords to search for, such as names, places, dates or key nouns.
            k: How many results to return.
        """
        if not tokenize(query):
            raise ToolError(
                "empty_query",
                f"the query {query!r} has no searchable words (only stopwords or punctuation)",
            )
        return format_hits(query, corpus.search(query, k))

    @tool
    def read(passage: Annotated[str, Field(min_length=1, max_length=300)]) -> str:
        """Read a whole passage, with its sentences numbered.

        Args:
            passage: The passage id from a search result (e.g. "p3"), or its exact title.
        """
        try:
            return format_passage(corpus.get(passage))
        except KeyError as exc:
            raise ToolError("not_found", exc.args[0]) from None

    return [search, read]
