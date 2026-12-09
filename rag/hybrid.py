"""Keyword (BM25) search and Reciprocal Rank Fusion."""

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"\w+", re.UNICODE)

STOP_WORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "how", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "their", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "whom", "why", "will", "with",
})


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _bm25_tokens(text: str) -> list[str]:
    tokens = tokenize(text)
    filtered = [t for t in tokens if t not in STOP_WORDS]
    return filtered or tokens


def reciprocal_rank_fusion(
    rankings,
    k: int = 60,
    key=lambda item: item.page_content,
    weights: list[float] | None = None,
):
    """Merge several ranked lists. score(d) = sum over lists of weight / (k + rank)."""
    if weights is None:
        weights = [1.0] * len(rankings)
    scores, first_seen = {}, {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            ident = key(item)
            scores[ident] = scores.get(ident, 0.0) + weight / (k + rank)
            first_seen.setdefault(ident, item)
    ordered = sorted(scores, key=lambda ident: scores[ident], reverse=True)
    return [first_seen[ident] for ident in ordered]


class Bm25Index:
    def __init__(self, chunks):
        self.chunks = list(chunks)
        corpus = [_bm25_tokens(chunk.page_content) for chunk in self.chunks]
        self._bm25 = BM25Okapi(corpus) if self.chunks else None

    def search(self, query: str, k: int):
        tokens = _bm25_tokens(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(self.chunks)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in ranked if scores[i] > 0]
