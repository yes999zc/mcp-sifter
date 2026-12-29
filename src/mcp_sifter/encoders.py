"""Pluggable encoder abstraction (Phase 1B ready) and pure-CPU retrieval encoders.

Core dependencies are strictly numpy + scipy (zero GPU/MLX/torch imports).
To plug in an open-weight dense embedding model or local Qwen3-4B (MLX) encoder
in Phase 1B, subclass `BaseEncoder` and implement `encode_documents` (and
optionally `encode_queries`).
"""

from __future__ import annotations

import collections
import math
import re
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def tokenize(text: str) -> list[str]:
    """Deterministic alphanumeric tokenizer with camelCase splitting."""
    if not text:
        return []
    expanded = _CAMEL_RE.sub(" ", text)
    return _TOKEN_RE.findall(expanded.lower())


def extract_ngrams(tokens: Sequence[str], ngram_range: tuple[int, int] = (1, 2)) -> list[str]:
    """Generate word n-grams within `ngram_range`."""
    min_n, max_n = ngram_range
    out: list[str] = []
    n_tok = len(tokens)
    for n in range(min_n, max_n + 1):
        if n == 1:
            out.extend(tokens)
        elif n <= n_tok:
            out.extend(" ".join(tokens[i : i + n]) for i in range(n_tok - n + 1))
    return out


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows of a 2D array safely."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


class BaseEncoder(ABC):
    """Pluggable dense text encoder interface for `mcp-sifter`.

    Phase 1A ships `TfidfSvdEncoder` (pure CPU).
    Phase 1B models (e.g., unmodified Qwen3-4B MLX or open-weight embedding models)
    implement this interface without changing `OnlineRidgeWhitener`, `ConformalPruner`,
    or `SifterRouter`.
    """

    name: str = "base"

    @property
    @abstractmethod
    def dim(self) -> int:
        """Output embedding dimensionality."""

    def fit(self, corpus: Sequence[str]) -> "BaseEncoder":
        """Optional corpus fitting step (no-op for pre-trained dense encoders)."""
        return self

    @abstractmethod
    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Encode catalog tool texts into an L2-normalized `(N, dim)` float64 array."""

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Encode user/agent queries into an L2-normalized `(Q, dim)` float64 array."""
        return self.encode_documents(queries)

    @staticmethod
    def cosine_similarity(query_vecs: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
        """Compute exact cosine similarity matrix `(Q, N)` for L2-normalized vectors."""
        q = l2_normalize_rows(query_vecs)
        d = l2_normalize_rows(doc_vecs)
        return q @ d.T


class TfidfSvdEncoder(BaseEncoder):
    """Pure-CPU sublinear TF-IDF + Truncated SVD dense encoder (numpy + scipy only).

    Produces deterministic, L2-normalized dense embeddings that expose real
    common-mode anisotropy on raw MCP catalogs and allow exact online ridge
    whitening in the same vector geometry as neural encoders.
    """

    def __init__(
        self,
        *,
        n_components: int = 256,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        max_features: int | None = 20000,
        sublinear_tf: bool = True,
        svd_power: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.name = f"tfidf_svd_{n_components}"
        self.n_components = int(n_components)
        self.ngram_range = ngram_range
        self.min_df = int(min_df)
        self.max_features = max_features
        self.sublinear_tf = bool(sublinear_tf)
        self.svd_power = float(svd_power)
        self.seed = int(seed)

        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.empty(0, dtype=np.float64)
        self.components_: np.ndarray = np.empty((0, 0), dtype=np.float64)  # (V, D)
        self.singular_values_: np.ndarray = np.empty(0, dtype=np.float64)
        self._fitted = False

    @property
    def dim(self) -> int:
        if not self._fitted:
            return self.n_components
        return int(self.components_.shape[1])

    def _build_tfidf_matrix(self, texts: Sequence[str], *, fit_vocab: bool) -> sparse.csr_matrix:
        n_docs = len(texts)
        if fit_vocab:
            df_counts: collections.Counter[str] = collections.Counter()
            doc_term_counts: list[collections.Counter[str]] = []
            for text in texts:
                grams = extract_ngrams(tokenize(text), self.ngram_range)
                tc = collections.Counter(grams)
                doc_term_counts.append(tc)
                for term in tc:
                    df_counts[term] += 1

            # Deterministic vocabulary ordering (by df descending, then lexicographic)
            filtered = [
                (term, df)
                for term, df in df_counts.items()
                if df >= self.min_df
            ]
            filtered.sort(key=lambda kv: (-kv[1], kv[0]))
            if self.max_features is not None and len(filtered) > self.max_features:
                filtered = filtered[: self.max_features]

            self.vocab_ = {term: idx for idx, (term, _) in enumerate(filtered)}
            n_vocab = len(self.vocab_)
            dfs = np.array([df for _, df in filtered], dtype=np.float64)
            # Smooth standard IDF
            self.idf_ = np.log((1.0 + n_docs) / (1.0 + dfs)) + 1.0
        else:
            n_vocab = len(self.vocab_)
            doc_term_counts = [
                collections.Counter(extract_ngrams(tokenize(text), self.ngram_range))
                for text in texts
            ]

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        vocab = self.vocab_
        idf = self.idf_

        for r, tc in enumerate(doc_term_counts):
            if not tc:
                continue
            r_cols: list[int] = []
            r_vals: list[float] = []
            for term, count in tc.items():
                col = vocab.get(term)
                if col is None:
                    continue
                tf = (1.0 + math.log(count)) if self.sublinear_tf else float(count)
                r_cols.append(col)
                r_vals.append(tf * float(idf[col]))
            if r_vals:
                norm = math.sqrt(sum(v * v for v in r_vals))
                inv_norm = 1.0 / max(norm, 1e-12)
                rows.extend([r] * len(r_cols))
                cols.extend(r_cols)
                vals.extend(v * inv_norm for v in r_vals)

        return sparse.csr_matrix(
            (np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
            shape=(n_docs, n_vocab),
            dtype=np.float64,
        )

    def fit(self, corpus: Sequence[str]) -> "TfidfSvdEncoder":
        if not corpus:
            raise ValueError("Cannot fit TfidfSvdEncoder on an empty corpus.")
        tfidf = self._build_tfidf_matrix(corpus, fit_vocab=True)
        n_docs, n_vocab = tfidf.shape
        if n_vocab == 0:
            raise ValueError("Empty vocabulary after tokenizing corpus.")

        k = min(self.n_components, n_docs - 1, n_vocab - 1) if min(n_docs, n_vocab) > 1 else 1
        k = max(1, k)

        if n_docs <= 2500:
            # Exact dense Gram eigendecomposition: fast (<0.15s for N=1010) and 100% deterministic.
            gram = (tfidf @ tfidf.T).toarray()
            gram = 0.5 * (gram + gram.T)
            eigvals, eigvecs = np.linalg.eigh(gram)
            # Sort descending
            order = np.argsort(eigvals)[::-1][:k]
            top_vals = np.maximum(eigvals[order], 0.0)
            s = np.sqrt(top_vals)
            u = eigvecs[:, order]
            # Filter numerically zero singular values
            valid = s > 1e-10
            if not np.any(valid):
                valid[0] = True
                s[0] = 1.0
            s = s[valid]
            u = u[:, valid]
            # Right singular vectors V = T^T U Sigma^{-1}
            vt_t = tfidf.T @ u
            v = vt_t / s[None, :]
        else:
            rng = np.random.default_rng(self.seed)
            v0 = rng.standard_normal(min(n_docs, n_vocab))
            u, s, vt = svds(tfidf, k=k, v0=v0)
            order = np.argsort(s)[::-1]
            s = s[order]
            v = vt[order].T
            valid = s > 1e-10
            s = s[valid]
            v = v[:, valid]

        # Deterministic sign canonicalization per singular vector
        max_abs_rows = np.argmax(np.abs(v), axis=0)
        signs = np.sign(v[max_abs_rows, np.arange(v.shape[1])])
        signs[signs == 0.0] = 1.0
        v = v * signs[None, :]

        # Store V (right singular vectors) in float32 to keep peak RAM compact (<350 MiB)
        if self.svd_power != 1.0:
            scale = np.power(np.maximum(s, 1e-12), self.svd_power - 1.0)
            self.components_ = (v * scale[None, :]).astype(np.float32, copy=False)
        else:
            self.components_ = v.astype(np.float32, copy=False)
        self.singular_values_ = s
        self._fitted = True
        return self

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdEncoder must be fitted before encoding.")
        if not texts:
            return np.empty((0, self.dim), dtype=np.float64)
        tfidf = self._build_tfidf_matrix(texts, fit_vocab=False)
        projected = tfidf @ self.components_
        return l2_normalize_rows(np.asarray(projected, dtype=np.float64))


class BM25Scorer:
    """Pure-CPU Okapi BM25 lexical scorer built on numpy + scipy.sparse."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.empty(0, dtype=np.float64)
        self._doc_term_bm25: sparse.csr_matrix | None = None
        self.n_docs_: int = 0

    def fit(self, documents: Sequence[str]) -> "BM25Scorer":
        n_docs = len(documents)
        if n_docs == 0:
            raise ValueError("Cannot fit BM25Scorer on an empty corpus.")
        self.n_docs_ = n_docs

        df_counts: collections.Counter[str] = collections.Counter()
        tokenized_docs: list[list[str]] = []
        lengths = np.zeros(n_docs, dtype=np.float64)

        for i, doc in enumerate(documents):
            toks = tokenize(doc)
            tokenized_docs.append(toks)
            lengths[i] = len(toks)
            for t in set(toks):
                df_counts[t] += 1

        avgdl = float(np.mean(lengths)) if n_docs > 0 else 1.0
        avgdl = max(avgdl, 1e-9)

        terms_sorted = sorted(df_counts.keys())
        self.vocab_ = {t: idx for idx, t in enumerate(terms_sorted)}
        dfs = np.array([df_counts[t] for t in terms_sorted], dtype=np.float64)
        # Non-negative Robertson-Sparck Jones IDF
        self.idf_ = np.log(1.0 + (n_docs - dfs + 0.5) / (dfs + 0.5))

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        k1 = self.k1
        b = self.b
        vocab = self.vocab_
        idf = self.idf_

        for r, toks in enumerate(tokenized_docs):
            if not toks:
                continue
            dl_norm = 1.0 - b + b * (lengths[r] / avgdl)
            tc = collections.Counter(toks)
            for term, tf in tc.items():
                c = vocab[term]
                score_w = float(idf[c]) * ((tf * (k1 + 1.0)) / (tf + k1 * dl_norm))
                rows.append(r)
                cols.append(c)
                vals.append(score_w)

        self._doc_term_bm25 = sparse.csr_matrix(
            (np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
            shape=(n_docs, len(vocab)),
            dtype=np.float64,
        )
        return self

    def score_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Return BM25 score matrix of shape `(Q, N_docs)`."""
        if self._doc_term_bm25 is None:
            raise RuntimeError("BM25Scorer must be fitted before scoring.")
        n_q = len(queries)
        if n_q == 0:
            return np.empty((0, self.n_docs_), dtype=np.float64)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        vocab = self.vocab_
        for r, q in enumerate(queries):
            tc = collections.Counter(tokenize(q))
            for term, tf in tc.items():
                c = vocab.get(term)
                if c is not None:
                    rows.append(r)
                    cols.append(c)
                    vals.append(float(tf))

        q_mat = sparse.csr_matrix(
            (np.array(vals, dtype=np.float64), (np.array(rows, dtype=np.int32), np.array(cols, dtype=np.int32))),
            shape=(n_q, len(vocab)),
            dtype=np.float64,
        )
        scores = (q_mat @ self._doc_term_bm25.T).toarray()
        return np.asarray(scores, dtype=np.float64)
