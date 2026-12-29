"""Deterministic linguistic Multi-Clause Query Splitter (`MultiClauseSplitter`).

Decomposes compound multi-tool user requests into atomic sub-clauses without any
benchmark-template regexes, while guarding strictly against false splits on:
  - Noun-phrase enumerations ("fetch A, MX, TXT, and NS records"),
  - Dependent output/reporting tails ("...and return the company name and address",
    "...and give a pass, warn, or fail verdict", "...and advise whether to automate"),
  - Unresolved anaphoric follow-ups ("...and check whether our retry budget covers it").
"""

from __future__ import annotations

import re
from typing import Sequence

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "before", "after", "both", "but",
        "by", "can", "could", "do", "does", "for", "from", "get", "have", "has", "had",
        "here", "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "my",
        "need", "no", "not", "now", "of", "on", "one", "only", "or", "our", "out",
        "please", "plus", "right", "same", "second", "first", "so", "some", "that",
        "the", "their", "them", "then", "there", "these", "this", "those", "to", "too",
        "two", "up", "us", "use", "using", "want", "we", "what", "when", "where",
        "whether", "which", "while", "who", "with", "would", "you", "your", "also",
        "along", "together", "well", "time", "step", "steps", "task", "tasks",
    }
)

# Independent task-initiating action verbs (excludes output/formatting tails)
_ACTION_VERBS: frozenset[str] = frozenset(
    {
        "add", "analyze", "assemble", "assess", "audit", "authenticate", "balance",
        "book", "break", "budget", "build", "calculate", "cancel", "check", "clean",
        "clear", "combine", "compare", "compute", "confirm", "connect", "construct",
        "convert", "count", "crawl", "create", "decode", "decompose", "delete",
        "deploy", "detect", "diagnose", "dim", "divide", "draft", "encode", "enrich",
        "enumerate", "escape", "estimate", "evaluate", "execute", "export", "express",
        "extract", "factor", "fetch", "figure", "file", "filter", "find", "fire",
        "flip", "flush", "forecast", "format", "freeze", "generate", "get", "grab",
        "grade", "harvest", "help", "identify", "inspect", "issue", "judge", "lint",
        "list", "locate", "lock", "look", "lookup", "map", "match", "measure", "merge",
        "mint", "model", "move", "multiply", "neutralize", "normalize", "notarize",
        "nudge", "open", "order", "parse", "perform", "ping", "pit", "play", "poll",
        "post", "predict", "preflight", "prevalidate", "price", "probe", "produce",
        "prove", "pull", "purchase", "purge", "query", "quantify", "rank", "rate",
        "read", "redact", "register", "remove", "reserve", "reset", "resolve",
        "restart", "retrieve", "review", "roll", "rollback", "rotate", "route", "run",
        "sanitize", "scale", "scan", "schedule", "score", "scrape", "screen", "scrub",
        "search", "see", "send", "set", "shift", "show", "sign", "simulate", "size", "sort",
        "space", "split", "spot", "spread", "start", "strip", "submit", "subtract",
        "sum", "swap", "tally", "test", "translate", "transform", "transpose", "turn",
        "unpack", "update", "validate", "verify", "vet", "weigh", "work",
    }
)

# Dependent output / reporting verbs that describe the return value of the SAME tool
_DEPENDENT_OUTPUT_LEADS: frozenset[str] = frozenset(
    {
        "return", "returns", "returning",
        "give", "gives", "giving",
        "output", "outputs", "outputting",
        "report", "reports", "reporting",
        "show", "shows", "showing",
        "display", "displays", "displaying",
        "explain", "explains", "explaining",
        "advise", "advises", "advising",
        "recommend", "recommends", "recommending",
        "tell", "tells", "telling",
        "flag", "flags", "flagging",
        "see", "include", "includes", "including",
    }
)

# Anaphoric pronouns pointing back to the LHS entity when RHS has no fresh target noun
_ANAPHORA_TOKENS: frozenset[str] = frozenset(
    {"it", "its", "them", "their", "theirs", "they"}
)

# Discourse & sentence boundary split patterns (ordered from strongest to weaker conjunctions)
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[a-zA-Z0-9\)\"'`])\s*(?:[;]|[.?!]+(?=\s+[A-Z]))\s*"
)

_DISCOURSE_CONNECTOR_RE = re.compile(
    r"""
    (?:
        [;—]\s*(?:in\s+addition,?\s+|meanwhile,?\s+|also,?\s+|and\s+(?:also\s+|at\s+the\s+same\s+time,?\s+)?)?
      | ,\s*(?:and\s+then|and\s+also|and\s+at\s+the\s+same\s+time|and\s+second(?:ly)?|in\s+addition|meanwhile|then|plus|as\s+well\s+as|along\s+with|followed\s+by|while\s+also)\s+
      | \s+(?:and\s+also|and\s+at\s+the\s+same\s+time|and\s+then|as\s+well\s+as|along\s+with|followed\s+by|while\s+also)\s+
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Strip lightweight meta-framing preambles ("Do two checks: first ...", "1) ...") without matching any fixed benchmark template
_LEADING_PREAMBLE_RE = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+|please\s+|help\s+(?:me|us|our\s+team)\s+)?"
    r"(?:[^:;—]{0,55}?(?:[:—]|\s+-\s+)\s*)?(?:first(?:ly)?[,:\s]+|\(1\)\s+|1[\.\)]\s+)?",
    re.IGNORECASE,
)
_PLAIN_AND_RE = re.compile(r"(?:\s*,\s*|\s+)and\s+", re.IGNORECASE)

_RHS_PLAIN_AND_FILLERS: frozenset[str] = frozenset(
    {"please", "also", "then", "simultaneously"}
)


_WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-']*")


def _tokenize_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _content_tokens(words: Sequence[str]) -> list[str]:
    return [w for w in words if len(w) >= 3 and w not in _STOPWORDS]


class MultiClauseSplitter:
    """Zero-model, deterministic multi-intent query splitter for compound MCP requests."""

    def __init__(
        self,
        *,
        min_content_tokens: int = 3,
        max_clauses: int = 4,
    ) -> None:
        self.min_content_tokens = int(min_content_tokens)
        self.max_clauses = int(max_clauses)

    def _has_action_verb(self, words: Sequence[str]) -> bool:
        for w in words:
            if w in _ACTION_VERBS:
                return True
            if "-" in w:
                dehyph = w.replace("-", "")
                tail = w.rsplit("-", 1)[-1]
                if dehyph in _ACTION_VERBS or tail in _ACTION_VERBS:
                    return True
        return False

    def _is_independent_clause(
        self,
        text: str,
        *,
        is_rhs: bool,
        is_sentence_boundary: bool = False,
    ) -> bool:
        words = _tokenize_words(text)
        if not words:
            return False
        content = _content_tokens(words)
        if len(content) < self.min_content_tokens:
            return False

        # Must carry at least one action predicate
        if not self._has_action_verb(words):
            return False

        if is_rhs:
            # Inspect the first non-filler tokens of the RHS clause
            lead_words = [
                w for w in words[:7]
                if w not in {
                    "please", "also", "then", "second", "secondly", "next", "finally",
                    "after", "that", "in", "addition", "meanwhile", "to", "we", "you",
                    "can", "could", "need", "want", "should", "help", "us", "me",
                }
            ]
            if lead_words:
                lead0 = lead_words[0]
                if is_sentence_boundary:
                    # Across full sentence/semicolon boundaries, only pure return-value verbs
                    # without a fresh independent object ("Return JSON only.") are dependent.
                    if lead0 in {"return", "returns", "output", "outputs", "explain", "advise"} and len(content) < 4:
                        return False
                elif lead0 in _DEPENDENT_OUTPUT_LEADS:
                    return False

            # Guard against cross-clause anaphora ("fetch their registered name", "check if it fits")
            # where an anaphoric pronoun appears in the first 4 RHS tokens BEFORE any RHS antecedent noun!
            early_anaphora = any(w in _ANAPHORA_TOKENS for w in words[:4])
            if early_anaphora:
                return False

        return True

    def _clean_clause(self, span: str, *, strip_preamble: bool) -> str:
        s = span.strip(" \t\r\n,;:-—")
        if strip_preamble:
            # Only strip leading meta-framing if what remains still has >= min_content_tokens
            candidate = _LEADING_PREAMBLE_RE.sub("", s).strip(" \t\r\n,;:-—")
            if len(_content_tokens(_tokenize_words(candidate))) >= self.min_content_tokens:
                s = candidate
        else:
            s = re.sub(r"^(?:second(?:ly)?|next|finally|\(2\)|2[\.\)])[,:\s]+", "", s, flags=re.IGNORECASE).strip()
        return s

    def split(self, query: str) -> list[str]:
        """Split `query` into `1..max_clauses` independent atomic clauses (or `[query]` if single-intent)."""
        raw = (query or "").strip()
        if not raw:
            return []

        # Pass 1: Check explicit multi-sentence / semicolon boundaries
        sent_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(raw) if p.strip()]
        candidate_clauses: list[str] = []

        if len(sent_parts) >= 2:
            # Keep sentence split only if at least 2 parts are genuinely independent action clauses
            valid_sents: list[str] = []
            for idx, sp in enumerate(sent_parts):
                cleaned = self._clean_clause(sp, strip_preamble=(idx == 0))
                if self._is_independent_clause(
                    cleaned,
                    is_rhs=(idx > 0),
                    is_sentence_boundary=(idx > 0),
                ):
                    valid_sents.append(cleaned)
                elif valid_sents:
                    # Merge dependent trailing explanation back onto previous clause
                    valid_sents[-1] = f"{valid_sents[-1]}. {sp.strip()}"
                else:
                    valid_sents.append(sp.strip())
            candidate_clauses = valid_sents
        else:
            candidate_clauses = [raw]

        # Pass 2: Check discourse connectors inside each sentence segment
        final_clauses: list[str] = []
        for seg_idx, seg in enumerate(candidate_clauses):
            pieces = _DISCOURSE_CONNECTOR_RE.split(seg)
            if len(pieces) < 2:
                final_clauses.append(seg)
                continue

            acc = self._clean_clause(pieces[0], strip_preamble=(seg_idx == 0))
            split_happened = False
            for rhs_raw in pieces[1:]:
                rhs_clean = self._clean_clause(rhs_raw, strip_preamble=False)
                if (
                    self._is_independent_clause(acc, is_rhs=False)
                    and self._is_independent_clause(rhs_clean, is_rhs=True)
                    and (len(final_clauses) + 1) < self.max_clauses
                ):
                    final_clauses.append(acc)
                    acc = rhs_clean
                    split_happened = True
                else:
                    # Re-join without losing text when RHS is dependent
                    acc = f"{acc}, and {rhs_raw.strip()}"
            final_clauses.append(acc if split_happened else seg)
            if len(final_clauses) >= self.max_clauses:
                break

        # Pass 3: Plain "and" / ", and" decomposition ONLY when RHS begins directly
        # with a fresh task-initiating action verb (never splitting noun lists like
        # "A, MX, TXT, and NS records" or dependent output tails like "and return JSON").
        expanded_clauses: list[str] = []
        for c_idx, clause_seg in enumerate(final_clauses):
            if len(expanded_clauses) >= self.max_clauses:
                break
            and_parts = _PLAIN_AND_RE.split(clause_seg)
            if len(and_parts) < 2:
                expanded_clauses.append(clause_seg)
                continue

            acc_and = self._clean_clause(and_parts[0], strip_preamble=(c_idx == 0 and len(final_clauses) == 1))
            and_split_ok = False
            for rhs_and_raw in and_parts[1:]:
                rhs_and_clean = self._clean_clause(rhs_and_raw, strip_preamble=False)
                rhs_words = _tokenize_words(rhs_and_clean)
                rhs_non_filler = [w for w in rhs_words[:4] if w not in _RHS_PLAIN_AND_FILLERS]
                lead_tok = rhs_non_filler[0] if rhs_non_filler else ""
                starts_with_verb = bool(lead_tok) and self._has_action_verb([lead_tok]) and (lead_tok not in _DEPENDENT_OUTPUT_LEADS)
                if lead_tok == "run" and len(rhs_non_filler) >= 2 and rhs_non_filler[1] in {"id", "ids", "identifier", "number"}:
                    starts_with_verb = False
                # Reject anaphoric tails referring back to LHS subject ("and grade its headers", "and check it")
                early_anaphora_and = any(w in _ANAPHORA_TOKENS for w in rhs_words[:4])
                rhs_content = _content_tokens(rhs_words)
                if (
                    starts_with_verb
                    and not early_anaphora_and
                    and len(rhs_content) >= self.min_content_tokens
                    and self._is_independent_clause(acc_and, is_rhs=False)
                    and (len(expanded_clauses) + 1) < self.max_clauses
                ):
                    expanded_clauses.append(acc_and)
                    acc_and = rhs_and_clean
                    and_split_ok = True
                else:
                    acc_and = f"{acc_and} and {rhs_and_raw.strip()}"
            expanded_clauses.append(acc_and if and_split_ok else clause_seg)

        final_clauses = [c.strip() for c in expanded_clauses if c.strip()]
        if len(final_clauses) <= 1:
            return [raw]
        return final_clauses[: self.max_clauses]
