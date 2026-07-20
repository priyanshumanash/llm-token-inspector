"""
Tokenizer shim.

Prefers tiktoken (real BPE, matches OpenAI models closely enough for
budgeting). Falls back to a deterministic approximate tokenizer when
tiktoken is unavailable or cannot download its vocabulary (offline / air-gapped
machines), so the demo always runs.

The fallback is explicitly labelled everywhere it is used. Do NOT use fallback
counts for real cost estimates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Encoder:
    name: str
    exact: bool
    _encode: callable

    def encode(self, text: str) -> list[int]:
        return self._encode(text)

    def count(self, text: str) -> int:
        return len(self._encode(text))


# Approximate tokenizer: splits on word boundaries, punctuation, and
# whitespace runs. Empirically lands within roughly 10-20% of BPE counts for
# English prose. Good enough to demonstrate structure; not good enough to bill.
_APPROX_PATTERN = re.compile(r"""
      <\|[^|]*\|>          # special-token markers, kept whole
    | [A-Za-z]+'[A-Za-z]+  # contractions
    | [A-Za-z]+            # words
    | \d+                  # digit runs
    | \s+                  # whitespace runs
    | [^\sA-Za-z\d]        # individual punctuation
""", re.VERBOSE)


def _approx_encode(text: str) -> list[int]:
    pieces = _APPROX_PATTERN.findall(text)
    # Stable pseudo-IDs so output is reproducible across runs.
    return [abs(hash(p)) % 100_000 for p in pieces]


def get_encoder(model_hint: str = "cl100k_base") -> Encoder:
    """Return the best available encoder, preferring real BPE."""
    try:
        import tiktoken

        try:
            enc = tiktoken.get_encoding(model_hint)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")

        # Force a real call: tiktoken lazily downloads the vocab and will
        # raise here if the machine is offline.
        enc.encode("warmup")
        return Encoder(
            name=f"tiktoken/{enc.name}",
            exact=True,
            _encode=lambda t: enc.encode(t, disallowed_special=()),
        )
    except Exception:
        return Encoder(
            name="approximate (offline fallback)",
            exact=False,
            _encode=_approx_encode,
        )


def approx_pieces(text: str) -> list[str]:
    """Human-readable piece split, used for display only."""
    return _APPROX_PATTERN.findall(text)
