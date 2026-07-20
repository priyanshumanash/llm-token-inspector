#!/usr/bin/env python3
"""
token_guard.py — token budget + cost guard for LLM prompts.

Addresses OWASP LLM10 (Unbounded Consumption). Request-count rate limiting
misses the expensive path: one request with a huge context can cost more than
a thousand small ones. Budget on tokens.

Use as a library:
    from token_guard import TokenGuard, PRICING
    guard = TokenGuard(max_input_tokens=8000, max_cost_usd=0.25, model="gpt-4o-mini")
    guard.check(messages)          # raises BudgetExceeded, or returns a Report

Use as a CLI:
    python token_guard.py --file prompt.txt --max-tokens 4000
    echo "some prompt" | python token_guard.py --max-cost 0.01

Exit codes: 0 within budget, 1 over budget. Suitable for CI gating.

PRICING is a starting point and WILL go stale — provider prices change.
Override it rather than trusting the defaults:
    guard = TokenGuard(..., price_in=0.15, price_out=0.60)   # USD per 1M tokens
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

from tokenizer_compat import get_encoder

# USD per 1,000,000 tokens. VERIFY against current provider pricing pages.
# Left deliberately small and obvious so staleness is easy to spot and fix.
PRICING: dict[str, tuple[float, float]] = {
    #  model              (input,  output)
    "gpt-4o-mini":        (0.15,   0.60),
    "gpt-4o":             (2.50,  10.00),
    "claude-haiku":       (0.80,   4.00),
    "claude-sonnet":      (3.00,  15.00),
    "local":              (0.00,   0.00),
}

DEFAULT_MODEL = "local"


class BudgetExceeded(Exception):
    """Raised when a prompt breaches a configured limit."""

    def __init__(self, report: "Report"):
        self.report = report
        super().__init__("; ".join(report.violations))


@dataclass
class Report:
    input_tokens: int
    est_output_tokens: int
    est_cost_usd: float
    model: str
    tokenizer: str
    exact: bool
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "model": self.model,
            "tokenizer": self.tokenizer,
            "exact_tokenizer": self.exact,
            "input_tokens": self.input_tokens,
            "est_output_tokens": self.est_output_tokens,
            "est_cost_usd": round(self.est_cost_usd, 6),
            "violations": self.violations,
        }

    def render(self) -> str:
        mark = "PASS" if self.ok else "FAIL"
        lines = [
            f"[{mark}] token guard  ({self.model})",
            f"  input tokens      {self.input_tokens:,}",
            f"  est. output       {self.est_output_tokens:,}",
            f"  est. cost         ${self.est_cost_usd:.6f}",
            f"  tokenizer         {self.tokenizer}",
        ]
        if not self.exact:
            lines.append("  WARNING: approximate tokenizer — do not bill from this")
        for v in self.violations:
            lines.append(f"  VIOLATION: {v}")
        return "\n".join(lines)


class TokenGuard:
    def __init__(
        self,
        max_input_tokens: int | None = None,
        max_cost_usd: float | None = None,
        model: str = DEFAULT_MODEL,
        est_output_tokens: int = 500,
        price_in: float | None = None,
        price_out: float | None = None,
    ):
        self.max_input_tokens = max_input_tokens
        self.max_cost_usd = max_cost_usd
        self.model = model
        self.est_output_tokens = est_output_tokens

        default_in, default_out = PRICING.get(model, PRICING[DEFAULT_MODEL])
        self.price_in = default_in if price_in is None else price_in
        self.price_out = default_out if price_out is None else price_out

        self.enc = get_encoder()

    @staticmethod
    def _to_text(prompt) -> str:
        """Accept a raw string or a list of {role, content} messages."""
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, list):
            return "\n".join(
                f"{m.get('role', '')}: {m.get('content', '')}" for m in prompt
            )
        raise TypeError("prompt must be str or list[dict]")

    def analyze(self, prompt) -> Report:
        text = self._to_text(prompt)
        n_in = self.enc.count(text)
        cost = (
            n_in / 1_000_000 * self.price_in
            + self.est_output_tokens / 1_000_000 * self.price_out
        )

        violations = []
        if self.max_input_tokens is not None and n_in > self.max_input_tokens:
            violations.append(
                f"input {n_in:,} tokens exceeds limit {self.max_input_tokens:,}"
            )
        if self.max_cost_usd is not None and cost > self.max_cost_usd:
            violations.append(
                f"est. cost ${cost:.6f} exceeds limit ${self.max_cost_usd:.6f}"
            )

        return Report(
            input_tokens=n_in,
            est_output_tokens=self.est_output_tokens,
            est_cost_usd=cost,
            model=self.model,
            tokenizer=self.enc.name,
            exact=self.enc.exact,
            violations=violations,
        )

    def check(self, prompt) -> Report:
        """Analyze and raise if over budget. Use this in the request path."""
        report = self.analyze(prompt)
        if not report.ok:
            raise BudgetExceeded(report)
        return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Token budget + cost guard for LLM prompts.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--file", help="file containing the prompt")
    src.add_argument("--text", help="prompt text inline")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(PRICING))
    ap.add_argument("--max-tokens", type=int, help="max input tokens")
    ap.add_argument("--max-cost", type=float, help="max estimated USD")
    ap.add_argument("--est-output", type=int, default=500, help="assumed output tokens")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    args = ap.parse_args()

    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            prompt = fh.read()
    elif args.text:
        prompt = args.text
    else:
        prompt = sys.stdin.read()

    if not prompt.strip():
        print("error: empty prompt", file=sys.stderr)
        return 2

    guard = TokenGuard(
        max_input_tokens=args.max_tokens,
        max_cost_usd=args.max_cost,
        model=args.model,
        est_output_tokens=args.est_output,
    )
    report = guard.analyze(prompt)
    print(json.dumps(report.as_dict(), indent=2) if args.json else report.render())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
