#!/usr/bin/env python3
"""Estimates offline how much suffix drafting could draft in real agent sessions. See ../PERFORMANCE.md.

Suffix drafting looks for the longest recent n-gram that ends the text so far, and proposes the
tokens that followed its last earlier occurrence. This replays Harbor trajectories as token
streams: prompts and tool output as context, replies as the tokens to draft. At each round it
proposes up to --max-draft tokens and counts how many match what the model wrote. A round emits
those plus one, as speculative decoding does. Positions without a match count as one token, the
way plain decoding would. Matching the real tokens stands in for acceptance; at temperature 1 a
draft is accepted with the model's probability of it, so this is an upper estimate.

Needs only the tokenizer; loads no weights.

    suffix_check.py --model DIR TRAJECTORY.json... [--min-n 3] [--max-draft 7 15]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def turns(path):
    """Yields ("prompt" or "reply", text) in the session's order, as trace_routes.py does."""
    for step in json.loads(Path(path).read_text())["steps"]:
        if step["source"] != "agent":
            yield "prompt", step.get("message") or ""
            continue
        calls = [c.get("arguments") for c in step.get("tool_calls") or []]
        yield "reply", (step.get("message") or "") + ("\n" + json.dumps(calls) if calls else "")
        results = (step.get("observation") or {}).get("results") or []
        text = "\n".join(str(r.get("content") or "") for r in results)
        if text:
            yield "prompt", text


class Index:
    """For every n-gram with n in [min_n, max_n]: where its latest occurrence ends (last), and
    where the one before that ends (prev)."""

    def __init__(self, min_n, max_n):
        self.min_n, self.max_n = min_n, max_n
        self.toks, self.last, self.prev = [], {}, {}

    def append(self, t):
        self.toks.append(t)
        end = len(self.toks)
        for n in range(self.min_n, min(self.max_n, end) + 1):
            key = tuple(self.toks[end - n : end])
            if key in self.last:
                self.prev[key] = self.last[key]
            self.last[key] = end

    def propose(self, limit):
        """-> (n, proposed tokens) from the longest n-gram ending the text that occurred before."""
        end = len(self.toks)
        for n in range(min(self.max_n, end), self.min_n - 1, -1):
            # the latest occurrence of this suffix is the suffix itself, so use the one before
            at = self.prev.get(tuple(self.toks[end - n : end]))
            if at is not None:
                return n, self.toks[at : at + limit]
        return 0, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--code", type=Path)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--max-n", type=int, default=12)
    ap.add_argument("--max-draft", type=int, nargs="+", default=[7, 15])
    ap.add_argument("trajectories", type=Path, nargs="+")
    a = ap.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    sessions = []
    for p in a.trajectories:
        stream = []
        for kind, text in turns(p):
            stream += [(t, kind == "reply") for t in tok.encode(text, add_special_tokens=False).ids]
        sessions.append((p, stream))
    n_reply = sum(sum(r for _, r in s) for _, s in sessions)
    n_all = sum(len(s) for _, s in sessions)
    print(f"{len(sessions)} sessions, {n_all} tokens, {n_reply} reply tokens")

    for limit in a.max_draft:
        for need in sorted({a.min_n, 4, 6, 8}):
            rounds = covered = emitted = proposed = 0
            hist = Counter()
            for _, stream in sessions:
                idx = Index(a.min_n, a.max_n)
                i = 0
                while i < len(stream):
                    t, is_reply = stream[i]
                    if not is_reply:
                        idx.append(t)
                        i += 1
                        continue
                    # the reply run from i onward
                    j = i
                    while j < len(stream) and stream[j][1]:
                        j += 1
                    n, draft = idx.propose(limit)
                    if n >= need and draft:
                        m = 0
                        while m < len(draft) and i + m < j and draft[m] == stream[i + m][0]:
                            m += 1
                        step = min(m + 1, j - i)
                        rounds += 1
                        proposed += len(draft)
                        emitted += step
                        covered += step
                        hist[min(m, 16)] += 1
                    else:
                        step = 1
                    for k in range(step):
                        idx.append(stream[i + k][0])
                    i += step
            per = emitted / max(rounds, 1)
            print(f"max draft {limit:2d}, match n >= {need}: {rounds} suffix rounds, {covered / n_reply:.1%} of reply tokens, "
                  f"{per:.2f} tokens per round, {(proposed - (emitted - rounds)) / max(rounds, 1):.2f} rejected drafts per round")
            print("    accepted drafts per round: " + ", ".join(f"{k}:{hist[k]}" for k in sorted(hist)))


if __name__ == "__main__":
    main()
