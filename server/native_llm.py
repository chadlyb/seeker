"""dsnative behind the reference engine's interface, for dsserve.py --engine native.

`NativeLLM` offers what dsserve uses from deepinfer_mac's `LLM`: `stream`, `tokenizer`, `reset`,
`last_stats` and `dspark`. The model runs in dsnative (native/src/dsnative.h, loaded with ctypes);
sampling, grammars and the output records are the reference engine's own code, so a request
samples the same way. Prefix reuse follows the reference's `_prefill`: the live sequence when the
new prompt extends it, else a snapshot taken one token before the previous prompt's end.

Prefill runs through dsnative's matmul kernels (prefill_fast): its state equals the one decoding the
prompt token by token would leave, to rounding (KL 0.021 on the steps after; the same reply NLL;
native/docs/prefill.md). Each decoding step runs the exact kernels, unless the optional lossy
settings are on (`nowait_mass`, `prefill_keep`). DSpark isn't wired yet, so decoding is plain.
"""

import ctypes
import time
from pathlib import Path

import numpy as np


class NativeLLM:
    def __init__(self, model, native, cache_gb=95.0, nowait_mass=0.0, prefill_keep=0, mirror=None):
        """nowait_mass and prefill_keep turn on dsnative's optional, lossy speedups (dsn_set_lossy in
        native/src/dsnative.h); 0 leaves each off. mirror: a folder on a second drive holding a
        byte-identical copy of the model's experts/, to read part of each expert from; None: none."""
        from tokenizers import Tokenizer

        self.root = Path(model).expanduser()
        native = Path(native).expanduser()
        lib = self.lib = ctypes.CDLL(str(native / "build" / "libdsnative.dylib"))
        p, i, f, d, s = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float), ctypes.c_double, ctypes.c_char_p
        lib.dsn_open.restype, lib.dsn_open.argtypes = p, [s, s, d, s, s, ctypes.c_size_t]
        lib.dsn_vocab_size.restype, lib.dsn_vocab_size.argtypes = i, [p]
        lib.dsn_position.restype, lib.dsn_position.argtypes = i, [p]
        lib.dsn_context_limit.restype, lib.dsn_context_limit.argtypes = i, [p]
        lib.dsn_reset.restype, lib.dsn_reset.argtypes = None, [p]
        lib.dsn_set_lossy.restype, lib.dsn_set_lossy.argtypes = None, [p, d, i]
        lib.dsn_prefill.restype, lib.dsn_prefill.argtypes = i, [p, ctypes.POINTER(i), i, f, s, ctypes.c_size_t]
        lib.dsn_step.restype, lib.dsn_step.argtypes = i, [p, i, f, s, ctypes.c_size_t]
        lib.dsn_snapshot_take.restype, lib.dsn_snapshot_take.argtypes = p, [p]
        lib.dsn_snapshot_restore.restype, lib.dsn_snapshot_restore.argtypes = None, [p, p]
        lib.dsn_snapshot_drop.restype, lib.dsn_snapshot_drop.argtypes = None, [p]
        lib.dsn_counters.restype, lib.dsn_counters.argtypes = None, [p, ctypes.POINTER(d), ctypes.POINTER(d), ctypes.POINTER(d)]
        self._err = ctypes.create_string_buffer(512)
        mirror_arg = str(Path(mirror).expanduser()).encode() if mirror else None
        self.h = lib.dsn_open(str(self.root).encode(), str(native / "metal").encode(), cache_gb, mirror_arg, self._err, 512)
        if not self.h:
            raise RuntimeError("dsnative: " + self._err.value.decode())
        if nowait_mass or prefill_keep:
            lib.dsn_set_lossy(self.h, nowait_mass, prefill_keep)
        self.vocab_size = lib.dsn_vocab_size(self.h)
        self.max_context = lib.dsn_context_limit(self.h)  # prompt and reply together; dsserve keeps requests inside it
        self._logits = np.empty(self.vocab_size, dtype=np.float32)
        self._lp = self._logits.ctypes.data_as(f)
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        self.dspark = None
        self.last_stats: dict = {}
        self._tokens = []  # what the engine's sequence holds
        self._snap = None  # (snapshot, its tokens)

    # ---- the engine

    def _check(self, rc, what):
        if rc:
            raise RuntimeError(f"dsnative {what}: {self._err.value.decode()}")

    def _prefill_tokens(self, toks, want_logits):
        arr = (ctypes.c_int * len(toks))(*toks)
        self._check(self.lib.dsn_prefill(self.h, arr, len(toks), self._lp if want_logits else None, self._err, 512), "prefill")
        self._tokens.extend(toks)

    def _feed(self, tok):
        self._check(self.lib.dsn_step(self.h, tok, self._lp, self._err, 512), "step")
        self._tokens.append(tok)

    def _counters(self):
        m, r, t = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self.lib.dsn_counters(self.h, ctypes.byref(m), ctypes.byref(r), ctypes.byref(t))
        return m.value, r.value

    def _prefill(self, prompt):
        """Feeds the part of `prompt` the engine doesn't hold; leaves the last token's logits in
        self._logits. Returns the number of tokens reused."""
        toks, snap = self._tokens, self._snap
        if len(toks) < len(prompt) and prompt[: len(toks)] == toks:
            reused = len(toks)
        elif snap is not None and len(snap[1]) < len(prompt) and prompt[: len(snap[1])] == snap[1]:
            self.lib.dsn_snapshot_restore(self.h, snap[0])
            self._tokens = list(snap[1])
            reused = len(snap[1])
        else:
            self.lib.dsn_reset(self.h)
            self._tokens = []
            reused = 0
        body = prompt[reused:-1]
        if body:
            self._prefill_tokens(body, False)
        # a snapshot one token before the prompt's end: a follow-up turn may diverge right after it
        if self._snap is not None:
            self.lib.dsn_snapshot_drop(self._snap[0])
        self._snap = (self.lib.dsn_snapshot_take(self.h), list(self._tokens))
        self._feed(prompt[-1])
        return reused

    # ---- what dsserve uses

    def reset(self):
        self.lib.dsn_reset(self.h)
        self._tokens = []
        if self._snap is not None:
            self.lib.dsn_snapshot_drop(self._snap[0])
            self._snap = None

    def stream(self, prompt_token_ids, sp=None, images=None):
        from deepinfer_mac.engine import EOS_ID, Grammar, RequestOutput, SamplingParams, sample_lp

        if images:
            raise ValueError("dsnative serves text only")
        sp = sp or SamplingParams()
        seed = sp.seq_seed if sp.seq_seed is not None else sp.seed
        rng = np.random.default_rng(seed)
        grammar = Grammar(sp.so_args, self.root / "tokenizer.json", self.vocab_size) if sp.so_args else None
        stops = set(sp.stop_token_ids) | (set() if sp.ignore_eos else {EOS_ID})
        prompt = list(prompt_token_ids)
        t0 = time.perf_counter()
        m0, r0 = self._counters()
        reused = self._prefill(prompt)
        t_prefill = time.perf_counter() - t0
        produced, t1 = 0, time.perf_counter()
        try:
            for i in range(sp.max_tokens):
                tok, lp, top = sample_lp(self._logits.copy(), sp, rng, grammar.mask() if grammar else None)
                if grammar is not None:
                    grammar.accept(tok)
                produced += 1
                yield RequestOutput(tok, lp, len(prompt), text=self.tokenizer.decode([tok], skip_special_tokens=False), top_logprobs=top)
                if tok in stops or (grammar is not None and grammar.done()) or i == sp.max_tokens - 1:
                    return  # the last token isn't fed, as in the reference: it would serve a token never sampled
                self._feed(tok)
        finally:
            m1, r1 = self._counters()
            dt = time.perf_counter() - t1
            self.last_stats = {
                "prompt_tokens": len(prompt), "reused_tokens": reused, "prefill_s": round(t_prefill, 2),
                "prefill_tok_s": round((len(prompt) - reused) / max(t_prefill, 1e-9), 1),
                "output_tokens": produced, "decode_s": round(dt, 2), "decode_tok_s": round(produced / max(dt, 1e-9), 2),
                "expert_misses": int(m1 - m0), "read_wait_s": round(r1 - r0, 2), "engine": "dsnative",
            }
