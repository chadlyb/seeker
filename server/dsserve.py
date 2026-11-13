#!/usr/bin/env python3
"""A small OpenAI-compatible server for DeepSeek V4.1 Flash, on 127.0.0.1 only. See README.md.

Prompts and tool calls go through DeepSeek's own encoding.py. One worker thread owns the model,
because MLX arrays and streams belong to the thread that made them, so requests run one at a time.

    dsserve.py --code DIR --model DIR [--port 8041] [--cache-gb 64]
"""

import argparse
import json
import queue
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = "127.0.0.1"
MODEL_ID = "deepseek-v4.1-flash-1017"
MAX_BODY = 64 << 20
KEEP_ALIVE_S = 10  # some clients give up after minutes without bytes, and prefill can take that long
DEFAULT_MAX_TOKENS = 32768  # when a request sets none; thinking counts toward it
ROLES = {"system", "developer", "user", "assistant", "tool", "latest_reminder"}
THINK_END = "</think>"


class BadRequest(Exception):
    """The client's request can't be served. The message goes back in the 400 body."""


# ------------------------------------------------------------------------------ requests


def flatten_content(content):
    """OpenAI text blocks -> one string. Images are out of scope, so they are refused here."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise BadRequest("message content must be a string or a list of blocks")
    parts = []
    for block in content:
        if not isinstance(block, dict) or block.get("type") != "text":
            kind = block.get("type") if isinstance(block, dict) else type(block).__name__
            raise BadRequest(f"unsupported content block {kind!r}: this server handles text only")
        parts.append(block.get("text", ""))
    return "\n\n".join(parts)


def clean_messages(raw):
    if not isinstance(raw, list) or not raw:
        raise BadRequest("messages must be a non-empty list")
    out = []
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise BadRequest(f"unsupported message role: {m.get('role') if isinstance(m, dict) else m!r}")
        msg = {"role": "system" if m["role"] == "developer" else m["role"], "content": flatten_content(m.get("content"))}
        for key in ("tool_calls", "tool_call_id", "reasoning_content"):
            if m.get(key):
                msg[key] = m[key]
        out.append(msg)
    return out


def response_format_of(body):
    """-> (schema shown to the model, so_args for the engine's grammar), or (None, None)."""
    rf = body.get("response_format")
    if not rf or rf.get("type") == "text":
        return None, None
    if rf.get("type") == "json_object":
        return {"type": "json_object"}, {"schema_type": "json_object", "schema": ""}
    if rf.get("type") == "json_schema":
        schema = (rf.get("json_schema") or {}).get("schema")
        if not isinstance(schema, dict):
            raise BadRequest("response_format.json_schema.schema must be an object")
        return schema, {"schema_type": "json", "schema": json.dumps(schema)}
    raise BadRequest(f"unsupported response_format type {rf.get('type')!r}")


def render_prompt(enc, body):
    """An OpenAI request body -> (prompt text, thinking mode, so_args, tools enabled)."""
    messages = clean_messages(body.get("messages"))
    if body.get("n", 1) != 1:
        raise BadRequest("n must be 1")
    tools = body.get("tools") or []
    if body.get("tool_choice") == "none":
        tools = []
    schema, so_args = response_format_of(body)
    if tools or schema:
        # encoding.py renders both only on a system message
        if messages[0]["role"] != "system":
            messages.insert(0, {"role": "system", "content": ""})
        if tools:
            messages[0]["tools"] = tools
        if schema:
            messages[0]["response_format"] = schema
    thinking = (body.get("thinking") or {}).get("type") == "enabled"
    mode = "thinking" if thinking else "chat"
    try:
        prompt = enc.encode_messages(messages, thinking_mode=mode, reasoning_effort=body.get("reasoning_effort") if thinking else None)
    except (ValueError, AssertionError, KeyError, TypeError, AttributeError, NotImplementedError) as e:
        raise BadRequest(f"can't render these messages: {e}") from e
    if so_args and thinking:
        so_args["trigger_token_ids"] = None  # filled once the tokenizer is at hand
    return prompt, mode, so_args, bool(tools)


def stop_strings(body):
    stop = body.get("stop")
    if stop is None:
        return []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise BadRequest("stop must be a string or a list of non-empty strings")
    return stop


# ------------------------------------------------------------------------------ output parsing


def earliest_marker(text, markers):
    best, found = len(text), None
    for m in markers:
        pos = text.find(m)
        if pos != -1 and pos < best:
            best, found = pos, m
    return best, found


def held_suffix(text, markers):
    """How many trailing characters might be the start of a marker, so can't be sent yet."""
    for n in range(min(len(text), max((len(m) for m in markers), default=0)), 0, -1):
        if any(m.startswith(text[-n:]) for m in markers):
            return n
    return 0


class OutputParser:
    """Splits the model's text stream into reasoning, content and tool calls."""

    def __init__(self, enc, mode, stops, tools_enabled):
        self.enc = enc
        self.stops = stops
        self.tool_start = f"\n\n<{enc.dsml_token}{enc.tool_calls_block_name}"
        self.tools_enabled = tools_enabled
        self.state = "reasoning" if mode == "thinking" else "content"
        self.buf = ""
        self.tool_buf = ""
        self.stopped = False

    def _markers(self):
        markers = list(self.stops)
        if self.tools_enabled:
            markers.append(self.tool_start)
        if self.state == "reasoning":
            markers.append(THINK_END)
        return markers

    def feed(self, text):
        """-> [(kind, text)] that is safe to send now."""
        out = []
        if self.stopped:
            return out
        if self.state == "tools":
            self.tool_buf += text
            return out
        self.buf += text
        while True:
            markers = self._markers()
            pos, found = earliest_marker(self.buf, markers)
            if found is None:
                keep = held_suffix(self.buf, markers)
                self._emit(out, self.buf[: len(self.buf) - keep])
                self.buf = self.buf[len(self.buf) - keep :]
                return out
            self._emit(out, self.buf[:pos])
            rest = self.buf[pos + len(found) :]
            self.buf = ""
            if found == THINK_END:
                self.state, self.buf = "content", rest
            elif found == self.tool_start and self.tools_enabled:
                self.state, self.tool_buf = "tools", rest
                return out
            else:
                self.stopped = True
                return out

    def _emit(self, out, text):
        if text:
            out.append((self.state, text))

    def finish(self):
        """-> ([(kind, text)], [tool call]) for what remains. Malformed tool calls stay as text."""
        out = []
        if self.stopped:
            return out, []
        self._emit(out, self.buf)
        self.buf = ""
        if self.state != "tools":
            return out, []
        calls = self._parse_tools()
        if calls is None:
            out.append(("content", self.tool_start + self.tool_buf))
            return out, []
        return out, calls

    def _parse_tools(self):
        enc = self.enc
        end_token = f"</{enc.dsml_token}{enc.tool_calls_block_name}>"
        try:
            _, stop, calls = enc.parse_tool_calls(0, self.tool_buf)
            if stop != end_token or not calls:
                return None
            openai = enc.tool_calls_to_openai_format(calls)
            for i, call in enumerate(openai):
                json.loads(call["function"]["arguments"])
                call["id"] = f"call_{uuid.uuid4().hex[:24]}"
                call["index"] = i
            return openai
        except (ValueError, AssertionError, KeyError):
            return None


# ------------------------------------------------------------------------------ the model thread


class Job:
    def __init__(self, ids, sampling):
        self.ids = ids
        self.sampling = sampling
        self.events = queue.Queue()
        self.cancel = threading.Event()


class Worker(threading.Thread):
    """Owns the model. Everything that touches MLX runs on this thread."""

    def __init__(self, load):
        super().__init__(daemon=True, name="model")
        self.load = load
        self.jobs = queue.Queue()
        self.ready = threading.Event()
        self.llm = None
        self.params = None
        self.eos = None
        self.load_error = None

    def run(self):
        try:
            self.llm, self.params, self.eos = self.load()
        except Exception as e:  # noqa: BLE001 - reported to every later request
            self.load_error = e
            print(f"load failed: {e}", file=sys.stderr, flush=True)
            self.ready.set()
            raise
        self.ready.set()
        while True:
            job = self.jobs.get()
            if job.cancel.is_set():
                job.events.put(("cancelled", None))
                continue
            try:
                self._generate(job)
            except Exception as e:  # noqa: BLE001 - one failed request must not end the server
                self.llm.reset()
                print(f"generation failed: {e}", file=sys.stderr, flush=True)
                job.events.put(("error", str(e)))

    def _generate(self, job):
        llm = self.llm
        pending, produced = [], 0
        finish = "length"
        gen = llm.stream(job.ids, self.params(**job.sampling))
        try:
            for o in gen:
                if o.token_id == self.eos:
                    finish = "stop"
                    break
                produced += 1
                pending.append(o.token_id)
                text = llm.tokenizer.decode(pending, skip_special_tokens=False)
                if not text.endswith("\N{REPLACEMENT CHARACTER}"):
                    job.events.put(("text", text))
                    pending = []
                if job.cancel.is_set():
                    finish = "stop"
                    break
        finally:
            gen.close()
        if pending:
            job.events.put(("text", llm.tokenizer.decode(pending, skip_special_tokens=False)))
        job.events.put(("done", {"finish": finish, "completion_tokens": produced, "stats": dict(llm.last_stats)}))


# ------------------------------------------------------------------------------ HTTP


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "dsserve"
    sys_version = ""

    def log_message(self, fmt, *args):
        pass

    def _json(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _error(self, status, message, kind="invalid_request_error"):
        self._json(status, {"error": {"message": message, "type": kind}})

    def _host_ok(self):
        """Refuses other Host names, so a web page can't reach this port by rebinding DNS."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self._host_ok():
            return self._error(403, "bad Host header")
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "deepseek-ai"}]})
        if self.path == "/health":
            worker = self.server.worker
            state = "failed" if worker.load_error else "ready" if worker.ready.is_set() else "loading"
            return self._json(200, {"status": state, "queued": worker.jobs.qsize()})
        return self._error(404, "not found")

    def do_POST(self):
        if not self._host_ok():
            return self._error(403, "bad Host header")
        if self.path != "/v1/chat/completions":
            return self._error(404, "not found")
        # JSON only: a browser can't send this type to another origin without a preflight we refuse
        if self.headers.get_content_type() != "application/json":
            return self._error(415, "Content-Type must be application/json")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._error(411, "Content-Length is required")
        if not 0 < length <= MAX_BODY:
            return self._error(413, f"body must be 1 to {MAX_BODY} bytes")
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise ValueError("not an object")
        except ValueError as e:
            return self._error(400, f"bad JSON: {e}")
        worker = self.server.worker
        if not worker.ready.is_set():
            return self._error(503, "the model is still loading", "server_error")
        if worker.load_error:
            return self._error(500, "the model failed to load", "server_error")
        try:
            job, parser = self._prepare(body, worker)
        except BadRequest as e:
            return self._error(400, str(e))
        worker.jobs.put(job)
        try:
            if body.get("stream"):
                self._stream(job, parser, body)
            else:
                self._complete(job, parser)
        except (BrokenPipeError, ConnectionError, TimeoutError):
            pass  # the client left; the worker stops at its next token
        finally:
            job.cancel.set()
            self.close_connection = True

    def _prepare(self, body, worker):
        enc, llm = self.server.enc, worker.llm
        prompt, mode, so_args, tools = render_prompt(enc, body)
        ids = llm.tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) > self.server.max_prompt_tokens:
            raise BadRequest(f"prompt has {len(ids)} tokens; this server's limit is {self.server.max_prompt_tokens}")
        # an engine that holds a bounded sequence (dsnative) needs room for at least one reply token
        context = getattr(llm, "max_context", None)
        if context and len(ids) >= context:
            raise BadRequest(f"prompt has {len(ids)} tokens; this engine holds {context} tokens, prompt and reply together")
        if so_args and "trigger_token_ids" in so_args:
            so_args["trigger_token_ids"] = llm.tokenizer.encode(THINK_END, add_special_tokens=False).ids
        sampling = {"max_tokens": 0, "temperature": 1.0, "top_p": 1.0}
        try:
            limit = body.get("max_completion_tokens")
            limit = body.get("max_tokens") if limit is None else limit
            sampling["max_tokens"] = DEFAULT_MAX_TOKENS if limit is None else int(limit)
            sampling["temperature"] = float(body.get("temperature", 1.0))
            sampling["top_p"] = float(body.get("top_p", 1.0))
            if body.get("seed") is not None:
                sampling["seed"] = int(body["seed"])
        except (TypeError, ValueError) as e:
            raise BadRequest(f"bad sampling value: {e}") from e
        if sampling["max_tokens"] < 1:
            raise BadRequest("max_tokens must be at least 1")
        if context:  # the reply stops at the engine's limit, with finish_reason "length"
            sampling["max_tokens"] = min(sampling["max_tokens"], context - len(ids))
        if so_args:
            sampling["so_args"] = so_args
        return Job(ids, sampling), OutputParser(enc, mode, stop_strings(body), tools)

    def _events(self, job):
        """Yields model events, or None each time a keep-alive byte is due."""
        while True:
            try:
                kind, value = job.events.get(timeout=KEEP_ALIVE_S)
            except queue.Empty:
                yield None
                continue
            yield kind, value
            if kind in ("done", "error", "cancelled"):
                return

    def _start(self, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.flush()

    def _complete(self, job, parser):
        # Headers go first, so leading spaces in the JSON body can keep the connection alive.
        self._start("application/json")
        message = {"content": "", "reasoning_content": ""}
        done = None
        for event in self._events(job):
            if event is None:
                self.wfile.write(b" ")
                self.wfile.flush()
                continue
            kind, value = event
            if kind == "error":
                self.wfile.write(json.dumps({"error": {"message": value, "type": "server_error"}}).encode())
                return
            if kind == "done":
                done = value
            elif kind == "text":
                self._collect(parser.feed(value), message)
                if parser.stopped:
                    job.cancel.set()
        pieces, calls = parser.finish()
        self._collect(pieces, message)
        choice = {"role": "assistant", "content": message["content"] or (None if calls else "")}
        if message["reasoning_content"]:
            choice["reasoning_content"] = message["reasoning_content"]
        if calls:
            choice["tool_calls"] = calls
        result = {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()), "model": MODEL_ID,
            "choices": [{"index": 0, "message": choice, "finish_reason": self._finish_reason(parser, calls, done)}],
            "usage": usage_of(done),
        }
        self.wfile.write(json.dumps(result).encode())
        log_request(done)

    @staticmethod
    def _collect(pieces, message):
        for kind, text in pieces:
            message["reasoning_content" if kind == "reasoning" else "content"] += text

    @staticmethod
    def _finish_reason(parser, calls, done):
        if calls:
            return "tool_calls"
        if parser.stopped:
            return "stop"
        return done["finish"]

    def _stream(self, job, parser, body):
        self._start("text/event-stream")
        ident, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

        def send(delta=None, finish=None, usage=None, choices=True):
            chunk = {"id": ident, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID}
            chunk["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []
            if usage:
                chunk["usage"] = usage
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            self.wfile.flush()

        def pieces_out(pieces):
            for kind, text in pieces:
                send({"reasoning_content" if kind == "reasoning" else "content": text})

        send({"role": "assistant", "content": ""})
        done = None
        for event in self._events(job):
            if event is None:
                self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
                continue
            kind, value = event
            if kind == "error":
                self.wfile.write(b"data: " + json.dumps({"error": {"message": value, "type": "server_error"}}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                return
            if kind == "done":
                done = value
            elif kind == "text":
                pieces_out(parser.feed(value))
                if parser.stopped:
                    job.cancel.set()
        pieces, calls = parser.finish()
        pieces_out(pieces)
        if calls:
            send({"tool_calls": calls})
        send(finish=self._finish_reason(parser, calls, done))
        if (body.get("stream_options") or {}).get("include_usage"):
            send(usage=usage_of(done), choices=False)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        log_request(done)


def usage_of(done):
    stats = done["stats"]
    prompt = stats.get("prompt_tokens", 0)
    return {
        "prompt_tokens": prompt, "completion_tokens": done["completion_tokens"], "total_tokens": prompt + done["completion_tokens"],
        "prompt_tokens_details": {"cached_tokens": stats.get("reused_tokens", 0)},
    }


def log_request(done):
    """Counts and timings only. Prompts and replies stay out of the log."""
    print(json.dumps({"event": "request", "time": time.strftime("%H:%M:%S"), "finish": done["finish"], **done["stats"]}), flush=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, port, worker, enc, max_prompt_tokens):
        self.worker, self.enc, self.max_prompt_tokens = worker, enc, max_prompt_tokens
        super().__init__((HOST, port), Handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", type=Path, required=True, help="folder holding the reduced deepinfer_mac copy")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8041)
    ap.add_argument("--cache-gb", type=float, default=64.0)
    ap.add_argument("--max-prompt-tokens", type=int, default=128000)
    ap.add_argument("--engine", choices=("reference", "native"), default="reference",
                    help="native: dsnative (native/), with the reference engine's sampling")
    ap.add_argument("--native", type=Path, help="dsnative's folder on this machine, with build/libdsnative.dylib and metal/")
    ap.add_argument("--native-nowait-mass", type=float, default=0.0,
                    help="dsnative, lossy: decoding leaves out routed experts not yet read while those kept carry this share "
                         "of the routing weight (0.85 is the mild setting); 0 waits for every read")
    ap.add_argument("--native-prefill-keep", type=int, default=0,
                    help="dsnative, lossy: bounded replay, the decoder layers on a prompt's last N tokens only (140); 0: every token")
    ap.add_argument("--native-mirror", type=Path,
                    help="dsnative: a folder on a second drive holding a byte-identical copy of the model's experts/; "
                         "30%% of each expert read comes from it. Missing (the drive unplugged): runs without it")
    a = ap.parse_args()
    sys.path[:0] = [str(a.code), str(a.model)]  # the build folder holds DeepSeek's encoding.py
    import encoding as enc

    def load_native():
        from deepinfer_mac.engine import EOS_ID, SamplingParams
        from native_llm import NativeLLM

        mirror = a.native_mirror
        if mirror:
            # Reading a byte, not just finding the folder: macOS privacy controls (TCC) can let a
            # process under a LaunchDaemon list an external drive but not open its files.
            try:
                with open(mirror.expanduser() / "experts" / "L00.bin", "rb") as f:
                    f.read(1)
            except OSError as e:
                print(json.dumps({"event": "warning", "message": f"mirror {mirror} unreadable ({e.strerror}); "
                                  "reading every expert from the model's drive"}), flush=True)
                mirror = None
        t = time.perf_counter()
        llm = NativeLLM(a.model, a.native, a.cache_gb, a.native_nowait_mass, a.native_prefill_keep, mirror)
        print(json.dumps({"event": "loaded", "engine": "dsnative", "load_s": round(time.perf_counter() - t, 1), "cache_gb": a.cache_gb,
                          "nowait_mass": a.native_nowait_mass, "prefill_keep": a.native_prefill_keep,
                          "mirror": str(mirror) if mirror else None}), flush=True)
        return llm, SamplingParams, EOS_ID

    def load():
        if a.engine == "native":
            return load_native()
        import hc_kernel
        import speed_patches
        from deepinfer_mac.engine import EOS_ID, LLM, SamplingParams
        from deepinfer_mac.model import model as M

        hc = hc_kernel.install_from_env(M)
        patches = speed_patches.install_from_env(M)

        t = time.perf_counter()
        llm = LLM(a.model, expert_cache_gb=a.cache_gb)
        if llm.dspark is not None:
            llm.dspark.ADAPTIVE = False  # it settled on plain decoding on the old batch path
        print(json.dumps({"event": "loaded", "load_s": round(time.perf_counter() - t, 1), "cache_gb": a.cache_gb,
                          "dspark": llm.dspark is not None, "hc_kernel": hc, **patches}), flush=True)
        return llm, SamplingParams, EOS_ID

    worker = Worker(load)
    server = Server(a.port, worker, enc, a.max_prompt_tokens)  # bind first, so a taken port fails before the load
    worker.start()
    print(json.dumps({"event": "listening", "url": f"http://{HOST}:{a.port}/v1"}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
