"""Tests for dsserve.py with a fake model. Needs DeepSeek's encoding.py, no MLX or weights:

    python -I test_dsserve.py /path/to/folder/holding/encoding.py
"""

import http.client
import json
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, sys.argv.pop(1))

import encoding as enc

import dsserve as S

TOOL_REPLY = (
    "Checking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
    "<｜DSML｜ parameter name=\"city\" string=\"true\">Lisbon</｜DSML｜ parameter>\n"
    "<｜DSML｜ parameter name=\"days\" string=\"false\">2</｜DSML｜ parameter>\n"
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
EOS = 1


class FakeTokenizer:
    """One token per character, with ids that survive a round trip."""

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=[ord(c) + 10 for c in text])

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 10) for i in ids)


class FakeLLM:
    def __init__(self, reply="Hello there", fail=False):
        self.tokenizer = FakeTokenizer()
        self.reply = reply
        self.fail = fail
        self.last_stats = {}
        self.seen = []
        self.closed = 0

    def reset(self):
        pass

    def stream(self, ids, sp):
        self.seen.append(SimpleNamespace(ids=ids, sampling=sp))
        if self.fail:
            raise RuntimeError("boom")
        self.last_stats = {"prompt_tokens": len(ids), "reused_tokens": 3}
        try:
            for i, tok in enumerate(self.tokenizer.encode(self.reply).ids):
                if i >= sp.max_tokens:
                    return
                yield SimpleNamespace(token_id=tok)
            yield SimpleNamespace(token_id=EOS)
        finally:
            self.closed += 1


def params(**kw):
    return SimpleNamespace(**kw)


class Live:
    """A real server on a free port, with a fake model behind it."""

    def __init__(self, llm, max_prompt=100000):
        self.llm = llm
        self.worker = S.Worker(lambda: (llm, params, EOS))
        self.server = S.Server(0, self.worker, enc, max_prompt)
        self.worker.start()
        self.worker.ready.wait(5)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def post(self, body, headers=None):
        c = http.client.HTTPConnection(S.HOST, self.port, timeout=10)
        h = {"Content-Type": "application/json"} if headers is None else headers
        c.request("POST", "/v1/chat/completions", json.dumps(body), h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data


USER = [{"role": "user", "content": "hi"}]


class Prompts(unittest.TestCase):
    def test_plain_chat_matches_encoding(self):
        prompt, mode, so, tools = S.render_prompt(enc, {"messages": USER})
        self.assertEqual(prompt, enc.encode_messages(USER, thinking_mode="chat"))
        self.assertEqual((mode, so, tools), ("chat", None, False))

    def test_tools_land_on_a_system_message(self):
        prompt, _, _, tools = S.render_prompt(enc, {"messages": USER, "tools": TOOLS})
        self.assertTrue(tools)
        self.assertIn("get_weather", prompt)
        self.assertLess(prompt.index("get_weather"), prompt.index(enc.USER_SP_TOKEN))

    def test_tool_choice_none_drops_tools(self):
        prompt, _, _, tools = S.render_prompt(enc, {"messages": USER, "tools": TOOLS, "tool_choice": "none"})
        self.assertFalse(tools)
        self.assertNotIn("get_weather", prompt)

    def test_tool_result_round_trip(self):
        msgs = USER + [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Lisbon\"}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "sunny"},
        ]
        prompt, *_ = S.render_prompt(enc, {"messages": msgs, "tools": TOOLS})
        self.assertIn("<tool_result>sunny</tool_result>", prompt)
        self.assertIn("Lisbon", prompt)

    def test_text_blocks_flatten(self):
        prompt, *_ = S.render_prompt(enc, {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
        self.assertIn("a\n\nb", prompt)

    def test_images_are_refused(self):
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://example.com/x.png"}}]}]
        with self.assertRaises(S.BadRequest):
            S.render_prompt(enc, {"messages": msg})

    def test_image_token_in_text_is_a_bad_request(self):
        with self.assertRaises(S.BadRequest):
            S.render_prompt(enc, {"messages": [{"role": "user", "content": enc.IMAGE_PLACEHOLDER}]})

    def test_thinking_opens_think_tag(self):
        prompt, mode, *_ = S.render_prompt(enc, {"messages": USER, "thinking": {"type": "enabled"}})
        self.assertEqual(mode, "thinking")
        self.assertTrue(prompt.endswith("<think>"))

    def test_json_schema_reaches_prompt_and_grammar(self):
        schema = {"type": "object", "properties": {"zzq": {"type": "string"}}}
        rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}
        prompt, _, so, _ = S.render_prompt(enc, {"messages": USER, "response_format": rf})
        self.assertIn("zzq", prompt)
        self.assertEqual(so["schema_type"], "json")
        self.assertEqual(json.loads(so["schema"]), schema)


class Parser(unittest.TestCase):
    def run_at(self, text, size, mode="chat", stops=(), tools=True):
        p = S.OutputParser(enc, mode, list(stops), tools)
        out = []
        for i in range(0, len(text), size):
            out += p.feed(text[i : i + size])
        rest, calls = p.finish()
        out += rest
        got = {"content": "", "reasoning": ""}
        for kind, t in out:
            got[kind] += t
        return got, calls, p

    def test_every_chunk_size_gives_the_same_result(self):
        for size in range(1, 40):
            got, calls, _ = self.run_at("why</think>" + TOOL_REPLY, size, mode="thinking")
            self.assertEqual(got, {"content": "Checking.", "reasoning": "why"}, size)
            self.assertEqual(calls[0]["function"]["name"], "get_weather", size)
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Lisbon", "days": 2}, size)

    def test_near_marker_text_isnt_lost(self):
        got, calls, _ = self.run_at("a\n\n<b and </thin", 1)
        self.assertEqual(got["content"], "a\n\n<b and </thin")
        self.assertEqual(calls, [])

    def test_truncated_tool_call_stays_as_text(self):
        got, calls, _ = self.run_at(TOOL_REPLY[:60], 3)
        self.assertEqual(calls, [])
        self.assertEqual(got["content"], TOOL_REPLY[:60])

    def test_bad_tool_arguments_stay_as_text(self):
        bad = TOOL_REPLY.replace('string="false">2<', 'string="false">not json<')
        got, calls, _ = self.run_at(bad, 5)
        self.assertEqual(calls, [])
        self.assertEqual(got["content"], bad)

    def test_stop_string_ends_output(self):
        got, _, p = self.run_at("one STOP two", 2, stops=["STOP"], tools=False)
        self.assertEqual(got["content"], "one ")
        self.assertTrue(p.stopped)

    def test_tool_marker_is_plain_text_without_tools(self):
        got, calls, _ = self.run_at(TOOL_REPLY, 4, tools=False)
        self.assertEqual(got["content"], TOOL_REPLY)
        self.assertEqual(calls, [])


class Http(unittest.TestCase):
    def setUp(self):
        self.live = Live(FakeLLM())
        self.addCleanup(self.live.close)

    def test_complete(self):
        status, data = self.live.post({"messages": USER, "temperature": 0, "seed": 7})
        out = json.loads(data)
        self.assertEqual(status, 200)
        self.assertEqual(out["choices"][0]["message"]["content"], "Hello there")
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertEqual(out["usage"]["completion_tokens"], 11)
        self.assertEqual(out["usage"]["prompt_tokens_details"]["cached_tokens"], 3)
        self.assertEqual(self.live.llm.seen[0].sampling.temperature, 0.0)
        self.assertEqual(self.live.llm.seen[0].sampling.seed, 7)

    def test_length_finish(self):
        _, data = self.live.post({"messages": USER, "max_tokens": 4})
        out = json.loads(data)
        self.assertEqual(out["choices"][0]["message"]["content"], "Hell")
        self.assertEqual(out["choices"][0]["finish_reason"], "length")

    def test_stream_format(self):
        status, data = self.live.post({"messages": USER, "stream": True, "stream_options": {"include_usage": True}})
        lines = [l[6:] for l in data.decode().split("\n\n") if l.startswith("data: ")]
        self.assertEqual(status, 200)
        self.assertEqual(lines[-1], "[DONE]")
        chunks = [json.loads(l) for l in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        self.assertEqual(text, "Hello there")
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 11)
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")

    def test_tool_call_response(self):
        self.live.llm.reply = TOOL_REPLY
        _, data = self.live.post({"messages": USER, "tools": TOOLS})
        out = json.loads(data)["choices"][0]
        self.assertEqual(out["finish_reason"], "tool_calls")
        self.assertEqual(out["message"]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertTrue(out["message"]["tool_calls"][0]["id"].startswith("call_"))

    def test_tool_call_stream(self):
        self.live.llm.reply = TOOL_REPLY
        _, data = self.live.post({"messages": USER, "tools": TOOLS, "stream": True})
        chunks = [json.loads(l[6:]) for l in data.decode().split("\n\n") if l.startswith("data: {")]
        calls = [c["choices"][0]["delta"]["tool_calls"] for c in chunks if "tool_calls" in c["choices"][0]["delta"]]
        self.assertEqual(calls[0][0]["index"], 0)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_stop_string_cancels_the_model(self):
        _, data = self.live.post({"messages": USER, "stop": ["lo"]})
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "Hel")

    def test_refusals(self):
        self.assertEqual(self.live.post({"messages": []})[0], 400)
        self.assertEqual(self.live.post({"messages": USER, "n": 2})[0], 400)
        self.assertEqual(self.live.post({"messages": USER, "max_tokens": 0})[0], 400)
        self.assertEqual(self.live.post({"messages": USER}, headers={"Content-Type": "text/plain"})[0], 415)
        c = http.client.HTTPConnection(S.HOST, self.live.port, timeout=5)
        c.putrequest("GET", "/v1/models", skip_host=True)
        c.putheader("Host", "evil.example")
        c.endheaders()
        self.assertEqual(c.getresponse().status, 403)
        c.close()

    def test_prompt_limit(self):
        self.live.server.max_prompt_tokens = 3
        self.assertEqual(self.live.post({"messages": USER})[0], 400)
        self.assertEqual(self.live.llm.seen, [])

    def test_model_failure_keeps_serving(self):
        self.live.llm.fail = True
        status, data = self.live.post({"messages": USER})
        self.assertEqual(status, 200)
        self.assertIn("boom", json.loads(data)["error"]["message"])
        self.live.llm.fail = False
        self.assertEqual(json.loads(self.live.post({"messages": USER})[1])["choices"][0]["message"]["content"], "Hello there")

    def test_keep_alive_bytes_are_valid_json(self):
        old, S.KEEP_ALIVE_S = S.KEEP_ALIVE_S, 0.01
        self.addCleanup(setattr, S, "KEEP_ALIVE_S", old)
        gate = threading.Event()
        real = self.live.llm.stream

        def slow(ids, sp):
            gate.wait(0.2)
            return real(ids, sp)

        self.live.llm.stream = slow
        _, data = self.live.post({"messages": USER})
        self.assertTrue(data.startswith(b" "))
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "Hello there")

    def test_requests_run_one_at_a_time(self):
        results = []
        threads = [threading.Thread(target=lambda: results.append(self.live.post({"messages": USER})[0])) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual(results, [200] * 4)
        self.assertEqual(len(self.live.llm.seen), 4)


if __name__ == "__main__":
    unittest.main(verbosity=1)
