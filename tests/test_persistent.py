"""Exercise stock A0 Lite with disposable settings, simulated providers and one loopback server."""

import asyncio
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import chdir
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, patch

PLUGIN = Path(__file__).resolve().parents[1]
APP = Path(os.getenv("A0LITE_APP", Path.home() / ".a0lite/app")).resolve()
NAME = "terminallylazy/persistent_reasoning"
ASTRA = "gpt-6.3-astra"
CLOCK = {"type": "clock"}
TOOLS = [{"type": "function", "function": {"name": "terminal", "parameters": {}}}]
CALL = {"type": "function_call", "call_id": "c1", "name": "terminal", "arguments": "{}"}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "ok"}
FINAL = {"type": "message", "role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "Done"}]}


def setUpModule():
    global agent, box, chat, codex, commands, compact, config, extensions, llm, persistent, plugins, ui, settings
    home = Path(unittest.enterModuleContext(tempfile.TemporaryDirectory())).resolve()
    unittest.enterModuleContext(chdir(home))
    env = {"HOME": str(home), "A0LITE_HOME": str(home / "state"), "PATH": os.defpath, "OPENAI_API_KEY": "mock"}
    unittest.enterModuleContext(patch.dict(os.environ, env, clear=True))
    sys.path.insert(0, str(APP / "a0lite"))
    unittest.addModuleCleanup(sys.path.pop, 0)
    root = home / "state/config/.a0lite"
    folder = root / "plugins" / NAME
    folder.parent.mkdir(parents=True)
    folder.symlink_to(PLUGIN)
    settings = root / "config.json"
    from core import commands, config, extensions, plugins, ui
    assert NAME in plugins.found() and NAME not in {p.name for p in plugins.enabled()}
    config.save({"plugins": {NAME: True}})
    extensions.load()
    from extensions import agent, chat, compact, input as box, llm
    from plugins.a0lite.codex.extensions import codex
    from plugins.terminallylazy.persistent_reasoning.extensions import persistent


def sse(*events):
    return io.BytesIO("".join(f"data: {json.dumps(event)}\n\n" for event in events).encode())


def complete(output, *events):
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    return sse(*events, {"type": "response.completed", "response": {"output": output, "usage": usage}})


class Persistent(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        settings.write_text(json.dumps({"plugins": {NAME: True}, "provider": "", "model": ""}))
        config.layers = None
        box.boxes.clear()
        agent.messages.clear()
        agent.attachments.clear()
        llm.without_tools.clear()
        llm.usage.clear()
        self.enterContext(patch.object(ui, "terminal", io.StringIO()))
        self.enterContext(patch.object(ui, "write"))
        self.enterContext(patch("os.get_terminal_size", return_value=os.terminal_size((90, 30))))
        self.enterContext(patch("extensions.progress.begin"))
        self.enterContext(patch.object(config, "env", return_value={codex.ACCESS: "simulated"}))
        claims = {"exp": 10**10, "https://api.openai.com/auth": {"chatgpt_account_id": "acct"}}
        self.enterContext(patch.object(codex, "claims", return_value=claims))
        self.send = self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("unexpected request")))
        self.messages = [{"role": "system", "content": "instructions"}, {"role": "user", "content": "check"}]
        self.seen = []

    def tearDown(self):
        chat.end()

    async def select(self, provider="responses", model=ASTRA):
        await commands.run(f"/provider {provider}")
        await commands.run(f"/model {model}")
        selected, current = llm.current()
        self.assertEqual((selected.name, current), (provider, model))

    async def enable(self, provider="responses"):
        await self.select(provider)
        await commands.run("/reasoning persistent")

    async def ask(self):
        return await llm.complete(self.messages, self.seen.append, TOOLS)

    def body(self, index=-1):
        return json.loads(self.send.call_args_list[index].args[0].data)

    async def test_opt_in_and_supported_models(self):
        self.assertTrue(plugins.found()[NAME].meta["disabled"])
        self.assertIn(NAME, {p.name for p in plugins.enabled()})
        await commands.run("/help")
        self.assertNotIn("persistent", commands.find("reasoning").options)
        config.save({"providers": {"test": {"url": "https://invalid.test"}}})
        for provider, model in [("test", ASTRA), ("responses", "other"), ("codex", "other")]:
            await self.select(provider, model)
            self.assertNotIn("persistent", commands.find("reasoning").options)
            with self.assertRaisesRegex(ValueError, ASTRA):
                await commands.run("/reasoning persistent")
        for provider in ("responses", "codex"):
            await self.select(provider)
            self.assertIn("persistent", commands.find("reasoning").options)
        self.send.assert_not_called()

    async def test_dialog_aliases_reload_and_model_scoping(self):
        await self.select()
        await commands.run("/thinking high")
        with patch.object(box, "asking", return_value=True), patch.object(box, "run", return_value="persistent") as dialog:
            await commands.run("/reasoning")
            shown = dialog.call_args.args[0]
            self.assertEqual(shown.choices[shown.pick][0], "high")
            self.assertIn("persistent", dict(shown.choices))
        config.layers = None  # reload from disk
        self.assertEqual(llm.current()[0].body, {})
        with patch.object(box, "asking", return_value=True), patch.object(box, "run", return_value=None) as dialog:
            await commands.run("/effort")
            shown = dialog.call_args.args[0]
            self.assertEqual(shown.choices[shown.pick][0], "persistent")
        with patch.object(ui, "write") as write:
            await commands.run("/reasoning")
            write.assert_called_with("persistent")
            await self.select("codex")
            await commands.run("/reasoning")
            write.assert_called_with("default")
        # A saved /provider entry must still be readable without the plugin's preset.
        with patch.dict(llm.PRESETS):
            llm.PRESETS.pop("responses")
            self.assertIn("codex", llm.providers())
            self.assertEqual(llm.providers()["responses"].api, "responses")
        await self.select()
        await commands.run("/effort low")
        self.assertEqual(llm.current()[0].body, {"reasoning": {"effort": "low"}})
        self.assertIsNone(persistent.requested(*llm.current()))
        await commands.run("/thinking persistent")
        await commands.run("/reasoning default")
        self.assertIsNone(persistent.requested(*llm.current()))
        self.assertEqual(llm.current()[0].body, {})

    async def test_public_request_and_exact_replay(self):
        await self.select()
        own = {"reasoning": {"effort": "high"}, "tools": [CLOCK, {"type": "web_search"}, CLOCK], "include": ["message.output_text.logprobs"]}
        config.save({"providers": {"responses": {"body": own}}})
        await commands.run("/reasoning persistent")
        output = [
            {"type": "reasoning_deadline", "deadline": "2026-01-02T00:00:00Z", "reason": "activated"},
            {"type": "current_time_reminder", "current_time": "2026-01-01T00:00:00Z"},
            {"type": "reasoning", "encrypted_content": "opaque", "summary": [{"type": "summary_text", "text": "Checking"}]},
            {"type": "clock_call", "call_id": "time"},
            {"type": "clock_call_output", "call_id": "time", "output": "2026-01-01T00:01:00Z"},
            {"type": "message", "role": "assistant", "phase": "commentary", "content": [{"type": "output_text", "text": "Start"}]},
            CALL,
        ]
        delta = {"type": "response.output_text.delta", "delta": "  Start"}
        self.send.side_effect = [complete(output, delta, {"type": "response.output_item.done", "item": CALL}), complete([FINAL]), complete([FINAL])]
        first = await self.ask()
        self.assertEqual([call["id"] for call in first["tool_calls"]], ["c1"])
        self.assertEqual(first["_extras"]["llm.reasoning"], "Checking")
        self.messages.extend([json.loads(json.dumps(first)), RESULT])
        await self.ask()
        self.assertEqual(self.seen, ["Start", "Done"])
        self.assertEqual(llm.usage["total_tokens"], 5)
        for i, call in enumerate(self.send.call_args_list):
            request = call.args[0]
            self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
            self.assertEqual(request.get_header("Authorization"), "Bearer mock")
            self.assertFalse(request.has_header("Chatgpt-account-id"))
            body = self.body(i)
            self.assertEqual((body["model"], body["store"], body["stream"]), (ASTRA, False, True))
            self.assertEqual(body["reasoning"], {"summary": "auto", "experimental": {"persistent": {"deadline": "24h"}}})
            self.assertEqual(body["include"], [*own["include"], "reasoning.encrypted_content"])
            self.assertEqual(body["tools"], [{"type": "function", **TOOLS[0]["function"]}, {"type": "web_search"}, CLOCK])
        start = self.body(0)["input"]
        self.assertEqual(start[0], {"role": "developer", "content": "instructions"})
        self.assertEqual(self.body()["input"], [*start, *output, {"type": "function_call_output", "call_id": "c1", "output": "ok"}])
        await self.enable("codex")
        await self.ask()
        self.assertNotIn(output[0], self.body()["input"])
        self.assertNotIn(output[2], self.body()["input"])

    async def test_codex_signing_budget_tool_attachments_and_fresh_turn(self):
        await self.enable("codex")
        config.save({"providers": {"codex": {"body": {"tools": [CLOCK]}}}})
        self.send.side_effect = [complete([CALL]), complete([FINAL]), complete([FINAL])]
        with patch("time.time", return_value=1767225600) as now:
            reply = await self.ask()
            self.messages.extend([json.loads(json.dumps(reply)), RESULT, {"role": "user", "content": "attached"}])
            now.return_value += 60
            final = await self.ask()
            for i, call in enumerate(self.send.call_args_list):
                request = call.args[0]
                self.assertEqual(request.full_url, "https://chatgpt.com/backend-api/codex/responses")
                self.assertEqual(request.get_header("Chatgpt-account-id"), "acct")
                self.assertEqual(request.get_header("Authorization"), "Bearer simulated")
                body = self.body(i)
                self.assertEqual(body["tools"], [{"type": "function", **TOOLS[0]["function"]}])
                self.assertEqual(body["reasoning"], {"summary": "auto", "effort": "disabled"})
                self.assertEqual(body["input"][-1]["role"], "developer")
                self.assertIn("2026-01-02 00:00:00 UTC", body["input"][-1]["content"])
            self.assertIn("2026-01-01 00:01:00 UTC", self.body()["input"][-1]["content"])
            self.assertEqual(self.body()["input"][-4], CALL)
            self.assertEqual(self.body()["input"][-3]["type"], "function_call_output")
            now.return_value += 86400
            with self.assertRaisesRegex(ValueError, "reasoning_deadline_exceeded"):
                await self.ask()
            self.assertEqual(self.send.call_count, 2)
            self.messages.extend([final, {"role": "user", "content": "next"}])
            await self.ask()
            self.assertIn("2026-01-03 00:01:00 UTC", self.body()["input"][-1]["content"])

    async def test_codex_turn_keeps_its_cutoff_even_after_compaction(self):
        await self.enable("codex")
        self.send.side_effect = [complete([CALL]), complete([FINAL], {"type": "response.output_text.delta", "delta": "Summary"}), complete([FINAL])]
        agent.messages[:] = self.messages[1:]
        with patch("time.time", return_value=1767225600) as now:
            async def more(calls):
                if calls:
                    now.return_value += 300
                    await compact.compact()
                    return ["Continue"]
                return []

            with patch.object(agent, "more", more), patch.object(agent.tools, "run", return_value="ok") as tool:
                await agent.turn("check")
            tool.assert_awaited_once()
        self.assertEqual(self.send.call_count, 3)
        self.assertEqual(self.body(1)["reasoning"], {"summary": "auto"})
        self.assertIn("2026-01-01 00:05:00 UTC", self.body()["input"][-1]["content"])
        self.assertIn("2026-01-02 00:00:00 UTC", self.body()["input"][-1]["content"])
        self.assertEqual(agent.messages[-1]["content"], "Done")
        self.assertIsNone(persistent.turn_deadlines.get())

    async def test_codex_prompt_override(self):
        await self.enable("codex")
        with patch.object(config, "prompt", return_value="From {now} until {deadline}.") as prompt:
            text = persistent.budget(1767225600, 1767312000)
        prompt.assert_called_once_with("persistent-reasoning")
        self.assertEqual(text, "From 2026-01-01 00:00:00 UTC until 2026-01-02 00:00:00 UTC.")

    async def test_raw_params_and_reset(self):
        await self.select("codex")
        await commands.run("/params reasoning/experimental/persistent/deadline=24h")
        with patch.object(ui, "write") as write:
            await commands.run("/reasoning")
            write.assert_called_with("persistent")
        self.send.side_effect = [complete([FINAL])]
        await self.ask()
        self.assertNotIn(CLOCK, self.body()["tools"])
        self.assertEqual(self.body()["reasoning"], {"summary": "auto", "effort": "disabled"})
        await commands.run("/reasoning default")
        self.assertEqual(llm.current()[0].body, {})
        self.assertIsNone(persistent.requested(*llm.current()))

    async def test_normal_requests_preserve_settings(self):
        await self.select("codex")
        await commands.run("/params reasoning/experimental/other=true")
        with patch.dict(persistent.ORIGINAL, codex=AsyncMock(return_value={"role": "assistant", "content": "ok"})):
            await self.ask()
            original = persistent.ORIGINAL["codex"]
            original.assert_awaited_once()
            self.assertEqual(original.call_args.args[0].body, {"reasoning": {"experimental": {"other": True}}})
        await self.enable()
        await commands.run("/reasoning high")
        await commands.run("/params reasoning/experimental/other=true")
        self.send.side_effect = [complete([FINAL])]
        await self.ask()
        self.assertEqual(self.body()["reasoning"], {"summary": "auto", "effort": "high", "experimental": {"other": True}})
        self.assertNotIn(CLOCK, self.body()["tools"])

    async def test_conflicts_never_reach_the_network(self):
        await self.enable()
        provider, model = llm.current()
        for key, value in [("stream", False), ("store", True), ("background", True), ("model", "other"), ("truncation", "auto"),
                           ("conversation", "x"), ("previous_response_id", "x"), ("input", []), ("multi_agent", {"enabled": True}),
                           ("reasoning_effort", "low"), ("reasoning", {"effort": "high"}),
                           ("reasoning", {"experimental": {"persistent": {"deadline": "1h"}}})]:
            with self.subTest(key=key), patch.dict(provider.body, {key: value}), self.assertRaises(ValueError):
                await llm.APIS[provider.api](provider, model, [], self.seen.append, None)
        await commands.run("/reasoning default")
        await commands.run("/params reasoning/effort=persistent")
        with self.assertRaisesRegex(ValueError, "/reasoning persistent"):
            await self.ask()
        self.send.assert_not_called()

    async def test_clock_refusal_does_not_retry_as_text_tools(self):
        await self.enable("codex")
        refusal = io.BytesIO(b'{"detail":"Unsupported tool type: clock"}')
        self.send.side_effect = urllib.error.HTTPError("https://invalid.test", 400, "Bad Request", {}, refusal)
        with self.assertRaisesRegex(ValueError, "Unsupported tool type: clock"):
            await self.ask()
        self.send.assert_called_once()
        self.assertNotIn(CLOCK, self.body()["tools"])
        self.assertFalse(llm.without_tools)

    async def test_interruption_empty_and_expired_responses_are_not_retried(self):
        await self.enable()
        expired = {"type": "response.incomplete", "response": {"incomplete_details": {"reason": "reasoning_deadline_exceeded"}}}
        for outcome, error in [(sse(expired), "reasoning_deadline_exceeded"), (sse({"type": "response.created"}), "before completion"),
                               (complete([]), "without text"), (sse({"type": "error", "message": "tool refused"}), "tool refused"),
                               (ConnectionResetError("disconnected"), "disconnected"), (TimeoutError("read timeout"), "read timeout")]:
            self.send.reset_mock()
            self.send.side_effect = [outcome, AssertionError("retried")]
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                await self.ask()
            self.send.assert_called_once()
        self.assertFalse(llm.without_tools)

    async def test_compaction_and_optional_prediction_are_not_persistent(self):
        await self.enable()
        agent.messages[:] = self.messages[1:]
        self.send.side_effect = [complete([FINAL])]
        await compact.compact()
        self.assertEqual(self.body()["reasoning"], {"summary": "auto"})
        self.assertNotIn(CLOCK, self.body().get("tools", []))
        self.assertFalse(persistent.compacting.get())
        # Register only a dummy extension target. The other plugin isn't required.
        async def predict():
            return "ordinary"

        predict.__module__ = "plugins.terminallylazy.prompt_suggestion.extensions.suggestion"
        predict.__qualname__ = "predict"
        sample = extensions.extensible(predict)
        self.assertEqual(await sample(), "")
        await commands.run("/reasoning default")
        self.assertEqual(await sample(), "ordinary")
        self.send.assert_called_once()

    async def test_codex_cutoff_cancels_a_stalled_request_once(self):
        await self.enable("codex")
        started = []

        async def stalled(*args):
            started.append(True)
            await asyncio.Event().wait()
            yield {}

        with patch.object(persistent, "DAY", 0.05), patch.object(persistent, "events", stalled):
            with self.assertRaisesRegex(ValueError, "reasoning_deadline_exceeded"):
                await asyncio.wait_for(self.ask(), 2)
        self.assertEqual(started, [True])

    async def test_cancelling_an_idle_http_stream_disconnects(self):
        await self.enable()
        sent, closed = asyncio.Event(), threading.Event()
        loop = asyncio.get_running_loop()

        class Idle(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response_only(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"type":"response.output_text.delta","delta":"ready"}\n\n')
                self.connection.settimeout(4)
                if self.connection.recv(1) == b"":
                    closed.set()

        with HTTPServer(("127.0.0.1", 0), Idle) as server:
            server.timeout = 4
            thread = threading.Thread(target=server.handle_request, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            config.save({"providers": {"responses": {"url": url}}})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            def loopback(request, timeout):
                self.assertEqual(request.full_url, url + "/responses")
                return opener.open(request, timeout=timeout)

            self.send.side_effect = loopback
            task = loop.create_task(llm.complete(self.messages, lambda _: sent.set()))
            try:
                await asyncio.wait_for(sent.wait(), 3)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            self.assertTrue(await asyncio.to_thread(closed.wait, 2))
            await asyncio.to_thread(thread.join, 1)
            self.send.assert_called_once()


if __name__ == "__main__":
    unittest.main()
