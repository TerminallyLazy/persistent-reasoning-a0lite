"""Opt-in Astra persistent turns on the Responses API and the Codex subscription backend."""

import asyncio
import json
import socket
import threading
import time
from contextlib import aclosing, suppress
from contextvars import ContextVar
from dataclasses import replace
from functools import partial

from core import config, ui
from core.extensions import Call, after, before, extensible, wrap
from extensions import agent, llm, reasoning
from extensions import input as box

ASTRA = "gpt-6.3-astra"
DAY = 24 * 3600
MODE = "persistent_reasoning"
COST = "Up to 24h; may increase cost"
ORIGINAL = {api: llm.APIS[api] for api in ("codex", "responses") if api in llm.APIS}
turn_deadlines = ContextVar("persistent.deadlines", default=None)
compacting = ContextVar("persistent.compacting", default=False)


def supported(provider: llm.Provider, model: str) -> bool:
    return model == ASTRA and provider.api in ("codex", "responses") and provider.api in llm.APIS


def requested(provider: llm.Provider, model: str):
    """Accept the original /params setting too. Keep the plugin switch outside the request body on disk."""
    raw = provider.body.get("reasoning", {}).get("experimental", {}).get("persistent")
    if raw is not None:
        return raw
    if model != ASTRA:
        return None
    own = config.load().get("providers", {}).get(provider.name, {}).get("models", {}).get(model, {})
    if own.get(MODE) is True:
        return {"deadline": "24h"}
    return None


@before("core.config.save")
def keep_endpoint(call: Call) -> None:
    """Stock /provider saves only the key. Without a URL, disabling this preset breaks *all* provider lookups."""
    values = call.args[0] if call.args else call.kwargs["values"]
    providers = values.get("providers", {})
    if "responses" not in providers or "responses" in ORIGINAL:
        return
    saved = config.settings.get("providers", {}).get("responses", {})
    if "url" in saved or "url" in providers["responses"]:
        return
    preset = llm.PRESETS["responses"]
    defaults = {key: preset[key] for key in ("url", "api") if key not in saved}
    updated = {**values, "providers": {**providers, "responses": {**defaults, **providers["responses"]}}}
    if call.args:
        call.args = (updated, *call.args[1:])
    else:
        call.kwargs["values"] = updated


@after("core.commands.list_commands", order=1)
def commands(call: Call) -> None:
    """Extend the existing command and both aliases without changing its shared options."""
    original = call.result["reasoning"]
    options = original.options
    with suppress(RuntimeError):  # no provider selected yet
        if supported(*llm.current()):
            options = {**options, "persistent": COST}
    call.result["reasoning"] = replace(original, run=partial(choose, original.run), options=options)


async def choose(original, args: str) -> None:
    provider, model = llm.current()
    if not supported(provider, model):
        if args == "persistent":
            raise ValueError(f"Choose {ASTRA} on OpenAI Responses or Codex first.")
        return await original(args)
    active = requested(provider, model) is not None
    if not args:
        current = "persistent" if active else reasoning.level()
        if not box.asking():
            return ui.write(current)
        levels = dict.fromkeys(reasoning.known()[1], "")
        choices = {"default": reasoning.OPTIONS["default"], **levels, "persistent": COST}
        pick = list(choices).index(current) if current in choices else 0
        args = await box.run(box.Box(label="Reasoning", choices=list(choices.items()), pick=pick))
        if not args:
            return
    if not active and args != "persistent":
        return await original(args)
    # A single save clears mutually exclusive options, including overrides from a more distant root.
    effort = None if args in ("persistent", "default") else args
    body = {"reasoning": {"effort": effort, "experimental": {"persistent": None}}, "reasoning_effort": None}
    own = {MODE: args == "persistent", "body": body}
    config.save({"providers": {provider.name: {"models": {model: own}}}})
    agent.note(f"/reasoning {args}", f"Reasoning changed to {args}")


@before("plugins.terminallylazy.prompt_suggestion.extensions.suggestion.predict")
def skip_preview(call: Call) -> None:
    """An optional follow-up preview must not open another long-running turn."""
    provider, model = llm.current()
    if supported(provider, model) and requested(provider, model) is not None:
        call.result = ""


def last_reply(messages: list[dict]) -> dict:
    return next((m.get("_extras", {}) for m in reversed(messages) if m["role"] == "assistant"), {})


@wrap("extensions.agent.turn")
async def turn(call: Call, proceed):
    """Keep the cutoff through tool attachments, steering and automatic context compaction."""
    text = call.args[0] if call.args else call.kwargs["text"]
    token = turn_deadlines.set({} if text else last_reply(agent.messages).copy())
    try:
        return await proceed()
    finally:
        turn_deadlines.reset(token)


@wrap("extensions.compact.compact")
async def summarize(call: Call, proceed):
    """An internal summary is not a new persistent turn."""
    token = compacting.set(True)
    try:
        return await proceed()
    finally:
        compacting.reset(token)


def history(messages: list[dict], replay: str, kept: str) -> list[dict]:
    """Preserve output order, including encrypted reasoning and phases, before each local result."""
    items = []
    for message in messages:
        extras = message.get("_extras", {})
        if replay and replay in extras:
            items.extend(extras[replay])
            continue
        items.extend(extras.get(kept, []))
        role, content = message["role"], message.get("content") or ""
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"], "output": content})
        elif role != "system" and content:
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            kind = "output_text" if role == "assistant" else "input_text"
            pieces = []
            for part in parts:
                if part["type"] == "image_url":
                    pieces.append({"type": "input_image", "image_url": part["image_url"]["url"]})
                else:
                    pieces.append({"type": kind, "text": part["text"]})
            items.append({"role": role, "content": pieces})
        for call in message.get("tool_calls") or []:
            items.append({"type": "function_call", "call_id": call["id"], **call["function"]})
    return items


def validate(body: dict, mode) -> None:
    if body["model"] != ASTRA or mode != {"deadline": "24h"}:
        raise ValueError(f'Persistent reasoning requires {ASTRA} and deadline "24h".')
    if body["reasoning"].get("effort") is not None or "reasoning_effort" in body:
        raise ValueError("Persistent reasoning cannot use effort. Run /reasoning persistent to clear it.")
    if any(k in body for k in ("conversation", "truncation", "input", "previous_response_id")):
        raise ValueError("Persistent reasoning needs the full input history without truncation.")
    if body.get("multi_agent", {}).get("enabled") or body["store"] or not body["stream"] or body.get("background"):
        raise ValueError("Persistent reasoning needs stateless foreground streaming without multi_agent.")


def utc(seconds: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(seconds))


@extensible
def budget(now: float, deadline: float) -> str:
    """The Codex client supplies the deadline; the subscription does not accept a hosted clock."""
    return config.prompt("persistent-reasoning").replace("{deadline}", utc(deadline)).replace("{now}", utc(now))


async def responses(provider: llm.Provider, model: str, messages: list[dict], on_text, tools) -> dict:
    """Leave ordinary Codex calls to A0 Lite, including authentication and token renewal."""
    mode = requested(provider, model)
    settings = provider.body
    think = {"summary": "auto", **settings.get("reasoning", {})}
    if "persistent" in (think.get("effort"), settings.get("reasoning_effort")):
        raise ValueError("Use /reasoning persistent instead of setting effort to persistent.")
    if mode is not None:
        experimental = dict(think.pop("experimental", {}))
        experimental.pop("persistent", None)
        if experimental:
            think["experimental"] = experimental
        if compacting.get():
            mode = None
            settings = {**settings, "reasoning": think}
            if "tools" in settings:
                settings["tools"] = [t for t in settings["tools"] if t["type"] != "clock"]
            provider = replace(provider, body=settings)
    if mode is None and provider.api in ORIGINAL:
        return await ORIGINAL[provider.api](provider, model, messages, on_text, tools)

    llm.usage.clear()
    encrypted = "reasoning.encrypted_content"
    body = {"model": model, "store": False, "stream": True, "include": [encrypted], **settings, "reasoning": think}
    functions = [{"type": "function", **tool["function"]} for tool in tools or []]
    subscription = provider.api == "codex"
    kept = "codex.reasoning" if subscription else f"codex.reasoning.{provider.name}"
    replay = ""
    if mode is not None:
        if not supported(provider, model):
            raise ValueError(f"Persistent reasoning requires {ASTRA} on OpenAI Responses or Codex.")
        if config.load().get("tools") == "text" or (provider.name, model) in llm.without_tools:
            raise ValueError("Persistent reasoning requires native tool calls, not text tools.")
        validate(body, mode)
        replay = f"codex.output.{provider.name}"
        if encrypted not in body["include"]:
            body["include"] = [*body["include"], encrypted]
        body["tools"] = functions + [tool for tool in body.get("tools", []) if tool["type"] != "clock"]
        if subscription:
            think["effort"] = "disabled"  # Codex's wire value for Persistent, not a public API effort
        else:
            think.setdefault("experimental", {})["persistent"] = mode
            body["tools"].append({"type": "clock"})
    elif functions:
        body.setdefault("tools", functions)
    items = history(messages, replay, kept)
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    if system and "instructions" not in body:
        items.insert(0, {"role": "developer", "content": system})
    body.setdefault("input", items)
    if not replay or not subscription:
        return await receive(provider, body, on_text, replay, kept)

    key = f"codex.deadline.{provider.name}"
    deadlines = turn_deadlines.get()
    previous = deadlines if deadlines is not None else last_reply(messages)
    now = time.time()
    deadline = previous.get(key, now + DAY)
    if deadline <= now:
        raise ValueError(f"{provider.name}: reasoning_deadline_exceeded")
    items.append({"role": "developer", "content": budget(now, deadline)})
    try:
        async with asyncio.timeout(deadline - now) as timer:
            reply = await receive(provider, body, on_text, replay, kept)
    except TimeoutError as error:
        if not timer.expired():
            raise ValueError(f"{provider.name}: request timed out") from error
        raise ValueError(f"{provider.name}: reasoning_deadline_exceeded") from error
    if reply.get("tool_calls"):
        reply["_extras"][key] = deadline
        if deadlines is not None:
            deadlines[key] = deadline
    elif deadlines is not None:
        deadlines.pop(key, None)
    return reply


async def events(provider: llm.Provider, body: dict):
    """Use A0 Lite's signed fetch, but allow idle reads and interrupt them on cancellation."""
    loop, queue = asyncio.get_running_loop(), asyncio.Queue()
    connection, stopped = None, False

    def read() -> None:
        nonlocal connection
        try:
            with llm.fetch(provider, "/responses", body) as response:
                with suppress(AttributeError):  # urllib has no public API for interrupting an idle read
                    connection = response.fp.raw._sock
                    connection.settimeout(DAY + 600)
                if stopped:
                    return
                for line in response:
                    if stopped:
                        return
                    if line.startswith(b"data:"):
                        if line[5:].strip() == b"[DONE]":
                            break
                        loop.call_soon_threadsafe(queue.put_nowait, json.loads(line[5:]))
            last = None
        except Exception as error:
            last = error
        if not stopped:
            loop.call_soon_threadsafe(queue.put_nowait, last)

    threading.Thread(target=read, daemon=True).start()
    try:
        while (event := await queue.get()) is not None:
            if isinstance(event, Exception):
                raise event
            yield event
    finally:
        stopped = True
        if sock := connection:
            with suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)


async def receive(provider: llm.Provider, body: dict, on_text, replay: str, kept: str) -> dict:
    """Only local function calls go to A0 Lite. Never retry a broken persistent turn as a text-only request."""
    reply, output = {"role": "assistant", "content": ""}, []
    stream = events(provider, body) if replay else llm.events(provider, "/responses", body)
    try:
        async with aclosing(stream):
            async for event in stream:
                kind, item, response = event.get("type"), event.get("item") or {}, event.get("response") or {}
                if error := event if kind == "error" else response.get("error"):
                    raise RuntimeError(f"{provider.name}: {error.get('message') or error}")
                if kind in ("response.incomplete", "response.failed"):
                    reason = (response.get("incomplete_details") or {}).get("reason") or kind
                    raise ValueError(f"{provider.name}: {reason}")
                if kind == "response.output_text.delta":
                    text = event["delta"] if reply["content"] else event["delta"].lstrip()
                    if text:
                        reply["content"] += text
                        on_text(text)
                if kind == "response.output_item.added" and item["type"] == "function_call":
                    llm.calling()
                if kind == "response.output_item.done":
                    output.append(item)
                if counted := response.get("usage"):
                    llm.usage.update(prompt_tokens=counted["input_tokens"], completion_tokens=counted["output_tokens"],
                                     total_tokens=counted["total_tokens"], prompt_tokens_details=counted.get("input_tokens_details"))
                if kind == "response.completed":
                    output = response.get("output") or output
                    break
            else:
                if replay:
                    raise ValueError(f"{provider.name}: persistent response ended before completion")
    except (*llm.LOST, RuntimeError) as error:
        if not replay:
            raise
        raise ValueError(f"Persistent request failed: {error}") from error

    if not reply["content"]:
        parts = (part for item in output if item["type"] == "message" for part in item["content"])
        if text := "".join(part["text"] for part in parts if part["type"] == "output_text").lstrip():
            reply["content"] = text
            on_text(text)
    reasoning_items = [item for item in output if item["type"] == "reasoning"]
    for item in output:
        if item["type"] == "function_call":
            function = {"name": item["name"], "arguments": item["arguments"]}
            reply.setdefault("tool_calls", []).append({"id": item["call_id"], "type": "function", "function": function})
    if replay:
        if not reply["content"] and not reply.get("tool_calls"):
            raise ValueError(f"{provider.name}: persistent response finished without text or a function call")
        if output:
            reply["_extras"] = {replay: output}
    elif reasoning_items and "tool_calls" in reply:
        reply["_extras"] = {kept: reasoning_items}
    summary = "\n\n".join(part.get("text", "") for item in reasoning_items for part in item.get("summary") or [])
    return llm.thought(reply, summary)


llm.PRESETS.setdefault("responses", {
    "title": "OpenAI Responses",
    "description": "OpenAI pay-as-you-go Responses API",
    "url": "https://api.openai.com/v1",
    "api": "responses",
    "key": "$OPENAI_API_KEY",
    "reasoning": {"field": "reasoning/effort"},
})
llm.APIS["responses"] = responses
if "codex" in ORIGINAL:
    llm.APIS["codex"] = responses
