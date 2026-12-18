[![A0 Lite Plugin](https://api.agent-zero.ai/lite/plugins/badge.svg?repo=TerminallyLazy/persistent-reasoning-a0lite)](https://www.agent-zero.ai/p/lite/plugins/?repo=TerminallyLazy/persistent-reasoning-a0lite)

# Persistent Reasoning for A0 Lite

`/reasoning persistent` gives `gpt-6.3-astra` up to 24 hours to work on a task, including time spent using tools. The model can finish sooner. Use your existing Codex subscription or the separately billed OpenAI Responses API. The plugin never switches providers for you.

## Install

Requires A0 Lite 0.10.1 or later in the 0.x series. No extra packages, changes to A0 Lite, or other third-party plugins are needed.

Run these in A0 Lite, one at a time:

```text
/plugins check TerminallyLazy/persistent-reasoning-a0lite
/plugins install TerminallyLazy/persistent-reasoning-a0lite
/plugins on terminallylazy/persistent_reasoning
```

The plugin starts **off**. Turning it on adds the option without selecting a provider, model or reasoning level. If you enable it from a shell, run `/reload` in an open session.

## Use it

**Codex subscription.** For first-time sign-in, open `/provider` and choose **OpenAI Codex**. Selecting it by name alone doesn't sign you in. If you're already signed in:

```text
/provider codex
/model gpt-6.3-astra
/reasoning persistent
```

**OpenAI Responses API.** This uses `OPENAI_API_KEY` and **bills your API account separately** from ChatGPT. To enter the key interactively, open `/provider` and choose **OpenAI Responses**. With the key already set:

```text
/provider responses
/model gpt-6.3-astra
/reasoning persistent
```

Choose the model in the dialog if it opens. Then send your task as usual. `/reasoning` shows the current selection. `/thinking` and `/effort` are aliases. The setting is saved for that provider and model, not just the next message.

To go back to ordinary reasoning, use `/reasoning default` or a fixed level such as `/reasoning high`. Either clears persistent mode. Before disabling the plugin, reset the mode and switch away from `responses` if selected: this plugin provides that adapter. Then run `/plugins off terminallylazy/persistent_reasoning`.

## How the two providers differ

- **Responses** uses OpenAI's [hosted persistent reasoning beta](https://developers.openai.com/api/docs/guides/persistent-reasoning). It sends a `24h` deadline and one hosted `clock` tool instead of a fixed effort. A0 Lite runs only the local function calls, not the clock.
- **Codex** uses A0 Lite's bundled Codex sign-in and token refresh. The subscription backend rejects the public `clock` tool. Following [Codex's effort mapping](https://github.com/openai/codex/blob/5bf4ab4919cd25b26bf4a32c4793870841751bfe/codex-rs/protocol/src/openai_models/reasoning_effort.rs), the plugin sends `effort: "disabled"` with a developer instruction, current time and a **client-managed** deadline. It sends neither a hosted clock nor an experimental API deadline. The cutoff stays fixed across tool calls and doesn't renew. This is not the hosted beta.

To customize the Codex instruction, override `prompts/persistent-reasoning.md` in an A0 Lite config root. Keep `{deadline}` and `{now}` for the UTC timestamps.

## Usage, privacy and limits

- **Long turns can consume considerably more tokens, API credit or subscription allowance.** Keep A0 Lite running in the foreground. The deadline isn't a spending limit. Use `/stop` to interrupt a turn. Stopping locally doesn't guarantee the provider stops billing immediately or undo actions already taken by tools.
- Requests stream with `store: false`. A0 Lite keeps the provider's ordered output, including encrypted reasoning, in the chat history and sends it back to the same provider in persistent mode alongside tool results. Normal chat saving and context compaction still apply. `store: false` doesn't disable local chat history.
- Use native tool calling. Fixed effort, server-side conversation state, background mode, truncation and multi-agent mode aren't supported together with persistent reasoning. The plugin doesn't automatically resubmit interrupted persistent requests or fall back to a different provider.
- Internal compaction requests use ordinary reasoning. If Prompt Suggestion is installed separately, its follow-up predictions are skipped while persistent mode is selected.
- Model access depends on your account. Tests simulate both providers; live account availability and uninterrupted 24-hour operation haven't been verified.

## Test

From this directory, run:

```sh
~/.a0lite/app/.venv/bin/python -B tests/test_persistent.py
```

Set `A0LITE_APP` to the root of another A0 Lite checkout to test it instead. Tests use temporary settings, simulated provider responses and a loopback HTTP server for cancellation. They don't need credentials.

Parts of the Responses adapter are adapted from [A0 Lite](https://github.com/agent0ai/a0lite) under the [MIT license](LICENSE).
