# Configuration

[← Back to README](../README.md) · [TOOLS.md](TOOLS.md) · [TELEGRAM.md](TELEGRAM.md) · [DEPLOYMENT.md](DEPLOYMENT.md)

`config.toml` is committed and holds no secrets. `.env` holds the secrets and is gitignored. Every config value can also be set as an environment variable:

```bash
LUMI__LLM__MODEL=qwen3:8b
LUMI__TOOLS__MODE=bypass
LUMI__TOOLS__SHELL__TIMEOUT_SECONDS=10
LUMI__TOOLS__WEB__PROVIDER_ORDER=you,tavily
LUMI__TOOLS__WEB__PROVIDERS__MCP__CODE_TIMEOUT_SECONDS=30
```

Precedence: dataclass defaults < `config.toml` < `config.local.toml` (gitignored)
< `LUMI__*` environment variables.

## The LLM

Any OpenAI-compatible endpoint: OpenAI, Ollama, LM Studio, vLLM, llama.cpp,
Groq, OpenRouter, Together, Nous. Put the key in `.env`, and the endpoint
wherever suits you:

```bash
# .env — per machine. This is the usual place.
OPENAI_API_KEY=sk-or-whatever
OPENAI_BASE_URL=http://localhost:20128/v1
OPENAI_MODEL=nemotron-3-nano-reasoning
```

```toml
# config.toml — per project, overrides the environment
[llm]
base_url = "https://openrouter.ai/api/v1"
model = "anthropic/claude-sonnet-4.5"
api_key_env = "OPENROUTER_API_KEY"   # this endpoint's own key variable
inference_retries = 4                 # extra attempts; 5 requests total
inference_retry_delay = 0.5           # seconds before the first retry
```

Images sent in Telegram are passed through the standard OpenAI multimodal content array, so any endpoint that accepts `image_url` parts works. Set `vision_model` to a vision-capable id (`gpt-4o`, `claude-3.5+`, `gemini-2.*`, `llama-3.2-vision`, `qwen2-vl`, …) and photo turns go to it while everything else stays on `model` — same endpoint, same keys. Leave it empty and photos go to `model` too, which then has to be vision-capable or they will fail.

Resolution order, most specific wins:

1. `LUMI__LLM__*` environment overrides
2. `config.local.toml`, then `config.toml`
3. For unset endpoint/model fields: `OPENAI_BASE_URL` (or `OPENAI_API_BASE` / `OPENAI_API_BASE_URL`), `OPENAI_MODEL`, and `OPENAI_VISION_MODEL`
4. Built-in defaults (OpenAI and `gpt-4.1-mini` for the main route)

`api_key_env` names the environment variable containing the credential; it is
not the credential itself.

The inference retry settings (`inference_retries`,
`inference_retry_delay`) and reasoning settings (`reasoning`,
`reasoning_effort`, `reasoning_tokens`, `show_reasoning`) are Lumi's own, so
they resolve from `config.toml` and `LUMI__LLM__*` only — no bare environment
variable. See [Reasoning models](#reasoning-models).

Always check what actually took effect:

```bash
lumi config --key llm.base_url      # -> http://localhost:20128/v1
lumi config --key llm.model         # -> nemotron-3-nano-reasoning
lumi config --key llm.vision_model  # -> gpt-4o (empty means: use llm.model for photos)
lumi config --key llm.file_model    # resolved file model, including the default fallback
lumi config --key llm.key_strategy  # -> fallback
lumi doctor | grep llm              # -> model via endpoint (from OPENAI_BASE_URL), keys: fallback
```

If a call fails, the error names the endpoint, model, and key variable it used, so a key rejected by the wrong host is obvious immediately. Transient connection, timeout, 408/409/429, 5xx and empty-answer failures get the configured bounded retry budget with exponential backoff. Permanent request errors such as 400, 404 and 422 are reported immediately. `temperature = null` omits the parameter, which some reasoning models require.

### Photo and PDF routing

With no dedicated OCR endpoint (`tools.ocr.base_url` empty), the model choice
is:

| Configured models | Text-only context | Photos / image files | Scanned PDF pages |
|-|-|-|-|
| Default only | default | default | refused |
| Default + vision | default | vision | refused |
| Default + file | default | default | file |
| All three | default | vision | file |

Use `LUMI__LLM__VISION_MODEL` for photos and `LUMI__LLM__FILE_MODEL` for scanned
PDFs. PDF pages with embedded text are extracted locally without inference.
The selected model for image files or rendered PDF pages must accept images;
`file_model` is a chat-completions model, not a dedicated `/ocr` model ID.
Chat turns remain on the vision route while any image is still in their context.

Scanned pages are never sent to the default model: most endpoints answer text
with a model that cannot see images, so without an explicitly configured file
model the read is refused with the fix in the message. Embedded-text pages
still come out — they need no model at all.

For separate endpoints or credentials, use `[llm.vision]` and `[llm.file]`:

```toml
[llm.vision]
base_url = "https://openrouter.ai/api/v1"
api_key_env = "OPENROUTER_API_KEY"
# model = "your-vision-model"

[llm.file]
# model = "your-document-chat-model"
```

Each route inherits unspecified fields from `[llm]`. A route's `model` takes
precedence over its flat `vision_model` or `file_model` setting. The file
route never inherits the vision endpoint, model, or key. `base_url` is the
whole routing decision — every endpoint speaks the same wire format, so there
is no provider preset to pick.

`tools.ocr.base_url` selects a dedicated document API instead of local PDF
extraction; there is no provider preset, only the endpoint. That path uses
`tools.ocr.model`, `tools.ocr.base_url`, and `tools.ocr.api_key_env`; it does
not use `llm.file_model`. The URL must be absolute HTTP(S). A `base_url` other
than Mistral's also needs `tools.ocr.model`; there is no portable default, so
an empty model makes the tool unavailable instead of sending Mistral's id to
another host. Missing OCR credentials on the hosted Mistral endpoint make the
tool unavailable too, with no automatic switch to another provider. The API
path follows Mistral's documented request shape: an explicit `max_pages` ask
becomes the 0-based `pages` parameter, `table_format` (`""` / `markdown` /
`html`) picks the table output format, `extract_header` / `extract_footer`
strip the repeating page header/footer, and page numbers come from the
response's `index` field. Local image files still use the photo
route. Public document URLs require the dedicated API, and `max_pages` applies
only to local PDF processing.

## No output ceiling

`max_tokens` is `0` by default, which sends **no** `max_tokens` /
`max_completion_tokens` parameter at all. The provider's own output limit
applies, and the model writes as long as it has something to say.

A number here is not a "generous default"; it is a wall the model stops at. A 2000-token answer is not a long answer; it is an answer cut off mid-sentence.
If your provider needs a specific limit, set it:

```toml
[llm]
max_tokens = 32000
```

`reasoning_tokens` adds headroom on top for the thinking trace, and is also `0`
by default: with no ceiling being sent there is nothing to add it to, and the
provider's own limit already covers the trace.

The same rule applies to the tools — nothing is cut at the source any more:

| Setting | Default | 0 means |
|-|-|-|
| `llm.max_tokens` | `0` | no ceiling sent; the provider decides |
| `llm.reasoning_tokens` | `0` | no separate thinking headroom |
| `tools.shell.max_output_chars` | `0` | the command's whole output is sent |
| `tools.web.max_content_chars` | `0` | no page or hit is cut short |
| `tools.files.max_read_chars` | `200000` | no cap |

`llm.max_memory_chars` is the exception, and deliberately so — see
[the memory file](#the-memory-file) below.

What does get cut is decided by the context window instead, and only when the
conversation actually outgrows the model — see
[The context window](#the-context-window).

## The context window

History is budgeted in **tokens against the model's window**, not counted in messages. A message count is what makes a bot forget: sixty messages is a busy afternoon, and the moment the count is exceeded the oldest prefix is deleted, so the model is later asked about something it has never seen and answers from imagination. With a 200k window you get the last 200k tokens instead, which on a normal day is *everything*.

```toml
[llm]
context_window = 200000        # your model's real limit
context_headroom = 16000       # kept free for the reply
context_target = 1.0            # trim older turns to this share of the usable budget
auto_compact_percent = 0       # condense at this percent of the usable budget; 0 = off
summary_model = ""             # model that writes the condensed record; empty = the chat's own
context_keep_recent = 12       # tail messages never condensed
compaction = true              # summarise before dropping
history_turns = 0              # replay as much as fits
max_conversations = 32         # chats held in memory at once
```

When the window fills, the oldest part is condensed rather than deleted. The order is:

1. **Old tool output is elided** to one line saying what ran. It is the bulkiest and least conversational thing in any context, and the model already has what it needed from it.
2. **The oldest turns are summarised** by the model itself, with instructions to keep decisions, facts about you, files and versions, and anything unfinished — and to leave out the sequence of tool calls. The record replaces the turns it covers.
3. **Only if that is not enough** are turns dropped verbatim, and only if the model would not write a record.
4. **Last resort**, a single message too big for the window on its own gets cut. The system prompt and the turn being answered are never cut.

The record is written to `data/history/<chat_id>.jsonl` as a `summary` row, so a
restart inherits the thread instead of starting it over. `/context` shows the
window, what is in use, and the record itself.

`context_target` is a soft fill line, expressed as a fraction of the usable
budget (`context_window - context_headroom`). The default `1.0` means "no
opinion of your own": with `auto_compact_percent` off the fill line stays on
the hard budget, and with it on, the landing point defaults to half the usable
budget — see the next section. An explicit `0.7` trims older turns back to 70%
of the usable budget, leaving slack for the next turn and its tool output. The
target cannot go below the system prompt, summary note, and protected recent
tail; if those already need more space, Lumi keeps the reachable floor and logs
a warning rather than pretending the target was met.

### Auto-compact: condensing at a percentage

`auto_compact_percent` is the same fill line spelled the way `/status` and
`/context` report it: a percentage of the usable budget. `0` (the default) is
off, and the conversation is condensed only when it reaches the hard budget.
`70` condenses the oldest turns as soon as a chat reaches 70% of that budget,
so the remaining third is there for the turn being answered — a big tool result
or a late reply — instead of being spent first and reclaimed under pressure.

```toml
[llm]
auto_compact_percent = 70
```

```bash
# .env — same setting, and it wins over config.toml
LUMI__LLM__AUTO_COMPACT_PERCENT=70
```

It is a bare number (`70`, not `70%`) and it is a **trigger**, not the landing
point. Where the conversation is trimmed back to is `context_target`: with a
`context_target` you set yourself, that value wins (capped by the trigger, and
`100` is the hard budget, so no value can push a request past the provider's
real limit). With `context_target` left at its default, the landing point is
**half the usable budget, capped by the trigger** — so `auto_compact_percent = 70`
condenses at 70% and trims back to 50%, which is the hysteresis that keeps a
long chat from re-summarising at every crossing: the next trigger is a full
20 points of budget away, not the very next turn. To pin the landing to the
trigger instead, set `context_target` to the same fraction (say `0.7`).

When condensing fires, the chat is told: one line summarising what was
condensed and how much, ahead of that turn's reply. `/context` still shows the
full picture.

### The summariser model

The condensing call runs on the chat's own model — the one that has to live
with the record. `summary_model` overrides that: a catalog id
(`provider/model`, an alias, or `default`) or a bare model name on the
configured endpoint. Useful for putting condensing on a small cheap model on
a busy endpoint, or on a model a `/model`-switched chat could not reach.

```toml
[llm]
summary_model = "provider/haiku-class-model"
```

A name nothing resolves to warns and falls back to the chat's own model — a
typo in a housekeeping setting must not fail a turn.

Two consequences worth knowing. The first is cost: each condensing pass is one
extra model call, so a lower percentage buys slack with more calls — 70 is a
sensible ceiling for a long chat, 30 is a lot of summarising. The second is
that with `compaction = false` the trigger has nothing to summarise with, and
trims the oldest turns away verbatim instead; Lumi logs a warning saying so
rather than quietly deleting history.

Two invariants worth knowing: an assistant's tool calls always move with their
tool results (half of either is a 400, not a shorter conversation), and the
newest `context_keep_recent` messages are never condensed — losing the newest
turns is how a model starts contradicting the message it was replying to.

### Memory

Long-term memory is **one file per chat**: `data/memory/<chat_id>/MEMORY.md`. A
private chat's id is the user's id and a group's id is the group's, so each
conversation gets its own memory and nothing learned in one chat is visible in
another — the same isolation the transcripts already have, extended to what the
bot remembers. In Telegram `/memory`, `/remember` and `/forget` act on the
current chat's file; from the terminal `lumi memory` acts on yours (the owner's
scope, shared with your private chat when `TELEGRAM_OWNER_ID` is set), with
`--scope <chat_id>` to reach any other chat's file. A legacy single-file
`MEMORY.md` at the project root is copied once into the owner's scope the first
time it is opened, and is not read after that.

A chat's memory file is the one part of the prompt with no second chance: the
system
prompt is never cut, so an oversized memory file would grow into the window with
nothing able to reclaim it, and the conversation would quietly get smaller
instead. It is therefore always bounded at an eighth of the effective fill
target by default, which is room for hundreds of facts. With a soft
`context_target`, the default cap follows that target rather than the full model
window:

```toml
[llm]
max_memory_chars = 0    # 0 = an eighth of the effective fill target
```

Set a number to cap it harder; the cap applies to each chat's memory
independently. When a file does not fit, the **oldest** of the
bot's own facts are elided — the recent ones are what it is still acting on, and
dropping them in favour of ancient ones is how a memory becomes useless while
still looking full. The hand-written parts of the file (headings, prose, links)
are kept as long as they fit.

Whatever is elided is stated in the prompt itself, because a model told it has
"all" of its memory and quietly missing the first forty facts will confidently
tell you it was never told:

```
<!-- 186 older remembered fact(s) elided to fit the memory budget; the ones below are the most recent -->
```

`/memory` and `lumi doctor` both report when this is happening and how many
facts are affected, so a memory that is on disk but not being sent is visible
rather than inferred.

### Memory usage

Each conversation is bounded by the window it was assembled for, transcripts are
read tail-first rather than whole (a megabyte at a time, however large the file
has grown), and at most `max_conversations` chats are held at once. An evicted
chat replays itself from its transcript on the next message, so the default of 32
is a memory ceiling with no functional cost. Measured at 32 chats × 25 turns:
**2.6 MiB** of live text, with the transcripts on disk.

## Reasoning models

A reasoning model thinks before it answers, and that breaks three conventions
the rest of the program relies on. All three are handled by one flag:

```toml
[llm]
reasoning = true
reasoning_effort = "medium"   # empty = "medium"; the value switches thinking on
reasoning_tokens = 0          # 0 = no separate headroom (the default)
show_reasoning = true
```

`reasoning = true` does three things:

| | Why |
|-|-|
| drops `temperature` | these models reject any value but their own default, and a 400 on every turn is the usual symptom |
| moves a configured limit to `max_completion_tokens` | o-series and gpt-5 reject the old `max_tokens` name outright (with `max_tokens = 0` there is no limit to move) |
| adds `reasoning_tokens` to a configured ceiling | thinking is billed as output, so headroom keeps a long trace from eating the answer |

If the endpoint rejects one of those parameters anyway, Lumi drops it and retries
with a plainer request rather than making you work out which combination your
provider wants. The same applies to `reasoning_effort`. Leaving `reasoning` on
for a model that does not reason is harmless — the extra parameters go unused.

`reasoning_effort` is `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or
`max`. Empty is not the same as `"none"`: empty sends `medium` while `reasoning`
is on, and `"none"` actively tells the model to skip thinking. Sending a value
matters more than which value: on some OpenAI-compatible endpoints (Ollama's,
for instance) `reasoning_effort` doubles as the thinking on/off switch, so a
model that ships thinking-off by default only ever thinks when a value is sent.
Ollama's own docs put it as: *"reasoning_effort and reasoning.effort control
model thinking."*

If a reasoning model 400s and you have not set the flag, the error says so and
names the line to add.

### Watching it think

The thinking itself stays internal — it is never posted, not behind a button,
not in a spoiler. What the chat shows is the steps the turn actually took, in
one small message above the answer that grows while the turn runs:

> 🧠 Thinking
> 💻 Run Bash
> 🌐 Web Search

A turn that never touches a tool posts no step message at all — it just
answers, as it always did. Up to three steps read as plain lines, exactly as
above; past that the list folds into one summary line with every step kept
inside a quote Telegram collapses and opens on tap:

> ▸ 7 steps

The header is only the count; the steps themselves are one line each inside
the quote, so open it to see them and nothing is repeated twice. Nothing is
dropped to make that fit — the old "… earlier" tail hid the oldest steps of a
long turn, which read as the message being cut off.

`/reasoning` reports the current setup; `/reasoning off` (or `on`) hides the
step list for the running process. `lumi ask` prints the raw trace to
**stderr**, so `lumi ask "..." > answer.md` still captures nothing but the
answer.

### The tool budget

One message gets a fixed number of *round trips* (`llm.max_tool_iterations`,
default 40) — a round trip is one model call, and it may carry several tool
calls, so reading three files at once costs one, not three. It is a guard
against a model looping, not a budget to spend carefully, and the model is
told how it stands rather than left to guess:

- At half, three quarters and nine tenths of the budget the model gets a note
  saying how many round trips are left and to batch what remains. The chat's
  step list shows the same meter (`⏳ 5 tool round trips left`).
- When the cap is reached the turn does **not** end with "I hit my tool-call
  limit". The model gets one last call — with no tools offered, so it cannot
  keep going — asking it to wrap up: what it found, what it did, what is left.
  You get a real answer, and the note under it says the limit was reached.
- Only if that wrap-up itself fails (the model asks for tools anyway, or
  returns nothing) does the turn fall back to the old cut-off message.

What you can do about a turn that keeps hitting it: raise
`max_tool_iterations`; and if the model is using one tool call per reply, the
prompt already tells it to batch — a stronger model follows that better.

`/context` reports what the model is holding for this chat right now: the window and budget, the fill, what has been condensed, and the record itself when there is one. It exists because "the bot forgot" is otherwise impossible to argue with. A bot that forgets is usually a bot that deleted your history, and you should be able to see that rather than infer it.

When the provider rejects the request itself — some endpoints answer a legitimate message with a security or content moderation error instead of a reply (SenseNova and MiniMax say "Inappropriate input/output rejected for security reasons", code 18) — `llm.content_filter_fallback` (default `true`) keeps the turn alive instead of failing it. Each request walks a ladder: parameter step-downs first (an "unknown parameter" 400 goes from the full request through swapping `max_completion_tokens` for `max_tokens` to dropping `reasoning_effort`), then, on a security rejection, the same request retried twice (moderation is probabilistic and a resample often passes), then sanitized prompt variants, mildest first — trigger words softened, the system prompt's persona replaced with a neutral one, reduced to a minimal one, then dropped entirely, each keeping the stepped-down parameters. The ladder is log-only: the attempts go to the terminal log, never the chat's step list, and the only security-related thing the chat sees is the safe-mode step and its note, emitted once when the entire ladder fails ("provider rejected the persona; continuing with a neutral one until /reload"). The variant that got through is remembered for the conversation and is the first request of every later turn — one request while it holds, no retries, and while a mode is stored the unsanitized prompt is never sent; if it starts failing, the ladder runs again, resampling the stored variant before stronger modes, and the new winner is remembered. `/reload` clears the stored mode along with the persona. If everything, the stored mode included, is refused too, the conversation continues in safe mode — a neutral persona and no long-term memory, with a note saying so — and `/reload` puts the real persona back.

## Owner-only introspection: `/config` and `/env`

Two Telegram commands show what the running process is built on, and both are locked to `TELEGRAM_OWNER_ID` — whitelisted users get the bot but not the backend view.

`/config` prints the resolved configuration: the model and endpoint in use, web provider order, shell and file limits, group mode. Nothing here is secret; it is owner-only because a shared group has no business reading the layout.

`/env` lists every credential variable with its value **masked** (`sk…efgh`, plus set/unset, pool size, and strategy), any `LUMI__` overrides, and a reminder that keys are read at startup — edit `.env` and restart. Full values are never sent to the chat on purpose: a Telegram chat lives on Telegram's servers and on every device logged into the account, so even an owner-only command keeps its secrets. Use `lumi doctor` in a terminal when you need the unchanged view of what is set.

The trace is read from `reasoning_content`, `reasoning` or `thinking` depending
on the provider, and a model that inlines `<think>` tags instead of using a
field has them stripped out — otherwise raw XML ends up in the chat. It is never
written back into the conversation history.

## Several keys

`OPENAI_API_KEY` takes a comma-separated list, so one dead key or one exhausted
quota does not take the bot offline:

```bash
OPENAI_API_KEY=sk-...90, sk-...91, sk-...92
```

Commas, semicolons and newlines all separate, and quotes and stray whitespace
are stripped, so a long list can be written one key per line and a trailing
separator is not a broken key.

`llm.key_strategy` decides how they are spent:

| Strategy | Behaviour | Use it when |
|-|-|-|
| `fallback` (default) | First key, moving on only when a call fails in a way another key would survive — 401, 403, 429, 5xx, dropped connection. A 400 fails immediately. | Keys are backups for one account |
| `round_robin` | One call each, in turn, so quotas are shared evenly. | Keys live on separate accounts |
| `random` | A random key per call. Same balance as round-robin, no shared cursor. | Same, and you do not care about order |

A failed call retries the same request on the next key within the same turn, so
a 429 mid-conversation is invisible to you. A key that fails is parked for a
minute before it is retried, so a rate limit that clears itself recovers
without a restart. If every key is parked, the one that has been cooling the
longest is probed anyway, and if all of them are dead the error says how many
were tried. With a single key in the variable, every one of these is a no-op and
the behaviour is unchanged.

`CONTEXT7_API_KEY` accepts the same shape and the same three strategies via `tools.context7.key_strategy`, so the `context7` tool gets the same self-healing when one of a pool of keys is rate-limited.

The web providers do too: `TAVILY_API_KEY`, `FIRECRAWL_API_KEY`, `EXA_API_KEY`, `CONTEXT_DEV_API_KEY`, `KEENABLE_API_KEY`, and `JINA_API_KEY` are all pools under the hood (`tools.web.<provider>.key_strategy`). Tavily additionally accepts a **keyless** mode — leave the variable unset and the SDK falls back to its free tier (lower rate limit; `search` and `extract` only). Keenable is keyless the same way: without `KEENABLE_API_KEY` it calls its public search and fetch endpoints (per-IP rate limit, app named by `tools.web.providers.keenable.app_title`), and a key only lifts that limit and bills the account's free allowance. Jina Reader reads any URL keyless; `JINA_API_KEY` raises its rate limit and is what enables Jina Search, so without one the provider is simply skipped for searches and used only for fetches. You.com is keyless the whole way: its free MCP profile (`tools.web.providers.you.url`) needs no account at all, and `YOU_API_KEY`, when set, is only sent as a header to raise the rate limit. Firecrawl and Exa have no keyless tier, so an unset env var means the provider is unavailable, not a fallback option. All of them share one parser and one rotation policy — `lumi/util/keys.py` and `lumi/llm/keypool.py` — so the rules above hold for every one of them.

`TAVILY_API_KEY`, `FIRECRAWL_API_KEY`, and `EXA_API_KEY` take a single key each. A comma in any of them is not a pool; it is a broken key.

Keys are read at startup, so a pool is picked up by a restart. `lumi doctor` shows how many keys it found and which strategy is active.
