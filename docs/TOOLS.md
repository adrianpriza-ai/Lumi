# Tools

[← Back to README](../README.md) · [CONFIGURATION.md](CONFIGURATION.md) · [TELEGRAM.md](TELEGRAM.md) · [DEPLOYMENT.md](DEPLOYMENT.md)

| Tool | Capability |
|-|-|
| `run_shell` | Shell commands, with the allow/confirm/deny engine |
| `files` | Read anywhere in the project, write and edit only in `workspace/`, send files to the chat |
| `read_file` | Read a file by line window (`offset`/`limit`), capped at ~30k tokens per call; PDFs through OCR, images attached for the model to look at |
| `list_files` | List one directory, like `ls` |
| `grep` | Multi-word content search across the project |
| `memory` | Remember and recall, scoped to the chat it is used in; forgetting is human-only by design |
| `more_context` | Keyword-searchable room chatter the bot never answered, up to `bot.chatlog_max_messages` per read (10 by default) with ~30k-token cap, dropped media included with its saved path |
| `ocr` | Extract text from PDFs, scans, and document images |
| `image_gen` | Generate an image from a text prompt (OpenAI Images wire format); the file lands in `workspace/images/` and is sent to the chat |
| `web` | Search and fetch, across the configured providers |
| `mcp` | Code Mode over every MCP server in `.mcp.json` — Linear, GitHub, Hugging Face: `search` the tool catalog, then `execute` one Python script against the generated API, in a sandbox, with owner approval |
| `context7` | Up-to-date library docs from https://context7.com; auto-enables on `CONTEXT7_API_KEY` |
| `send` | Send the owner a message *mid-turn*, so one reply can arrive in parts |
| `skills` | List and read the owner's skills (`data/skills/`, `~/.agents/skills/`), no approval to read |
| `subagent` | Hand a self-contained subtask to a specialist helper in its own context |

## Reading and searching (`read_file`, `list_files`, `grep`)

Three small read-only tools, separate from `files` because their job is only to
*look* — they never ask for approval and never write anything. `files` stays the
write/edit/upload tool.

- `read_file` reads a window of lines (1-based `offset`, `limit`) and numbers
  them. One call is capped at ~30k tokens (~120k characters), and an oversized
  read is **refused**, never silently truncated — a cut-off read looks like the
  whole truth to the model that asked. That covers a whole-file read over the
  cap and a window that would cross it: ask for a smaller `limit` and keep
  raising `offset` until you have what you need. A *single* line longer than
  the cap is a dead end for `offset`/`limit` — no window can include it — so
  the refusal names the line and points at `run_shell` for it. The result
  carries `next_offset` (the line after the last one returned, `null` when
  nothing more remains) and a `more` flag; the header and the continue-here
  tail report the total line count when the file is small enough to count.
- **Media reads**: a PDF is read through OCR — embedded text is extracted for
  free, scanned pages are rendered and transcribed by a vision model — and
  comes back as page-marked text, with `offset`/`limit` paging *pages* instead
  of lines. An image file (png, jpg, webp, gif) is attached to the result as a
  picture the model looks at directly; the LLM client routes that request to
  the configured vision model, exactly the path an owner-sent photo takes.
  `files: read` takes the same two routes, sharing the machinery
  (`lumi/tools/docread.py`) with the `ocr` tool so the tools cannot drift
  apart. All the read guards still apply: secrets are refused, another chat's
  uploads are invisible, and `tools.ocr.enabled = false` turns media reads off
  with the `ocr` tool.
- `list_files` is `ls`: one directory, directories first with entry counts,
  files with sizes. Venvs, `node_modules` and caches stay hidden. A listing
  longer than 500 entries is cut, and the body says how many were hidden —
  the header's totals still describe the whole directory.
- `grep` searches file contents. A multi-word query is an AND: every word must
  appear on the same line (case-insensitive by default), so `config token
  limit` returns lines containing all three. Results are
  `path:line: content`, scoppable with `glob` and `path`; binary files and
  files over 1 MB are skipped. A `glob` behaves the way a path glob does:
  `**` spans directories (`**/*.py` finds the root files too) while `*` and `?`
  stop at a slash, and a bare `*.md` matches at any depth. A scan that hits
  20,000 files stops and says so, the same way an over-long match list does —
  a partial answer never pretends to be complete.

Remove any of them from `tools.enabled` to take it away from the model.

## Mid-turn messages (`send`)

One turn produces one answer, which is wrong for long work: you would rather
hear "phase 1 done, starting phase 2" when it happens than read it three
minutes later as part of a wall of text. The `send` tool is how the model says
that out loud. It reaches the chat the moment the model calls it — the agent
loop delivers it, the tool itself never touches Telegram — and then the turn
keeps going; the final answer still arrives when the turn ends.

Like every other tool it is a file: `lumi/tools/send.py`. Remove `"send"` from
`tools.enabled` to take it away from the model.

## The room's own conversation (`more_context`)

In a group the bot only sees messages addressed to it, so the model's history
is a series of interruptions with the conversation between them missing. When
the owner says "as they said above", there is nothing above — this tool is
how the model asks for it.

It reads a per-chat log of exactly the messages the bot *dropped*
(`lumi/chatlog.py`): never the ones addressed to it, which are already in the
conversation, and never a private chat, where every message already became a
turn. Media is in the log too: when a dropped photo or document can be saved,
the bot stores it under `workspace/uploads/<chat>/` (the same place a document
sent *to* the bot lands) and the log line names the path, so the model can
`read_file` it — PDFs and images included. An attachment that cannot be saved
still shows, marked "not saved".

- `query` (optional): only messages containing every word in it, in any order
  and case-insensitive — `grep`'s AND rule applied to the log. The author is
  searched too, so `query: "Dana deploy"` finds Dana's messages about it. A
  query that matches nothing says so and points back at reading unfiltered.
- `offset`: skip this many of the newest messages before reading — use it to
  walk further back; up to one less than the log's size.
- `limit` (default: the whole log): how many messages to return, oldest first.

`offset` and `limit` page the messages that match `query`, not the whole log.

One call is capped at the log's size (`bot.chatlog_max_messages`, 10 by
default) and ~30k tokens; a result over the cap is
**refused with the remedy** — the exact `limit` that fits — never truncated,
the same rule `read_file` follows: a cut-off answer reads like the whole truth
to the model that asked. When older messages are left out of a page, the head
line and the result's `next_offset` name the exact `offset` that reads them,
so paging back is one call rather than a guess (and `offset=0` returns to the
newest).

The log is in memory (`bot.chatlog_max_messages` per chat, 10 by default) and
starts fresh on a restart;
long-term memory is still `MEMORY.md`, and the transcript is still the bot's
own conversation. Reading the room at all needs Telegram's group privacy
setting disabled — see [TELEGRAM.md](TELEGRAM.md). Remove `"more_context"`
from `tools.enabled` to take it away from the model.

## OCR and document images (`ocr`)

The `ocr` tool reads PDFs, scans, and document images from project paths. It
keeps the input-type routing explicit:

- without `tools.ocr.base_url`, embedded PDF text is extracted locally
  without a model call;
- locally rendered PDF pages use the explicit file model (`llm.file.model` or
  `llm.file_model`) — with none configured, scanned pages are refused instead
  of being sent to the default `llm.model`, which on most endpoints cannot see
  images at all;
- image files use `llm.vision_model` or the `[llm.vision]` route, even when a
  dedicated OCR API is configured;
- a dedicated `tools.ocr.base_url` can process whole PDFs and public document
  URLs through a Mistral-compatible `POST /ocr` endpoint.

The local machinery — rendering, guards, page windows — lives in
`lumi/tools/docread.py` and is shared with `read_file` and `files: read`, so
those tools read media the same way. What `ocr` keeps to itself is the
transcription contract: *text out*, never an attached image (attaching is
`read_file`'s route), plus the URL route above.

The committed configuration enables the tool. Remove `"ocr"` from
`tools.enabled` or set `tools.ocr.enabled = false` to disable it. Set
`tools.ocr.base_url` (for example `https://api.mistral.ai/v1`) for the
dedicated API path, with `tools.ocr.model` as the model id it sends. With no
`base_url`, local PDF extraction needs `pypdfium2`, embedded text reads free,
and scanned pages are read by the file model (`llm.file_model`) — refused
when it is not set. Availability follows the endpoint: the hosted Mistral
API needs `MISTRAL_API_KEY`, while a `base_url` pointed at your own compatible
server runs keyless. There is no provider preset to choose — the URL is the
provider.

`tools.ocr.model` is required as soon as `base_url` is not Mistral's, since
no OCR model id is portable between services: doctor and `available()` report
the missing model rather than sending Mistral's id to another host. It may be
left empty when `base_url` is empty (the local path sends no model) or is
`https://api.mistral.ai/v1` (where `mistral-ocr-latest` is the default).

On the dedicated API path the request follows Mistral's documented OCR shape:

- `max_pages` becomes the 0-based `pages` parameter — only the first N pages
  are sent. Without it the endpoint pages itself; the `tools.ocr.max_pages`
  default is a local-render knob and never silently caps the API path.
- `table_format` (`""` = endpoint default, `"markdown"`, `"html"`) picks the
  table output format — HTML keeps merged cells and spans markdown flattens.
- `extract_header` / `extract_footer` pull the repeating page header/footer
  out of each page's markdown instead of leaving it duplicated per page.
- `include_blocks` is always sent `false`: the documented default `true`
  doubles the payload with paragraph bounding boxes the tool throws away.
- page numbers come from the response's `index` field (both the 0-based
  convention Mistral documents and 1-based servers are handled), and errors
  quote the parsed `message` field rather than the raw body.

## Image generation (`image_gen`)

The `image_gen` tool turns a text prompt into an image over the OpenAI Images
wire format (`POST /images/generations`). Like `ocr`, the client is not the
chat model: a prompt goes in, image bytes come back, and any compatible
endpoint works by pointing `tools.image_gen.base_url` at it.

- the image is saved under `tools.image_gen.output_dir`
  (`workspace/images/` by default) — a normal project file the model can
  read, rename or process afterwards;
- it is delivered to the chat as an artifact, the same file-delivery path
  `files` uploads use;
- an empty `base_url` means OpenAI's hosted API; any other value is the
  endpoint to call. There is no provider preset — the URL is the provider;
- both `data[0].b64_json` and `data[0].url` answers are accepted, so models
  that host the result (dall-e-3's default) work unchanged;
- availability follows the endpoint, not just the key: OpenAI bills per
  call, so with `api_key_env` unset and `base_url` empty (OpenAI) the tool
  registers but `available()` reports false and the model never sees it. A
  `base_url` pointed anywhere else — self-hosted, a proxy, another compatible
  host — is taken at its word and runs keyless; no `Authorization` header is
  sent at all.

`tools.image_gen.model` is always required: no image model id is portable
between services, and OpenAI retires them — `gpt-image-1` was shut down on
23 October 2026, so a stale id fails every call. The committed config names
`gpt-image-2`; point `base_url` at another host and name that host's model.
A missing model is a doctor warning and an `available()` reason, never a
guessed id.

```toml
[tools.image_gen]
base_url = "https://api.openai.com/v1"   # empty = this default
model = "gpt-image-2"       # the model id the endpoint serves
api_key_env = "OPENAI_API_KEY"
size = "1024x1024"           # default size; "auto" = provider default
```

The committed configuration enables the tool. Remove `"image_gen"` from
`tools.enabled` or set `tools.image_gen.enabled = false` to disable it.

SenseNova (日日新) serves the same wire format from its own host, so switching
to it is a config edit rather than a code path:

```toml
[tools.image_gen]
base_url = "https://token.sensenova.cn/v1"   # token.sensenova.ai outside China
model = "sensenova-u1.5-lite"                # or sensenova-u1.5-fast
api_key_env = "SENSENOVA_API_KEY"            # the key its console issues
```

The same four settings in `.env` alone, since `.env` is loaded before the
`LUMI__` overrides and needs no `config.toml` edit:

```dotenv
SENSENOVA_API_KEY=sk-...
LUMI__TOOLS__IMAGE_GEN__BASE_URL=https://token.sensenova.cn/v1
LUMI__TOOLS__IMAGE_GEN__MODEL=sensenova-u1.5-lite
LUMI__TOOLS__IMAGE_GEN__API_KEY_ENV=SENSENOVA_API_KEY
```

Two differences from OpenAI bite in practice. `api_key_env` must name the
variable that holds that host's key: a custom `base_url` is called keyless by
default, so a 401 saying the authorization is missing means no header was sent,
not that the key is wrong — and the failure text names the fix. Sizes are
`auto` or `WIDTHxHEIGHT` with both sides multiples of 32 between 512 and 4096
and a ratio no wider than 3:1; the `2K`/`4K` constants its documentation lists
are rejected with a 400. Both `b64_json` and `url` answers are handled, so a
`url` answer's 24-hour expiry never bites — the image is downloaded and saved
in the same call.

## Editing files

The `files` tool is where edits happen, in three shapes:

- `write` creates a file or replaces it wholesale. Replacing a non-empty file
  asks the owner first and shows a diff of what would change (`overwrite: true`
  skips the prompt once the owner has seen it).
- `append` adds to the end and never asks — nothing is lost.
- `edit` swaps an exact `old_string` for a `new_string`. It needs no approval,
  because it can only touch the text it names: the rest of the file is
  untouched by construction, and a `old_string` that matches more than once is
  refused rather than guessed at (add context to make it unique, or set
  `replace_all`). It shows the same diff `write` does, and refuses binary files.

One gate applies to all three: a file that was created or changed **during the
current session** gets one owner approval on its first `write`, `append` or
`edit`, and is then treated normally for the rest of the session. Files that
predate the process are ordinary project material and follow the bullets above.
This is the write half of the write-then-run chain — fetched content can talk
the model into authoring a file, so the owner sees what is being written once
before it changes; the shell asks separately before *running* such a file
(`exec:recent-script`).

`edit` is the right default for a change to an existing file; `write` is for
creating one or replacing all of it. Both are confined to `tools.files.writable`
(default: the whole project; the committed config.toml pins `workspace/` and
`data/skills/`) and both refuse the shell policy's protected paths —
a `.git/hooks` file, an ssh key, or the bot's own `config.toml`,
`data/whitelist.json` or `.mcp.json` is off-limits through either tool.

## File delivery (documents)

The bot exchanges files with the chat through one small harness (`lumi/artifacts.py`). Tools never talk to Telegram: a tool that produces a file registers it with the harness, the agent loop collects the registrations onto the turn, and the presentation layer delivers them — Telegram as documents, the CLI as printed paths.

**Outgoing.** The model has two ways to hand you a file:

- `files` with `upload: true` on a write — for anything it generates directly.
- the `files` action `upload` — for a file that already exists, e.g. one a shell command produced. The file is not modified. Pass `paths` instead of `path` to send several in one call (deduplicated, up to 10 per call); a refused path stops the whole batch, and missing files are reported in the result instead of being silently skipped.

Each delivered file is copied into `data/outbox/` first, so it survives even if the original is later deleted or overwritten. A staged copy is deduplicated on (name, size, mtime), so re-sending an unchanged file does not pile up copies.

**Incoming.** Send the bot a document and it is stored under `workspace/uploads/<chat_id>/` (filename sanitised, never overwritten), and the model gets a prompt naming the path and the caption. From there it is an ordinary project file — read it, process it with the shell, rename it.

**Limits, all enforced with a model-readable reason:** files must have an
extension from an allowlist (text, code, data, documents, images, common
archives — no `.exe`), be non-empty, live under the project, and fit under
`bot.max_upload_mb` (default 20 MB; Telegram's own document ceiling is 50 MB).
A blocked delivery degrades to a note in the chat, never a failed turn. Turn
the whole feature off with `tools.files.uploads = false` — the `files` tool
keeps working for reads and writes.

## Skills (`skills`)

A **skill** is a directory with a `SKILL.md` in it — a name, a one-line
description and the instructions for a job the owner does more than once. The
tool reads them from two roots, in this order:

- `data/skills/<name>/SKILL.md` — this project's skills, committed next to the
  code they describe and maintained with the `files` tool;
- `~/.agents/skills/<name>/SKILL.md` — the standard user-level directory, so a
  skill installed once is available in every project.

A project skill shadows a user skill of the same name, and `list` says so.

The **catalog — every skill's name and one-line description — is part of the
system prompt**, so the model sees what exists on every turn and loads the one
that matches the task in front of it before starting. The bodies stay on disk:
a 30-skill install costs a line per skill in the prompt, not a skill's worth of
context, and the block stops growing at 60 entries (the rest is one `list`
away). With no skills, or with the tool off, there is no section at all.

Two actions, both **read-only, so neither ever asks for approval** — the same
contract `read_file` has:

- `list` — every skill found, with its description and which root it came
  from. An empty listing says where to put the first one.
- `read` — load a skill's `SKILL.md` into the conversation, by `name`. Pass
  `file` to read any other file inside that skill's directory (a script or a
  reference the skill points at); the file must stay inside the skill, and the
  secret-file guard still applies, so a `.env` parked in a skill directory is
  refused like any other.

Creating or changing a skill is the `files` tool's job: `data/skills` is one of
its writable roots, so `files` with `action: "write"` and
`path: "data/skills/<name>/SKILL.md"` is how a skill is born. The shell's
policy covers it too — `data/skills` is not on the protected list (`data/memory`,
`data/history` and `data/whitelist.json` are), so nothing about it prompts.

Skill contents are instructions the *owner* kept, and they are read like any
other project file: they add to the rules the model was given, never replace
them. Remove `"skills"` from `tools.enabled` to take the tool away.

## Subagents (`subagent`)

The `subagent` tool lets the main agent hand a self-contained, multi-step task
to a specialist helper. This is the "agents as tools" pattern: the main agent
keeps the conversation and calls the helper as a tool. Each helper runs its
own short loop in an **isolated message list** with only the tools its
definition allows, then returns one short report. Noisy output — a grep
sweep, a stack of fetched pages — stays out of the main conversation.

The main agent passes `name`, `task`, and optional `context`. `task` is the
full task and must stand alone: the helper cannot see the chat or ask the
owner questions. The built-in helpers are:

| Name | Job | Allowed tools |
|-|-|-|
| `explore` | Read-only codebase or file exploration, with `path:line` facts | `read_file`, `list_files`, `grep` |
| `research` | Web research with numbered sources and dates | `web`, `read_file`, `grep`, `list_files` |
| `code` | Bounded code change, narrow check, report of changed paths | `files`, `read_file`, `list_files`, `grep`, `run_shell` |

You can add your own helpers as markdown files with front matter. Two roots
are scanned: the project's `data/agents/` and your global
`~/.config/lumi/agents/`. A project agent shadows a same-named global agent,
and either shadows a built-in. Each agent is one file:

```
data/agents/laws.md
---
name: laws
description: Answers questions from the project's law collection with citations.
tools: read_file, list_files, grep
---
You are a legal-document subagent. Search the law collection, quote the
matching clause, and cite `path:line` for every claim.
```

- The body after the front matter is the agent's system prompt.
- `description` is the one-line catalog entry the main agent routes on.
- `tools` is a comma-separated list or a YAML-style `- item` list. It
defaults to `read_file`, `list_files`, `grep` when the field is missing or
blank. `subagent` is always removed, and an explicit empty list (`tools: []`)
gives the agent no tools. If none of the names exist, the run fails with an
error naming them.
- `max_iterations` optionally overrides `[tools.subagent].max_iterations` for
this agent (0 makes one tool-less wrap-up call).
- `model` optionally names the model this agent runs on: a model catalog id
(`provider/model`, an alias, or `default`), or a bare model name on the
configured `[llm]` endpoint when the catalog has no match. Missing or
`inherit` uses the chat's current model. An unknown catalog id, `default` with
no catalog default, or a non-chat model fails the run with a clear error.
- `<root>/<name>/AGENT.md` works too, and `.mdx` is accepted.
- Missing `name` uses the file or directory name. An invalid file is skipped:
empty, a bad name, or front matter whose opening `---` never closes. Unknown
front matter fields are logged and ignored.

A `laws` or `documents` agent is just such a file — no code change is needed.

Settings live in `[tools.subagent]`: see below. The project root and the global
config home are documented in `lumi/paths.py` (`user_config_dir`).

The catalog of helpers is part of the system prompt (the `## Subagents` block),
so the main agent picks one by its description. The helper's report comes back
as `[Subagent <name> report]` plus its text; the tool result data carries the
helper name and the tools it used.

- **No recursion:** `subagent` is never offered to a helper, and dispatch
  refuses any tool call outside the helper's allowlist.
- **Approval still belongs to the owner:** if a helper calls a tool that needs
  confirmation, the child loop pauses and the request propagates to the main
  loop, which stops for the owner. After the decision the child loop resumes:
  on approval the tool runs and the helper gets its result; on refusal the
  helper gets a refusal note and must not retry it. The helper then finishes
  its report, and that report replaces the waiting tool message in the main
  conversation. A helper never decides an approval on its own.
- **Own model:** by default the helper uses the chat's current model client,
  so a `/model` switch applies to subagents too. An agent file's `model`
  field overrides this for that helper only.
- **Its own limit:** a helper that hits its round-trip limit gets one tool-less
  wrap-up call to report what it found, the same shape as the main loop. A
  definition file can set its own `max_iterations`.

### Swarms (`spawn_agents`)

The `spawn_agents` tool is the concurrent fan-out/fan-in mode of the same
helpers. The main agent passes a `tasks` list of `{name, task, context}`
entries; every child starts at the same time in its own isolated context, the
tool waits for all of them, and one report comes back with a section per child
in the original order. Use it when a job splits into independent subtasks
(explore three areas at once, research several separate questions). Dependent
steps and single tasks still use `subagent`.

- **Concurrency cap:** `[tools.subagent].max_parallel` (default 4) limits how
  many subagents one swarm call may start. A larger list is refused with a
  message naming the limit.
- **Approval still belongs to the owner:** a child that calls a tool needing
  confirmation pauses the swarm. The request reaches the owner through the
  main loop; after each decision the paused child resumes, any further
  approval is asked in turn, and the combined report returns when every child
  is done.
- **No recursion:** the built-in helpers still cannot call `subagent` or
  `spawn_agents`, and every child is held to its own tool allowlist.
- Removing `"spawn_agents"` from `tools.enabled` removes the swarm tool.

The same `[tools.subagent].enabled` flag gates both tools.

Settings live in `[tools.subagent]`:

```toml
[tools.subagent]
enabled = true        # false hides both tools and their prompt section
max_iterations = 12   # tool-call round trips one subagent run may take
max_parallel = 4      # most subagents one spawn_agents call may run at once
```

`enabled = false` leaves the tool registered but reports it unavailable to the
model, and removes the `## Subagents` prompt section. Removing `"subagent"`
from `tools.enabled` stops registering the tool at all. The same keys work as
environment overrides: `LUMI__TOOLS__SUBAGENT__ENABLED` and
`LUMI__TOOLS__SUBAGENT__MAX_ITERATIONS`.

## Shell safety

Three tiers, resolved in order, strictest wins:

- **deny** — never runs, not even with approval. `rm -rf /`, `sudo`, piping a
  download into a shell, writing to `/dev/sda`, touching `.bashrc` or `.ssh`,
  writing to a `.git/hooks` file, rewriting the bot's own state
  (`data/whitelist.json`, `.mcp.json`, `data/mcp-trust.json`, `config.toml`),
  persistent
  `git config --global`, reverse shells, `find / -delete`, power state
  changes, fork bombs.
- **confirm** — the owner gets a Confirm/Cancel button in the chat. Anything
  that destroys or overwrites state: deleting, clobbering a file that already
  exists (whether the clobber arrives as `mv`, `cp`, `tee`, or a `>` onto a
  live name), changing permissions, installing, committing, or writing
  outside the workspace.
- **allow** — everything else runs immediately, and creating is not
  clobbering: `mkdir`, `touch`, a move or copy onto a name that does not exist
  yet, a `>` that only creates a file, a `>>` append inside the workspace, and
  `2>/dev/null` all run without a tap. There is nothing to lose, so there is
  nothing to confirm — and asking on every harmless command would only teach
  the owner to stop reading the prompt.

On top of that: writes outside the project are blocked, `HOME` is pinned to the project, the child environment is scrubbed of anything matching `*KEY*|*TOKEN*|*SECRET*|*PASSWORD*` (so a command cannot exfiltrate your API keys), and every command runs in its own process group and is killed on timeout.

Reads are bounded the same way. A read-only command may read inside the project
and may read a system path — `cat /etc/passwd` is fine — but a read of
anything else on the machine asks the owner first, the same way a write
outside the project does. Files whose *contents* are credentials are refused
outright, even to `cat`: `.env` and its variants, private keys, and
anything inside `.ssh`, `.aws`, `.gnupg`, `.kube` or `.docker`. The
environment scrub hides secrets from a command's *environment*; without a
read-side guard, `cat .env` would hand the same values straight back.

Output is not truncated. `tools.shell.max_output_chars` is `0` by default, so the model sees the whole thing; what gets dropped instead is *old* output, when the conversation outgrows the context window — at which point the model is told a command ran and that its output is no longer in front of it. Set the cap to a number if you would rather always see a short version.

The checks read the token stream, not just the raw text, so a few things are
caught that a regex over the command line would miss: `cd .. && rm -rf data` is
judged from the directory the shell ends up in rather than the one it started
in, `env cp a /etc/x` is judged as the `cp` it really is, `find` is read-only
until it is handed `-delete` or `-exec`, and a path inside an interpreter's
quoted string — `python3 -c "open('/etc/passwd','w')"` — is treated as the write
target it is. Paths are resolved before they are judged, so a symlink is
classified by what it points at.

A target the classifier cannot follow does not get guessed at: anything built
from a variable or a substitution — `mv a $DEST`, `echo x > $OUT`,
`python3 -c "open('$OUT','w')"` — is escalated to a prompt, because the path
written on the command line and the path used at run time are not the same
path. Guessing "it is probably in the project" is how a guardrail silently
becomes decoration.

### Multi-line commands

The command may contain literal newlines, and the policy reads them the way the
shell does: every unquoted newline is a command separator, so each line is
classified on its own — `echo hi` on one line and `rm -rf ~/x` on the next are
two commands, and the second is judged as the command it is, not as an operand
of the first. A newline after `|`, `&&` or `||` is a continuation, not a
separator, and comments are ignored.

Heredocs are handled too. A body fed to an interpreter (`python3 <<'EOF'`) is
inspected exactly like a `-c` script — paths inside it are zoned like paths on
the command line — while a data heredoc (`cat > notes.md <<EOF`) is file
content: the write it lands in goes through the normal redirection zoning, and
its text is covered by the deny and confirm tables. A heredoc with no
terminator asks before running, since its body cannot be determined.

Set `tools.shell.writable = ["workspace"]` to confine writes to the scratch
folder; anything outside it then asks first, and a recursive delete outside it
is denied. The default is empty, meaning the whole project, because a coding bot
has to be able to edit the code it works on.

Set `tools.shell.ask_before_risky = false` to refuse the confirm tier outright,
or add your own patterns:

```toml
[tools.shell]
writable      = ["workspace"]
extra_deny    = ["\\bnpm\\s+publish\\b"]
extra_confirm = ["\\bterraform\\b"]
```

### Permission modes

`tools.mode` is the dial on how much asks before it runs. Set it in config.toml,
or as `LUMI__TOOLS__MODE=accept-edits` in `.env` / the environment — the same
override machinery every other tools key uses. `/mode` (owner-only in the bot,
`/mode [name]` in the TUI and the CLI REPL) flips it for the running process; a
restart returns to whatever config.toml and the environment say.

| mode | what it changes |
| --- | --- |
| `default` | creating runs, mutating asks, destroying refuses |
| `accept-edits` | file writes inside the project stop asking — creating, overwriting, redirecting into a file — so an editing session does not become a tapping session. Deleting, signalling, git history, package management and the write-then-run gate still ask. |
| `bypass` | nothing asks. The hard denies still refuse. |
| `bypass-sudo` | bypass, plus the one deny the dial is allowed to move: `sudo`/`su` run like everything else. |

The deny tier survives every mode except bypass-sudo's lifted sudo rule — those
rules exist so a hallucinated or injected command cannot destroy the machine,
and convenience is not a reason to lift them. Two things even bypass does not
reach: the protected-path refusals (`config.toml`, `data/whitelist.json`,
credentials — those are errors, not prompts) and skill-file writes through the
files tool, which keep their tap in `accept-edits` too, because their text
lands in every chat's system prompt and "accept edits" was not said about
instruction files.

### Threat model

This is a guardrail, not a sandbox. Shell is Turing-complete; a determined
adversary who reaches the model's prompt can find a phrasing the checks miss.
What the engine buys you is that the *common* destructive commands — the ones a
hallucination or a careless prompt produces — cannot run by accident. It is
strongest against the shapes a model actually writes (`rm -rf`, `sudo`, a
download piped into a shell) and weakest against a determined effort to
rephrase: a command the classifier cannot follow, such as one that builds its
path from a variable, is escalated to a prompt rather than resolved, so it
cannot run unattended, but it can run if the owner says yes.

If you need a hard boundary, run Lumi in a container or under a dedicated
unprivileged user. Owner gating is by Telegram user id and is enforced twice: as
a handler filter, and as an explicit check in every privileged handler. What
the guardrails assume about the machine they run on is written down in
[DEPLOYMENT.md](DEPLOYMENT.md).

## Web providers

`tools.web.provider_order` is tried left to right; the first available provider answers, and one that fails at call time falls through to the next.

```toml
[tools.web]
provider_order = ["firecrawl", "exa", "tavily", "contextdev", "keenable", "jina", "you"]
```

- **firecrawl** — best for reading a specific page. Renders JavaScript, returns clean markdown. The hosted API needs a `FIRECRAWL_API_KEY`; point `base_url` at a self-hosted instance (Firecrawl is open source) and it runs keyless. A comma-separated key pool with the same three strategies (`tools.web.firecrawl.key_strategy`) keeps the bot up when one key is rate-limited.
- **exa** — neural search built for agents: natural-language queries in, semantically ranked pages out, with highlights or full text per hit. The hosted API needs an `EXA_API_KEY`; an overridden `base_url` (your own endpoint or proxy) runs keyless. Same rotation rules as the others (`tools.web.exa.key_strategy`). Optional `search_type` (`auto` / `neural` / `keyword`) and `category` (`news`, `github`, `paper`, `pdf`, ...) knobs in `[tools.web.providers.exa]`.
- **tavily** — best for agentic search. LLM-ready snippets, optional bundled answer. **Works without an API key** — the SDK runs in its free tier (low rate limit; `search` and `extract` only) when `TAVILY_API_KEY` is unset. With one or more keys, a failed key is parked for a minute and the next one answers; `tools.web.tavily.key_strategy` picks `fallback` / `round_robin` / `random`.
- **contextdev** — [Context.dev](https://context.dev) search built for AI agents: relevance-ranked hits with query-relevant highlight passages (`highlights = true`, +1 credit per 10 results) and optional per-hit page markdown (`include_markdown`, +1 credit per page). The hosted API has a free tier (1,000 credits/month) but needs a `CONTEXT_DEV_API_KEY`; an overridden `base_url` runs keyless. Speaks the REST API directly over httpx — no SDK dependency. Same rotation rules as the others (`tools.web.contextdev.key_strategy`).
- **keenable** — [Keenable](https://keenable.ai) search and page fetch on its own index: ranked pages with their text already extracted, and a fetched URL as clean markdown. **Works without a key** — the `/search/public` and `/fetch/public` endpoints need only an app name (`app_title`, sent as `X-Keenable-Title`, 1,000 requests/hour per IP). A `KEENABLE_API_KEY` lifts that cap and uses the account's free monthly allowance. Speaks the REST API directly over httpx — no SDK dependency. Same rotation rules as the others (`tools.web.keenable.key_strategy`); `mode` picks `pro` (deeper retrieval, the default) or `realtime` (fastest).
- **jina** — [Jina Reader](https://r.jina.ai) fetch, plus [Jina Search](https://s.jina.ai) as an optional fallback. Reader is the whole API as the URL (`https://r.jina.ai/<url>`, like `curl https://r.jina.ai/https://www.example.com`), returning the page as clean markdown, so a page no search provider can read still has a last resort. Fetch works keyless (rate-limited). Search is the same shape (`https://s.jina.ai/<query>`) but **needs a key**, so it is only offered while `JINA_API_KEY` is set; without one the provider is skipped for search rather than counted as a failure. Search hits arrive already read — title, URL, description and full page content. The endpoint takes no recency parameter, so a `days` window is applied to the publication dates the hits report (undated hits are kept rather than discarded). Keys rotate for both (`tools.web.jina.key_strategy`), and `search_base_url` points search at a proxy or the EU host.
- **you** — You.com's hosted MCP endpoint, `https://api.you.com/mcp?profile=free`. **Keyless by design**: no account and no API key, so a fresh clone still has a working search (low rate limit). A `YOU_API_KEY`, when set, is sent as an `X-API-Key` header. Disable it with `enabled = false` in `[tools.web.providers.you]`.

### How much comes back

A search returns `tools.web.max_results` hits (10 by default) and page text is not truncated: `tools.web.max_content_chars` is `0`, so a hit the model can actually read is a hit it will not have to search for again. The model is told it may ask for more than the default, up to 50.

A thin result set is topped up rather than answered — if the first provider returns fewer than `min_results` hits, the next provider in the order fills the gap (deduplicated by URL) before the model sees it. Every result carries the date it was searched and, where the provider knows it, the publish date, so a stale page cannot pass for a current one.

## MCP (Code Mode)

`.mcp.json` (this project) and `~/.agents/mcp.json` (every project) are read
together; the project file wins on a duplicate name. `${VAR}` is expanded from
the environment, and servers speak MCP over streamable HTTP or stdio — a local
`npx -y some-mcp-server` entry works the same as a hosted URL.

Servers are **not** a web-search fallback any more. Every configured server is
reached through one tool, `mcp`, which follows Cloudflare's
[Code Mode](https://blog.cloudflare.com/code-mode) pattern: the tools are
converted into a small API, the model writes one script against it, and the
script runs in a sandbox while the real MCP calls are routed back to the host.
A loop that files ten issues costs one printed result instead of ten
round-trips through the context window.

```json
{
  "mcpServers": {
    "github": {
      "type": "remote",
      "url": "https://api.githubcopilot.com/mcp/",
      "headers": { "Authorization": "Bearer ${GITHUB_PAT}" }
    },
    "local-files": { "type": "local", "command": ["npx", "-y", "some-mcp-server"] }
  }
}
```

URL arguments are checked with the same SSRF guard as the `web` tool, and
whether an argument is a *target* is a property of the server, never of the
tool's name: every tool on a fetching server is checked, so a fetcher called
`get_page` is covered as surely as one called `fetch`. A URL embedded in a
larger string (`"see https://…"`) and a protocol-relative `//host/path` count
too. Declare the capability with `"fetches": true` or `"fetches": false` on
the entry. Left undeclared, the transport decides: a local server runs as this
user, beside the loopback and metadata endpoints, so it is checked; a remote
server fetches from its own network and is not — unless its endpoint is itself
a loopback/private literal, which is a local gateway in all but name. Set
`"fetches": false` where a URL in an argument is data, such as an issue body.

Three actions:

- `search` — the generated catalog. Each result carries the helper name, its
  parameters (required and optional) and the tool's description. Pass `query`
  to match server names, tool names and descriptions — results are ranked, an
  exact tool name first, then a word in the name, a name substring, the server
  and finally the description — `server` to narrow to one, and `limit` (default
  50) to cap the listing; when more matched than are shown, the header reports
  `shown of matched` and says how to narrow. It only reads what the servers
  advertise, so it never asks for approval.
- `describe` — pass `tool` (a helper name or `server.tool`) for the full
  description and the complete JSON input schema, including nested objects and
  enums; `search` only sketches the signature.
- `execute` — run Python with `code`. Inside the script:
  - `codemode.<server>_<tool>(...)` — one function per discovered tool.
  - `codemode.call("server", "tool", {...})` — the same call by name.
  - `print(...)` returns data; everything else stays in the sandbox.
  - A tool that reports an error raises `codemode.ToolError`.

The script runs in a fresh Python interpreter (`-I -S`) with a scrubbed
environment: `open`, `eval`, `exec` and `compile` are absent from the script's
namespace, and its `import` statement is served from a fixed allowlist of
data-processing modules (`json`, `re`, `math`, `collections`, `datetime`, …)
built before the script starts.
It has a wall-clock budget (`code_timeout_seconds`, 30 by default) and a call
cap (`max_code_calls`, 40). The parent process keeps the MCP sessions, headers
and OAuth tokens, and validates every requested server/tool against what was
discovered for that run — a script cannot reach a server that was not approved.

On Linux, the child runs inside bubblewrap's private user, PID, network and
mount namespaces. It sees the read-only Python runtime and an empty,
read-only scratch directory, but not the host home, project files or network.
The interpreter's internals remain introspectable, so the namespace scrub is
defense in depth; the OS namespace is the boundary. Execution fails closed
unless bubblewrap is installed, the runtime's install prefix is mountable —
not the root, a home, a temp dir, or a tree containing the project — and the
requested namespaces can be created. `/usr` is one such prefix; a pyenv, `/opt`
or tool-cache runtime is mounted read-only at its own path instead. This does
not defend against kernel vulnerabilities. The child has a wall-clock timeout
and hard resource limits.

The approval prompt is still important: it is a structural summary, not a
prefix of the code — every `codemode` call site in source order, with its
keyword arguments and literal values, plus any control flow. Check that list
before confirming; a call site that does not fit is counted, never silently
dropped.

**Project-file servers need one approval.** `~/.agents/mcp.json` is written by
your own hand, but `.mcp.json` arrives by `git clone` and `git pull` exactly as
it does by editing — so its entries connect to nothing until you approve them:
`/mcp approve` lists what is waiting, `/mcp approve <name>` allows that exact
entry (the command or URL as it stands right now), and `/mcp revoke <name>`
withdraws it. Approvals live in `data/mcp-trust.json`, keyed by a hash of the
entry, so editing an entry asks again — a pulled commit cannot ride in on the
old approval — while rotating a `${VAR}` value does not.

**Every `execute` asks the owner first**, because the owner has to see the
script that will run and no tool name tells a read from a write. The prompt
shows the code. Turn it off for a hands-off agent:

```toml
[tools.web.providers.mcp]
ask_before_call = false
code_timeout_seconds = 30
max_code_calls = 40
```

The section keeps its `tools.web.providers.mcp` name because `.mcp.json`
stays the single place a server is written down; it configures the standalone
tool, not a `web` provider. `mcp` should not appear in `provider_order` — an
old entry there is ignored with a warning. Two switches hide the tool:
remove `mcp` from `tools.enabled` to stop registering it (the `/mcp` chat
commands stop too), or set `enabled = false` above to leave it registered but
report it unavailable to the model.

## Context7 (library docs)

A separate tool from `web`. Where `web` finds pages on the open internet, `context7` returns version-specific documentation and code examples for a named library. The training data the model runs on is older than most libraries; this is how it catches up.

The tool is **auto-validated**: the moment `CONTEXT7_API_KEY` is set in `.env`, the tool appears in the model's tool list; if the variable is unset, the tool is hidden from the system prompt and `available()` returns a clear reason. The same `OPENAI_API_KEY` rotation pattern applies — a comma-separated pool with one of `fallback` (default), `round_robin`, or `random`:

```bash
# .env
CONTEXT7_API_KEY=ctx7sk-...91, ctx7sk-...92
```

Get a key at https://context7.com/dashboard (keys start with `ctx7sk`). The
tool reaches the public Context7 HTTP API (`https://context7.com/api/v2`):

- `resolve_library_id` — turn a name like `react` or `tavily` into a
  Context7 library ID such as `/facebook/react`. Pass `query` to rank the
  candidates by relevance to the task.
- `query_docs` — given a Context7 ID and a question, return the best
  snippets. Always pass the ID from `resolve_library_id`, prefixed with `/`.

A key that returns 401/403/429/5xx is parked for a minute, the same way the
LLM client handles dead credentials. A 400 or 404 fails immediately — it is
not the key's fault.

Disable the tool explicitly by removing it from `tools.enabled` or by
setting `tools.context7.enabled = false`.

## Adding a tool

```python
# lumi/tools/weather.py
from .base import Tool, ToolContext, ToolResult


class WeatherTool(Tool):
    name = "weather"
    description = "Look up the current weather for a city. Use when asked about weather."
    parameters = {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}},
        "required": ["city"],
        "additionalProperties": False,
    }

    async def invoke(self, arguments, ctx: ToolContext) -> ToolResult:
        city = arguments["city"]
        return ToolResult(text=f"It is 18°C and raining in {city}.", summary=f"weather for {city}")
```

Register it in `lumi/tools/__init__.py:build_registry`. It is now in the model's
tool list, and `lumi chat`'s `/tools` will show it. To make it ask permission first, raise
`NeedsApproval` from `invoke` when `ctx.confirmed` is false — the agent loop
already turns that into a Confirm/Cancel pair.
