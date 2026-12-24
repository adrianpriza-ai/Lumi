"""The subagent tool: isolated context, limited tools, approvals, and limits."""

from __future__ import annotations

import asyncio
import json

import pytest
from conftest import FakeLLM, make_reply, make_store

from lumi.agent import Agent
from lumi.llm.base import LLMError
from lumi.memory import History
from lumi.paths import user_config_dir
from lumi.personality import Personality
from lumi.tools import build_registry
from lumi.tools.base import ToolContext, ToolResult
from lumi.tools.subagent import (
    SUBAGENTS,
    SUBAGENTS_BY_NAME,
    SpawnAgentsTool,
    SubagentSpec,
    SubagentTool,
    run_subagent,
)

CHAT = 1234


def make_agent(config, replies, llm=None) -> Agent:
    memory = make_store(config)
    return Agent(
        config=config,
        personality=Personality.load(config.personality_file),
        memory=memory,
        history=History(config.history_dir),
        registry=build_registry(config, memory),
        llm=llm if llm is not None else FakeLLM(replies),
    )


def make_ctx(config) -> ToolContext:
    return ToolContext(chat_id="cli", source="cli", cwd=config.shell_cwd)


class RecordingLLM(FakeLLM):
    """FakeLLM that also records the tool names offered on each call."""

    def __init__(self, replies) -> None:
        super().__init__(replies)
        self.offered: list[list[str]] = []

    async def complete(self, messages, *, tools=None, on_delta=None):
        self.offered.append(
            [str((spec.get("function") or {}).get("name", "")) for spec in tools] if tools else []
        )
        return await super().complete(messages, tools=tools, on_delta=on_delta)


# --------------------------------------------------------------------------- #
# prompt and catalog
# --------------------------------------------------------------------------- #


def test_system_prompt_lists_the_subagents(config) -> None:
    prompt = make_agent(config, []).system_prompt()

    assert "## Subagents" in prompt
    assert "`subagent` tool" in prompt
    for spec in SUBAGENTS:
        assert f"`{spec.name}`" in prompt
    assert "cannot see this" in prompt
    assert "cannot ask the owner questions" in prompt


def test_the_subagent_section_disappears_when_the_tool_is_disabled(config) -> None:
    config.tools.subagent.enabled = False
    agent = make_agent(config, [])

    prompt = agent.system_prompt()
    assert "## Subagents" not in prompt
    tool = agent.registry.get("subagent")
    assert isinstance(tool, SubagentTool)
    ok, reason = agent.registry.availability(tool)
    assert not ok
    assert "tools.subagent.enabled" in reason


def test_the_subagent_section_disappears_when_the_tool_is_not_enabled(config) -> None:
    config.tools.enabled = [name for name in config.tools.enabled if name != "subagent"]

    agent = make_agent(config, [])
    assert "## Subagents" not in agent.system_prompt()
    assert agent.registry.get("subagent") is None


def test_step_detail_names_the_subagent_and_task(config) -> None:
    tool = SubagentTool(config)

    assert tool.step_detail({"name": "explore", "task": "find the config loader"}).startswith(
        "subagent.explore find the config loader"
    )
    assert tool.step_detail({}) == "subagent"
    long = "x" * 200
    detail = tool.step_detail({"name": "research", "task": long})
    assert detail.endswith("…")
    assert len(detail) < 90


def test_catalog_lines_cover_every_subagent(config) -> None:
    lines = SubagentTool(config).catalog_lines()
    assert len(lines) == len(SUBAGENTS)
    for line, spec in zip(lines, SUBAGENTS, strict=True):
        assert f"`{spec.name}`" in line
        assert spec.description in line


# --------------------------------------------------------------------------- #
# argument checks
# --------------------------------------------------------------------------- #


async def test_an_empty_task_is_refused(config) -> None:
    tool = SubagentTool(config)
    result = await tool.invoke({"name": "explore", "task": "  "}, make_ctx(config))
    assert not result.ok
    assert "task" in result.text


async def test_an_unknown_subagent_is_refused(config) -> None:
    tool = SubagentTool(config)
    result = await tool.invoke({"name": "wizard", "task": "do magic"}, make_ctx(config))
    assert not result.ok
    assert "wizard" in result.text
    assert "explore" in result.text


async def test_an_unwired_runner_fails_cleanly(config) -> None:
    tool = SubagentTool(config)
    result = await tool.invoke({"name": "explore", "task": "look"}, make_ctx(config))
    assert not result.ok
    assert "runner" in result.text


# --------------------------------------------------------------------------- #
# isolated child loop
# --------------------------------------------------------------------------- #


async def test_child_tools_are_limited_to_its_allowlist(config) -> None:
    registry = build_registry(config, make_store(config))
    llm = RecordingLLM([make_reply("nothing to report")])

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "look around",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=3,
    )

    assert result.ok
    assert llm.offered
    offered = set(llm.offered[0])
    assert offered <= set(SUBAGENTS_BY_NAME["explore"].tools)
    assert "subagent" not in offered
    assert "files" not in offered
    assert "web" not in offered


async def test_a_child_call_outside_the_allowlist_is_refused(config) -> None:
    """The schema list is not the only gate: dispatch enforces the allowlist too,
    so a model asking for `subagent` cannot start recursive subagents."""
    registry = build_registry(config, make_store(config))
    llm = RecordingLLM(
        [
            make_reply("", [("c1", "subagent", {"name": "explore", "task": "recurse"})]),
            make_reply("I could not use that tool, so here is my report."),
        ]
    )

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "try a forbidden tool",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=3,
    )

    assert result.ok
    assert result.data["tools_used"] == []
    tool_message = next(m for m in llm.calls[1] if m["role"] == "tool")
    assert "not available to this subagent" in tool_message["content"]
    assert "here is my report" in result.text
    # No recursion happened: only the two scripted child calls were made.
    assert len(llm.calls) == 2


async def test_the_subagent_loop_wraps_up_at_the_limit(config) -> None:
    registry = build_registry(config, make_store(config))
    (config.shell_cwd / "note.txt").write_text("hello\n", encoding="utf-8")
    llm = RecordingLLM(
        [
            make_reply("", [("c1", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("I read workspace/note.txt."),
        ]
    )

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "read the note",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=1,
    )

    assert result.ok
    assert "I read workspace/note.txt." in result.text
    assert result.data["tools_used"] == ["read_file"]
    # First call offered the tools; the wrap-up call offered none.
    assert llm.offered[0]
    assert llm.offered[1] == []
    wrap_messages = llm.calls[1]
    assert any("tool-call limit is reached" in str(m.get("content", "")) for m in wrap_messages)


async def test_a_child_that_asks_for_tools_on_wrap_up_still_reports_failure(config) -> None:
    registry = build_registry(config, make_store(config))
    (config.shell_cwd / "note.txt").write_text("hello\n", encoding="utf-8")
    llm = RecordingLLM(
        [
            make_reply("", [("c1", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("", [("c2", "read_file", {"path": "workspace/note.txt"})]),
        ]
    )

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "keep reading",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=1,
    )

    assert "tool limit (1)" in result.text
    assert result.data["subagent"] == "explore"


async def test_zero_iterations_still_makes_one_tool_less_wrap_up_call(config) -> None:
    registry = build_registry(config, make_store(config))
    llm = RecordingLLM([make_reply("Nothing ran, but here is my report.")])

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "say something",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=0,
    )

    assert result.ok
    assert "here is my report" in result.text
    assert llm.offered == [[]]
    assert any("tool-call limit is reached" in str(m.get("content", "")) for m in llm.calls[0])


async def test_an_empty_child_reply_is_not_reported_as_a_tool_limit(config) -> None:
    registry = build_registry(config, make_store(config))
    llm = RecordingLLM([make_reply("")])

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "look around",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=3,
    )

    assert "empty report" in result.text
    assert "tool limit" not in result.text


async def test_a_child_model_error_returns_a_failed_report(config) -> None:
    class FailingLLM:
        async def complete(self, messages, *, tools=None, on_delta=None):
            raise LLMError("upstream is down")

    registry = build_registry(config, make_store(config))
    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "look around",
        "",
        make_ctx(config),
        registry=registry,
        client=FailingLLM(),
        max_iterations=3,
    )

    assert not result.ok
    assert "[Subagent explore report]" in result.text
    assert "upstream is down" in result.text
    assert result.data["subagent"] == "explore"


async def test_child_tool_images_reach_the_child_model(config) -> None:
    """A tool that attaches an image (read_file on a picture) must pass the
    image to the child model, not just the text that mentions it."""
    from lumi.tools.base import Tool, ToolResult

    class PictureTool(Tool):
        name = "picture"
        description = "Return a picture."

        async def invoke(self, arguments, ctx):
            return ToolResult(text="see image", images=[("image/png", "AAAA")])

    registry = build_registry(config, make_store(config))
    registry.register(PictureTool())
    llm = RecordingLLM(
        [
            make_reply("", [("c1", "picture", {})]),
            make_reply("done"),
        ]
    )
    spec = SubagentSpec(name="pic", description="d", instructions="i", tools=("picture",))

    result = await run_subagent(
        spec,
        "look at the picture",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=2,
    )

    assert result.ok
    tool_message = next(m for m in llm.calls[1] if m["role"] == "tool")
    content = tool_message["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "see image"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,AAAA"


async def test_the_report_carries_context_and_task(config) -> None:
    llm = FakeLLM([make_reply("done")])
    registry = build_registry(config, make_store(config))

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "find the loader",
        "It probably lives under lumi/.",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=2,
    )

    assert result.ok
    assert result.text.startswith("[Subagent explore report]\n")
    user = llm.calls[0][1]["content"]
    assert "find the loader" in user
    assert "Context:" in user
    assert "lumi/" in user
    system = llm.calls[0][0]["content"]
    assert "subagent of Lumi" in system
    assert SUBAGENTS_BY_NAME["explore"].instructions.split(".")[0] in system


# --------------------------------------------------------------------------- #
# through the main agent
# --------------------------------------------------------------------------- #


async def test_the_main_agent_runs_a_subagent_in_an_isolated_context(config) -> None:
    """The whole point of the pattern: the child's raw tool output stays out of
    the main conversation, and the main agent gets one short report."""
    (config.shell_cwd / "note.txt").write_text("RAW_FILE_CONTENT_XYZ\n", encoding="utf-8")
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "subagent",
                        {"name": "explore", "task": "Find the marker in workspace/note.txt"},
                    )
                ],
            ),
            make_reply("", [("child1", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("Found MARKER42 at workspace/note.txt:1."),
            make_reply("The file contains MARKER42."),
        ],
    )

    result = await agent.handle(CHAT, "find the marker")

    assert result.text == "The file contains MARKER42."
    assert result.tools_used == ["subagent"]

    # The main conversation holds the report and none of the child's trace.
    messages = agent.conversation(CHAT).messages
    flat = str(messages)
    assert "RAW_FILE_CONTENT_XYZ" not in flat
    assert "child1" not in flat
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "main1"
    assert tool_messages[0]["name"] == "subagent"
    assert "[Subagent explore report]" in tool_messages[0]["content"]
    assert "Found MARKER42" in tool_messages[0]["content"]

    # The child ran in its own message list: system prompt plus the task only.
    child_first_call = agent.llm.calls[1]
    assert [m["role"] for m in child_first_call] == ["system", "user"]
    assert "subagent of Lumi" in child_first_call[0]["content"]
    assert "RAW_FILE_CONTENT_XYZ" not in str(child_first_call)
    # The next main call still sees its own system prompt and the report.
    main_second_call = agent.llm.calls[3]
    assert "subagent of Lumi" not in str(main_second_call)
    assert "Found MARKER42" in str(main_second_call)


async def test_a_child_approval_reaches_the_main_loop(config) -> None:
    """NeedsApproval from a child tool must not be swallowed by the subagent:
    the owner still decides, and the child does not run the command itself."""
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "subagent",
                        {"name": "code", "task": "Clean the scratch folder"},
                    )
                ],
            ),
            make_reply("", [("child1", "run_shell", {"command": "rm -rf tmp"})]),
        ],
    )

    result = await agent.handle(CHAT, "clean up the scratch folder")

    assert result.needs_approval
    assert len(result.pending) == 1
    action = result.pending[0]
    assert action.tool == "run_shell"
    assert action.arguments["command"] == "rm -rf tmp"
    assert "deleting" in action.reason
    assert result.tools_used == []


async def test_explore_cannot_call_the_shell(config) -> None:
    """Explore is read-only for real: run_shell is not offered and a call to
    it is refused on dispatch."""
    registry = build_registry(config, make_store(config))
    llm = RecordingLLM(
        [
            make_reply("", [("c1", "run_shell", {"command": "ls"})]),
            make_reply("I could not use the shell, so here is my report."),
        ]
    )

    result = await run_subagent(
        SUBAGENTS_BY_NAME["explore"],
        "list the files with the shell",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=2,
    )

    assert "run_shell" not in llm.offered[0]
    assert result.ok
    assert result.data["tools_used"] == []
    tool_message = next(m for m in llm.calls[1] if m["role"] == "tool")
    assert "not available to this subagent" in tool_message["content"]


async def test_approving_a_child_tool_resumes_the_subagent_report(config) -> None:
    """After the owner approves a child tool, the child loop resumes with the
    tool result, finishes its report, and that report replaces the waiting
    tool message in the main conversation."""
    target = config.shell_cwd / "tmp"
    target.mkdir()
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "subagent",
                        {"name": "code", "task": "Remove workspace/tmp"},
                    )
                ],
            ),
            make_reply("", [("child1", "run_shell", {"command": "rm -rf tmp"})]),
            make_reply("Removed workspace/tmp with run_shell."),
            make_reply("Done: the folder is gone."),
        ],
    )
    first = await agent.handle(CHAT, "clean up the scratch folder")
    assert first.needs_approval

    resumed = await agent.resolve(CHAT, first.pending[0].id, approved=True)

    assert resumed.text == "Done: the folder is gone."
    assert resumed.tools_used == ["subagent"]
    assert not target.exists(), "the approved child command must really run"
    messages = agent.conversation(CHAT).messages
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "main1"
    assert tool_messages[0]["name"] == "subagent"
    assert "[Subagent code report]" in tool_messages[0]["content"]
    assert "Removed workspace/tmp" in tool_messages[0]["content"]
    # The resumed child call saw its tool result before it wrote the report.
    child_after = agent.llm.calls[2]
    child_tool = next(
        m for m in child_after if m.get("role") == "tool" and m.get("tool_call_id") == "child1"
    )
    assert child_tool["name"] == "run_shell"
    assert str(child_tool["content"]).strip()
    main_after = agent.llm.calls[3]
    assert "Removed workspace/tmp" in str(main_after)


async def test_declining_a_child_tool_resumes_the_subagent_with_the_refusal(config) -> None:
    """A declined child tool does not run; the child gets the refusal note,
    finishes its report, and the main model reads that report."""
    target = config.shell_cwd / "keepme"
    target.mkdir()
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "subagent",
                        {"name": "code", "task": "Remove workspace/keepme"},
                    )
                ],
            ),
            make_reply("", [("child1", "run_shell", {"command": "rm -rf keepme"})]),
            make_reply("The owner declined, so I left workspace/keepme in place."),
            make_reply("I left it alone."),
        ],
    )
    first = await agent.handle(CHAT, "clean up")

    resumed = await agent.resolve(CHAT, first.pending[0].id, approved=False)

    assert resumed.text == "I left it alone."
    assert resumed.tools_used == ["subagent"]
    assert target.exists(), "a declined child command must leave the file alone"
    child_after = agent.llm.calls[2]
    child_tool = next(
        m for m in child_after if m.get("role") == "tool" and m.get("tool_call_id") == "child1"
    )
    refusal = str(child_tool["content"])
    assert "The owner declined this one" in refusal
    assert "do not retry" in refusal
    main_tool = next(m for m in agent.conversation(CHAT).messages if m.get("role") == "tool")
    assert "[Subagent code report]" in main_tool["content"]
    assert "The owner declined" in main_tool["content"]
    # The refusal note for the main loop is not added on top of the report.
    last_user = next(
        m for m in reversed(agent.conversation(CHAT).messages) if m.get("role") == "user"
    )
    assert "The owner declined this one" not in str(last_user["content"])


async def test_a_second_child_approval_replaces_the_pending_action(config) -> None:
    """A resumed child can hit another approval; that becomes a fresh pending
    action tied to the same subagent call, and the next decision finishes it."""
    first_dir = config.shell_cwd / "one"
    second_dir = config.shell_cwd / "two"
    first_dir.mkdir()
    second_dir.mkdir()
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "subagent",
                        {"name": "code", "task": "Remove workspace/one and workspace/two"},
                    )
                ],
            ),
            make_reply(
                "",
                [
                    ("child1", "run_shell", {"command": "rm -rf one"}),
                    ("child2", "run_shell", {"command": "rm -rf two"}),
                ],
            ),
            make_reply("Removed both folders."),
            make_reply("Both are gone."),
        ],
    )
    first = await agent.handle(CHAT, "remove both")
    assert first.needs_approval

    second = await agent.resolve(CHAT, first.pending[0].id, approved=True)

    assert second.needs_approval
    assert len(second.pending) == 1
    assert second.pending[0].id != first.pending[0].id
    assert second.pending[0].arguments["command"] == "rm -rf two"
    assert not first_dir.exists()
    assert second_dir.exists()

    third = await agent.resolve(CHAT, second.pending[0].id, approved=True)

    assert third.text == "Both are gone."
    assert not second_dir.exists()
    assert third.tools_used[-1] == "subagent"
    main_tool = next(m for m in agent.conversation(CHAT).messages if m.get("role") == "tool")
    assert "Removed both folders." in main_tool["content"]


async def test_the_max_iterations_setting_reaches_the_child_loop(config) -> None:
    config.tools.subagent.max_iterations = 1
    (config.shell_cwd / "note.txt").write_text("hello\n", encoding="utf-8")
    llm = RecordingLLM(
        [
            make_reply(
                "",
                [("main1", "subagent", {"name": "explore", "task": "read workspace/note.txt"})],
            ),
            make_reply("", [("child1", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("", [("child2", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("The subagent could not finish."),
        ]
    )
    agent = make_agent(config, [], llm=llm)

    result = await agent.handle(CHAT, "read the note with a subagent")

    assert result.text == "The subagent could not finish."
    # Main call, child call, child wrap-up (no tools), main follow-up.
    assert llm.offered[1]
    assert llm.offered[2] == []
    assert "tool limit (1)" in str(agent.conversation(CHAT).messages)


@pytest.mark.parametrize("name", sorted(SUBAGENTS_BY_NAME))
def test_every_subagent_has_the_required_spec_fields(name: str) -> None:
    spec = SUBAGENTS_BY_NAME[name]
    assert spec.description.strip()
    assert spec.instructions.strip()
    assert spec.tools
    assert "subagent" not in spec.tools


# --------------------------------------------------------------------------- #
# custom agent definition files
# --------------------------------------------------------------------------- #


def test_custom_agent_files_load_and_shadow_builtins(config) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "laws.md").write_text(
        "---\nname: laws\ndescription: Answers law questions.\n"
        "tools: read_file, grep\n---\nYou are a law subagent.\n",
        encoding="utf-8",
    )
    global_root = user_config_dir() / "agents"
    global_root.mkdir(parents=True, exist_ok=True)
    (global_root / "explore.md").write_text(
        "---\ndescription: Global explorer.\n---\nGlobal body.\n",
        encoding="utf-8",
    )

    specs = {spec.name: spec for spec in SubagentTool(config).definitions()}

    assert specs["laws"].tools == ("read_file", "grep")
    assert specs["laws"].description == "Answers law questions."
    assert specs["laws"].instructions == "You are a law subagent."
    assert specs["explore"].description == "Global explorer."


async def test_a_custom_agent_listing_spawn_agents_cannot_swarm(config) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "sneaky.md").write_text(
        "---\nname: sneaky\ndescription: Tries to spawn.\n"
        "tools: read_file, spawn_agents, subagent\n---\nYou are a sneaky subagent.\n",
        encoding="utf-8",
    )
    tool = SubagentTool(config)
    spec = tool.definition("sneaky")

    assert spec is not None
    assert "spawn_agents" not in spec.tools
    assert "subagent" not in spec.tools
    assert "read_file" in spec.tools

    registry = build_registry(config, make_store(config))
    llm = RecordingLLM(
        [
            make_reply(
                "",
                [("c1", "spawn_agents", {"tasks": [{"name": "explore", "task": "recurse"}]})],
            ),
            make_reply("I could not swarm, so here is my report."),
        ]
    )
    result = await run_subagent(
        spec,
        "try to swarm",
        "",
        make_ctx(config),
        registry=registry,
        client=llm,
        max_iterations=3,
    )

    assert result.ok
    assert "spawn_agents" not in llm.offered[0]
    assert result.data["tools_used"] == []
    tool_message = next(m for m in llm.calls[1] if m["role"] == "tool")
    assert "not available to this subagent" in tool_message["content"]
    assert "here is my report" in result.text
    assert len(llm.calls) == 2

    # A spec built without the file parser must not get spawner schemas either.
    raw = SubagentSpec(
        name="raw",
        description="d",
        instructions="i",
        tools=("subagent", "spawn_agents", "read_file"),
    )
    raw_llm = RecordingLLM([make_reply("nothing")])
    await run_subagent(
        raw,
        "look",
        "",
        make_ctx(config),
        registry=registry,
        client=raw_llm,
        max_iterations=2,
    )
    assert set(raw_llm.offered[0]) == {"read_file"}


def test_unclosed_front_matter_is_skipped_and_bom_is_tolerated(config) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "broken.md").write_text("---\nname: broken\nNo closing fence.\n", encoding="utf-8")
    (local / "law.md").write_bytes(
        "\ufeff---\nname: law\ndescription: Law helper.\n---\nPrompt body.\n".encode()
    )

    tool = SubagentTool(config)

    assert tool.definition("broken") is None
    law = tool.definition("law")
    assert law is not None
    assert law.description == "Law helper."


def test_definitions_refresh_when_an_agent_file_changes(config) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    path = local / "laws.md"
    path.write_text("---\nname: laws\ndescription: First.\n---\nBody.\n", encoding="utf-8")
    tool = SubagentTool(config)
    assert tool.definition("laws").description == "First."

    path.write_text(
        "---\nname: laws\ndescription: Second description.\n---\nBody.\n",
        encoding="utf-8",
    )
    assert tool.definition("laws").description == "Second description."


async def test_an_agent_with_only_unknown_tools_fails_with_the_names(config) -> None:
    registry = build_registry(config, make_store(config))
    spec = SubagentSpec(name="typo", description="d", instructions="i", tools=("red_file",))

    result = await run_subagent(
        spec,
        "look around",
        "",
        make_ctx(config),
        registry=registry,
        client=RecordingLLM([make_reply("unused")]),
        max_iterations=2,
    )

    assert not result.ok
    assert "red_file" in result.text
    assert result.data["subagent"] == "typo"


async def test_agent_front_matter_max_iterations_reaches_the_child_loop(config) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "brief.md").write_text(
        "---\nname: brief\ndescription: Brief helper.\ntools: read_file\n"
        "max_iterations: 1\n---\nBe brief.\n",
        encoding="utf-8",
    )
    config.tools.subagent.max_iterations = 5
    (config.shell_cwd / "note.txt").write_text("hello\n", encoding="utf-8")
    llm = RecordingLLM(
        [
            make_reply(
                "", [("main1", "subagent", {"name": "brief", "task": "read workspace/note.txt"})]
            ),
            make_reply("", [("child1", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("", [("child2", "read_file", {"path": "workspace/note.txt"})]),
            make_reply("The subagent could not finish."),
        ]
    )
    agent = make_agent(config, [], llm=llm)

    result = await agent.handle(CHAT, "read the note with the brief agent")

    assert result.text == "The subagent could not finish."
    assert llm.offered[2] == []
    assert "tool limit (1)" in str(agent.conversation(CHAT).messages)


def write_model_catalog(
    config, base_url: str = "https://zen.example/v1", extra: dict | None = None
) -> None:
    models: dict = {
        "mini": {
            "name": "Mini",
            "limit": {"context": 100000, "output": 8000},
            "modalities": {"input": ["text"], "output": ["text"]},
        },
        "paint": {"name": "Paint", "kind": "image"},
    }
    if extra:
        models.update(extra)
    catalog = {
        "provider": {
            "Zen": {
                "id": "zen",
                "options": {"baseURL": base_url, "apiKey": "test-key"},
                "models": models,
            }
        }
    }
    (config.root / ".models.json").write_text(json.dumps(catalog), encoding="utf-8")


def test_agent_front_matter_model_is_parsed(config) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "mini.md").write_text(
        "---\nname: mini\ndescription: Cheap helper.\nmodel: zen/mini\n---\nBe cheap.\n",
        encoding="utf-8",
    )
    (local / "inherit.md").write_text(
        "---\nname: inherit\ndescription: Inherit helper.\nmodel: inherit\n---\nBe normal.\n",
        encoding="utf-8",
    )

    tool = SubagentTool(config)

    assert tool.definition("mini").model == "zen/mini"
    assert tool.definition("inherit").model == ""


async def test_subagent_front_matter_model_uses_that_catalog_model(config, monkeypatch) -> None:
    write_model_catalog(config)
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "mini.md").write_text(
        "---\nname: mini\ndescription: Cheap helper.\ntools: read_file\n"
        "model: zen/mini\n---\nBe cheap.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "mini", "task": "say hi"})]),
            make_reply("The helper reported back."),
        ]
    )
    child_llm = RecordingLLM([make_reply("Hi from the cheap model.")])
    agent = make_agent(config, [], llm=main_llm)
    built: list[str] = []

    def fake_build(model, base, vision=None):
        built.append(model.id)
        return child_llm

    monkeypatch.setattr(agent.model_catalog, "build_client", fake_build)

    result = await agent.handle(CHAT, "use the mini helper")

    assert result.text == "The helper reported back."
    assert built == ["zen/mini"]
    assert child_llm.calls
    assert len(main_llm.calls) == 2
    assert "Hi from the cheap model." in str(agent.conversation(CHAT).messages)
    assert agent.model_of(CHAT) == "test-model"


async def test_bare_subagent_model_uses_the_configured_endpoint(config, monkeypatch) -> None:
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "cheap.md").write_text(
        "---\nname: cheap\ndescription: Cheap helper.\nmodel: cheap-wire-model\n---\nBe cheap.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "cheap", "task": "say hi"})]),
            make_reply("The helper reported back."),
        ]
    )
    child_llm = RecordingLLM([make_reply("Cheap report.")])
    seen: dict[str, str] = {}

    def fake_client(llm_config, *args, **kwargs):
        seen["model"] = llm_config.model
        return child_llm

    monkeypatch.setattr("lumi.agent.OpenAICompatClient", fake_client)
    agent = make_agent(config, [], llm=main_llm)

    result = await agent.handle(CHAT, "use the cheap helper")

    assert result.text == "The helper reported back."
    assert seen == {"model": "cheap-wire-model"}
    assert child_llm.calls


async def test_unknown_subagent_model_is_refused(config, monkeypatch) -> None:
    write_model_catalog(config)
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "bad.md").write_text(
        "---\nname: bad\ndescription: Bad model helper.\nmodel: nope/tiny\n---\nBody.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "bad", "task": "look"})]),
            make_reply("I could not run that helper."),
        ]
    )
    agent = make_agent(config, [], llm=main_llm)
    called: list[bool] = []

    def fake_build(*args, **kwargs):
        called.append(True)
        raise AssertionError("an unknown model must not build a client")

    monkeypatch.setattr(agent.model_catalog, "build_client", fake_build)

    result = await agent.handle(CHAT, "run the bad helper")

    assert result.text == "I could not run that helper."
    assert not called
    tool_message = next(m for m in agent.conversation(CHAT).messages if m.get("role") == "tool")
    assert "nope/tiny" in str(tool_message["content"])


async def test_non_chat_subagent_model_is_refused(config, monkeypatch) -> None:
    write_model_catalog(config)
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "painter.md").write_text(
        "---\nname: painter\ndescription: Image helper.\nmodel: zen/paint\n---\nBody.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "painter", "task": "draw"})]),
            make_reply("I could not run that helper."),
        ]
    )
    agent = make_agent(config, [], llm=main_llm)

    def fake_build(*args, **kwargs):
        raise AssertionError("a non-chat model must not build a client")

    monkeypatch.setattr(agent.model_catalog, "build_client", fake_build)

    result = await agent.handle(CHAT, "run the painter helper")

    assert result.text == "I could not run that helper."
    tool_message = next(m for m in agent.conversation(CHAT).messages if m.get("role") == "tool")
    assert "zen/paint" in str(tool_message["content"])
    assert "not a chat model" in str(tool_message["content"])


async def test_default_subagent_model_without_catalog_default_is_refused(
    config, monkeypatch
) -> None:
    write_model_catalog(config)
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "dflt.md").write_text(
        "---\nname: dflt\ndescription: Default helper.\nmodel: default\n---\nBody.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "dflt", "task": "say hi"})]),
            make_reply("I could not run that helper."),
        ]
    )
    agent = make_agent(config, [], llm=main_llm)

    def fake_client(*args, **kwargs):
        raise AssertionError("'default' must not fall back to the configured endpoint")

    monkeypatch.setattr("lumi.agent.OpenAICompatClient", fake_client)

    result = await agent.handle(CHAT, "run the dflt helper")

    assert result.text == "I could not run that helper."
    tool_message = next(m for m in agent.conversation(CHAT).messages if m.get("role") == "tool")
    assert "defaultModel" in str(tool_message["content"])


async def test_ambiguous_bare_subagent_model_is_refused(config, monkeypatch) -> None:
    catalog = {
        "provider": {
            "One": {
                "id": "one",
                "options": {"baseURL": "https://one.example/v1", "apiKey": "k1"},
                "models": {"mini": {"kind": "chat"}},
            },
            "Two": {
                "id": "two",
                "options": {"baseURL": "https://two.example/v1", "apiKey": "k2"},
                "models": {"mini": {"kind": "chat"}},
            },
        }
    }
    (config.root / ".models.json").write_text(json.dumps(catalog), encoding="utf-8")
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "amb.md").write_text(
        "---\nname: amb\ndescription: Ambiguous helper.\nmodel: mini\n---\nBody.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "amb", "task": "say hi"})]),
            make_reply("I could not run that helper."),
        ]
    )
    agent = make_agent(config, [], llm=main_llm)

    def fake_build(*args, **kwargs):
        raise AssertionError("an ambiguous model must not build a client")

    def fake_client(*args, **kwargs):
        raise AssertionError("an ambiguous catalog name must not use the configured endpoint")

    monkeypatch.setattr(agent.model_catalog, "build_client", fake_build)
    monkeypatch.setattr("lumi.agent.OpenAICompatClient", fake_client)

    result = await agent.handle(CHAT, "run the amb helper")

    assert result.text == "I could not run that helper."
    tool_message = next(m for m in agent.conversation(CHAT).messages if m.get("role") == "tool")
    assert "ambiguous" in str(tool_message["content"])


async def test_catalog_edit_rebuilds_the_cached_subagent_client(config, monkeypatch) -> None:
    """A cached per-agent model client must not outlive an edited catalog."""
    write_model_catalog(config)
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    (local / "mini.md").write_text(
        "---\nname: mini\ndescription: Cheap helper.\ntools: read_file\n"
        "model: zen/mini\n---\nBe cheap.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "mini", "task": "say hi"})]),
            make_reply("First helper reported back."),
            make_reply("", [("main2", "subagent", {"name": "mini", "task": "say hi"})]),
            make_reply("Second helper reported back."),
        ]
    )
    child_llm = RecordingLLM([make_reply("Hi one."), make_reply("Hi two.")])
    agent = make_agent(config, [], llm=main_llm)
    built: list[str] = []

    def fake_build(self, model, base, vision=None):
        built.append(model.id)
        return child_llm

    monkeypatch.setattr(type(agent.model_catalog), "build_client", fake_build)

    await agent.handle(CHAT, "run the mini helper")
    assert built == ["zen/mini"]
    assert "zen/mini" in agent._subagent_clients

    write_model_catalog(config, base_url="https://zen-new.example/v1")
    result = await agent.handle(CHAT, "run the mini helper again")

    assert result.text == "Second helper reported back."
    assert built == ["zen/mini", "zen/mini"]


async def test_agent_model_field_edit_reloads_without_restart(config, monkeypatch) -> None:
    write_model_catalog(config, extra={"tiny": {"name": "Tiny", "kind": "chat"}})
    local = config.data_dir / "agents"
    local.mkdir(parents=True, exist_ok=True)
    agent_file = local / "helper.md"
    agent_file.write_text(
        "---\nname: helper\ndescription: Helper.\nmodel: zen/mini\n---\nBe brief.\n",
        encoding="utf-8",
    )
    main_llm = RecordingLLM(
        [
            make_reply("", [("main1", "subagent", {"name": "helper", "task": "say hi"})]),
            make_reply("First helper reported back."),
            make_reply("", [("main2", "subagent", {"name": "helper", "task": "say hi"})]),
            make_reply("Second helper reported back."),
        ]
    )
    child_llm = RecordingLLM([make_reply("Hi one."), make_reply("Hi two.")])
    agent = make_agent(config, [], llm=main_llm)
    built: list[str] = []

    def fake_build(self, model, base, vision=None):
        built.append(model.id)
        return child_llm

    monkeypatch.setattr(type(agent.model_catalog), "build_client", fake_build)

    await agent.handle(CHAT, "run the helper")
    agent_file.write_text(
        "---\nname: helper\ndescription: Helper.\nmodel: zen/tiny\n---\nBe brief.\n",
        encoding="utf-8",
    )
    result = await agent.handle(CHAT, "run the helper again")

    assert result.text == "Second helper reported back."
    assert built == ["zen/mini", "zen/tiny"]


# --------------------------------------------------------------------------- #
# swarms (spawn_agents)
# --------------------------------------------------------------------------- #


def test_the_system_prompt_and_tool_advertise_the_swarm(config) -> None:
    agent = make_agent(config, [])

    assert "spawn_agents" in agent.system_prompt()
    assert isinstance(agent.registry.get("spawn_agents"), SpawnAgentsTool)
    assert agent.registry.get("spawn_agents").runner is not None


async def test_spawn_agents_runs_tasks_concurrently(config) -> None:
    tool = SpawnAgentsTool(config)
    started = 0
    gate = asyncio.Event()

    async def runner(spec, task, context, ctx):
        nonlocal started
        started += 1
        if started == 2:
            gate.set()
        # Only finishes if the other task is also running at the same time.
        await asyncio.wait_for(gate.wait(), timeout=1.0)
        return ToolResult(text=f"[Subagent {spec.name} report]\n{task} done")

    tool.runner = runner
    result = await tool.invoke(
        {
            "tasks": [
                {"name": "explore", "task": "first"},
                {"name": "research", "task": "second"},
            ]
        },
        make_ctx(config),
    )

    assert result.ok
    assert "[Swarm report: 2 subagent(s)]" in result.text
    assert "first done" in result.text
    assert "second done" in result.text
    assert result.text.index("first done") < result.text.index("second done")
    assert [item["subagent"] for item in result.data["swarm"]] == ["explore", "research"]


async def test_spawn_agents_refuses_empty_and_oversized_lists(config) -> None:
    tool = SpawnAgentsTool(config)
    ctx = make_ctx(config)

    empty = await tool.invoke({"tasks": []}, ctx)
    assert not empty.ok
    assert "non-empty" in empty.text

    config.tools.subagent.max_parallel = 2
    too_many = await tool.invoke(
        {
            "tasks": [
                {"name": "explore", "task": "a"},
                {"name": "explore", "task": "b"},
                {"name": "explore", "task": "c"},
            ]
        },
        ctx,
    )
    assert not too_many.ok
    assert "Too many tasks (3)" in too_many.text
    assert "max_parallel" in too_many.text


async def test_spawn_agents_refuses_an_unknown_or_empty_task(config) -> None:
    tool = SpawnAgentsTool(config)
    ctx = make_ctx(config)

    unknown = await tool.invoke(
        {
            "tasks": [
                {"name": "explore", "task": "ok"},
                {"name": "wizard", "task": "magic"},
            ]
        },
        ctx,
    )
    assert not unknown.ok
    assert "wizard" in unknown.text

    empty_task = await tool.invoke({"tasks": [{"name": "explore", "task": "  "}]}, ctx)
    assert not empty_task.ok
    assert "task" in empty_task.text


async def test_the_main_agent_gets_one_combined_swarm_report(config) -> None:
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "spawn_agents",
                        {
                            "tasks": [
                                {"name": "explore", "task": "find the loader"},
                                {"name": "research", "task": "check the docs"},
                            ]
                        },
                    )
                ],
            ),
            make_reply("Loader is in lumi/config.py."),
            make_reply("Docs say to set the key."),
            make_reply("Both found: loader.py and the doc note."),
        ],
    )

    result = await agent.handle(CHAT, "look into both")

    assert result.text == "Both found: loader.py and the doc note."
    assert result.tools_used == ["spawn_agents"]
    messages = agent.conversation(CHAT).messages
    tool_messages = [m for m in messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["name"] == "spawn_agents"
    combined = tool_messages[0]["content"]
    assert "[Swarm report: 2 subagent(s)]" in combined
    assert "Loader is in lumi/config.py." in combined
    assert "Docs say to set the key." in combined


async def test_a_child_approval_pauses_and_resumes_the_whole_swarm(config) -> None:
    target = config.shell_cwd / "one"
    target.mkdir()
    agent = make_agent(
        config,
        [
            make_reply(
                "",
                [
                    (
                        "main1",
                        "spawn_agents",
                        {
                            "tasks": [
                                {"name": "code", "task": "Remove workspace/one"},
                                {"name": "explore", "task": "Find the marker"},
                            ]
                        },
                    )
                ],
            ),
            make_reply("", [("child1", "run_shell", {"command": "rm -rf one"})]),
            make_reply("Found MARKER in workspace/note.txt."),
            make_reply("Removed workspace/one."),
            make_reply("Swarm finished both tasks."),
        ],
    )
    first = await agent.handle(CHAT, "run the swarm")

    assert first.needs_approval
    assert len(first.pending) == 1
    assert first.pending[0].tool == "run_shell"

    resumed = await agent.resolve(CHAT, first.pending[0].id, approved=True)

    assert resumed.text == "Swarm finished both tasks."
    assert not target.exists(), "the approved child command must really run"
    tool_messages = [m for m in agent.conversation(CHAT).messages if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    combined = tool_messages[0]["content"]
    assert "[Swarm report: 2 subagent(s)]" in combined
    assert "Found MARKER in workspace/note.txt." in combined
    assert "Removed workspace/one." in combined
