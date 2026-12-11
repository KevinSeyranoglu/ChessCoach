"""The MCP server, driven through the MCP client in-process (no subprocess, no model)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import Client

from chesscoach.coach.mcp_server import PROMPTS, build_server
from chesscoach.coach.memory import CoachMemory
from chesscoach.coach.tools import TOOL_SPECS
from chesscoach.config import Config
from chesscoach.engine.derive import derive_analysis
from tests.conftest import fake_evals, write_cache
from tests.factories import USER

PROJECT = Path(__file__).parents[1]


@pytest.fixture
def analysed(ingested: Config) -> Config:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    return ingested


def session(cfg: Config, body: Callable[[Client], Awaitable[Any]]) -> Any:
    async def main() -> Any:
        async with Client(build_server(cfg)) as client:
            return await body(client)

    return anyio.run(main)


def test_lists_every_coach_tool_plus_log_session(analysed: Config) -> None:
    async def body(c: Client) -> Any:
        return (await c.list_tools()).tools

    tools = session(analysed, body)
    names = [t.name for t in tools]
    assert names == [s["name"] for s in TOOL_SPECS] + ["log_session"]
    by_name = {t.name: t for t in tools}
    assert by_name["get_overview"].annotations.read_only_hint is True
    assert by_name["save_recommendation"].annotations.read_only_hint is False


def test_instructions_carry_the_coaching_rules(analysed: Config) -> None:
    options = build_server(analysed).create_initialization_options()
    assert USER in (options.instructions or "")
    assert "Never make up a variation" in (options.instructions or "")
    assert "log_session" in (options.instructions or "")


def test_tool_call_and_error_result(analysed: Config) -> None:
    async def body(c: Client) -> Any:
        ok = await c.call_tool("get_overview", {})
        bad = await c.call_tool("get_overview", {"since": "June"})
        unknown = await c.call_tool("drop_everything", {})
        return ok, bad, unknown

    ok, bad, unknown = session(analysed, body)
    assert not ok.is_error and json.loads(ok.content[0].text)["results"]["games"] == 3
    assert bad.is_error and "YYYY-MM-DD" in bad.content[0].text
    assert unknown.is_error and "unknown tool" in unknown.content[0].text


def test_log_session_writes_coaching_memory(analysed: Config) -> None:
    async def body(c: Client) -> Any:
        good = await c.call_tool(
            "log_session",
            {"kind": "review", "question": "Review my last game", "summary": "Hung a knight."},
        )
        bad = await c.call_tool("log_session", {"kind": "gossip", "question": "q", "summary": "s"})
        return good, bad

    good, bad = session(analysed, body)
    assert not good.is_error and bad.is_error
    sessions = CoachMemory(analysed.paths.coach_db_path).recent_sessions()
    assert [(s["kind"], s["answer"]) for s in sessions] == [("review", "Hung a knight.")]


def test_prompts(analysed: Config) -> None:
    async def body(c: Client) -> Any:
        listed = await c.list_prompts()
        review = await c.get_prompt("review", {"game_id": "g2"})
        plan = await c.get_prompt("plan", {"weeks": "6", "goal": "1100"})
        default_review = await c.get_prompt("review", {})
        return listed, review, plan, default_review

    listed, review, plan, default_review = session(analysed, body)
    assert [p.name for p in listed.prompts] == [p.name for p in PROMPTS]
    assert "game g2" in review.messages[0].content.text
    assert "6 weeks" in plan.messages[0].content.text and "1100" in plan.messages[0].content.text
    assert "game latest" in default_review.messages[0].content.text


def test_project_registers_the_server() -> None:
    config = json.loads((PROJECT / ".mcp.json").read_text(encoding="utf-8"))
    server = config["mcpServers"]["chesscoach"]
    assert server["args"][-2:] == ["coach", "mcp"]
