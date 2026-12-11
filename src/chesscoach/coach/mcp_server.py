"""The coach's tools as an MCP server, so Claude Code / Claude Desktop can be the coach.

No Anthropic API key is involved: the MCP client (e.g. Claude Code on the user's
subscription) runs the model and the tool loop; this process only answers tool
calls, over stdio, from the same ``ToolBox`` the API coach uses. The coaching rules
travel as the server's instructions, and the preset requests (game review,
weaknesses, training plan) as MCP prompts, which Claude Code offers as slash commands.

Started by ``chesscoach mcp`` (see ``.mcp.json``). Logs go to stderr; stdout is the
protocol channel.
"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from chesscoach import __version__
from chesscoach.coach.agent import PRESETS, SYSTEM_PROMPT
from chesscoach.coach.memory import CoachMemory, SessionRecord
from chesscoach.coach.tools import TOOL_SPECS, ToolBox, ToolInputError
from chesscoach.config import Config
from chesscoach.engine.runner import EngineError

log = logging.getLogger(__name__)

SERVER_NAME = "chesscoach"
CLIENT_MODEL = "mcp-client"  # the model runs in the MCP client; we never learn which
SESSION_KINDS = ("ask", "review", "weaknesses", "plan", "chat", "report")
WRITES = {"save_recommendation", "update_recommendation", "log_session"}

MCP_NOTE = """

Working through MCP
- These tools are your only access to the player's games; none of them edits the \
games database.
- Before quoting a source, confirm the exact words with verify_quote; if it finds \
nothing, paraphrase instead and do not attribute the words to anyone.
- When a coaching conversation reaches a conclusion (a review, a weakness report, a \
plan or a substantial answer), call log_session once with a short summary, so future \
sessions can follow up on it."""

LOG_SESSION_SPEC: dict[str, Any] = {
    "name": "log_session",
    "description": (
        "Record this coaching session in coaching memory: what was asked and a summary of "
        "your conclusions and advice (a few paragraphs at most). Call once per conclusion."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": list(SESSION_KINDS)},
            "question": {"type": "string"},
            "summary": {"type": "string"},
        },
        "required": ["kind", "question", "summary"],
        "additionalProperties": False,
    },
}

PROMPTS: list[types.Prompt] = [
    types.Prompt(
        name="review",
        description="Review one game: turning points, mistakes, better moves, exercises.",
        arguments=[
            types.PromptArgument(
                name="game_id", description="Game id, or 'latest' (default).", required=False
            )
        ],
    ),
    types.Prompt(
        name="report",
        description="Go through a period report: what changed, why, priorities for next week.",
        arguments=[
            types.PromptArgument(
                name="period",
                description="week (default), last-week, month, last-month or YYYY-MM.",
                required=False,
            )
        ],
    ),
    types.Prompt(
        name="weaknesses",
        description="Your weaknesses across all games, ranked by frequency and impact.",
        arguments=[],
    ),
    types.Prompt(
        name="plan",
        description="A personalised training plan built on your weaknesses.",
        arguments=[
            types.PromptArgument(name="weeks", description="Length (default 4).", required=False),
            types.PromptArgument(
                name="goal", description="Target rating, e.g. 1000.", required=False
            ),
        ],
    ),
]


def build_server(cfg: Config) -> Server[Any]:
    username = cfg.chesscom.require_username()
    memory = CoachMemory(cfg.paths.coach_db_path)
    session_id = uuid.uuid4().hex[:12]  # one per MCP connection
    box = ToolBox(cfg, memory, session_id)
    tools = [
        types.Tool(
            name=s["name"],
            description=s["description"],
            input_schema=s["input_schema"],
            annotations=types.ToolAnnotations(
                read_only_hint=s["name"] not in WRITES,
                destructive_hint=False,
                open_world_hint=False,
            ),
        )
        for s in [*TOOL_SPECS, LOG_SESSION_SPEC]
    ]

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        name, args = params.name, dict(params.arguments or {})
        log.info("tool %s(%s)", name, ", ".join(sorted(args)))
        try:
            if name == "log_session":
                text = log_session(memory, session_id, args)
            else:
                # Database and engine work is blocking: keep it off the event loop.
                text = await anyio.to_thread.run_sync(box.run, name, args)
        except (ToolInputError, EngineError) as exc:
            return _result(f"Error: {exc}", error=True)
        except Exception as exc:  # report it; one failing tool must not end the session
            log.exception("tool %s failed", name)
            return _result(f"Error: internal failure in {name}: {exc}", error=True)
        return _result(text)

    async def list_prompts(ctx: Any, params: Any) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=PROMPTS)

    async def get_prompt(ctx: Any, params: types.GetPromptRequestParams) -> types.GetPromptResult:
        text = prompt_text(params.name, dict(params.arguments or {}))
        message = types.PromptMessage(
            role="user", content=types.TextContent(type="text", text=text)
        )
        return types.GetPromptResult(description=params.name, messages=[message])

    return Server(
        SERVER_NAME,
        version=__version__,
        title="ChessCoach",
        description=f"Chess.com history of {username}, analysed with Stockfish.",
        instructions=SYSTEM_PROMPT.format(username=username) + MCP_NOTE,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
        on_list_prompts=list_prompts,
        on_get_prompt=get_prompt,
    )


async def serve(cfg: Config) -> None:
    server = build_server(cfg)
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def prompt_text(name: str, args: dict[str, str]) -> str:
    if name == "review":
        return PRESETS["review"].format(game_id=args.get("game_id") or "latest")
    if name == "report":
        return PRESETS["report"].format(period=args.get("period") or "week")
    if name == "weaknesses":
        return PRESETS["weaknesses"]
    if name == "plan":
        goal = args.get("goal")
        return PRESETS["plan"].format(
            weeks=args.get("weeks") or "4",
            goal=f", aiming for a rating of {goal}" if goal else "",
        )
    raise ValueError(f"unknown prompt {name!r}")


def log_session(memory: CoachMemory, session_id: str, args: dict[str, Any]) -> str:
    extra = set(args) - {"kind", "question", "summary"}
    if extra:
        raise ToolInputError(f"unknown argument(s): {', '.join(sorted(extra))}")
    for key in ("kind", "question", "summary"):
        if not isinstance(args.get(key), str) or not args[key].strip():
            raise ToolInputError(f"{key} must be a non-empty string")
    if args["kind"] not in SESSION_KINDS:
        raise ToolInputError(f"kind must be one of: {', '.join(SESSION_KINDS)}")
    record_id = f"{session_id}-{uuid.uuid4().hex[:6]}"
    memory.save_session(
        SessionRecord(
            session_id=record_id,
            kind=args["kind"],
            question=args["question"].strip(),
            answer=args["summary"].strip(),
            model=CLIENT_MODEL,
            tool_calls=0,
            input_tokens=0,
            output_tokens=0,
        )
    )
    return json.dumps({"logged": record_id})


def _result(text: str, *, error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=error)
