"""The coach loop and its tools, with a scripted stand-in for the Anthropic client."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import chess
import httpx2
import pytest
from typer.testing import CliRunner

from chesscoach.cli import app
from chesscoach.coach.agent import FALLBACK_BETA, Callbacks, Coach, CoachError, Usage
from chesscoach.coach.memory import CoachMemory
from chesscoach.coach.tools import TOOL_SPECS, ToolBox, ToolInputError, board_facts
from chesscoach.config import Config, load_config
from chesscoach.engine.derive import derive_analysis
from tests.conftest import fake_evals, write_cache
from tests.factories import USER

# --- a scripted client ------------------------------------------------------------------


def text(t: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=t)


def tool_use(name: str, args: Any, use_id: str = "tu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=use_id, name=name, input=args)


def message(*blocks: Any, stop: str = "end_turn") -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=100, output_tokens=50, cache_read_input_tokens=1000,
        cache_creation_input_tokens=0,
    )  # fmt: skip
    return SimpleNamespace(content=list(blocks), stop_reason=stop, usage=usage)


class FakeStream:
    def __init__(self, msg: Any, fail: Exception | None) -> None:
        self.msg, self.fail = msg, fail

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def __iter__(self) -> Iterator[Any]:
        if self.fail is not None:
            raise self.fail
        for block in self.msg.content:
            if block.type == "text":
                delta = SimpleNamespace(type="text_delta", text=block.text)
                yield SimpleNamespace(type="content_block_delta", delta=delta)

    def get_final_message(self) -> Any:
        return self.msg


class FakeMessages:
    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def stream(self, **params: Any) -> FakeStream:
        # Snapshot: the coach keeps appending to the same list.
        self.calls.append({**params, "messages": list(params["messages"])})
        item = self.script.pop(0)
        if isinstance(item, ValueError):
            return FakeStream(None, item)
        if isinstance(item, Exception):
            raise item
        return FakeStream(item, None)


def fake_client(*script: Any) -> Any:
    return SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages(list(script))))


@pytest.fixture
def analysed(ingested: Config) -> Config:
    write_cache(ingested, fake_evals(ingested))
    derive_analysis(ingested)
    return ingested


def calls(coach: Coach) -> list[dict[str, Any]]:
    return coach.client.beta.messages.calls  # type: ignore[no-any-return]


# --- the loop --------------------------------------------------------------------------


def test_tool_round_trip_and_request_settings(analysed: Config) -> None:
    coach = Coach(
        analysed,
        client=fake_client(
            message(text("Let me look."), tool_use("get_overview", {}), stop="tool_use"),
            message(text(" You score 100%.")),
        ),
    )
    streamed: list[str] = []
    tools_seen: list[str] = []
    answer = coach.ask(
        "How am I doing?",
        callbacks=Callbacks(on_text=streamed.append, on_tool=lambda n, a: tools_seen.append(n)),
    )

    assert answer.text == "Let me look. You score 100%."
    assert "".join(streamed) == answer.text
    assert tools_seen == ["get_overview"] and answer.tool_calls == 1
    first, second = calls(coach)
    assert first["model"] == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["output_config"] == {"effort": "high"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert first["betas"] == [FALLBACK_BETA] and first["fallbacks"] == "default"
    assert "tool_choice" not in first
    assert all(t["eager_input_streaming"] for t in first["tools"])
    assert [t["name"] for t in first["tools"]] == [s["name"] for s in TOOL_SPECS]
    assert USER in first["system"]
    assert "Today is" not in first["system"]  # keeps the cached prefix stable
    assert "Today is" in first["messages"][0]["content"]
    # second request carries the assistant turn and the tool result
    result = second["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "tu_1"
    assert json.loads(result["content"])["results"]["games"] == 3
    assert second["messages"][-2]["role"] == "assistant"


def test_session_is_saved(analysed: Config) -> None:
    coach = Coach(analysed, client=fake_client(message(text("Hi."))))
    answer = coach.ask("Hello", kind="chat")
    sessions = CoachMemory(analysed.paths.coach_db_path).recent_sessions()
    assert [(s["session_id"], s["kind"], s["answer"]) for s in sessions] == [
        (answer.session_id, "chat", "Hi.")
    ]


def test_history_continues_the_conversation(analysed: Config) -> None:
    coach = Coach(analysed, client=fake_client(message(text("A.")), message(text("B."))))
    first = coach.ask("one")
    coach.ask("two", history=first.messages)
    roles = [m["role"] for m in calls(coach)[1]["messages"]]
    assert roles == ["user", "assistant", "user"]


def test_bad_tool_input_becomes_an_error_result(analysed: Config) -> None:
    errors: list[str] = []
    coach = Coach(
        analysed,
        client=fake_client(
            message(tool_use("get_overview", {"since": "last June"}), stop="tool_use"),
            message(text("Fixed.")),
        ),
    )
    coach.ask("q", callbacks=Callbacks(on_tool_error=lambda n, e: errors.append(e)))
    result = calls(coach)[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True and "YYYY-MM-DD" in result["content"]
    assert errors and "YYYY-MM-DD" in errors[0]


def test_parallel_tool_calls_return_in_one_message(analysed: Config) -> None:
    coach = Coach(
        analysed,
        client=fake_client(
            message(
                tool_use("get_overview", {}, "a"),
                tool_use("get_weaknesses", {}, "b"),
                stop="tool_use",
            ),
            message(text("Done.")),
        ),
    )
    coach.ask("q")
    results = calls(coach)[1]["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["a", "b"]


def test_refusal_stops_the_loop(analysed: Config) -> None:
    coach = Coach(analysed, client=fake_client(message(text("Partial"), stop="refusal")))
    answer = coach.ask("q")
    assert answer.stop_reason == "refusal" and "declined" in answer.text
    assert len(calls(coach)) == 1


def test_truncated_tool_call_is_not_run(analysed: Config) -> None:
    coach = Coach(
        analysed,
        client=fake_client(message(tool_use("run_sql", {"sql": "SELEC"}), stop="max_tokens")),
    )
    with pytest.raises(CoachError, match="cut off"):
        coach.ask("q")


def test_tool_budget_forces_a_final_answer(analysed: Config, tmp_path: Path) -> None:
    path = tmp_path / "c.toml"
    path.write_text(
        f'[chesscom]\nusername = "{USER}"\n[coach]\nmax_tool_rounds = 2\nfallback = false\n'
        f'[paths]\ndata_dir = "{analysed.paths.data_dir}"\n',
        encoding="utf-8",
    )
    cfg = load_config(path, env={})
    loop = message(tool_use("get_overview", {}), stop="tool_use")
    coach = Coach(cfg, client=fake_client(loop, loop, message(text("Final."))))
    answer = coach.ask("q")
    final = calls(coach)[-1]
    assert answer.text == "Final." and len(calls(coach)) == 3
    assert final["tool_choice"] == {"type": "none"}
    assert "Tool budget reached" in final["messages"][-1]["content"]
    assert "betas" not in final and "fallbacks" not in final  # fallback = false


def test_unparseable_stream_is_retried_once(analysed: Config) -> None:
    coach = Coach(analysed, client=fake_client(ValueError("bad json"), message(text("ok"))))
    assert coach.ask("q").text == "ok"
    coach = Coach(analysed, client=fake_client(ValueError("bad"), ValueError("bad")))
    with pytest.raises(CoachError, match="unreadable"):
        coach.ask("q")


def _api_error(cls: Any, status: int) -> Exception:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("cls", "status", "match"),
    [
        (anthropic.AuthenticationError, 401, "ANTHROPIC_API_KEY"),
        (anthropic.RateLimitError, 429, "Rate limited"),
        (anthropic.BadRequestError, 400, "rejected the request"),
        (anthropic.InternalServerError, 500, "error 500"),
    ],
)
def test_api_errors_become_coach_errors(
    analysed: Config, cls: Any, status: int, match: str
) -> None:
    coach = Coach(analysed, client=fake_client(_api_error(cls, status)))
    with pytest.raises(CoachError, match=match):
        coach.ask("q")


def test_usage_cost() -> None:
    u = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=1_000_000)
    assert u.cost("claude-opus-5-5") == pytest.approx(4.0 + 2.0 + 0.2)
    assert u.cost("some-other-model") is None


# --- tools -----------------------------------------------------------------------------


@pytest.fixture
def box(analysed: Config) -> ToolBox:
    return ToolBox(analysed, CoachMemory(analysed.paths.coach_db_path), "sess1")


@pytest.mark.parametrize(
    "name",
    ["get_overview", "get_weaknesses", "get_time_management", "get_openings", "get_opponents",
     "get_progress", "list_games", "get_training_positions", "get_coaching_history"],
)  # fmt: skip
def test_tools_return_json(box: ToolBox, name: str) -> None:
    json.loads(box.run(name, {}))


def test_get_game_latest(box: ToolBox) -> None:
    out = json.loads(box.run("get_game", {"game_id": "latest"}))
    assert out["game"]["game_id"] == "g3"  # newest game
    assert [m["ply"] for m in out["moves"]] == [1, 2, 3, 4, 5]
    errors = [m for m in out["moves"] if m.get("cls") in ("inaccuracy", "mistake", "blunder")]
    assert all("fen_before" in m and "tags" in m for m in errors)


def test_filters_are_validated(box: ToolBox) -> None:
    out = json.loads(box.run("list_games", {"time_classes": ["blitz"], "color": "white"}))
    assert len(out["games"]) == 3
    for bad in ({"time_classes": ["classical"]}, {"color": "red"}, {"since": "2025-13-01"}):
        with pytest.raises(ToolInputError):
            box.run("list_games", bad)
    with pytest.raises(ToolInputError, match="unknown argument"):
        box.run("get_overview", {"verbose": True})
    with pytest.raises(ToolInputError, match="missing"):
        box.run("get_game", {})
    with pytest.raises(ToolInputError, match="unknown tool"):
        box.run("drop_tables", {})


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE games",
        "SELECT 1; DROP TABLE games",
        "COPY games TO 'x.csv'",
        "SELECT * FROM read_csv('/etc/hostname')",
        "WITH x AS (SELECT 1) SELECT * FROM glob('/*')",
        "SELECT nonexistent FROM games",
    ],
)
def test_run_sql_is_read_only(box: ToolBox, sql: str) -> None:
    with pytest.raises(ToolInputError):
        box.run("run_sql", {"sql": sql})


def test_run_sql_returns_rows(box: ToolBox) -> None:
    out = json.loads(box.run("run_sql", {"sql": "SELECT game_id FROM games ORDER BY 1"}))
    rows = [{"game_id": "g1"}, {"game_id": "g2"}, {"game_id": "g3"}]
    assert out == {"rows": rows, "truncated": False}


def test_recommendations_round_trip(box: ToolBox) -> None:
    saved = json.loads(
        box.run(
            "save_recommendation",
            {
                "focus_area": "tactics",
                "title": "Blunder check",
                "details": "Before every move...",
                "evidence": "hung_piece 1.17x opponents",
            },
        )
    )
    history = json.loads(box.run("get_coaching_history", {}))
    assert history["recommendations"][0]["rec_id"] == saved["saved"]
    assert history["recommendations"][0]["status"] == "open"
    json.loads(box.run("update_recommendation", {"rec_id": saved["saved"], "status": "done"}))
    assert box.memory.recommendations("done")[0]["title"] == "Blunder check"
    with pytest.raises(ToolInputError):
        box.run(
            "save_recommendation",
            {"focus_area": "luck", "title": "t", "details": "d", "evidence": "e"},
        )
    with pytest.raises(ToolInputError):
        box.run("update_recommendation", {"rec_id": "nope", "status": "done"})


def test_board_facts_find_loose_pieces() -> None:
    # White knight on c3 attacked by the f6 queen and not defended; the black bishop on
    # b4 is attacked by the a3 pawn (cheaper) and also hits c3.
    board = chess.Board("4k3/8/5q2/8/1b6/P1N5/8/4K3 w - - 0 1")
    facts = board_facts(board)
    assert facts["loose_pieces"]["white"] == ["Nc3"]
    assert facts["loose_pieces"]["black"] == ["bb4"]
    assert facts["material"] == {"white": 4, "black": 12}


def test_analyze_position_rejects_bad_fen(box: ToolBox) -> None:
    with pytest.raises(ToolInputError):
        box.run("analyze_position", {"fen": "not a position"})


# --- CLI -------------------------------------------------------------------------------


def test_cli_without_credentials(analysed: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(analysed.paths.data_dir))  # no `ant` profile on disk
    assert analysed.source is not None
    result = CliRunner().invoke(app, ["--config", str(analysed.source), "coach", "ask", "hi"])
    assert result.exit_code == 2
    assert "ANTHROPIC_API_KEY" in result.output


def test_cli_history_and_recs(analysed: Config) -> None:
    assert analysed.source is not None
    runner = CliRunner()
    base = ["--config", str(analysed.source), "coach"]
    assert "No coaching sessions" in runner.invoke(app, [*base, "history"]).output
    memory = CoachMemory(analysed.paths.coach_db_path)
    rec = memory.add_recommendation(
        focus_area="tactics", title="Check", details="d", evidence="e", session_id=None
    )
    out = runner.invoke(app, [*base, "recs"]).output
    assert rec in out and "Check" in out
    assert runner.invoke(app, [*base, "recs", "--done", rec]).exit_code == 0
    assert "No open recommendations" in runner.invoke(app, [*base, "recs"]).output


@pytest.mark.skipif(
    not Path("/usr/games/stockfish").exists() and not __import__("shutil").which("stockfish"),
    reason="Stockfish not installed",
)
def test_analyze_position_with_stockfish(box: ToolBox) -> None:
    out = json.loads(box.run("analyze_position", {"fen": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - -"}))
    assert out["side_to_move"] == "white"
    assert out["lines"][0]["line"].startswith("Ra8#")
    assert out["lines"][0]["eval"] == "mate in 1 for side to move"
    assert out["board"]["material"] == {"white": 8, "black": 3}
