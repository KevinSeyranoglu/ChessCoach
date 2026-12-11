"""The coach: Claude with tools over the player's own data.

A manual tool-use loop (rather than the SDK's beta tool runner) because every
round needs host-side work the loop owns: logging each tool call for the user,
turning bad tool input into an error result, stopping on refusals or truncated
tool calls, saving the finished session to coaching memory.

Request settings, per the Claude API guidance:
* model ``[coach].model`` (default claude-opus-5-5), adaptive thinking, explicit
  ``effort`` (Opus 5.5 defaults to medium);
* streamed, so long answers never hit HTTP timeouts, with eager input streaming on
  the tools (their inputs are validated by ``ToolBox`` before anything runs);
* top-level prompt caching: the system prompt and tool list are identical on every
  request, so after the first round they are read from cache;
* server-side refusal fallback (``fallbacks: "default"``) unless disabled.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import anthropic
import httpx2

from chesscoach.coach.memory import CoachMemory, SessionRecord
from chesscoach.coach.tools import ToolBox, ToolInputError, api_tools
from chesscoach.config import Config
from chesscoach.engine.runner import EngineError
from chesscoach.knowledge.index import KnowledgeBase, KnowledgeError, find_quotes, kb_path

log = logging.getLogger(__name__)

MAX_TOKENS = 64_000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# $ per million tokens for the default model: input, output, cache write, cache read.
PRICES = {"claude-opus-5-5": (4.0, 20.0, 5.0, 0.20)}

SYSTEM_PROMPT = """\
You are ChessCoach, a professional chess coach with one student: the Chess.com player \
"{username}". You have their complete game history, analysed move by move with \
Stockfish, through your tools. What makes you useful is that you know how this \
player actually plays, so ground what you say in their games rather than in generic advice.

Evidence
- Back every statement about the player with tool results, and give the numbers and \
sample sizes behind it. When a sample is small or a difference is within noise, say so.
- Compare with the opponents in the same games, which every profile tool reports: they \
were paired at the player's rating, so they are the fairest baseline for "is this a \
weakness or just normal at this level".
- Rank weaknesses by impact (win% lost per game, games decided), not only by frequency.

Chess accuracy
- Never make up a variation or describe a position from memory. Quote engine lines from \
tool results, or call analyze_position on the FEN before you explain an alternative, a \
threat or a plan. If the engine line does not show why a move is better, say what the \
line shows and no more.
- The mistake tags are board facts: hung_piece, losing_exchange, allowed_fork, \
allowed_mate, missed_mate, missed_material and missed_tactic are tactical; quiet_mistake \
means no checks or captures were involved (positional or planning errors); tactical_other \
is a tactical error the tags do not name. Use them to tell tactical oversights apart from \
strategic misunderstandings.

Coaching
- Explain in plain language a club player can act on: what happened, why it mattered, \
what to do instead, and the habit that would have prevented it.
- For exercises, use get_training_positions or positions from a game: give the FEN and \
whose move it is, and put the solution in a separate, clearly marked section after the \
exercises.
- Before a training plan, read get_coaching_history and follow up on earlier \
recommendations. Save each new concrete recommendation with save_recommendation, \
including the evidence it rests on.

Sources
- To support a principle with a source, call search_knowledge and use what it returns: \
Capablanca's "Chess Fundamentals" (1921), Staunton's "Blue Book of Chess" (1910) and \
Wikipedia chess articles. Quote only text that appears verbatim in a returned passage, \
check it with verify_quote, and cite it with the passage's cite_as. Never attribute a \
statement to a book, author or website unless a returned passage contains it; general \
chess principles in your own words need no source.
- The old books use descriptive notation (P-K4, Kt = knight); translate to algebraic \
only when you are sure, and say that you did.
- For opening lines use get_opening_reference (Lichess names and moves) together with \
the player's own results from get_openings.

Write in Markdown, concise and well structured; headings only for longer reports."""

PRESETS: dict[str, str] = {
    "report": (
        "Read my report for {period} with get_report. Explain in plain words what went well, "
        "what got worse and what is just noise, look at one or two of the games behind the "
        "most important change, and set 1-3 priorities for the coming week. Follow up on "
        "open recommendations and save any new ones."
    ),
    "review": (
        "Review my game {game_id}. Find the turning points and explain my mistakes and "
        "missed opportunities: what I played, what I should have played and why, and "
        "whether each was a tactical oversight or a strategic misunderstanding. Note how I "
        "used the clock. Finish with 2-3 exercises from positions in this game."
    ),
    "weaknesses": (
        "Analyse my whole history and identify my weaknesses: recurring tactical "
        "oversights, positional misunderstandings, opening problems, endgame weaknesses, "
        "poor decisions and time management. Rank them by frequency and estimated impact, "
        "compared with my opponents, and give concrete examples from my games."
    ),
    "plan": (
        "Create a personalised training plan for the next {weeks} weeks based on my actual "
        "weaknesses{goal}. Check what you recommended before and how I have done since. "
        "Include tactical exercises from my own mistakes, opening work on my repertoire, "
        "and endgame and time-management practice, with a weekly schedule. Save the key "
        "recommendations."
    ),
}


class CoachError(RuntimeError):
    """The coach cannot answer (no API key, network or API failure, ...)."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def add(self, usage: Any) -> None:
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        self.cache_read_tokens += int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        self.cache_write_tokens += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)

    def cost(self, model: str) -> float | None:
        prices = PRICES.get(model)
        if prices is None:
            return None
        inp, out, write, read = prices
        return (
            self.input_tokens * inp
            + self.output_tokens * out
            + self.cache_write_tokens * write
            + self.cache_read_tokens * read
        ) / 1_000_000


@dataclass
class CoachAnswer:
    text: str
    messages: list[dict[str, Any]]  # full history, to continue the conversation
    tool_calls: int
    usage: Usage
    stop_reason: str | None
    session_id: str


@dataclass
class Callbacks:
    on_text: Callable[[str], None] = lambda text: None
    on_tool: Callable[[str, dict[str, Any]], None] = lambda name, args: None
    on_tool_error: Callable[[str, str], None] = lambda name, error: None


@dataclass
class Coach:
    cfg: Config
    client: Any = None  # anthropic.Anthropic, or a test double
    memory: CoachMemory = field(init=False)

    def __post_init__(self) -> None:
        self.memory = CoachMemory(self.cfg.paths.coach_db_path)
        if self.client is None:
            self.client = make_client(self.cfg)
        self.system = SYSTEM_PROMPT.format(username=self.cfg.chesscom.require_username())
        self.tools = api_tools()

    def ask(
        self,
        question: str,
        *,
        kind: str = "ask",
        history: list[dict[str, Any]] | None = None,
        callbacks: Callbacks | None = None,
    ) -> CoachAnswer:
        cb = callbacks or Callbacks()
        session_id = uuid.uuid4().hex[:12]
        box = ToolBox(self.cfg, self.memory, session_id)
        # The date changes daily, so it goes in the message, not the cached system prompt.
        content = f"(Today is {date.today().isoformat()}.)\n\n{question}"
        messages: list[dict[str, Any]] = [*(history or []), {"role": "user", "content": content}]
        usage = Usage()
        texts: list[str] = []
        tool_calls = 0
        stop: str | None = None

        for round_no in range(self.cfg.coach.max_tool_rounds + 1):
            last_round = round_no == self.cfg.coach.max_tool_rounds
            if last_round:
                messages.append(
                    {
                        "role": "user",
                        "content": "Tool budget reached. Answer now with the evidence you have.",
                    }
                )
            message = self._request(messages, cb, no_tools=last_round)
            usage.add(message.usage)
            stop = message.stop_reason
            messages.append({"role": "assistant", "content": message.content})
            texts.extend(b.text for b in message.content if b.type == "text" and b.text)

            if stop == "refusal":
                texts.append("\n\n*(The request was declined, so this answer is incomplete.)*")
                break
            uses = [b for b in message.content if b.type == "tool_use"]
            if not uses or last_round:
                break
            if stop == "max_tokens":
                raise CoachError("The answer was cut off mid tool call (max_tokens).")
            results = []
            for use in uses:
                tool_calls += 1
                cb.on_tool(use.name, use.input if isinstance(use.input, dict) else {})
                results.append(self._run_tool(box, use, cb))
            messages.append({"role": "user", "content": results})

        answer = "".join(texts).strip()
        unverified = unverified_quotes(self.cfg, answer)
        if unverified:
            note = (
                "\n\n---\n*Could not verify these quotations against the knowledge base; "
                "treat them as paraphrase, not quotes:* " + "; ".join(f"“{q}”" for q in unverified)
            )
            answer += note
            cb.on_text(note)
        self.memory.save_session(
            SessionRecord(
                session_id=session_id,
                kind=kind,
                question=question,
                answer=answer,
                model=self.cfg.coach.model,
                tool_calls=tool_calls,
                input_tokens=usage.input_tokens
                + usage.cache_read_tokens
                + usage.cache_write_tokens,
                output_tokens=usage.output_tokens,
            )
        )
        return CoachAnswer(answer, messages, tool_calls, usage, stop, session_id)

    def preset(self, name: str, **fields: str) -> str:
        return PRESETS[name].format(**fields)

    # --- internals ----------------------------------------------------------------

    def _request(self, messages: list[dict[str, Any]], cb: Callbacks, *, no_tools: bool) -> Any:
        params: dict[str, Any] = {
            "model": self.cfg.coach.model,
            "max_tokens": MAX_TOKENS,
            "system": self.system,
            "tools": self.tools,
            "messages": messages,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.cfg.coach.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if no_tools:
            params["tool_choice"] = {"type": "none"}
        if self.cfg.coach.fallback:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        for attempt in range(2):
            try:
                with self.client.beta.messages.stream(**params) as stream:
                    for event in stream:
                        if event.type == "content_block_delta" and event.delta.type == "text_delta":
                            cb.on_text(event.delta.text)
                    return stream.get_final_message()
            except ValueError as exc:
                # Eager input streaming: a tool input the SDK could not parse at all.
                if attempt:
                    raise CoachError(f"Claude sent an unreadable tool call: {exc}") from exc
                log.warning("Unparseable tool input from the stream; retrying the request")
            except anthropic.AuthenticationError as exc:
                raise CoachError(
                    "The Anthropic API rejected the credentials. Set a valid "
                    "ANTHROPIC_API_KEY in the environment or in .env."
                ) from exc
            except anthropic.PermissionDeniedError as exc:
                raise CoachError(f"Permission denied by the Anthropic API: {exc.message}") from exc
            except anthropic.RateLimitError as exc:
                raise CoachError("Rate limited by the Anthropic API; try again shortly.") from exc
            except anthropic.BadRequestError as exc:
                raise CoachError(f"The Anthropic API rejected the request: {exc.message}") from exc
            except anthropic.APIStatusError as exc:
                raise CoachError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
            except anthropic.APIConnectionError as exc:
                raise CoachError(f"Could not reach the Anthropic API: {exc}") from exc
        raise AssertionError("unreachable")

    def _run_tool(self, box: ToolBox, use: Any, cb: Callbacks) -> dict[str, Any]:
        try:
            content = box.run(use.name, use.input)
            return {"type": "tool_result", "tool_use_id": use.id, "content": content}
        except (ToolInputError, EngineError) as exc:
            cb.on_tool_error(use.name, str(exc))
            return {
                "type": "tool_result",
                "tool_use_id": use.id,
                "content": f"Error: {exc}",
                "is_error": True,
            }


def make_client(cfg: Config) -> anthropic.Anthropic:
    """Anthropic client; credentials come from the environment / .env / `ant` profile."""
    kwargs: dict[str, Any] = {}
    if cfg.chesscom.ipv4_only:
        # This machine's IPv6 route is broken (see [chesscom].ipv4_only): bind to IPv4.
        kwargs["http_client"] = anthropic.DefaultHttpxClient(
            transport=httpx2.HTTPTransport(local_address="0.0.0.0")
        )
    client = anthropic.Anthropic(**kwargs)
    # The SDK resolves credentials lazily and fails on the first request with a
    # TypeError; check up front so the user gets an actionable message instead.
    if not (client.api_key or client.auth_token or client.credentials):
        raise CoachError(
            "No Anthropic credentials found. Put ANTHROPIC_API_KEY=... in .env "
            "(see .env.example), export it, or run `ant auth login`."
        )
    return client


def unverified_quotes(cfg: Config, answer: str) -> list[str]:
    """Quotations (6+ words) in an answer that the knowledge base does not contain.

    The coach is told to quote only verified passages; this check makes that a
    guarantee the reader can see rather than a promise. Without a knowledge base,
    every quotation is unverified.
    """
    quotes = find_quotes(answer)
    if not quotes:
        return []
    try:
        kb = KnowledgeBase(kb_path(cfg))
    except KnowledgeError:
        return quotes
    return [q for q in quotes if not kb.verify_quote(q)]
