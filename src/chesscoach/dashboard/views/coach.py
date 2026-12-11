"""Coach page: chat with the Claude coach about your games."""

from __future__ import annotations

from typing import Any

import streamlit as st

from chesscoach.config import ConfigError
from chesscoach.dashboard.common import get_config
from chesscoach.stats.filters import GameFilter

SUGGESTIONS = (
    "What are my three biggest weaknesses?",
    "Why do I score worse in blitz than in rapid?",
    "Compare my last 20 games with the 20 before.",
    "Which openings should I focus on?",
)


def render(f: GameFilter) -> None:
    del f  # the coach chooses its own filters through its tools
    st.title("Coach")
    st.caption(
        "Claude answers from your own games through read-only database and engine tools; "
        "every lookup is shown. Sessions and recommendations are saved in data/coach.duckdb. "
        "The sidebar filters do not apply here; say what you want in your question."
    )
    from chesscoach.coach.agent import PRESETS, Callbacks, Coach, CoachError

    cfg = get_config()
    try:
        coach = st.session_state.get("coach") or Coach(cfg)
    except (CoachError, ConfigError) as exc:
        st.warning(str(exc))
        return
    st.session_state["coach"] = coach
    st.session_state.setdefault("coach_history", None)
    st.session_state.setdefault("coach_log", [])  # (role, text, lookups)

    cols = st.columns(4)
    preset: tuple[str, str] | None = None
    if cols[0].button("Review my latest game", width="stretch"):
        preset = ("review", PRESETS["review"].format(game_id="latest"))
    if cols[1].button("My weaknesses", width="stretch"):
        preset = ("weaknesses", PRESETS["weaknesses"])
    if cols[2].button("4-week training plan", width="stretch"):
        preset = ("plan", PRESETS["plan"].format(weeks=4, goal=""))
    if cols[3].button("New conversation", width="stretch", type="tertiary"):
        st.session_state["coach_history"] = None
        st.session_state["coach_log"] = []
        st.rerun()

    log: list[tuple[str, str, list[str]]] = st.session_state["coach_log"]
    if not log:
        st.markdown("**Try asking:** " + " · ".join(f"*{q}*" for q in SUGGESTIONS))
    for role, text, past_lookups in log:
        with st.chat_message(role):
            if past_lookups:
                with st.expander(f"{len(past_lookups)} lookups"):
                    st.code("\n".join(past_lookups), language=None)
            st.markdown(text)

    typed = st.chat_input("Ask your coach")
    if typed:
        preset = ("chat", typed)
    if preset is None:
        return

    kind, question = preset
    shown = question if kind == "chat" else f"*{kind.title()}*"
    log.append(("user", shown, []))
    with st.chat_message("user"):
        st.markdown(shown)
    with st.chat_message("assistant"):
        status = st.status("Looking at your games…", expanded=False)
        placeholder = st.empty()
        lookups: list[str] = []
        streamed: list[str] = []

        def on_text(text: str) -> None:
            streamed.append(text)
            placeholder.markdown("".join(streamed))

        def on_tool(name: str, args: dict[str, Any]) -> None:
            lookups.append(f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
            status.update(label=f"Lookup {len(lookups)}: {name}")
            status.write(lookups[-1])

        def on_tool_error(name: str, error: str) -> None:
            status.write(f"⚠ {name}: {error}")

        try:
            answer = coach.ask(
                question,
                kind=kind,
                history=st.session_state["coach_history"],
                callbacks=Callbacks(on_text=on_text, on_tool=on_tool, on_tool_error=on_tool_error),
            )
        except CoachError as exc:
            status.update(label="Failed", state="error")
            st.error(str(exc))
            log.pop()
            return
        status.update(label=f"Done · {len(lookups)} lookups", state="complete")
        placeholder.markdown(answer.text)
        cost = answer.usage.cost(cfg.coach.model)
        if cost is not None:
            st.caption(f"≈ ${cost:.2f} · session {answer.session_id}")
    st.session_state["coach_history"] = answer.messages
    log.append(("assistant", answer.text, lookups))
