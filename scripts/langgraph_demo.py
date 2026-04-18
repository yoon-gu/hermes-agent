"""LangGraph demo: minimal reproduction of Hermes-Agent orchestration.

Covers: memory injection, sub-agent delegation (Send API), human-in-the-loop
approval (interrupt), session persistence (SqliteSaver), and streaming events.

Supports three LLM backends selected via LLM_BACKEND env var:
    - "claude"  : Anthropic Claude (default)
    - "gpt-oss" : gpt-oss-120b via OpenAI-compatible endpoint
    - "qwen3"   : Qwen3-32B via OpenAI-compatible endpoint

Run:
    pip install langgraph langchain-anthropic langchain-openai \\
        langgraph-checkpoint-sqlite

    # Claude (default)
    ANTHROPIC_API_KEY=... python scripts/langgraph_demo.py

    # gpt-oss-120b (self-hosted vLLM / OpenRouter / Together 등)
    LLM_BACKEND=gpt-oss \\
    GPT_OSS_BASE_URL=http://localhost:8000/v1 \\
    GPT_OSS_API_KEY=sk-... \\
        python scripts/langgraph_demo.py

    # Qwen3-32B
    LLM_BACKEND=qwen3 \\
    QWEN3_BASE_URL=http://localhost:8001/v1 \\
    QWEN3_API_KEY=sk-... \\
        python scripts/langgraph_demo.py
"""

from __future__ import annotations

import asyncio
import os
from typing import Annotated, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, Send, interrupt


# ---------- 1) Tools (Hermes tools.registry 대응) ----------
@tool
def read_file(path: str) -> str:
    """Read a text file and return its contents."""
    with open(path) as f:
        return f.read()


@tool
def list_dir(path: str) -> list[str]:
    """List entries in a directory."""
    return sorted(os.listdir(path))


@tool
def delete_file(path: str) -> str:
    """Delete a file (sensitive — requires approval)."""
    os.remove(path)
    return f"deleted {path}"


@tool
def delegate(task: str) -> str:
    """Delegate a subtask to a child agent. Returns child's result."""
    return f"__DELEGATE__:{task}"


TOOLS = [read_file, list_dir, delete_file, delegate]
SENSITIVE = {"delete_file"}


# ---------- 2) State ----------
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    memory_block: str


# ---------- 3) Memory 노드 (MemoryManager 대응) ----------
def fetch_memory() -> str:
    return (
        "User prefers concise Korean responses. "
        "Project root is /home/user/hermes-agent."
    )


def memory_node(state: AgentState) -> dict:
    return {"memory_block": fetch_memory()}


# ---------- 4) LLM 백엔드 선택 (Claude / gpt-oss-120b / qwen3-32b) ----------
def build_llm(backend: str) -> BaseChatModel:
    """Return a LangChain chat model for the given backend.

    OpenAI-compatible endpoints (vLLM, Ollama, OpenRouter, Together, Groq,
    Fireworks 등)은 모두 ChatOpenAI의 base_url을 바꾸는 것만으로 사용 가능.
    """
    if backend == "claude":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=os.environ.get("CLAUDE_MODEL", "claude-opus-4-7"),
        )

    if backend == "gpt-oss":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.environ.get("GPT_OSS_MODEL", "openai/gpt-oss-120b"),
            base_url=os.environ.get(
                "GPT_OSS_BASE_URL", "http://localhost:8000/v1"
            ),
            api_key=os.environ.get("GPT_OSS_API_KEY", "EMPTY"),
            temperature=0.2,
        )

    if backend == "qwen3":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.environ.get("QWEN3_MODEL", "Qwen/Qwen3-32B"),
            base_url=os.environ.get(
                "QWEN3_BASE_URL", "http://localhost:8001/v1"
            ),
            api_key=os.environ.get("QWEN3_API_KEY", "EMPTY"),
            temperature=0.2,
        )

    raise ValueError(
        f"Unknown LLM_BACKEND={backend!r}. "
        "Expected one of: claude, gpt-oss, qwen3."
    )


BACKEND = os.environ.get("LLM_BACKEND", "claude")
llm = build_llm(BACKEND).bind_tools(TOOLS)


def agent_node(state: AgentState) -> dict:
    system = SystemMessage(content=f"[memory]\n{state['memory_block']}")
    response = llm.invoke([system, *state["messages"]])
    return {"messages": [response]}


# ---------- 5) Routing (tool_use 분기) ----------
def route_after_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    tool_calls = getattr(last, "tool_calls", None) or []
    if not tool_calls:
        return END
    names = {tc["name"] for tc in tool_calls}
    if "delegate" in names:
        return "delegate"
    if names & SENSITIVE:
        return "approval"
    return "tools"


# ---------- 6) Approval 노드 (human-in-the-loop) ----------
def approval_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    denied: list[ToolMessage] = []
    for tc in last.tool_calls:
        if tc["name"] in SENSITIVE:
            decision = interrupt(
                {"action": tc["name"], "args": tc["args"], "id": tc["id"]}
            )
            if not decision:
                denied.append(
                    ToolMessage(
                        content=f"denied by user: {tc['name']}",
                        tool_call_id=tc["id"],
                    )
                )
    return {"messages": denied} if denied else {}


# ---------- 7) Subagent (Send API) ----------
def delegate_dispatch(state: AgentState) -> list[Send]:
    last = state["messages"][-1]
    return [
        Send(
            "subagent",
            {"task": tc["args"]["task"], "tool_call_id": tc["id"]},
        )
        for tc in last.tool_calls
        if tc["name"] == "delegate"
    ]


def subagent_node(payload: dict) -> dict:
    result = f"[child] processed task: {payload['task']}"
    return {
        "messages": [
            ToolMessage(content=result, tool_call_id=payload["tool_call_id"])
        ]
    }


# ---------- 8) Graph ----------
def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    graph.add_node("memory", memory_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_node("approval", approval_node)
    graph.add_node("subagent", subagent_node)

    graph.add_edge(START, "memory")
    graph.add_edge("memory", "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "approval": "approval",
            "delegate": "agent",
            END: END,
        },
    )
    graph.add_conditional_edges("agent", delegate_dispatch, ["subagent"])
    graph.add_edge("approval", "tools")
    graph.add_edge("tools", "agent")
    graph.add_edge("subagent", "agent")
    return graph


# ---------- 9) 실행 (스트리밍 + Checkpointer) ----------
async def run(user_input: str, thread_id: str = "demo-1") -> None:
    with SqliteSaver.from_conn_string("sessions.db") as saver:
        app = build_graph().compile(checkpointer=saver)
        config = {"configurable": {"thread_id": thread_id}}

        async for ev in app.astream_events(
            {"messages": [("user", user_input)]},
            config,
            version="v2",
        ):
            kind = ev["event"]
            if kind == "on_chat_model_stream":
                chunk = ev["data"]["chunk"]
                if chunk.content:
                    print(chunk.content, end="", flush=True)
            elif kind == "on_tool_start":
                print(f"\n[tool:{ev['name']}] {ev['data'].get('input')}")
            elif kind == "on_tool_end":
                print(f"\n[tool:{ev['name']} done]")


def resume(decision: bool, thread_id: str = "demo-1") -> None:
    """Resume after an interrupt() pause."""
    with SqliteSaver.from_conn_string("sessions.db") as saver:
        app = build_graph().compile(checkpointer=saver)
        config = {"configurable": {"thread_id": thread_id}}
        for ev in app.stream(Command(resume=decision), config, stream_mode="values"):
            ev["messages"][-1].pretty_print()


if __name__ == "__main__":
    asyncio.run(run("README.md을 읽고 한 줄로 요약해줘"))
