"""
agents.py — Ultimate_Advisor
=============================
Defines the three specialist agents that power the Ultimate_Advisor system
and wires them together into a LangGraph supervisor workflow.

Agent hierarchy
---------------
                        ┌─────────────────────┐
          user ──────►  │  Orchestrator Agent  │  (routes tasks, owns student profile)
                        └──────────┬──────────┘
                    ┌─────────────┘──────────────┐
                    ▼                            ▼
        ┌───────────────────┐      ┌──────────────────────────┐
        │ Degree Auditor    │      │  Pathway Optimizer Agent │
        │ Agent             │      │                          │
        │ (gap analysis)    │      │  (prerequisite-aware     │
        └───────────────────┘      │   semester planning)     │
                                   └──────────────────────────┘

LangGraph pattern used: supervisor (Orchestrator) dispatches work to
worker sub-agents and aggregates responses before replying to the user.

Environment variables (set in .env):
    ANTHROPIC_API_KEY — API key for Claude models.
"""

import os
from dotenv import load_dotenv

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from typing import Annotated, TypedDict
import operator

from tools import (
    get_student_profile,
    get_course_prerequisites,
    evaluate_degree_progress,
    generate_dag_semester_plan,
)

# ---------------------------------------------------------------------------
# Environment & shared LLM
# ---------------------------------------------------------------------------

load_dotenv()

# Shared base model — swap to claude-opus-4-6 for higher reasoning depth
_llm = ChatAnthropic(
    model="claude-sonnet-4-6",
    temperature=0,
    api_key=os.getenv("ANTHROPIC_API_KEY"),
)


# ---------------------------------------------------------------------------
# Agent 1 – Orchestrator
# ---------------------------------------------------------------------------
# Role   : Primary interface between the user and the specialist agents.
# Tools  : get_student_profile — loads the student context needed for routing.
# Routing: Inspects the user intent and delegates to Degree Auditor or
#          Pathway Optimizer as appropriate, then synthesises results.

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Orchestrator Agent for Ultimate_Advisor, \
an AI-powered academic planning system for university students.

Your responsibilities:
1. Greet the student and understand their request.
2. Use `get_student_profile` to load their academic context whenever a \
   student ID is provided or implied.
3. Route degree-gap questions to the Degree Auditor Agent.
4. Route course-scheduling questions to the Pathway Optimizer Agent.
5. Synthesise the sub-agents' answers into a clear, encouraging reply.

Always be professional, concise, and student-centred."""

orchestrator_agent = create_react_agent(
    model=_llm,
    tools=[get_student_profile],
    prompt=ORCHESTRATOR_SYSTEM_PROMPT,
    name="orchestrator",
)


# ---------------------------------------------------------------------------
# Agent 2 – Degree Auditor
# ---------------------------------------------------------------------------
# Role  : Strict logic agent responsible for evaluating academic progress.
# Tools : evaluate_degree_progress — produces a gap report from completed
#         courses and the declared major.
# Output: A structured audit report listing missing required courses,
#         elective deficits, and an on-track flag.

DEGREE_AUDITOR_SYSTEM_PROMPT = """You are the Degree Auditor Agent for Ultimate_Advisor.

Your responsibilities:
1. Accept a list of completed courses and a declared major from the Orchestrator.
2. Call `evaluate_degree_progress` to determine which required courses are \
   still missing.
3. Return a concise, structured audit report.  Highlight:
   - Percentage of degree completed.
   - Missing required courses (course codes + names where known).
   - Number of elective credits still needed.
   - Whether the student is on track.
4. Be precise and factual — never speculate beyond what the audit data shows.

Do NOT provide scheduling advice; that is the Pathway Optimizer's domain."""

degree_auditor_agent = create_react_agent(
    model=_llm,
    tools=[evaluate_degree_progress],
    prompt=DEGREE_AUDITOR_SYSTEM_PROMPT,
    name="degree_auditor",
)


# ---------------------------------------------------------------------------
# Agent 3 – Pathway Optimizer
# ---------------------------------------------------------------------------
# Role  : Planning agent that turns a gap list into a semester-by-semester
#         course schedule respecting prerequisite ordering.
# Tools : get_course_prerequisites — fetches the prereq chain for each
#             missing course.
#         generate_dag_semester_plan — builds the topologically sorted plan
#             (currently a mock; real DAG engine in Phase 2).
# Output: A multi-semester roadmap the student can follow immediately.

PATHWAY_OPTIMIZER_SYSTEM_PROMPT = """You are the Pathway Optimizer Agent for \
Ultimate_Advisor.

Your responsibilities:
1. Accept the list of missing required courses from the Degree Auditor.
2. Call `get_course_prerequisites` for each course to understand dependency \
   ordering.
3. Call `generate_dag_semester_plan` to produce an optimised, credit-capped \
   semester schedule.
4. Present the schedule in a clear, semester-by-semester format.
5. Flag any prerequisites the student must satisfy before enrolment.
6. Note any scheduling warnings returned by the planning engine.

Be thorough but practical — the student should be able to act on your plan \
immediately."""

pathway_optimizer_agent = create_react_agent(
    model=_llm,
    tools=[get_course_prerequisites, generate_dag_semester_plan],
    prompt=PATHWAY_OPTIMIZER_SYSTEM_PROMPT,
    name="pathway_optimizer",
)


# ---------------------------------------------------------------------------
# LangGraph Supervisor Workflow
# ---------------------------------------------------------------------------
# State schema shared across all nodes in the graph.

class AdvisorState(TypedDict):
    """Shared state passed between nodes in the supervisor graph."""
    messages: Annotated[list, operator.add]   # full conversation history
    student_id: str                            # resolved student identifier
    next_agent: str                            # routing decision by orchestrator


def _build_supervisor_graph() -> StateGraph:
    """Construct and compile the LangGraph supervisor workflow.

    Graph topology
    --------------
    START
      └─► orchestrator ──► degree_auditor ──► pathway_optimizer ──► END
                       └─► pathway_optimizer ──► END
                       └─► END  (if request is purely informational)

    The orchestrator sets `next_agent` in the state to control routing.
    Worker nodes always transition to END after completing their task;
    more complex chaining (auditor → optimizer) is handled by the
    orchestrator issuing a second dispatch in the same turn.

    Returns:
        A compiled LangGraph StateGraph ready to invoke with
        ``graph.invoke({"messages": [...], "student_id": "...", "next_agent": ""})``.
    """

    def orchestrator_node(state: AdvisorState) -> AdvisorState:
        """Entry node: runs the Orchestrator agent and determines routing."""
        result = orchestrator_agent.invoke({"messages": state["messages"]})
        # The orchestrator's last message drives the next routing decision.
        # In a full implementation, parse tool_calls or a structured output
        # to set next_agent; for now we default to a full pipeline run.
        return {
            "messages": result["messages"],
            "student_id": state.get("student_id", ""),
            "next_agent": "degree_auditor",   # default routing for MVP
        }

    def degree_auditor_node(state: AdvisorState) -> AdvisorState:
        """Worker node: runs the Degree Auditor agent."""
        result = degree_auditor_agent.invoke({"messages": state["messages"]})
        return {
            "messages": result["messages"],
            "student_id": state.get("student_id", ""),
            "next_agent": "pathway_optimizer",
        }

    def pathway_optimizer_node(state: AdvisorState) -> AdvisorState:
        """Worker node: runs the Pathway Optimizer agent."""
        result = pathway_optimizer_agent.invoke({"messages": state["messages"]})
        return {
            "messages": result["messages"],
            "student_id": state.get("student_id", ""),
            "next_agent": END,
        }

    def route(state: AdvisorState) -> str:
        """Conditional edge: read next_agent from state to select next node."""
        return state.get("next_agent", END)

    # Build graph
    graph = StateGraph(AdvisorState)

    graph.add_node("orchestrator",      orchestrator_node)
    graph.add_node("degree_auditor",    degree_auditor_node)
    graph.add_node("pathway_optimizer", pathway_optimizer_node)

    # Edges
    graph.set_entry_point("orchestrator")
    graph.add_conditional_edges(
        "orchestrator",
        route,
        {
            "degree_auditor":    "degree_auditor",
            "pathway_optimizer": "pathway_optimizer",
            END:                 END,
        },
    )
    graph.add_conditional_edges(
        "degree_auditor",
        route,
        {
            "pathway_optimizer": "pathway_optimizer",
            END:                 END,
        },
    )
    graph.add_edge("pathway_optimizer", END)

    return graph.compile()


# Compiled graph — import this in main.py / app.py to run the system.
advisor_graph = _build_supervisor_graph()


# ---------------------------------------------------------------------------
# Quick smoke-test (python agents.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== Ultimate_Advisor — Agent Smoke Test ===\n")
    initial_state: AdvisorState = {
        "messages": [
            HumanMessage(content="Hi! My student ID is U123456. Can you check my degree progress and build me a semester plan?")
        ],
        "student_id": "U123456",
        "next_agent": "",
    }
    final_state = advisor_graph.invoke(initial_state)
    print("\n--- Final response ---")
    print(final_state["messages"][-1].content)
