"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           core/types.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Shared types for the core pipeline.
"""


from __future__ import annotations
from typing import Callable, Dict, Iterable, NotRequired, Optional, Protocol, TypedDict


class ChatHistoryPair(TypedDict):
    """One completed user-assistant exchange."""
    question: str
    answer: str


ChatHistory = list[ChatHistoryPair]


class LLMClient(Protocol):
    """Protocol for pluggable LLM clients."""

    def generate(self, prompt: str, chat_history: Optional[ChatHistory] = None) -> str:
        """Generate a text response for the provided prompt."""

    def generate_stream(
        self,
        prompt: str,
        chat_history: Optional[ChatHistory] = None,
    ) -> Iterable[str]:
        """Stream response chunks for the provided prompt."""


class SQLExecutionOutcome(TypedDict):
    """Structured output for General agent with one-time repair."""
    sql_query: str
    executed_sql_trace: str
    raw_results: str
    error: str
    no_results: bool
    reprompt_used: bool
    surname_fix_used: bool
    initial_rows: NotRequired[list[tuple]]
    initial_columns: NotRequired[list[str]]


class AgentRouteDecision(TypedDict):
    """Routing decision for selecting context retrieval agent."""
    agent: str
    confidence_score: float
    reasoning: str
    args: Dict[str, str]


class RoutedPipelineOutcome(TypedDict):
    """End-to-end pipeline output with routing metadata."""
    agent_used: str
    route_confidence_score: float
    route_reasoning: str
    fallback_used: bool
    sql_query: str
    executed_sql_trace: str
    raw_results: str
    error: str
    no_results: bool
    reprompt_used: bool
    surname_fix_used: bool

ProgressCallback = Optional[Callable[[str], None]]
