"""
Database Processing of Historical Parish Registers of Frelichov and Preparation of Dataset for LLM

File:           core/public_api.py
Author:         Jakub Lůčný (Brno University of Technology, FIT)
Date:           3.5.2026
Description:    Public entry points used by UI and evaluation scripts.
"""


from __future__ import annotations

from config.specialized_templates_and_helpers import SPECIALIZED_SQL_TEMPLATES
from . import pipeline
from .types import (
    AgentRouteDecision,
    ChatHistory,
    LLMClient,
    ProgressCallback,
    RoutedPipelineOutcome,
    SQLExecutionOutcome,
)


def route_question_to_agent(
    question: str,
    client: LLMClient,
    chat_history: ChatHistory | None = None,
) -> AgentRouteDecision:
    """Route a question and return the router decision. Public entry used by evaluation scripts."""
    return pipeline._route_question_to_agent(
        question=question,
        client=client,
        chat_history=chat_history,
    )


def run_specialized_sql_agent(
    agent_name: str,
    question: str,
    schema: str,
    db_path: str,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> SQLExecutionOutcome:
    """Run one specialized agent directly, without routing. Public entry used by evaluation scripts."""
    normalized_agent = agent_name.strip().lower()
    if normalized_agent not in SPECIALIZED_SQL_TEMPLATES:
        raise ValueError(f"Unsupported specialized agent: {agent_name}")
    return pipeline._run_specialized_sql_agent(
        agent_name=normalized_agent,
        question=question,
        schema=schema,
        db_path=db_path,
        sql_client=sql_client,
        progress_callback=progress_callback,
        chat_history=chat_history,
    )


def run_routed_pipeline(
    question: str,
    schema: str,
    db_path: str,
    router_client: LLMClient,
    sql_client: LLMClient,
    progress_callback: ProgressCallback = None,
    chat_history: ChatHistory | None = None,
) -> RoutedPipelineOutcome:
    """Run full routed pipeline through the public API."""
    return pipeline.run_routed_pipeline(
        question=question,
        schema=schema,
        db_path=db_path,
        router_client=router_client,
        sql_client=sql_client,
        progress_callback=progress_callback,
        chat_history=chat_history,
    )
