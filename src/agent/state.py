"""Definição do estado explícito do grafo LangGraph do job-market-agent."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """Estado compartilhado entre os nós do grafo LangGraph.

    Attributes:
        messages: Histórico conversacional acumulado (gerenciado via add_messages).
        plan: Plano curto em etapas criado pelo nó planner para o objetivo atual.
        iterations: Contador de chamadas do nó agent no turno atual.
        max_iterations: Limite rígido de iterações para prevenir loops infinitos.
        sql_retries: Contador de erros consecutivos de run_sql_query no turno atual.
        max_sql_retries: Limite máximo de falhas consecutivas de SQL antes de encerrar.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    plan: str
    iterations: int
    max_iterations: int
    sql_retries: int
    max_sql_retries: int
