"""
LangGraph workflow definition for the Debales AI Chatbot.
Defines the state graph with routing logic between RAG and SERP tools.
"""

from langgraph.graph import StateGraph, END
from nodes import (
    AgentState,
    router_node,
    rag_node,
    serp_node,
    generate_node,
    route_query,
)


def build_graph() -> StateGraph:
    """
    Build the LangGraph workflow.

    Flow:
      1. Router → classifies the query
      2. Conditional branch:
         - "rag"  → RAG retrieval → Generate
         - "serp" → SERP search   → Generate
         - "both" → RAG + SERP    → Generate
      3. Generate → final response
    """
    # Create the state graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("router", router_node)
    workflow.add_node("rag_retrieval", rag_node)
    workflow.add_node("serp_search", serp_node)
    workflow.add_node("rag_then_serp", rag_node)       # RAG step for mixed queries
    workflow.add_node("serp_after_rag", serp_node)      # SERP step for mixed queries
    workflow.add_node("generate", generate_node)

    # Set entry point
    workflow.set_entry_point("router")

    # Add conditional edges from router
    workflow.add_conditional_edges(
        "router",
        route_query,
        {
            "rag": "rag_retrieval",
            "serp": "serp_search",
            "both": "rag_then_serp",
        },
    )

    # Connect nodes to generate
    workflow.add_edge("rag_retrieval", "generate")
    workflow.add_edge("serp_search", "generate")
    workflow.add_edge("rag_then_serp", "serp_after_rag")
    workflow.add_edge("serp_after_rag", "generate")

    # Generate → END
    workflow.add_edge("generate", END)

    return workflow.compile()


def run_agent(query: str) -> dict:
    """
    Run the agent with a user query.

    Args:
        query: The user's question

    Returns:
        dict with keys: response, route, sources_used
    """
    graph = build_graph()

    # Initialize state
    initial_state: AgentState = {
        "query": query,
        "route": "",
        "rag_context": "",
        "serp_context": "",
        "response": "",
        "sources_used": [],
    }

    print(f"\n{'='*50}")
    print(f"🤖 Processing: {query}")
    print(f"{'='*50}")

    # Run the graph
    final_state = graph.invoke(initial_state)

    return {
        "response": final_state["response"],
        "route": final_state["route"],
        "sources_used": final_state["sources_used"],
    }


if __name__ == "__main__":
    # Quick test
    from config import validate_config
    validate_config()

    # Initialize knowledge base
    from knowledge_base import get_vectorstore
    get_vectorstore()

    result = run_agent("What does Debales AI do?")
    print(f"\n📋 Route: {result['route']}")
    print(f"📋 Sources: {', '.join(result['sources_used'])}")
    print(f"\n💬 Response:\n{result['response']}")
