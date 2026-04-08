"""
Node functions for the LangGraph workflow.
Each node represents a step in the agent's decision-making process.
"""

from typing import TypedDict, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from config import GEMINI_API_KEY, LLM_MODEL
from knowledge_base import retrieve
from tools import search_web


# --- State Definition ---

class AgentState(TypedDict):
    """State that flows through the LangGraph workflow."""
    query: str                    # User's original question
    route: str                    # Classification: "debales", "external", or "mixed"
    rag_context: str              # Retrieved context from knowledge base
    serp_context: str             # Search results from SERP API
    response: str                 # Final generated response
    sources_used: list[str]       # Which sources were used


# --- LLM Instance ---

def get_llm():
    """Get a configured ChatGoogleGenerativeAI instance."""
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=0.3,
        convert_system_message_to_human=True,
    )


# --- Node Functions ---

def router_node(state: AgentState) -> AgentState:
    """
    Router node: Classifies the user query to determine which tool to use.
    
    Routes:
      - "debales"  → Query is about Debales AI → Use RAG
      - "external" → Query is NOT about Debales AI → Use SERP API
      - "mixed"    → Query involves both Debales AI and external info → Use both
    """
    llm = get_llm()

    classification_prompt = f"""You are a query classifier for a Debales AI assistant chatbot.

Debales AI is an autonomous logistics and e-commerce automation platform that provides:
- AI agents for email, chat, SMS, WhatsApp automation
- Logistics automation for freight brokers, 3PLs, and carriers
- E-commerce AI sales agents for Shopify, WooCommerce, etc.
- TMS/WMS/ERP integrations (Manhattan, McLeod, SAP, etc.)
- Features like freight quoting, load tracking, carrier sourcing, exception handling

Classify the following user query into ONE of these categories:
- "debales" → The query is specifically about Debales AI, its products, features, integrations, pricing, case studies, or how it works
- "external" → The query is NOT about Debales AI at all (general knowledge, other companies, unrelated topics)
- "mixed" → The query involves comparing Debales AI with competitors, or asks how Debales AI relates to general industry topics

IMPORTANT: Only respond with one word: "debales", "external", or "mixed"

User query: {state['query']}"""

    response = llm.invoke([HumanMessage(content=classification_prompt)])
    route = response.content.strip().lower().strip('"').strip("'")

    # Normalize the route
    if route not in ("debales", "external", "mixed"):
        # Default fallback: check for keywords
        query_lower = state["query"].lower()
        debales_keywords = ["debales", "debale", "logistics automation", "ai agent"]
        if any(kw in query_lower for kw in debales_keywords):
            route = "debales"
        else:
            route = "external"

    state["route"] = route
    state["sources_used"] = []
    print(f"  🔀 Router → {route}")
    return state


def rag_node(state: AgentState) -> AgentState:
    """
    RAG node: Retrieves relevant context from the Debales AI knowledge base.
    """
    query = state["query"]

    try:
        results = retrieve(query)

        if results:
            context_parts = []
            for i, doc in enumerate(results, 1):
                source = doc.metadata.get("source", "Unknown")
                section = doc.metadata.get("section", "")
                header = f"[Source {i}: {source}]"
                if section:
                    header += f" Section: {section}"
                context_parts.append(f"{header}\n{doc.page_content}")

            state["rag_context"] = "\n\n---\n\n".join(context_parts)
            state["sources_used"].append("RAG (Debales AI Knowledge Base)")
            print(f"  📚 RAG → Retrieved {len(results)} relevant chunks")
        else:
            state["rag_context"] = "No relevant information found in the Debales AI knowledge base."
            print("  📚 RAG → No results found")

    except Exception as e:
        state["rag_context"] = f"Error retrieving from knowledge base: {str(e)}"
        print(f"  ⚠ RAG error: {e}")

    return state


def serp_node(state: AgentState) -> AgentState:
    """
    SERP node: Searches the web using SerpAPI for external queries.
    """
    query = state["query"]

    try:
        results = search_web(query)
        state["serp_context"] = results
        state["sources_used"].append("SERP API (Google Search)")
        print(f"  🌐 SERP → Got search results")
    except Exception as e:
        state["serp_context"] = f"Error performing web search: {str(e)}"
        print(f"  ⚠ SERP error: {e}")

    return state


def generate_node(state: AgentState) -> AgentState:
    """
    Generation node: Produces the final response using the gathered context.
    Includes anti-hallucination instructions.
    """
    llm = get_llm()

    # Build context based on what's available
    context_sections = []

    if state.get("rag_context"):
        context_sections.append(
            f"=== DEBALES AI KNOWLEDGE BASE ===\n{state['rag_context']}"
        )

    if state.get("serp_context"):
        context_sections.append(
            f"=== WEB SEARCH RESULTS ===\n{state['serp_context']}"
        )

    combined_context = "\n\n".join(context_sections) if context_sections else "No context available."

    prompt = f"""You are a helpful Debales AI assistant chatbot. Your job is to provide accurate, helpful answers based ONLY on the provided context.

CRITICAL RULES:
1. ONLY use information from the provided context to answer questions.
2. If the context does not contain enough information to fully answer the question, clearly state what you do know and what you don't.
3. NEVER make up information, features, pricing, or capabilities that are not explicitly mentioned in the context.
4. If you genuinely cannot answer the question from the provided context, say: "I don't have enough information to answer that accurately."
5. For Debales AI questions, be enthusiastic but factual.
6. For external questions, provide a clear and concise answer based on the search results.
7. Always cite your sources when possible.
8. Format your response in a clear, readable way using markdown when appropriate.

Context:
{combined_context}

User Question: {state['query']}

Provide a comprehensive answer based ONLY on the above context. Do not hallucinate or make up information."""

    response = llm.invoke([HumanMessage(content=prompt)])

    state["response"] = response.content
    print(f"  ✅ Generated response ({len(response.content)} chars)")
    return state


# --- Routing Logic ---

def route_query(state: AgentState) -> Literal["rag", "serp", "both"]:
    """
    Conditional edge function: determines which path to take based on the route.
    """
    route = state.get("route", "external")
    if route == "debales":
        return "rag"
    elif route == "external":
        return "serp"
    else:  # mixed
        return "both"
