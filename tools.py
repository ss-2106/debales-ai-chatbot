"""
Tool definitions for the Debales AI Chatbot.
Provides SERP API search capability for external queries.
"""

from serpapi import GoogleSearch
from config import SERPAPI_API_KEY, SERP_NUM_RESULTS


def search_web(query: str) -> str:
    """
    Search the web using SerpAPI Google Search.

    Args:
        query: The search query string

    Returns:
        Formatted string with search results (title + snippet + link)
    """
    try:
        params = {
            "q": query,
            "api_key": SERPAPI_API_KEY,
            "engine": "google",
            "num": SERP_NUM_RESULTS,
            "gl": "us",
            "hl": "en",
        }

        search = GoogleSearch(params)
        results = search.get_dict()

        # Extract organic results
        organic_results = results.get("organic_results", [])

        if not organic_results:
            # Try answer box or knowledge graph
            answer_box = results.get("answer_box", {})
            if answer_box:
                answer = answer_box.get("answer") or answer_box.get("snippet", "")
                title = answer_box.get("title", "Answer")
                return f"**{title}**\n{answer}"

            knowledge_graph = results.get("knowledge_graph", {})
            if knowledge_graph:
                desc = knowledge_graph.get("description", "")
                title = knowledge_graph.get("title", "")
                return f"**{title}**\n{desc}"

            return "No search results found for this query."

        # Format results
        formatted_results = []
        for i, result in enumerate(organic_results[:SERP_NUM_RESULTS], 1):
            title = result.get("title", "No title")
            snippet = result.get("snippet", "No description")
            link = result.get("link", "")
            formatted_results.append(
                f"{i}. **{title}**\n   {snippet}\n   Source: {link}"
            )

        return "\n\n".join(formatted_results)

    except Exception as e:
        return f"Error performing web search: {str(e)}"


if __name__ == "__main__":
    # Test the search tool
    from config import validate_config

    validate_config()

    test_query = "What is machine learning?"
    print(f"🔍 Searching: '{test_query}'\n")
    results = search_web(test_query)
    print(results)
