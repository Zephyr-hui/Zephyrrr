from langchain_community.tools import DuckDuckGoSearchRun, DuckDuckGoSearchResults
from langchain.tools import tool

@tool
def duck_duck_go_search(query: str) -> str:
    """Search DuckDuckGo for a given query."""
    print("Running duck_duck_go_search…")
    try:
        search = DuckDuckGoSearchRun()
        res = search.run(query)
        print("✓ duck_duck_go_search completed")
        return res
    except Exception as e:
        print("✗ duck_duck_go_search failed")
        return f"Error: {e}"
@tool
def duck_duck_go_search_results(query: str) -> str:
    """Search DuckDuckGo for a given query and return the results."""
    print("Running duck_duck_go_search_results…")
    try:
        search = DuckDuckGoSearchResults()
        res = search.run(query)
        print("✓ duck_duck_go_search_results completed")
        return res
    except Exception as e:
        print("✗ duck_duck_go_search_results failed")
        return f"Error: {e}"
