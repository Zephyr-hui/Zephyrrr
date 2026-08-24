from langchain.tools import tool
import wikipedia

@tool
def wiki_search(query: str) -> str:
    """Search Wikipedia and return a short summary."""
    print("Running wiki_search…")
    try:
        res = wikipedia.summary(query, sentences=100)
        print("✓ wiki_search completed")
        return res
    except Exception as e:
        print("✗ wiki_search failed")
        return f"Error: {e}"
