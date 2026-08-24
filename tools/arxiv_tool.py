from langchain_community.utilities import ArxivAPIWrapper
from langchain.tools import tool

arxiv = ArxivAPIWrapper()

@tool
def arxiv_search(query: str) -> str:
    """
    Search research papers from arXiv.
    Returns publishing date, title, authors, and summary.
    Use this for scientific, academic, or AI research-related questions.
    """
    print("Running arxiv_search…")
    try:
        results = arxiv.run(query)
        print("✓ arxiv_search completed")
        return results
    except Exception as e:
        print("✗ arxiv_search failed")
        return f"Arxiv Error: {e}"
