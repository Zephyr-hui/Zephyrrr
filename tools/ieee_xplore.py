import os
import requests

from dotenv import load_dotenv
from langchain.tools import tool



load_dotenv()

IEEE_API_URL = "https://ieeexploreapi.ieee.org/api/v1/search/articles"


@tool
def ieee_xplore_search(query: str) -> str:
    """
    Search IEEE Xplore for engineering and technical literature.

    Use this tool for topics such as fault diagnosis, signal processing,
    rotating machinery, bearings, vibration analysis, AI applications,
    control systems, and electrical engineering.

    Args:
        query: IEEE Xplore search query. Boolean operators such as
               AND, OR, and NOT may be used.
    """

    print("Running ieee_xplore_search…")

    try:
        api_key = os.getenv("IEEE_API_KEY")

        if not api_key:
            print("✗ ieee_xplore_search failed")
            return "Error: IEEE_API_KEY is not configured."

        params = {
            "apikey": api_key,
            "querytext": query,
            "format": "json",
        }

        response = requests.get(
            IEEE_API_URL,
            params=params,
            timeout=20,
        )

        response.raise_for_status()

        data = response.json()
        articles = data.get("articles", [])

        if not articles:
            print("✓ ieee_xplore_search completed")
            return "No results found in IEEE Xplore."

        lines = ["### IEEE Xplore Results"]

        for i, article in enumerate(articles[:10], 1):
            title = article.get("title", "No title")
            authors = article.get("authors", {}).get("authors", [])
            author_names = [
                author.get("full_name", "")
                for author in authors
                if author.get("full_name")
            ]

            publication = article.get("publication_title", "")
            year = article.get("publication_year", "")
            doi = article.get("doi", "")
            abstract = article.get("abstract", "")
            url = article.get("html_url", "")

            lines.append(
                f"\n{i}. **{title}**\n"
                f"   - Authors: {', '.join(author_names) or 'N/A'}\n"
                f"   - Publication: {publication or 'N/A'}\n"
                f"   - Year: {year or 'N/A'}\n"
                f"   - DOI: {doi or 'N/A'}\n"
                f"   - URL: {url or 'N/A'}\n"
                f"   - Abstract: {abstract or 'N/A'}"
            )

        print("✓ ieee_xplore_search completed")
        return "\n".join(lines)

    except requests.RequestException as e:
        print("✗ ieee_xplore_search failed")
        return f"IEEE Xplore request error: {e}"

    except Exception as e:
        print("✗ ieee_xplore_search failed")
        return f"IEEE Xplore error: {e}"
