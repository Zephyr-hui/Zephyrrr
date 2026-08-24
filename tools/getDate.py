from datetime import datetime
from langchain.tools import tool

@tool
def get_current_date():
    """Returns the current date as a string in YYYY-MM-DD format."""
    print("Running get_current_date…")
    try:
        res = datetime.now().strftime("%Y-%m-%d")
        print("✓ get_current_date completed")
        return res
    except Exception:
        print("✗ get_current_date failed")
        raise
