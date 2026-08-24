import os

from dotenv import load_dotenv
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool


load_dotenv()

@tool
def summarize_text(text: str) -> str:
    """
    Summarize long text into clear, structured Markdown while
    preserving important facts and conclusions.
    """
    print("Running summarize_text…")

    try:
        model_name = os.getenv("DEEPSEEK_MODEL")

        if not model_name:
            raise ValueError("DEEPSEEK_MODEL is not set in .env")

        llm = ChatDeepSeek(
            model=model_name,
            temperature=0.3
        )

        llm = ChatDeepSeek(model=model_name, temperature=0.3)
        prompt = (
            "Summarize the following text in clear, structured Markdown. "
            "Preserve important facts, evidence, and conclusions. "
            "End with a short 'Key Takeaway' section.\n\n"
            f"{text}"
        )

        summary = llm.invoke(prompt)

        print("✓ summarize_text completed")

        content = summary.content

        if isinstance(content, str):
            return content

        return str(content)
    
    except Exception as e:
        print("✗ summarize_text failed")
        return f"Summarization error: {str(e)}"
    
