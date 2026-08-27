import os
from pathlib import Path
from langchain.tools import tool
from dotenv import load_dotenv
import subprocess
import sys
import pymupdf


load_dotenv()

LOCALAGENT_ROOT = Path(__file__).resolve().parent.parent

WORKSPACE_ROOT = Path(
    os.getenv(
        "AGENT_WORKSPACE",
        str(LOCALAGENT_ROOT)
    )
).expanduser().resolve()

IGNORE_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "chromadb_store",
    "LocalStore",
}

SCRIPT_SUFFIXES = {
    ".py",
    ".m",
    ".sh",
    ".ps1",
    ".bat",
    ".cmd",
    ".js",
    ".ts",
    ".r",
    ".jl",
}

def _safe_path(relative_path: str) -> Path:
    root = WORKSPACE_ROOT.resolve()
    path = (root / relative_path).resolve()

    # Windows may return an extended-length path (``\\?\C:\...``) for one
    # concurrent call but a regular path for another.  Normalize both forms
    # before the containment check so equivalent paths are not rejected.
    if os.name == "nt":
        root = Path(os.path.normpath(str(root).removeprefix("\\\\?\\")))
        path = Path(os.path.normpath(str(path).removeprefix("\\\\?\\")))

    try:
        path.relative_to(root)
    except ValueError:
        raise ValueError(
            "Access outside the project directory is not allowed."
        )

    return path


def _is_check_script(file_path: Path) -> bool:
    """Return whether a script is located in the temporary check area."""

    try:
        relative_parts = file_path.relative_to(WORKSPACE_ROOT).parts
    except ValueError:
        return False

    return (
        bool(relative_parts)
        and relative_parts[0].casefold() == "check"
        and file_path.suffix.lower() in SCRIPT_SUFFIXES
    )

@tool
def list_files() -> str:
    """
    List files in the current project recursively.

    Use this tool to understand the project structure before
    reading or modifying files.
    """

    files = []

    for path in WORKSPACE_ROOT.rglob("*"):
        if any(part in IGNORE_DIRS for part in path.parts):
            continue

        if path.is_file():
            files.append(
                str(path.relative_to(WORKSPACE_ROOT))
            )

    return "\n".join(files)


@tool
def search_text(
    query: str,
    path: str = ".",
    max_results: int = 50,
) -> str:
    """Search text files inside the workspace without modifying them.

    Use this tool instead of creating a temporary search script. Results
    contain the relative file path, line number, and a short matching line.

    Args:
        query: Exact text to find. The search is case-sensitive.
        path: File or directory to search, relative to the workspace.
        max_results: Maximum number of matches to return, from 1 to 200.
    """

    if not query:
        return "Error: query must not be empty."
    if not 1 <= max_results <= 200:
        return "Error: max_results must be between 1 and 200."

    search_root = _safe_path(path)
    if not search_root.exists():
        return f"Error: path '{path}' does not exist."

    candidates = (
        [search_root]
        if search_root.is_file()
        else search_root.rglob("*")
    )
    matches: list[str] = []

    for candidate in candidates:
        if any(part in IGNORE_DIRS for part in candidate.parts):
            continue
        if not candidate.is_file():
            continue

        try:
            relative_path = candidate.relative_to(WORKSPACE_ROOT)
            safe_candidate = _safe_path(str(relative_path))
            with safe_candidate.open(
                "r",
                encoding="utf-8",
                errors="replace",
            ) as file:
                for line_number, line in enumerate(file, start=1):
                    if query not in line:
                        continue
                    snippet = line.strip().replace("\x00", "")[:240]
                    matches.append(
                        f"{relative_path.as_posix()}:{line_number}: {snippet}"
                    )
                    if len(matches) >= max_results:
                        return "\n".join(matches)
        except (OSError, UnicodeError, ValueError):
            continue

    return "\n".join(matches) if matches else "No matches found."


@tool
def read_file(path: str) -> str:
    """
    Read a UTF-8 text file from the current project.

    Args:
        path: File path relative to the project root,
              for example "agent.py" or "tools/math.py".
    """

    file_path = _safe_path(path)

    if not file_path.exists():
        return f"Error: file '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    try:
        return file_path.read_text(
            encoding="utf-8"
        )
    except Exception as e:
        return f"Error reading file: {e}"

@tool
def write_file(
    path: str,
    content: str,
    is_test_script: bool = False,
) -> str:
    """
    Create or completely overwrite a UTF-8 text file inside the
    configured workspace.

    Missing parent directories are created automatically when needed.

    Args:
        path: File path relative to the configured workspace.
        content: Complete new file content.
        is_test_script: Set to True only for a temporary test or verification
                        script created during the current user turn.
    """

    file_path = _safe_path(path)

    existed_before_write = file_path.exists()

    if existed_before_write and not file_path.is_file():
        return (
            f"Error: '{path}' exists "
            f"but is not a file."
        )

    if existed_before_write:
        try:
            old_content = file_path.read_text(
                encoding="utf-8"
            )

            if old_content == content:
                return (
                    f"No change needed: "
                    f"'{path}' already contains "
                    f"the requested content."
                )

        except Exception as e:
            return f"Error reading existing file: {e}"

    try:

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        file_path.write_text(
            content,
            encoding="utf-8"
        )

        operation = (
            "updated"
            if existed_before_write
            else "created"
        )
        temporary_test_script = (
            file_path.suffix.lower() in SCRIPT_SUFFIXES
            and (
                is_test_script
                or _is_check_script(file_path)
            )
        )

        return (
            f"Successfully {operation} file: '{path}'\n"
            "Temporary test script: "
            f"{'yes' if temporary_test_script else 'no'}"
        )

    except Exception as e:
        return f"Error writing file: {e}"


@tool
def delete_file(path: str) -> str:
    """Delete one script file inside the configured workspace.

    This tool deletes files only, never directories. Supported script types
    include Python, MATLAB, shell, PowerShell, batch, JavaScript, TypeScript,
    R, and Julia scripts.

    Args:
        path: Script path relative to the configured workspace.
    """

    file_path = _safe_path(path)

    if not file_path.exists():
        return f"Error: file '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    if file_path.suffix.lower() not in SCRIPT_SUFFIXES:
        return (
            f"Error: '{path}' is not a supported script file. "
            "delete_file does not delete documents, data files, or directories."
        )

    try:
        file_path.unlink()
        return f"Successfully deleted script: '{path}'"
    except Exception as e:
        return f"Error deleting file: {e}"

@tool
def replace_code(
    path: str,
    old_code: str,
    new_code: str
) -> str:
    """
    Replace exactly one text/code block in an existing workspace file.

    Use this tool for small, targeted modifications to an existing file.
    The old_code must match exactly one location in the file.

    Args:
        path: File path relative to the project root,
              for example "agent.py" or "tools/math.py".
        old_code: The exact existing code to replace.
        new_code: The replacement code.
    """

    if not old_code:
        return "Error: old_code cannot be empty."

    if old_code == new_code:
        return "No change needed: old_code and new_code are identical."

    file_path = _safe_path(path)

    if not file_path.exists():
        return f"Error: file '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as e:
        return f"Error reading file: {e}"

    match_count = content.count(old_code)

    if match_count == 0:
        return (
            f"Error: old_code was not found in '{path}'. "
            "Read the file again and provide the exact existing code."
        )

    if match_count > 1:
        return (
            f"Error: old_code appears {match_count} times in '{path}'. "
            "Provide a larger and more specific code block so that it "
            "matches exactly once."
        )

    start_index = content.index(old_code)
    start_line = content[:start_index].count("\n") + 1
    end_line = start_line + old_code.count("\n")

    new_content = content.replace(
        old_code,
        new_code,
        1
    )

    try:
        file_path.write_text(
            new_content,
            encoding="utf-8"
        )
    except Exception as e:
        return f"Error writing file: {e}"

    return (
        f"Successfully replaced code in '{path}' "
        f"(lines {start_line}-{end_line})."
    )

@tool
def make_directory(path: str) -> str:
    """
    Create a directory inside the configured workspace.

    Use this tool when a directory is required before creating files,
    such as a 'check' directory for temporary verification scripts.

    Args:
        path: Directory path relative to the configured workspace.
    """

    dir_path = _safe_path(path)

    if dir_path.exists():
        if dir_path.is_dir():
            return f"Directory already exists: '{path}'"

        return (
            f"Error: '{path}' already exists "
            f"and is not a directory."
        )

    try:
        dir_path.mkdir(
            parents=True,
            exist_ok=True
        )

        return (
            f"Successfully created directory: '{path}'"
        )

    except Exception as e:
        return (
            f"Error creating directory '{path}': {e}"
        )

@tool
def run_python(
    path: str,
    script_args: list[str] | None = None,
    timeout: int = 20
) -> str:
    """
    Run a Python file inside the current project and return its output.

    Use this tool to verify code after creating or modifying Python files.

    Args:
        path: Python file path relative to the project root,
              for example "demo.py" or "tests/test_demo.py".
        script_args: Optional command-line arguments passed to the Python file.
        timeout: Maximum execution time in seconds.
    """

    file_path = _safe_path(path)

    if not file_path.exists():
        return f"Error: file '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    if file_path.suffix.lower() != ".py":
        return f"Error: '{path}' is not a Python file."

    if timeout <= 0:
        return "Error: timeout must be greater than 0."

    command = [
        sys.executable,
        str(file_path),
    ]

    if script_args:
        command.extend(script_args)

    try:
        result = subprocess.run(
            command,
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    except subprocess.TimeoutExpired:
        return (
            f"Error: '{path}' exceeded the "
            f"{timeout}-second execution timeout."
        )

    except Exception as e:
        return f"Error running Python file: {e}"

    stdout = result.stdout.strip()
    stderr = result.stderr.strip()

    output = [
        f"Exit code: {result.returncode}",
    ]

    if stdout:
        output.append(
            f"\nSTDOUT:\n{stdout}"
        )

    if stderr:
        output.append(
            f"\nSTDERR:\n{stderr}"
        )

    if not stdout and not stderr:
        output.append("\nNo output.")

    return "\n".join(output)

@tool
def read_pdf(path: str) -> str:
    """
    Extract text from a PDF file inside the configured workspace.

    Use this tool to read academic papers, technical documents,
    manuals, and other PDF files.

    Args:
        path: PDF path relative to the configured workspace.
    """

    file_path = _safe_path(path)

    if not file_path.exists():
        return f"Error: file '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    if file_path.suffix.lower() != ".pdf":
        return f"Error: '{path}' is not a PDF file."

    try:
        document = pymupdf.open(file_path)

        pages = []

        for i, page in enumerate(document):
            text = page.get_text("text")

            pages.append(
                f"\n--- Page {i + 1} ---\n{text}"
            )

        document.close()

        result = "\n".join(pages).strip()

        if not result:
            return (
                f"No extractable text found in '{path}'. "
                "The PDF may contain scanned images only."
            )

        return result

    except Exception as e:
        return f"Error reading PDF: {e}"
