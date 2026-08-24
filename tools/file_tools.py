import os
from pathlib import Path
from langchain.tools import tool
from dotenv import load_dotenv
import subprocess
import sys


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

def _safe_path(relative_path: str) -> Path:
    path = (WORKSPACE_ROOT / relative_path).resolve()

    try:
        path.relative_to(WORKSPACE_ROOT)
    except ValueError:
        raise ValueError(
            "Access outside the project directory is not allowed."
        )

    return path

def _auto_approve_enabled() -> bool:
    """
    Return whether file-changing operations are automatically approved.

    Controlled by AUTO_APPROVE_FILE_CHANGES in .env.
    """

    value = os.getenv(
        "AUTO_APPROVE_FILE_CHANGES",
        "false"
    )

    return value.strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }


def _confirm_change(
    action: str,
    target: str,
    details: str | None = None
) -> bool:
    """
    Ask the user for permission before changing the workspace.

    Returns True when:
    - AUTO_APPROVE_FILE_CHANGES is enabled, or
    - the user explicitly approves the operation.
    """

    if _auto_approve_enabled():
        return True

    print("\n⚠️ File change permission required")
    print(f"Action : {action}")
    print(f"Target : {target}")

    if details:
        print(f"Details: {details}")

    choice = input(
        "Allow this change? [y/N]: "
    ).strip().lower()

    return choice in {
        "y",
        "yes",
    }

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
    content: str
) -> str:
    """
    Create or completely overwrite a UTF-8 text file inside the
    configured workspace.

    User approval is required before creating or overwriting files,
    unless AUTO_APPROVE_FILE_CHANGES is enabled.

    Missing parent directories may also be created after approval.

    Args:
        path: File path relative to the configured workspace.
        content: Complete new file content.
    """

    file_path = _safe_path(path)

    if file_path.exists() and not file_path.is_file():
        return (
            f"Error: '{path}' exists "
            f"but is not a file."
        )

    # --------------------------------------------------------
    # Avoid asking permission if no actual modification occurs.
    # --------------------------------------------------------

    if file_path.exists():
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

    # --------------------------------------------------------
    # Determine what changes will occur.
    # --------------------------------------------------------

    if file_path.exists():
        action = "Overwrite file"
    else:
        action = "Create file"

    details = None

    if not file_path.parent.exists():

        relative_parent = file_path.parent.relative_to(
            WORKSPACE_ROOT
        )

        details = (
            f"Parent directory '{relative_parent}' "
            f"does not exist and will also be created."
        )

    # --------------------------------------------------------
    # Permission gate
    # --------------------------------------------------------

    if not _confirm_change(
        action=action,
        target=path,
        details=details,
    ):
        return (
            f"Operation cancelled by user: "
            f"'{path}' was not changed."
        )

    # --------------------------------------------------------
    # Perform operation only after approval
    # --------------------------------------------------------

    try:

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        file_path.write_text(
            content,
            encoding="utf-8"
        )

        return (
            f"Successfully wrote file: '{path}'"
        )

    except Exception as e:
        return f"Error writing file: {e}"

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

    if not _confirm_change(
        action="Modify file",
        target=path,
        details=(
            f"Lines {start_line}-{end_line} will be replaced."
        ),
    ):
        return (
            f"Operation cancelled by user: "
            f"code in '{path}' was not modified."
        )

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

    The operation requires user approval unless
    AUTO_APPROVE_FILE_CHANGES is enabled.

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

    if not _confirm_change(
        action="Create directory",
        target=path,
    ):
        return (
            f"Operation cancelled by user: "
            f"directory '{path}' was not created."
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