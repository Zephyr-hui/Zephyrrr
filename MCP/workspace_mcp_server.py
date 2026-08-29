import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


load_dotenv()

LOCALAGENT_ROOT = Path(__file__).resolve().parent.parent

WORKSPACE_ROOT = Path(
    os.getenv(
        "AGENT_WORKSPACE",
        str(LOCALAGENT_ROOT),
    )
).expanduser().resolve()

IGNORE_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    "chromadb_store",
    "LocalStore",
}

MAX_READ_CHARS = 2_500_000


def _safe_path(relative_path: str) -> Path:
    """Resolve a workspace path and reject directory traversal."""

    root = WORKSPACE_ROOT.resolve()
    path = (root / relative_path).resolve()

    # Windows may represent the same path with or without the extended-length
    # prefix. Normalize both sides before checking workspace containment.
    if os.name == "nt":
        root = Path(os.path.normpath(str(root).removeprefix("\\\\?\\")))
        path = Path(os.path.normpath(str(path).removeprefix("\\\\?\\")))

    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            "Access outside the project directory is not allowed."
        ) from exc

    return path


mcp = FastMCP(
    name="LocalAgent Workspace"
)


@mcp.tool()
def mcp_list_files() -> str:
    """
    Recursively list files inside the configured Agent workspace.

    Use this tool to inspect the workspace structure before reading
    or searching files.
    """
    files: list[str] = []

    for path in WORKSPACE_ROOT.rglob("*"):
        if any(part in IGNORE_DIRS for part in path.parts):
            continue

        if path.is_file():
            files.append(str(path.relative_to(WORKSPACE_ROOT)))

    return "\n".join(files)


@mcp.tool()
def mcp_search_text(
    query: str,
    directory: str = ".",
    max_results: int = 20,
) -> str:
    """
    Search for text recursively inside files in the workspace.

    Args:
        query: Text or code fragment to search for.
        directory: Relative workspace directory to search.
        max_results: Maximum number of matches to return.
    """
    if not query:
        return "Error: query must not be empty."
    if not 1 <= max_results <= 200:
        return "Error: max_results must be between 1 and 200."

    search_root = _safe_path(directory)
    if not search_root.exists():
        return f"Error: path '{directory}' does not exist."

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
                        f"{relative_path.as_posix()}:{line_number}: "
                        f"{snippet}"
                    )
                    if len(matches) >= max_results:
                        return "\n".join(matches)
        except (OSError, UnicodeError, ValueError):
            continue

    return "\n".join(matches) if matches else "No matches found."


@mcp.tool()
def mcp_read_file(
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    max_chars: int = 12_000,
) -> str:
    """
    Read a file inside the configured workspace.

    Prefer reading a limited line range for large files.

    Args:
        path: Path relative to the workspace.
        start_line: First line to read, starting from 1.
        end_line: Last line to read. None means use the tool default.
        max_chars: Maximum content characters to return.
    """
    if start_line < 1:
        return "Error: start_line must be at least 1."
    if end_line is not None and end_line < start_line:
        return "Error: end_line must be greater than or equal to start_line."
    if not 1 <= max_chars <= MAX_READ_CHARS:
        return (
            "Error: max_chars must be between 1 and "
            f"{MAX_READ_CHARS}."
        )

    file_path = _safe_path(path)
    if not file_path.exists():
        return f"Error: file '{path}' does not exist."
    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    try:
        content = file_path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Error reading file: {exc}"

    lines = content.splitlines(keepends=True)
    total_lines = len(lines)

    if start_line == 1 and end_line is None and len(content) <= max_chars:
        return content
    if total_lines == 0:
        return "Error: the file is empty and has no readable line range."
    if start_line > total_lines:
        return (
            f"Error: start_line {start_line} exceeds the file's "
            f"{total_lines} lines."
        )

    requested_end = min(end_line or total_lines, total_lines)
    returned_parts: list[str] = []
    returned_chars = 0
    returned_end = start_line - 1
    partial_line = False

    for line_number in range(start_line, requested_end + 1):
        line = lines[line_number - 1]
        remaining = max_chars - returned_chars
        if remaining <= 0:
            break
        if len(line) > remaining:
            returned_parts.append(line[:remaining])
            returned_end = line_number
            partial_line = True
            break

        returned_parts.append(line)
        returned_chars += len(line)
        returned_end = line_number

    truncated = (
        start_line > 1
        or returned_end < total_lines
        or partial_line
    )
    if partial_line:
        suggestion = (
            f"{returned_end}-{returned_end} with a larger max_chars "
            "(the returned line was cut)"
        )
    elif returned_end < total_lines:
        page_size = max(1, returned_end - start_line + 1)
        next_start = returned_end + 1
        next_end = min(total_lines, next_start + page_size - 1)
        suggestion = f"{next_start}-{next_end}"
    else:
        suggestion = "none"

    return (
        f"File: {path}\n"
        f"Total lines: {total_lines}\n"
        f"Returned: lines {start_line}-{returned_end}\n"
        f"Content truncated: {'yes' if truncated else 'no'}\n"
        f"Suggested next range: {suggestion}\n"
        "Content:\n"
        + "".join(returned_parts)
    )

if __name__ == "__main__":
    mcp.run(transport="stdio")