import os
import subprocess
from pathlib import Path

from dotenv import load_dotenv
from langchain.tools import tool


load_dotenv()

LOCALAGENT_ROOT = Path(__file__).resolve().parent.parent

WORKSPACE_ROOT = Path(
    os.getenv(
        "AGENT_WORKSPACE",
        str(LOCALAGENT_ROOT)
    )
).expanduser().resolve()


def _safe_matlab_path(relative_path: str) -> Path:
    path = (WORKSPACE_ROOT / relative_path).resolve()

    try:
        path.relative_to(WORKSPACE_ROOT)
    except ValueError:
        raise ValueError(
            "Access outside the configured workspace is not allowed."
        )

    return path


@tool
def run_matlab(
    path: str,
    timeout: int = 60
) -> str:
    """
    Run a MATLAB .m file inside the configured workspace.

    Use this tool to execute MATLAB scripts after inspecting or
    modifying them.

    Args:
        path: MATLAB file path relative to the workspace,
              for example "main.m" or "scripts/test_vme.m".
        timeout: Maximum execution time in seconds.
    """

    file_path = _safe_matlab_path(path)

    if not file_path.exists():
        return f"Error: file '{path}' does not exist."

    if not file_path.is_file():
        return f"Error: '{path}' is not a file."

    if file_path.suffix.lower() != ".m":
        return f"Error: '{path}' is not a MATLAB .m file."

    if timeout <= 0:
        return "Error: timeout must be greater than 0."

    matlab_executable = os.getenv("MATLAB_EXECUTABLE")

    if not matlab_executable:
        return (
            "Error: MATLAB_EXECUTABLE is not configured "
            "in the .env file."
        )

    matlab_path = Path(matlab_executable)

    if not matlab_path.exists():
        return (
            f"Error: MATLAB executable not found at "
            f"'{matlab_executable}'."
        )

    # MATLAB run() handles full script paths.
    matlab_command = (
        f"cd('{file_path.parent.as_posix()}'); "
        f"run('{file_path.name}');"
    )

    command = [
        str(matlab_path),
        "-batch",
        matlab_command,
    ]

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
            f"Error: MATLAB execution of '{path}' "
            f"exceeded the {timeout}-second timeout."
        )

    except Exception as e:
        return f"Error running MATLAB: {e}"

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