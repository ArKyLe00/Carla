import argparse
import os
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
DRIVING_DIR = ROOT / "CARLA" / "EdgeNodeCar" / "CAR"
NODE_DIR = ROOT / "CARLA" / "EdgeServerNavigation"
VENV_PYTHON = ROOT / ".venv" / (
    Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
)


def _python_executable():
    if not VENV_PYTHON.is_file():
        raise FileNotFoundError(
            f"Project virtual environment not found at {VENV_PYTHON}. "
            "Create .venv before using this launcher."
        )
    return str(VENV_PYTHON)


def _find_free_port():
    for _ in range(10):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.bind(("127.0.0.1", 0))
            port = server_socket.getsockname()[1]
        if port not in {2000, 8000}:
            return port
    raise OSError("Could not find an available port for the Node server.")


def _start_node_server(python, port):
    command = [
        python,
        "-m",
        "uvicorn",
        "edge_server:app",
        "--host",
        "127.0.0.1",
        "--no-access-log",
        "--port",
        str(port),
    ]
    process = subprocess.Popen(command, cwd=NODE_DIR)
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 30

    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"Node server exited during startup (exit code {process.returncode}).")
            try:
                with urlopen(health_url, timeout=1) as response:
                    if response.status == 200:
                        return process
            except (OSError, URLError):
                time.sleep(0.25)
        raise TimeoutError(f"Node server did not become ready at {health_url}.")
    except BaseException:
        _stop_process(process)
        raise


def _stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _open_dashboard(url):
    try:
        if webbrowser.open(url):
            return
    except (webbrowser.Error, OSError) as error:
        print(f"Could not open the dashboard automatically: {error}", file=sys.stderr)
    print(f"Open the dashboard manually at {url}.", file=sys.stderr)


def _run_driving(python, edge_nav_url=None):
    command = [python, str(DRIVING_DIR / "live_demo.py")]
    if edge_nav_url:
        command.extend(["--edge-nav-url", edge_nav_url])
    environment = os.environ.copy()
    existing_pythonpath = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = os.pathsep.join(
        path for path in (str(ROOT), existing_pythonpath) if path
    )
    return subprocess.run(command, cwd=DRIVING_DIR, env=environment).returncode


def _run_node(python):
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    process = _start_node_server(python, port)
    print(f"Node dashboard: {url}/dashboard")
    _open_dashboard(f"{url}/dashboard")
    print("Press Ctrl+C to stop the server.")
    try:
        return process.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        _stop_process(process)


def _run_both(python):
    port = _find_free_port()
    node_url = f"http://127.0.0.1:{port}"
    node_process = _start_node_server(python, port)
    print(f"Node dashboard: {node_url}/dashboard")
    _open_dashboard(f"{node_url}/dashboard")
    print("Starting the driving simulator client with Node navigation enabled...")
    try:
        return _run_driving(python, node_url)
    except KeyboardInterrupt:
        return 0
    finally:
        _stop_process(node_process)


def _choose_command(command):
    if command is not None:
        return command

    print("Select a project to run:")
    print("  1. Driving simulator only")
    print("  2. Node navigation server only")
    print("  3. Both projects")
    try:
        return input("Enter 1, 2, or 3: ").strip()
    except EOFError:
        return ""


def main():
    parser = argparse.ArgumentParser(description="Launch the CARLA driving module and/or Edge Node server.")
    parser.add_argument("command", nargs="?", choices=("1", "2", "3"), help="1: driving, 2: Edge Node, 3: both")
    args = parser.parse_args()
    command = _choose_command(args.command)

    if command not in {"1", "2", "3"}:
        print("No valid selection was made.")
        return 2

    if command == "3":
        try:
            permission = input("Start both projects? [y/N]: ").strip().lower()
        except EOFError:
            permission = ""
        if permission not in {"y", "yes"}:
            print("Startup cancelled.")
            return 0

    try:
        python = _python_executable()
        if command == "1":
            return _run_driving(python)
        if command == "2":
            return _run_node(python)
        return _run_both(python)
    except (FileNotFoundError, OSError, RuntimeError, TimeoutError) as error:
        print(f"Could not start the requested project: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
