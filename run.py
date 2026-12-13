import argparse
import math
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
EDGE_SERVER_DIR = ROOT / "CARLA" / "EdgeServerNavigation"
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
    raise OSError("Could not find an available port for EdgeServerNavigation.")


def _start_edge_server_navigation(python, port, sim_delay_ms=0.0, sim_drop=0.0):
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
    environment = os.environ.copy()
    environment["EDGE_SIM_DELAY_MS"] = str(sim_delay_ms)
    environment["EDGE_SIM_DROP"] = str(sim_drop)
    process = subprocess.Popen(command, cwd=EDGE_SERVER_DIR, env=environment)
    health_url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + 30

    try:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    "EdgeServerNavigation exited during startup "
                    f"(exit code {process.returncode})."
                )
            try:
                with urlopen(health_url, timeout=1) as response:
                    if response.status == 200:
                        return process
            except (OSError, URLError):
                time.sleep(0.25)
        raise TimeoutError(f"EdgeServerNavigation did not become ready at {health_url}.")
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


def _run_edge_server_navigation(python, sim_delay_ms=0.0, sim_drop=0.0):
    port = _find_free_port()
    url = f"http://127.0.0.1:{port}"
    process = _start_edge_server_navigation(python, port, sim_delay_ms, sim_drop)
    print(f"EdgeServerNavigation dashboard: {url}/dashboard")
    _open_dashboard(f"{url}/dashboard")
    print("Press Ctrl+C to stop the server.")
    try:
        return process.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        _stop_process(process)


def _run_both(python, sim_delay_ms=0.0, sim_drop=0.0):
    port = _find_free_port()
    edge_server_url = f"http://127.0.0.1:{port}"
    edge_server_process = _start_edge_server_navigation(
        python, port, sim_delay_ms, sim_drop
    )
    print(f"EdgeServerNavigation dashboard: {edge_server_url}/dashboard")
    _open_dashboard(f"{edge_server_url}/dashboard")
    print("Starting EdgeNodeCar with EdgeServerNavigation enabled...")
    try:
        return _run_driving(python, edge_server_url)
    except KeyboardInterrupt:
        return 0
    finally:
        _stop_process(edge_server_process)


def _choose_command(command):
    if command is not None:
        return command

    print("Select an application to run:")
    print("  1. EdgeNodeCar only")
    print("  2. EdgeServerNavigation only")
    print("  3. Both applications")
    try:
        return input("Enter 1, 2, or 3: ").strip()
    except EOFError:
        return ""


def main():
    parser = argparse.ArgumentParser(
        description="Launch EdgeNodeCar, EdgeServerNavigation, or both."
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("1", "2", "3"),
        help="1: EdgeNodeCar, 2: EdgeServerNavigation, 3: both",
    )
    parser.add_argument(
        "--sim-delay-ms",
        type=float,
        default=0.0,
        help="extra delay on each EdgeServerNavigation step request",
    )
    parser.add_argument(
        "--sim-drop",
        type=float,
        default=0.0,
        help="probability from 0 to 1 that an EdgeServerNavigation step returns 503",
    )
    args = parser.parse_args()
    if not math.isfinite(args.sim_delay_ms) or args.sim_delay_ms < 0:
        parser.error("--sim-delay-ms must be a finite non-negative number")
    if not math.isfinite(args.sim_drop) or not 0.0 <= args.sim_drop <= 1.0:
        parser.error("--sim-drop must be a number between 0 and 1")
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
            return _run_edge_server_navigation(
                python, args.sim_delay_ms, args.sim_drop
            )
        return _run_both(python, args.sim_delay_ms, args.sim_drop)
    except (FileNotFoundError, OSError, RuntimeError, TimeoutError) as error:
        print(f"Could not start the requested project: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
