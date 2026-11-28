"""Start Vigilair One's local dashboard and audio/visual inference API."""
from pathlib import Path
import os
import shutil
import socket
import subprocess
import time
from urllib.request import urlopen
import webbrowser


ROOT = Path(__file__).resolve().parent


def ready(url, expected):
    try:
        with urlopen(url, timeout=2) as response:
            return expected in response.read().decode('utf-8')
    except OSError:
        return False


def main():
    python = ROOT / '.venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    node = shutil.which('node')
    local_node = ROOT / 'artifacts' / 'run' / 'node-path.txt'
    if node is None and local_node.is_file():
        node = local_node.read_text(encoding='utf-8').strip()
    if not python.is_file() or not node or not Path(node).is_file():
        raise SystemExit('Install the project Python environment and Node.js before starting the demo.')
    if not (ROOT / 'dashboard' / 'dist' / 'index.html').is_file():
        raise SystemExit('Build the frontend from dashboard before starting the demo.')
    services = [
        (8000, 'http://127.0.0.1:8000/health', '"physical_control":false',
         [str(python), '-B', '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '8000'], ROOT),
        (5173, 'http://127.0.0.1:5173/', 'VIGILAIR ONE',
         [node, 'node_modules/vite/bin/vite.js', 'preview', '--host', '127.0.0.1', '--port', '5173', '--strictPort'], ROOT / 'dashboard'),
    ]
    pending = []
    for port, url, expected, command, cwd in services:
        if ready(url, expected):
            continue
        with socket.socket() as connection:
            if connection.connect_ex(('127.0.0.1', port)) == 0:
                raise SystemExit(f'Another service is using port {port}.')
        pending.append((url, expected, command, cwd))
    processes = []
    try:
        for url, expected, command, cwd in pending:
            environment = dict(os.environ, PYTHONIOENCODING='utf-8', YOLO_AUTOINSTALL='false')
            process = subprocess.Popen(command, cwd=cwd, env=environment,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            processes.append(process)
            for _ in range(80):
                if ready(url, expected):
                    break
                if process.poll() is not None:
                    raise RuntimeError(f'Service exited with status {process.returncode}')
                time.sleep(0.25)
            else:
                raise RuntimeError(f'Timed out waiting for {url}')
        print('Vigilair One is running at http://127.0.0.1:5173/', flush=True)
        webbrowser.open('http://127.0.0.1:5173/')
        if processes:
            print('Keep this terminal open. Press Ctrl+C to stop the servers started here.', flush=True)
        while processes and all(process.poll() is None for process in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)


if __name__ == '__main__':
    main()
