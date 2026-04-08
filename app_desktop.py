"""Windows Desktop Launcher — PyWebView wrapper.

Opens the HIC GUI as a native Windows application window.
Falls back to opening in the default browser if PyWebView is not installed.

Usage:
    python app_desktop.py
"""

from __future__ import annotations

import os
import threading
import time

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("PYTHONPATH", os.path.dirname(__file__))


def _start_server(host: str, port: int) -> None:
    import uvicorn
    from src.web.api import app
    uvicorn.run(app, host=host, port=port, log_level="warning")


def main() -> None:
    host = "127.0.0.1"
    port = 8765
    url = f"http://{host}:{port}"

    server_thread = threading.Thread(target=_start_server, args=(host, port), daemon=True)
    server_thread.start()
    time.sleep(1.5)

    try:
        import webview
        webview.create_window(
            "Hybrid Intelligence Council",
            url,
            width=1280,
            height=820,
            min_size=(900, 600),
            text_select=True,
        )
        webview.start()
    except ImportError:
        import webbrowser
        print(f"PyWebView not installed. Opening in browser: {url}")
        print("To install: pip install pywebview")
        print("Press Ctrl+C to stop the server.")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
