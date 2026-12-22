"""Start the app and open it in the browser: python -m do_sau"""
import argparse
import socket
import sys
import threading
import webbrowser

import uvicorn

from .server import create_app


def listen(port):
    """Listen on this computer only. If the usual port is taken, let the system pick a free one."""
    for candidate in (port, 0):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.bind(("127.0.0.1", candidate))
            return listener
        except OSError:
            listener.close()
    raise SystemExit("Không mở được cổng mạng nào trên máy này.")


def main(argv=None):
    # A Windows console or log file may not be able to show Vietnamese; that must never stop the app.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="do_sau", description="Xem chiều sâu của ảnh, chạy trên CPU.")
    parser.add_argument("--port", type=int, default=8756)
    parser.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    options = parser.parse_args(argv)

    listener = listen(options.port)
    address = f"http://127.0.0.1:{listener.getsockname()[1]}/"
    app = create_app()
    app.state.loader.start()
    print(f"\n  Độ Sâu đang chạy tại {address}\n  Đóng cửa sổ này để tắt app.\n", flush=True)
    if not options.no_browser:
        threading.Timer(1, webbrowser.open, [address]).start()
    try:
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[listener])
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
