"""Start the app and open it in the browser: python -m do_sau"""
import argparse
import http.client
import json
import socket
import sys
import threading
import webbrowser

import uvicorn

from .server import code_version, create_app


def listen(port):
    """Listen on this computer only. Returns None if the port is taken."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", port))
        listener.listen()  # at once, so that a second start moments later finds this one and waits for its answer
        return listener
    except OSError:
        listener.close()


def already_open(port):
    """Is this same app, with the same code, running on that port? Then a second copy would only cost memory."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request("GET", "/api/status")
        status = json.loads(connection.getresponse().read())
        return status["app"] == "do-sau" and status["code"] == code_version()
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return False
    finally:
        connection.close()


def main(argv=None):
    # A Windows console or log file may not be able to show Vietnamese; that must never stop the app.
    for stream in (sys.stdout, sys.stderr):
        if stream and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="do_sau", description="Xem chiều sâu của ảnh, chạy trên CPU.")
    parser.add_argument("--port", type=int, default=8756)
    parser.add_argument("--no-browser", action="store_true", help="không tự mở trình duyệt")
    options = parser.parse_args(argv)

    listener = listen(options.port)
    if not listener and already_open(options.port):
        address = f"http://127.0.0.1:{options.port}/"
        print(f"\n  Độ Sâu đã mở sẵn tại {address}\n", flush=True)
        if not options.no_browser:
            webbrowser.open(address)
        return
    listener = listener or listen(0)  # any free port
    if not listener:
        raise SystemExit("Không mở được cổng mạng nào trên máy này.")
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
