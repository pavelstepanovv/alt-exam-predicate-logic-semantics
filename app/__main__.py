"""Запуск из корня проекта через python -B -m app."""
import argparse
import json
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from .translator import Translator

HERE = Path(__file__).resolve().parent
FILES = {"/": (HERE / "index.html", "text/html; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    def send_data(self, code, body, mime="application/json; charset=utf-8"):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "script-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        if self.path == "/status":
            return self.send_data(200, self.server.status)
        resource = FILES.get(self.path)
        if not resource or not resource[0].is_file():
            return self.send_error(404)
        self.send_data(200, resource[0].read_bytes(), resource[1])

    def do_POST(self):
        if self.path != "/translate":
            return self.send_error(404)
        if (self.headers.get("Origin", self.server.url) != self.server.url
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        if self.server.translator is None:
            return self.send_data(503, {"error": self.server.status.get("error", "Модель загружается.")})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 16000:
                raise ValueError("Недопустимый размер запроса.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Ожидается поле text.")
            result = self.server.translator.translate(request.get("text"))
        except (ValueError, UnicodeError) as exc:
            return self.send_data(400, {"error": str(exc)})
        except Exception:
            traceback.print_exc()
            return self.send_data(500, {"error": "Ошибка при получении ответа. Подробности в окне запуска."})
        self.send_data(200, result)

    def log_message(self, *args):
        pass


def load(server):
    try:
        model = Translator()
        server.translator = model
        server.status = {"model": "D-prefix-v1", "ready": True, "device": model.device}
        print("Модель готова.", model.device.upper(), flush=True)
    except Exception as exc:
        traceback.print_exc()
        server.status = {"model": "D-prefix-v1", "ready": False, "error": str(exc) or type(exc).__name__}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        try:
            with urlopen(url + "/status", timeout=1) as resp:
                if json.load(resp).get("model") == "D-prefix-v1":
                    if not args.no_browser:
                        webbrowser.open(url)
                    return
        except (OSError, ValueError, AttributeError):
            pass
        raise SystemExit("Порт занят. Выберите другой порт с помощью --port.")
    with server:
        server.url = url
        server.translator = None
        server.status = {"model": "D-prefix-v1", "ready": False}
        threading.Thread(target=load, args=(server,), daemon=True).start()
        print(f"Переводчик D — {url}\nОставьте это окно открытым. Для остановки нажмите Ctrl+C.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
