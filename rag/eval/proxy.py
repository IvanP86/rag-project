"""Счётчик токенов между приложением и Ollama. Подставляет единую модель во все запросы к чату.

Запускайте в отдельном окне. Если он не запущен, run.py поднимет его сам на время проверки.
"""
import argparse
import json
import platform
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CHAT = ("/chat/completions", "/completions", "/responses", "/api/chat", "/api/generate")


def count(body):
    """(входные, выходные) токены из ответа: JSON, SSE или NDJSON."""
    best = (0, 0)
    text = body.decode("utf-8", "replace")
    for line in [text, *text.splitlines()]:
        try:
            data = json.loads(line.strip().removeprefix("data:").strip())
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        nested = data.get("response")  # /responses кладёт usage внутрь response
        usage = data.get("usage") or (nested.get("usage") if isinstance(nested, dict) else None) or {}
        tokens = (
            usage.get("prompt_tokens") or usage.get("input_tokens") or data.get("prompt_eval_count") or 0,
            usage.get("completion_tokens") or usage.get("output_tokens") or data.get("eval_count") or 0,
        )
        best = max(best, tokens, key=sum)
    return best


def make_server(ollama, model, port):
    stats = {"model": model, "requests": 0, "input": 0, "output": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, content_type="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/_stats":
                with lock:
                    return self.reply(200, json.dumps(stats).encode())
            self.forward(None)

        def read_body(self):
            if "chunked" not in self.headers.get("Transfer-Encoding", "").lower():
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = b""
            while size := int(self.rfile.readline().split(b";")[0], 16):
                body += self.rfile.read(size)
                self.rfile.readline()
            self.rfile.readline()
            return body

        def do_POST(self):
            self.forward(self.read_body())

        def forward(self, body):
            chat = body is not None and self.path.split("?")[0].endswith(CHAT)
            if chat:
                try:
                    data = json.loads(body)
                except ValueError:
                    return self.reply(400, b'{"error": "bad json"}')
                data["model"] = model
                if data.get("stream") and self.path.split("?")[0].endswith("/completions"):
                    data["stream_options"] = {"include_usage": True}
                body = json.dumps(data).encode()
            request = urllib.request.Request(
                ollama + self.path, data=body, method=self.command, headers={"Content-Type": "application/json"}
            )
            try:
                response = urllib.request.urlopen(request, timeout=600)
            except urllib.error.HTTPError as error:
                return self.reply(error.code, error.read())
            except OSError as error:
                return self.reply(502, json.dumps({"error": f"Ollama недоступна: {error}"}).encode())
            with response:
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
                self.end_headers()
                seen = b""
                try:
                    while part := response.read1(65536):
                        seen += part if chat else b""
                        self.wfile.write(part)
                        self.wfile.flush()
                finally:
                    if chat:
                        tokens = count(seen)
                        with lock:
                            stats["requests"] += 1
                            stats["input"] += tokens[0]
                            stats["output"] += tokens[1]

    # В Docker Desktop контейнер видит localhost компьютера, в Linux - нет.
    host = "0.0.0.0" if platform.system() == "Linux" else "127.0.0.1"
    return ThreadingHTTPServer((host, port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Счётчик токенов перед Ollama")
    parser.add_argument("--ollama", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--port", type=int, default=11500)
    args = parser.parse_args()
    print(f"http://localhost:{args.port} -> {args.ollama}, модель {args.model}. Ctrl+C - выход", flush=True)
    make_server(args.ollama, args.model, args.port).serve_forever()
