import json
import os
import re
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8000
JUDGE_MARKER = "Fusion analysis judge"

ANALYSIS = {
    "consensus": ["Both responses agree on the core approach."],
    "contradictions": ["Response A prefers recursion where B prefers iteration."],
    "partial_coverage": ["Neither covers the empty-input case."],
    "unique_insights": ["Response B notes the O(n log n) bound."],
    "blind_spots": ["Neither discusses memory pressure."],
}


def served_model() -> str:
    return os.environ.get("STUB_MODEL", "stub")


def is_judge(messages: list[dict]) -> bool:
    return any(JUDGE_MARKER in str(m.get("content", "")) for m in messages)


def count_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\S+", text)))


def prompt_tokens(messages: list[dict]) -> int:
    return sum(count_tokens(str(m.get("content", ""))) for m in messages)


def reply_text(messages: list[dict], max_tokens: int) -> str:
    if is_judge(messages):
        return json.dumps(ANALYSIS, separators=(",", ":"))
    body = (
        f"[{served_model()}] This is a stub answer used to exercise the Fusion "
        f"pipeline end to end. It carries no information about answer quality. "
    )
    filler = "The response continues with additional filler content. "
    while count_tokens(body + filler) < min(max_tokens, 120):
        body += filler
    return body.strip()


def completion(model: str, messages: list[dict], max_tokens: int):
    text = reply_text(messages, max_tokens)
    pt = prompt_tokens(messages)
    ct = count_tokens(text)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
        },
    }


def sse_chunks(payload: dict) -> list[str]:
    text = payload["choices"][0]["message"]["content"]
    head = {
        "id": payload["id"],
        "object": "chat.completion.chunk",
        "created": payload["created"],
        "model": payload["model"],
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
    }
    out = [json.dumps(head)]
    for word in text.split(" "):
        out.append(
            json.dumps(
                {
                    "id": payload["id"],
                    "object": "chat.completion.chunk",
                    "created": payload["created"],
                    "model": payload["model"],
                    "choices": [
                        {"index": 0, "delta": {"content": word + " "}, "finish_reason": None}
                    ],
                }
            )
        )
    out.append(
        json.dumps(
            {
                "id": payload["id"],
                "object": "chat.completion.chunk",
                "created": payload["created"],
                "model": payload["model"],
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": payload["usage"],
            }
        )
    )
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} {fmt % args}", flush=True)

    def send_json(self, code: int, payload: dict):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/v1/models"):
            self.send_json(
                200,
                {"object": "list", "data": [{"id": served_model(), "object": "model"}]},
            )
            return
        self.send_json(404, {"error": {"message": "not found"}})

    def read_body(self) -> bytes:
        if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
            buf = b""
            while True:
                line = self.rfile.readline().strip()
                if not line:
                    continue
                size = int(line.split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    return buf
                buf += self.rfile.read(size)
                self.rfile.readline()
        return self.rfile.read(int(self.headers.get("Content-Length", 0)))

    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            self.send_json(404, {"error": {"message": "not found"}})
            return
        try:
            body = json.loads(self.read_body() or b"{}")
        except (json.JSONDecodeError, ValueError) as exc:
            self.send_json(400, {"error": {"message": f"bad json: {exc}"}})
            return

        messages = body.get("messages", [])
        model = body.get("model", served_model())
        max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or 512
        payload = completion(model, messages, int(max_tokens))

        print(
            f"  -> model={model} judge={is_judge(messages)} "
            f"msgs={len(messages)} out_tok={payload['usage']['completion_tokens']}",
            flush=True,
        )

        if not body.get("stream"):
            self.send_json(200, payload)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for chunk in sse_chunks(payload):
            self.wfile.write(f"data: {chunk}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"stub openai server on :{PORT} as model={served_model()}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
