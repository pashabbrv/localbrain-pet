import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "")

SMOKE_VALUE = "SMOKE_VALUE=LB-4821"


def normalize_model(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class FakeOllamaHandler(BaseHTTPRequestHandler):
    def send_json(
        self,
        status: int,
        payload: dict[str, object],
    ) -> None:
        body = json.dumps(payload).encode("utf-8")

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path != "/api/tags":
            self.send_json(404, {"error": "Not found"})
            return

        self.send_json(
            200,
            {
                "models": [
                    {
                        "name": normalize_model(OLLAMA_MODEL),
                        "model": normalize_model(OLLAMA_MODEL),
                    },
                    {
                        "name": normalize_model(EMBEDDING_MODEL),
                        "model": normalize_model(EMBEDDING_MODEL),
                    },
                ]
            },
        )

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
        except ValueError:
            self.send_json(400, {"error": "Invalid JSON"})
            return

        if not isinstance(payload, dict):
            self.send_json(400, {"error": "Invalid payload"})
            return

        if self.path == "/api/embeddings":
            self.handle_embeddings(payload)
        elif self.path == "/api/generate":
            self.handle_generation(payload)
        else:
            self.send_json(404, {"error": "Not found"})

    def handle_embeddings(
        self,
        payload: dict[str, object],
    ) -> None:
        if payload.get("model") != EMBEDDING_MODEL:
            self.send_json(400, {"error": "Unexpected embedding model"})
            return

        prompt = payload.get("prompt")

        if not isinstance(prompt, str):
            self.send_json(400, {"error": "Invalid prompt"})
            return

        vector = [1.0, 0.0] if "smoke-token" in prompt.lower() else [0.0, 1.0]

        self.send_json(200, {"embedding": vector})

    def handle_generation(
        self,
        payload: dict[str, object],
    ) -> None:
        if payload.get("model") != OLLAMA_MODEL:
            self.send_json(400, {"error": "Unexpected language model"})
            return

        if payload.get("stream") is not False:
            self.send_json(400, {"error": "Unexpected streaming mode"})
            return

        prompt = payload.get("prompt", "")

        if not isinstance(prompt, str):
            self.send_json(400, {"error": "Invalid prompt"})
            return

        answer = ""

        if prompt:
            answer = SMOKE_VALUE if SMOKE_VALUE in prompt else "Я пока ничего не знаю"

        self.send_json(
            200,
            {
                "response": answer,
                "done": True,
            },
        )


def main() -> None:
    with ThreadingHTTPServer(
        ("0.0.0.0", 11434),
        FakeOllamaHandler,
    ) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
