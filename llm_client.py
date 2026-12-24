"""
llm_client.py - Client for the local llama-server (llama.cpp OpenAI-compatible API).

Connects to the already-running llama-server on http://127.0.0.1:11435 and
performs streaming chat completions using the configured model alias.

Target: http://127.0.0.1:11435/v1/chat/completions
Model:  ornith-1.5-9b
"""

import json
import urllib.request
import urllib.error


class LLMClient:
    def __init__(self, base_url="http://127.0.0.1:11435",
                 endpoint="/v1/chat/completions",
                 models_endpoint="/v1/models",
                 model="ornith-1.5-9b",
                 temperature=0.7,
                 stream=True):
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint
        self.models_endpoint = models_endpoint
        self.model = model
        self.temperature = temperature
        self.stream = stream

    def _build_payload(self, messages, system_prompt=None):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if system_prompt:
            payload["messages"].insert(0, {"role": "system", "content": system_prompt})
        if self.stream:
            payload["stream"] = True
        return json.dumps(payload).encode("utf-8")

    def check_connection(self, timeout=10):
        """Return True if the server responds to /v1/models."""
        url = f"{self.base_url}{self.models_endpoint}"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return bool(data.get("object"))
        except urllib.error.URLError as e:
            print(f"  [llm] Connection check failed: {e}")
            return False

    def chat(self, user_text, system_prompt=None):
        """
        Send a chat completion request.

        Returns a dict with keys: text (full response), streaming (list of chunks).
        """
        url = f"{self.base_url}{self.endpoint}"
        payload = self._build_payload(
            [{"role": "user", "content": user_text}],
            system_prompt=system_prompt,
        )
        req = urllib.request.Request(url, data=payload, method="POST")
        req.add_header("Content-Type", "application/json")

        chunks = []
        full_text = ""
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                if self.stream:
                    for line in resp:
                        raw = line.decode("utf-8", errors="replace")
                        line = raw.strip()
                        if not line:
                            continue
                        # Skip HTTP status lines.
                        if line.startswith("HTTP/") or line.startswith("HTTP"):
                            continue
                        # SSE format: strip the "data: " prefix.
                        if line.startswith("data: "):
                            line = line[len("data: "):]
                        if line == "[DONE]":
                            break
                        try:
                            obj = json.loads(line)
                            choice = obj.get("choices", [{}])[0]
                            delta = choice.get("delta", {})
                            content = delta.get("content", "")
                            reasoning = delta.get("reasoning_content", "")
                            # Handle reasoning models: reasoning text is streamed
                            # separately from visible content. Only the visible
                            # content is included in the final response text.
                            if content:
                                full_text += content
                                chunks.append(content)
                            # Reasoning text is internal thinking and should NOT
                            # be included in the user-visible response.
                        except json.JSONDecodeError:
                            continue
                else:
                    data = json.loads(resp.read().decode("utf-8"))
                    choice = data.get("choices", [{}])[0]
                    content = choice.get("message", {}).get("content", "")
                    full_text = content
                    chunks.append(content)
            return {"text": full_text, "streaming": chunks}
        except urllib.error.URLError as e:
            print(f"  [llm] Chat request failed: {e}")
            return {"text": "", "streaming": []}