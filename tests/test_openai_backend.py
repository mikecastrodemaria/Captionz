"""The "openai" backend against a fake OpenAI-compatible server (Unsloth Studio,
LM Studio, vLLM…): model list, a caption with the image as a data URL, the Bearer
key, and the CLI end to end. Stdlib + Pillow only.

    python -m pytest tests            (or: python tests/test_openai_backend.py)
"""
import http.server
import json
import sys
import tempfile
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

import captionz_core  # noqa: E402
import cli  # noqa: E402
from captionz_core import OpenAIBackend, Settings, active_model, make_backend  # noqa: E402


class FakeOpenAI:
    def __init__(self, answer, key="sk-test"):
        fake = self
        self.seen = []

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _refused(self):
                if self.headers.get("Authorization") != f"Bearer {key}":
                    self._json({"error": "bad key"}, 401)
                    return True

            def do_GET(self):
                if self._refused():
                    return
                if self.path != "/v1/models":
                    return self._json({}, 404)
                self._json({"data": [{"id": "gemma-vision"}, {"id": "other"}]})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self._refused():
                    return
                if self.path != "/v1/chat/completions":
                    return self._json({}, 404)
                fake.seen.append(body)
                self._json({"choices": [{"finish_reason": "stop",
                                         "message": {"role": "assistant", "content": answer}}]})

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


def _image(folder):
    p = Path(folder) / "a.png"
    Image.new("RGB", (64, 48), (200, 60, 60)).save(p)
    return p


def test_backend_lists_models_and_captions():
    o = FakeOpenAI("<think>hm</think>a red square, flat light")
    with tempfile.TemporaryDirectory() as d:
        img = _image(d)
        be = OpenAIBackend(o.url + "/v1/", "sk-test", max_tokens=77)       # with or without /v1
        assert be.list_models() == ["gemma-vision", "other"]
        assert be.caption("other", "describe", img, temperature=0.3) == "a red square, flat light"
        sent = o.seen[-1]
        assert sent["model"] == "other" and sent["max_tokens"] == 77 and sent["stream"] is False
        text, image = sent["messages"][0]["content"]
        assert text == {"type": "text", "text": "describe"}
        assert image["image_url"]["url"].startswith("data:image/jpeg;base64,/9j/")
        # a refused key says so, in both calls
        bad = OpenAIBackend(o.url, "wrong")
        for call in (bad.list_models, lambda: bad.caption("other", "describe", img)):
            try:
                call()
                raise AssertionError("a wrong key must raise")
            except RuntimeError as e:
                assert "clé API refusée" in str(e) and "401" in str(e)
    o.srv.shutdown()


def test_settings_pick_the_backend():
    s = Settings(backend="openai", openai_url="http://x:1", openai_key="k", openai_model="m", model="ollama-one")
    be = make_backend(s)
    assert isinstance(be, OpenAIBackend) and be.base_url == "http://x:1" and be.api_key == "k"
    assert active_model(s) == "m"
    assert "openai" in captionz_core.BACKENDS and "openai" in captionz_core.BACKEND_LABELS
    assert active_model(Settings(model="ollama-one")) == "ollama-one"       # Ollama stays the default


def test_cli_end_to_end():
    o = FakeOpenAI("a red square")
    with tempfile.TemporaryDirectory() as d:
        img = _image(d)
        saved = captionz_core.SETTINGS_FILE
        captionz_core.SETTINGS_FILE = Path(d) / "settings.json"            # never the user's settings
        try:
            rc = cli.main([str(img), "--backend", "openai", "--url", o.url, "--api-key", "sk-test",
                           "--existing", "overwrite", "-q"])
        finally:
            captionz_core.SETTINGS_FILE = saved
        assert rc == 0
        assert img.with_suffix(".txt").read_text("utf-8").strip() == "a red square"
        assert o.seen[-1]["model"] == "gemma-vision"                        # no -m: the first listed
    o.srv.shutdown()


if __name__ == "__main__":
    test_backend_lists_models_and_captions()
    test_settings_pick_the_backend()
    test_cli_end_to_end()
    print("ok")
