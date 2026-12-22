import importlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module

OPENING = "Once upon a time there was"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "limiter", app_module.RateLimiter(1000))
    return TestClient(app_module.app, raise_server_exceptions=False)


def text(response):
    return "".join(token["text"] for token in response.json()["tokens"])


def ask(client, prompt=OPENING, **options):
    return client.post("/api/story", json={"prompt": prompt, **options})


def test_greedy_output_matches_original_model(client):
    # Expected text recorded from the original model code and checkpoint, which has no repetition penalty.
    response = ask(client, temperature=0, max_tokens=40, repetition_penalty=1)
    assert text(response).startswith(
        " a little girl named Mary. She was very happy. One day, Mary was very excited and wanted to eat a spoon"
    )
    assert response.json()["cut_off"] is True


def test_token_text_matches_the_tokenizer(client):
    writer = app_module.writer
    ids = writer.encode(OPENING)
    steps = list(writer.steps(ids, 200, 1.0, 1.2))
    pieces = "".join(app_module.network.text(t) for t in ids + [s.token for s in steps])
    assert pieces.strip() == writer.tokenizer.decode(ids + [s.token for s in steps], skip_special_tokens=False).strip()


@pytest.mark.parametrize("temperature", [0, 0.3, 1.5])
def test_options_are_the_real_sampling_probabilities(client, temperature):
    writer = app_module.writer
    for step in writer.steps(writer.encode(OPENING), 60, temperature, 1.2):
        frame = app_module.network.frame(step)
        shown = [p for _, p in frame["options"]]
        assert float(step.probs.sum()) == pytest.approx(1, abs=1e-4)
        assert shown[:8] == sorted(shown[:8], reverse=True)
        assert shown[0] == pytest.approx(float(step.probs.max()), abs=1e-4)
        assert frame["options"][frame["picked"]][0] == writer.piece(step.token)
        if temperature == 0:
            assert frame["picked"] == 0


def test_activations_are_scaled_and_previous_hidden_lines_up(client):
    tokens = ask(client, max_tokens=30).json()["tokens"]
    for before, after in zip(tokens, tokens[1:]):
        assert after["previous"] == before["hidden"][:10]
    for token in tokens:
        for layer in ("embedding", "previous", "hidden", "output", "mixed", "value", "attended"):
            assert all(-1 <= x <= 1 for x in token[layer])


def test_only_a_small_sample_of_weights_is_sent(client):
    weights = client.get("/api/network").json()["weights"]
    assert sum(len(row) for layer in weights.values() for row in layer) < 1500


@pytest.mark.parametrize("prompt", ["", "   ", "\n\t", "\u200b"])
def test_empty_prompts_are_rejected(client, prompt):
    response = ask(client, prompt)
    assert response.status_code == 422
    assert "prompt" in response.json()["error"]


@pytest.mark.parametrize("prompt", ["a", "🐉", "café 你好", "<script>alert(1)</script>", "</s>", "\x00"])
def test_odd_prompts_do_not_crash(client, prompt):
    assert ask(client, prompt, max_tokens=10).status_code == 200


def test_long_prompts_are_rejected(client):
    assert ask(client, "a" * 1001).status_code == 422
    assert ask(client, "x9" * 400).status_code == 422  # few characters, many tokens


@pytest.mark.parametrize(
    "options",
    [{"temperature": -1}, {"temperature": 9}, {"temperature": "NaN"}, {"max_tokens": 0}, {"max_tokens": 9999},
     {"repetition_penalty": 0.5}, {"repetition_penalty": 3}, {"repetition_penalty": "NaN"}],
)
def test_out_of_range_settings_are_rejected(client, options):
    assert ask(client, **options).status_code == 422


def test_penalty_is_on_by_default(client):
    default = text(ask(client, temperature=0))
    assert default == text(ask(client, temperature=0, repetition_penalty=1.2))
    assert default != text(ask(client, temperature=0, repetition_penalty=1))


def test_penalty_reduces_repetition(client):
    def repeated(penalty):
        words = text(ask(client, temperature=0, max_tokens=256, repetition_penalty=penalty)).split()
        phrases = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        return 1 - len(set(phrases)) / len(phrases)

    assert repeated(1.3) < repeated(1) / 2


def test_settings_at_the_limits(client):
    assert ask(client, max_tokens=256, temperature=1.5, repetition_penalty=1.5).status_code == 200
    assert ask(client, max_tokens=1, temperature=0.001).status_code == 200


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(app_module, "limiter", app_module.RateLimiter(2))
    assert [ask(client, max_tokens=1).status_code for _ in range(3)] == [200, 200, 429]


def test_errors_do_not_leak_details(client, monkeypatch):
    def explode(*_):
        raise RuntimeError("secret detail in model.py")

    monkeypatch.setattr(app_module.writer, "steps", explode)
    response = ask(client)
    assert response.status_code == 500
    assert "secret" not in response.text and "model.py" not in response.text


@pytest.mark.parametrize(
    "path",
    [
        "/backend/model.py", "/backend/app.py", "/backend/network.py", "/model.py", "/app.py", "/backend/model/weights.npz", "/backend/model/tokenizer.json",
        "/../backend/model.py", "/%2e%2e/backend/model.py", "/..%2fbackend%2fmodel.py",
        "/pyproject.toml", "/vercel.json", "/README.md", "/docs", "/redoc", "/openapi.json",
    ],
)
def test_private_files_are_not_served(client, path):
    assert client.get(path).status_code == 404


def test_page_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "Generate" in page.text and "Finish my story" not in page.text


def test_vercel_headers_match_the_app():
    config = json.loads((Path(__file__).parent.parent / "vercel.json").read_text())
    assert {h["key"]: h["value"] for h in config["headers"][0]["headers"]} == app_module.SECURITY_HEADERS


@pytest.fixture
def vercel_app(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    yield importlib.reload(app_module)
    monkeypatch.undo()
    importlib.reload(app_module)


def test_on_vercel(vercel_app):
    client = TestClient(vercel_app.app, raise_server_exceptions=False)
    assert client.get("/", follow_redirects=False).headers["location"] == "/index.html"
    assert client.get("/api/network").status_code == 200
    assert client.get("/backend/model.py").status_code == 404

    # Each visitor gets their own limit, read from Vercel's header.
    vercel_app.limiter = vercel_app.RateLimiter(1)
    def status(ip):
        body = {"prompt": OPENING, "max_tokens": 1}
        return client.post("/api/story", json=body, headers={"x-forwarded-for": ip}).status_code
    assert [status("1.1.1.1"), status("1.1.1.1"), status("2.2.2.2")] == [200, 429, 200]
