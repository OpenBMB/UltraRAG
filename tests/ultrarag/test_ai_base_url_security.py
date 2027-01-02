"""AI proxy endpoints must not issue SSRF requests to user-supplied base URLs."""

import importlib
import socket
from types import SimpleNamespace

import pytest
import requests


@pytest.fixture
def client(tmp_path, monkeypatch):
    module = importlib.import_module("ui.backend.app")
    monkeypatch.setattr(module, "AUTH_DB_PATH", tmp_path / "users.sqlite3")
    monkeypatch.delenv("ULTRARAG_AI_ALLOWED_PRIVATE_HOSTS", raising=False)
    app = module.create_app(admin_mode=True, no_mcp=True)
    with app.test_client() as client:
        yield client


def _resolver(*addresses):
    def resolve(host, port, *args, **kwargs):
        return [
            (
                socket.AF_INET6 if ":" in address else socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (address, port or 443),
            )
            for address in addresses
        ]

    return resolve


def _blocked_post(calls):
    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        )

    return post


SETTINGS = {
    "provider": "openai",
    "baseUrl": "https://api.openai.com/v1",
    "apiKey": "test-key",
    "model": "test-model",
}

BLOCKED_URLS = [
    "http://169.254.169.254/latest",
    "http://127.0.0.1:11434/v1",
    "http://10.0.0.5/v1",
    "http://172.16.5.4/v1",
    "http://192.168.1.20/v1",
    "http://100.64.0.1/v1",
    "http://0.0.0.0/v1",
    "http://224.0.0.1/v1",
    "http://[::1]/v1",
    "http://[::]/v1",
    "http://[fe80::1]/v1",
    "http://[fc00::1]/v1",
    "http://[::ffff:127.0.0.1]/v1",
    "http://[::ffff:10.0.0.1]/v1",
    "http://localhost:11434/v1",
    "http://internal.example/v1",
    "ftp://api.openai.com/v1",
    "file:///etc/passwd",
    "ws://api.openai.com/v1",
    "api.openai.com/v1",
    "//api.openai.com/v1",
    "https://user:cred@api.openai.com/v1",
    "https://user@api.openai.com/v1",
    "http://api.openai.com@127.0.0.1/v1",
    "http:///v1",
    "https://",
    "https://api.openai.com/v1\r\nX-Injected: yes",
    "https://api.openai.com/v1?token=1",
]


@pytest.mark.parametrize("base_url", BLOCKED_URLS)
def test_ai_test_rejects_unsafe_base_url_without_outbound_request(
    client, monkeypatch, base_url
):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver("127.0.0.1"))
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))
    monkeypatch.setattr(
        requests, "get", lambda *args, **kwargs: calls.append((args, kwargs))
    )

    response = client.post("/api/ai/test", json={**SETTINGS, "baseUrl": base_url})

    assert response.status_code == 400
    body = response.get_json()
    assert body["success"] is False
    assert isinstance(body["error"], str) and body["error"]
    assert calls == []


@pytest.mark.parametrize("provider", ["openai", "custom", "anthropic", "azure"])
@pytest.mark.parametrize(
    "base_url", ["http://169.254.169.254/latest", "http://127.0.0.1/v1"]
)
def test_ai_test_rejects_unsafe_base_url_for_all_providers(
    client, monkeypatch, provider, base_url
):
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))

    response = client.post(
        "/api/ai/test",
        json={**SETTINGS, "provider": provider, "baseUrl": base_url},
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False
    assert calls == []


@pytest.mark.parametrize(
    "provider,stream",
    [
        ("openai", False),
        ("custom", False),
        ("openai", True),
        ("custom", True),
        ("anthropic", False),
        ("azure", False),
    ],
)
@pytest.mark.parametrize(
    "base_url", ["http://169.254.169.254/latest", "http://[::1]/v1"]
)
def test_ai_chat_rejects_unsafe_base_url_for_all_branches(
    client, monkeypatch, provider, stream, base_url
):
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))

    response = client.post(
        "/api/ai/chat",
        json={
            "settings": {**SETTINGS, "provider": provider, "baseUrl": base_url},
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        },
    )

    assert response.status_code == 400
    body = response.get_json()
    assert isinstance(body["error"], str) and body["error"]
    assert calls == []


def test_unresolvable_host_is_rejected_before_outbound_request(client, monkeypatch):
    def resolve(host, port, *args, **kwargs):
        raise socket.gaierror("name not known")

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))

    response = client.post(
        "/api/ai/test",
        json={**SETTINGS, "baseUrl": "https://unknown.invalid/v1"},
    )

    assert response.status_code == 400
    assert response.get_json()["success"] is False
    assert calls == []


@pytest.mark.parametrize(
    "resolved_addresses",
    [
        ("93.184.216.34", "10.0.0.8"),
        ("93.184.216.34", "::1"),
        ("93.184.216.34", "::ffff:10.0.0.8"),
    ],
)
def test_any_non_public_resolved_address_is_rejected(
    client, monkeypatch, resolved_addresses
):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver(*resolved_addresses))
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))

    response = client.post(
        "/api/ai/chat",
        json={
            "settings": {**SETTINGS, "baseUrl": "https://api.openai.com/v1"},
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert response.status_code == 400
    assert response.get_json()["error"]
    assert calls == []


def test_public_provider_url_with_mocked_dns_still_succeeds(client, monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _resolver("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"),
    )
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        assert kwargs["allow_redirects"] is False
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {"choices": [{"message": {"content": "ok"}}]},
        )

    monkeypatch.setattr(requests, "post", post)

    response = client.post(
        "/api/ai/test",
        json={**SETTINGS, "baseUrl": "https://api.openai.com/v1/"},
    )

    assert response.status_code == 200
    assert response.get_json() == {"success": True, "model": "test-model"}
    assert len(calls) == 1
    assert calls[0][0] == "https://api.openai.com/v1/chat/completions"
    assert calls[0][1]["allow_redirects"] is False


def test_public_ipv6_literal_provider_url_still_succeeds(client, monkeypatch):
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))

    response = client.post(
        "/api/ai/test",
        json={
            **SETTINGS,
            "baseUrl": "http://[2606:4700:4700::1111]/v1",
        },
    )

    assert response.status_code == 200
    assert response.get_json()["success"] is True
    assert calls[0][0] == "http://[2606:4700:4700::1111]/v1/chat/completions"
    assert calls[0][1]["allow_redirects"] is False


@pytest.mark.parametrize("provider", ["openai", "custom", "anthropic", "azure"])
def test_ai_chat_all_provider_branches_keep_working(client, monkeypatch, provider):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver("93.184.216.34"))
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        assert kwargs["allow_redirects"] is False
        if provider == "anthropic":
            return SimpleNamespace(
                status_code=200,
                content=b"",
                encoding=None,
                json=lambda: {"content": [{"type": "text", "text": "hello"}]},
            )
        return SimpleNamespace(
            status_code=200,
            content=b"",
            encoding=None,
            json=lambda: {"choices": [{"message": {"content": "hello"}}]},
        )

    monkeypatch.setattr(requests, "post", post)

    response = client.post(
        "/api/ai/chat",
        json={
            "settings": {**SETTINGS, "provider": provider},
            "messages": [{"role": "user", "content": "hi"}],
            "context": {},
        },
    )

    assert response.status_code == 200
    assert response.get_json()["content"] == "hello"
    assert len(calls) == 1
    assert calls[0][1]["allow_redirects"] is False


def test_ai_chat_streaming_keeps_working_with_redirects_disabled(client, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver("93.184.216.34"))
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        assert kwargs["allow_redirects"] is False
        return SimpleNamespace(
            status_code=200,
            encoding=None,
            iter_lines=lambda decode_unicode=False: iter(
                [
                    b'data: {"choices":[{"delta":{"content":"hi"}}]}',
                    b"data: [DONE]",
                ]
            ),
        )

    monkeypatch.setattr(requests, "post", post)

    response = client.post(
        "/api/ai/chat",
        json={
            "settings": SETTINGS,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    text = response.get_data(as_text=True)
    assert '"content": "hi"' in text
    assert calls[0][1]["allow_redirects"] is False


@pytest.mark.parametrize(
    "endpoint",
    ["test", "chat", "chat-stream"],
)
def test_redirect_response_from_public_host_is_not_followed(
    client, monkeypatch, endpoint
):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver("93.184.216.34"))
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        return SimpleNamespace(
            status_code=302,
            headers={"Location": "http://169.254.169.254/latest/meta-data"},
            text="",
            content=b"",
            encoding=None,
            iter_lines=lambda decode_unicode=False: iter(()),
            json=dict,
        )

    monkeypatch.setattr(requests, "post", post)

    if endpoint == "test":
        response = client.post("/api/ai/test", json=SETTINGS)
        assert response.get_json()["success"] is False
    else:
        response = client.post(
            "/api/ai/chat",
            json={
                "settings": SETTINGS,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": endpoint == "chat-stream",
            },
        )
        if endpoint == "chat-stream":
            assert "API error: 302" in response.get_data(as_text=True)
        else:
            assert "302" in response.get_json()["error"]

    assert len(calls) == 1
    assert calls[0][0] == "https://api.openai.com/v1/chat/completions"
    assert calls[0][1].get("allow_redirects") is False
    assert all("169.254.169.254" not in url for url, _ in calls)


def test_private_host_allowlist_requires_explicit_opt_in(client, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver("127.0.0.1"))
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))
    payload = {**SETTINGS, "baseUrl": "http://localhost:11434/v1"}

    blocked = client.post("/api/ai/test", json=payload)
    assert blocked.status_code == 400
    assert calls == []

    monkeypatch.setenv("ULTRARAG_AI_ALLOWED_PRIVATE_HOSTS", "localhost")
    allowed = client.post("/api/ai/test", json=payload)
    assert allowed.status_code == 200
    assert allowed.get_json()["success"] is True
    assert calls[0][0] == "http://localhost:11434/v1/chat/completions"


def test_private_host_allowlist_still_rejects_credentials_and_schemes(
    client, monkeypatch
):
    monkeypatch.setattr(socket, "getaddrinfo", _resolver("127.0.0.1"))
    monkeypatch.setenv("ULTRARAG_AI_ALLOWED_PRIVATE_HOSTS", "localhost")
    calls = []
    monkeypatch.setattr(requests, "post", _blocked_post(calls))

    for base_url in (
        "http://user:cred@localhost:11434/v1",
        "ftp://localhost:11434/v1",
    ):
        response = client.post(
            "/api/ai/chat",
            json={
                "settings": {**SETTINGS, "baseUrl": base_url},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert response.status_code == 400
        assert response.get_json()["error"]
    assert calls == []
