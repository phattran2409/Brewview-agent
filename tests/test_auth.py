import httpx

from app.main import create_app
from tests.conftest import bearer, make_settings, make_token, text_turn


async def test_chat_requires_login(client):
    response = await client.post("/v1/chat", json={"message": "Tìm quán yên tĩnh"})
    assert response.status_code == 401
    assert response.json()["errorCode"] == "UNAUTHORIZED"


async def test_token_rejected_by_core_is_unauthorized(client, model):
    model.script = [text_turn("hi")]
    response = await client.post("/v1/chat", json={"message": "hi"}, headers=bearer(make_token(sub="mallory")))
    assert response.status_code == 401
    assert model.calls == []


async def test_refresh_token_is_rejected_without_calling_core(client, core):
    response = await client.post("/v1/chat", json={"message": "hi"}, headers=bearer(make_token(token_use="refresh")))
    assert response.status_code == 401
    assert "/api/auth/me" not in core.paths()


async def test_expired_token_is_rejected(client):
    response = await client.post("/v1/chat", json={"message": "hi"}, headers=bearer(make_token(exp_in=-10)))
    assert response.status_code == 401


async def test_malformed_token_is_rejected(client):
    response = await client.post("/v1/chat", json={"message": "hi"}, headers=bearer("not-a-jwt"))
    assert response.status_code == 401


async def test_verified_token_is_cached(client, core, model):
    model.script = [text_turn("a"), text_turn("b")]
    token = make_token()
    await client.post("/v1/chat", json={"message": "1"}, headers=bearer(token))
    await client.post("/v1/chat", json={"message": "2"}, headers=bearer(token))
    assert core.paths().count("/api/auth/me") == 1


async def test_service_key_mode_requires_header(tmp_path, core, model):
    settings = make_settings(tmp_path, agent_service_key="k" * 32)
    app = create_app(settings=settings, model=model, core_transport=httpx.MockTransport(core.handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        response = await http.get("/v1/conversations", headers=bearer())
        assert response.status_code == 401
    await app.state.core.aclose()
    await app.state.engine.dispose()


async def test_check_path_without_identity_is_a_config_error_not_a_bad_token(tmp_path, core, model):
    # The old default pointed at /api/bookings/me: Core accepts the token but returns a list, not an identity.
    settings = make_settings(tmp_path, core_auth_check_path="/api/bookings/me?size=1")
    app = create_app(settings=settings, model=model, core_transport=httpx.MockTransport(core.handler))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://agent") as http:
        for _ in range(2):
            response = await http.post("/v1/chat", json={"message": "hi"}, headers=bearer())
            assert response.status_code == 503
            assert response.json()["errorCode"] == "AUTH_CHECK_MISCONFIGURED"
        bad_token = await http.post("/v1/chat", json={"message": "hi"}, headers=bearer(make_token(sub="mallory")))
        assert bad_token.status_code == 401  # a token Core rejects is still a login problem
    assert model.calls == []
    assert core.paths().count("/api/bookings/me") == 3  # misconfigured answers are not cached
    await app.state.core.aclose()
    await app.state.engine.dispose()


async def test_openapi_declares_bearer_scheme_so_swagger_sends_the_token(client):
    spec = (await client.get("/openapi.json")).json()
    assert spec["components"]["securitySchemes"]["CoreAccessToken"] == {
        "type": "http", "scheme": "bearer", "description": spec["components"]["securitySchemes"]["CoreAccessToken"]["description"]}
    chat = spec["paths"]["/v1/chat"]["post"]
    assert {"CoreAccessToken": []} in chat["security"]
    assert "authorization" not in [p["name"].lower() for p in chat.get("parameters", [])]


async def test_token_without_bearer_prefix_is_rejected_with_a_hint(client):
    response = await client.get("/v1/conversations", headers={"Authorization": make_token()})
    assert response.status_code == 401 and "Bearer" in response.json()["message"]
