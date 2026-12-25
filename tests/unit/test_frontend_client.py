import httpx
import pytest

from agent_research.frontend.client import Api, ApiError, SignInNeeded, create_http_client
from agent_research.frontend.text import plain, web_link


def api(handler, token="secret-token"):
    return Api(create_http_client("http://api.test", transport=httpx.MockTransport(handler)), token)


def test_token_and_key_go_in_headers_only():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(202, json={"job_id": "one"})

    api(handler).research({"query": "Rail"}, key="k1")
    assert seen[0].headers["Authorization"] == "Bearer secret-token" and seen[0].headers["Idempotency-Key"] == "k1"
    assert "secret-token" not in str(seen[0].url) and "Cookie" not in seen[0].headers


def test_redirects_are_not_followed_and_cookies_are_not_shared():
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(302, headers={"Location": "http://other.test/", "Set-Cookie": "user=one"})

    client = create_http_client("http://api.test", transport=httpx.MockTransport(handler))
    with pytest.raises(ApiError):
        Api(client, "t").me()
    assert seen == ["http://api.test/api/v1/me"] and len(client.cookies.jar) == 0


def test_failures_become_safe_messages():
    def refused(_request):
        raise httpx.ConnectError("password=hunter2")

    with pytest.raises(ApiError) as lost:
        api(refused).me()
    assert "hunter2" not in str(lost.value) and lost.value.status is None
    with pytest.raises(SignInNeeded):
        api(lambda _r: httpx.Response(401, json={})).me()
    error = {"error": {"code": "stale_draft", "message": "Read the latest draft."}, "request_id": "r1"}
    with pytest.raises(ApiError) as stale:
        api(lambda _r: httpx.Response(409, json=error)).me()
    assert (stale.value.code, str(stale.value), stale.value.request_id) == ("stale_draft", "Read the latest draft.", "r1")
    for body in (httpx.Response(502, text="<html>proxy</html>"), httpx.Response(200, text="not json"),
                 httpx.Response(500, json=["odd"])):
        with pytest.raises(ApiError) as odd:
            api(lambda _r, body=body: body).me()
        assert "proxy" not in str(odd.value)


@pytest.mark.parametrize("url", ["", "ftp://api.test", "http://user:pass@api.test", "api.test"])
def test_api_address_must_be_a_plain_web_address(url):
    with pytest.raises(ValueError):
        create_http_client(url)


def test_plain_text_cannot_add_links_images_or_styling():
    marked = plain("![x](https://evil.test/a.png) :red[hi] $x$ <b>b</b> www.evil.test a@evil.test\n# big")
    assert "\n" not in marked
    for live in ("![", "](", "https://", ":red", "www.evil", "a@evil", "<b>"):
        assert live not in marked
    assert plain("Rail service") == "Rail service"


@pytest.mark.parametrize(("url", "expected"), [
    ("https://rail.example/a", ("https://rail.example/a", "rail.example")), ("javascript:alert(1)", None),
    ("document://local/plan/1", None), ("https://", None), ("https://user:pw@rail.example/", None), (None, None),
])
def test_only_web_links_open(url, expected):
    assert web_link(url) == expected
