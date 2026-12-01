"""The chat UI turns the API's protective responses into plain-language messages (no network)."""
import httpx

from src.ui.app import _explain_http_error


def _err(status, json=None, headers=None):
    req = httpx.Request("POST", "http://api/chat")
    return httpx.HTTPStatusError("x", request=req, response=httpx.Response(status, json=json, headers=headers or {}, request=req))


def test_rate_limit_message_includes_how_long_to_wait():
    msg = _explain_http_error(_err(429, {"detail": "Too many requests - please wait a moment and try again."}, {"retry-after": "42"}))
    assert "Too many requests" in msg and "42 seconds" in msg


def test_auth_failure_is_explained_as_a_configuration_problem_not_the_users_fault():
    assert "API key" in _explain_http_error(_err(401, {"detail": "Invalid or missing API key."}))


def test_size_type_and_capacity_messages_pass_the_servers_plain_text_through():
    assert _explain_http_error(_err(413, {"detail": "File too large (maximum 5 MB)."})) == "File too large (maximum 5 MB)."
    assert "PDF, PNG or JPEG" in _explain_http_error(_err(415, {"detail": "Unsupported file type. Please upload a PDF, PNG or JPEG."}))
    assert "daily capacity" in _explain_http_error(_err(503, {"detail": "ASHAA has reached its daily capacity. Please try again tomorrow."}))


def test_unknown_errors_get_a_generic_message_without_leaking_the_body():
    msg = _explain_http_error(_err(500, {"detail": "Traceback (most recent call last) secret internals"}))
    assert "500" in msg and "secret" not in msg
