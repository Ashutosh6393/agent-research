"""Sign-in and the API connection. Other code never touches tokens."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import streamlit as st

from agent_research.frontend.client import Api, ApiError, SignInNeeded, create_http_client


def access_token() -> str | None:
    if not st.user.get("is_logged_in"):
        return None
    return st.user.tokens.get("access")


def user_name() -> str:
    return str(st.user.get("name") or st.user.get("preferred_username") or "Signed in")


@st.cache_resource
def http_client() -> httpx.Client:
    return create_http_client(os.environ.get("AGENT_RESEARCH_API_URL", ""))


def api() -> Api:
    token = access_token()
    if token is None:
        raise SignInNeeded("Sign in again to continue.")
    return Api(http_client(), token)


def me() -> dict[str, Any]:
    """Look up what this person may do once for each sign-in. The API still checks every request."""
    token = access_token()
    saved = st.session_state.get("me")
    if saved is None or saved[0] != token:
        saved = st.session_state["me"] = (token, api().me())
    return saved[1]


def explain(error: ApiError) -> str:
    """Add the request number only when support would need it."""
    failed = error.request_id and (error.status or 0) >= 500
    return f"{error} (Request {error.request_id})" if failed else str(error)


def sign_in_again() -> None:
    st.warning("Sign in again to continue. If this keeps happening, your account may not have access. "
               "Ask an admin to add it.")
    st.button("Sign in again", on_click=st.login, type="primary", key="sign_in_again")


@contextmanager
def problems_shown() -> Iterator[None]:
    try:
        yield
    except SignInNeeded:
        sign_in_again()
    except ApiError as error:
        st.error(explain(error))
