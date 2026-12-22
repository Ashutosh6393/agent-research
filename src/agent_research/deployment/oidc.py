from urllib.parse import urlsplit
from uuid import UUID

import jwt
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from agent_research.api.routes.research import Authenticate
from agent_research.db.models.research import OIDCIdentityRow


def keycloak_keys(issuer: str, timeout: int) -> jwt.PyJWKClient:
    try:
        url = urlsplit(issuer)
        secure = url.scheme == "https"
        local = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
        if ((secure or local) and url.hostname and not (url.username or url.password or url.query or url.fragment)
                and url.path and not issuer.endswith("/") and not any(char.isspace() for char in issuer)):
            return jwt.PyJWKClient(f"{issuer}/protocol/openid-connect/certs", timeout=timeout)
    except ValueError:
        pass
    raise ValueError("AGENT_RESEARCH_OIDC_ISSUER must be a Keycloak realm URL")


def authenticate_keycloak(issuer: str, audience: str, keys: jwt.PyJWKClient,
                          sessions: sessionmaker[Session]) -> Authenticate:
    def authenticate(token: str) -> UUID | None:
        try:
            signing_key = keys.get_signing_key_from_jwt(token)
            claims = jwt.decode(
                token, signing_key.key, algorithms=["RS256"], issuer=issuer, audience=audience,
                options={"require": ["iss", "aud", "exp", "sub"]},
            )
        except jwt.PyJWTError:
            return None
        subject = claims["sub"]
        if claims.get("typ") != "Bearer" or not subject or len(subject) > 255 or "\x00" in subject:
            return None

        try:
            with sessions() as session:
                return session.scalar(select(OIDCIdentityRow.user_id).where(
                    OIDCIdentityRow.issuer == issuer, OIDCIdentityRow.subject == subject,
                ))
        except SQLAlchemyError:
            raise HTTPException(status_code=503) from None

    return authenticate
