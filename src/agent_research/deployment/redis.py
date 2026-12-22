from pydantic import SecretStr
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry


def create_redis_client(url: SecretStr, timeout_seconds: int) -> Redis:
    try:
        return Redis.from_url(
            url.get_secret_value(),
            socket_connect_timeout=timeout_seconds,
            socket_timeout=timeout_seconds,
            # Redis may have incremented the request count even if the reply is lost.
            retry=Retry(NoBackoff(), 0),
        )
    except ValueError:
        raise ValueError("AGENT_RESEARCH_REDIS_URL is invalid") from None
