from fastapi import APIRouter

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def liveness() -> dict[str, str]:
    # Liveness only checks that this process can answer requests.
    return {"status": "ok"}
