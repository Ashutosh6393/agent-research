from fastapi import FastAPI

from deepresearch.api.routes.health import router as health_router


def create_app() -> FastAPI:
    app = FastAPI(title="DeepResearch AI")
    app.include_router(health_router)
    return app
