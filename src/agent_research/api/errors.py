from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
    request_id: str


def error_response(request: Request, status: int, code: str, message: str, *, headers=None) -> JSONResponse:
    payload = ErrorResponse(error=ErrorDetail(code=code, message=message), request_id=request.state.request_id)
    return JSONResponse(status_code=status, content=jsonable_encoder(payload), headers=headers)
