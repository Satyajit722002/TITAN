"""Structured exception hierarchy and HTTP error mapping for TITAN API."""
from __future__ import annotations


class TITANAPIError(Exception):
    """Base API error mapped to structured JSON responses."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, error_code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class BadRequestError(TITANAPIError):
    status_code = 400
    error_code = "bad_request"


class UnauthorizedError(TITANAPIError):
    status_code = 401
    error_code = "unauthorized"


class ForbiddenError(TITANAPIError):
    status_code = 403
    error_code = "forbidden"


class NotFoundError(TITANAPIError):
    status_code = 404
    error_code = "not_found"


class ConflictError(TITANAPIError):
    status_code = 409
    error_code = "conflict"


class PayloadTooLargeError(TITANAPIError):
    status_code = 413
    error_code = "payload_too_large"


class RateLimitError(TITANAPIError):
    status_code = 429
    error_code = "rate_limit_exceeded"


class GPUBusyError(TITANAPIError):
    status_code = 429
    error_code = "gpu_busy"


class ServiceUnavailableError(TITANAPIError):
    status_code = 503
    error_code = "service_unavailable"
