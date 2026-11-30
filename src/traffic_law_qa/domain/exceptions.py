"""Domain exception hierarchy isolating business failures from infrastructure errors."""


class AppError(Exception):
    """Base exception for all application-level errors."""


class ValidationError(AppError):
    """Raised when user input or corpus data violates domain constraints."""


class AuthenticationError(AppError):
    """Raised when caller identity cannot be verified."""


class AuthorizationError(AppError):
    """Raised when an authenticated caller lacks permission for an object."""


class NotFoundError(AppError):
    """Raised when a requested domain resource does not exist for the caller."""


class RateLimitError(AppError):
    """Raised when caller traffic exceeds the configured quota."""

    def __init__(self, message: str, retry_after_seconds: int = 60) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class DependencyUnavailableError(AppError):
    """Raised when an external backing service fails or times out."""


class ConfigurationError(AppError):
    """Raised when runtime configuration is missing or inconsistent."""


class EvaluationGateError(AppError):
    """Raised when candidate evaluation results violate regression thresholds."""
