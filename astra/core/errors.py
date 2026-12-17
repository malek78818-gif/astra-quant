"""Exception hierarchy. Errors are raised loudly; nothing is silently swallowed."""


class AstraError(Exception):
    """Base class for all Astra Quant errors."""


class ConfigError(AstraError):
    """Invalid or missing configuration."""


class CapabilityNotSupported(AstraError):
    """A provider was asked for data it does not supply. Never answered with synthetic data."""


class DataIntegrityError(AstraError):
    """Data violates a structural contract (schema, lineage, origin)."""


class DataQualityError(AstraError):
    """A dataset has unresolved critical data-quality issues and no recorded override."""

    def __init__(self, message: str, issues: list[object] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or []


class ForbiddenOperation(AstraError):
    """An operation that the platform's guardrails prohibit (e.g. real order routing)."""


class LookAheadError(AstraError):
    """A query asked for information beyond what was available at the requested time or snapshot."""


class InsufficientDataError(AstraError):
    """A study was asked to run on too few observations to be meaningful. No estimate is produced."""
