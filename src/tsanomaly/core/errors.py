"""Exception hierarchy."""


class TSAnomalyError(Exception):
    """Root of all TSAnomaly exceptions."""


class ConfigError(TSAnomalyError):
    """Invalid or inconsistent configuration."""


class IngestionError(TSAnomalyError):
    """Input data could not be interpreted (schema, timestamps, dimensions)."""


class StateError(TSAnomalyError):
    """Metric state is missing, corrupt, or from an incompatible schema version."""


class MissingExtraError(TSAnomalyError):
    """A plugin needs an optional dependency that is not installed."""

    def __init__(self, plugin: str, extra: str) -> None:
        super().__init__(
            f"Plugin {plugin!r} requires the {extra!r} extra: pip install 'tsanomaly[{extra}]'"
        )
        self.plugin = plugin
        self.extra = extra
