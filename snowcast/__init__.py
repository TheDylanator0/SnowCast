"""Snowcast: calibrated multi-model snow probabilities for the lower 48."""
import truststore

from ._version import __version__  # noqa: F401

# Use the operating system's certificate store, so antivirus or corporate HTTPS scanning does not break requests.
truststore.inject_into_ssl()
