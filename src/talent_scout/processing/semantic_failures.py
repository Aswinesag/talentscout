"""Narrowly scoped semantic validation failures.

These exceptions mark provider responses that parsed successfully
but failed semantic validation: posting identity mismatches or
incomplete requirement coverage. They inherit from ``ValueError``
so existing callers that catch ``ValueError`` keep working, while
the failure classifier can distinguish them from unexpected
programming errors.
"""

from __future__ import annotations


class SemanticResponseValidationError(ValueError):
    """Base class for semantic response validation failures."""


class PostingIdentityMismatchError(SemanticResponseValidationError):
    """The response returned missing, duplicate or unexpected posting IDs."""


class RequirementCoverageError(SemanticResponseValidationError):
    """The response omitted or duplicated mandatory requirement assessments."""
