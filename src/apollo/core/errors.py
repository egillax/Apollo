"""Structured exception hierarchy for OHDSI/Apollo v2."""

from __future__ import annotations


class ApolloError(Exception):
    """Base exception for all Apollo errors."""


class SpecError(ApolloError):
    """Invalid user configuration, hyperparameter, or specification."""


class DataError(ApolloError):
    """Malformed, incomplete, or inconsistent timeline or cohort data."""


class VocabAlignmentError(DataError):
    """Incompatible or unalignable vocabulary between store and checkpoint."""


class CausalityError(ApolloError):
    """Temporal leakage or causality invariant violation."""


class CheckpointError(ApolloError):
    """Corrupted, incompatible, or unsupported checkpoint artifact."""


class MissingDependencyError(ApolloError):
    """Required optional dependency is not installed in the current environment."""


class TrainingError(ApolloError):
    """Numerical divergence or unrecoverable error during model training or adaptation."""
