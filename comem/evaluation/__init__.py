"""Evaluation helpers; registration labels stay outside the inference API."""

from .registration import causal_histories, registration_success, aggregate, paired_outcomes

__all__ = ['causal_histories', 'registration_success', 'aggregate', 'paired_outcomes']
