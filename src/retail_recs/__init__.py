"""Retail Recommendation System - CRISP-DM Pipeline."""

__version__ = "0.1.0"
__author__ = "Elena Pchelnikova"

from .data_preparation import DataPreparator
from .evaluation import SolutionEvaluator
from .modeling import ItemItemCF, RecommendationBaseline

__all__ = [
    "DataPreparator",
    "ItemItemCF",
    "RecommendationBaseline",
    "SolutionEvaluator",
]
