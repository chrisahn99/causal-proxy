"""Data loading, pre-processing, auxiliary-variable encoding and toy data generation."""

from .auxiliary import AuxSpec, describe_auxiliary, encode_auxiliary
from .dataset import DataConfig, PreparedData, load_table, prepare_data
from .preprocessing import PREPROCESSING_STEPS, apply_steps
from .toy import GroundTruth, ToyDataset, load_ground_truth, make_toy_microbiome

__all__ = [
    "AuxSpec", "describe_auxiliary", "encode_auxiliary",
    "DataConfig", "PreparedData", "load_table", "prepare_data",
    "PREPROCESSING_STEPS", "apply_steps",
    "GroundTruth", "ToyDataset", "load_ground_truth", "make_toy_microbiome",
]
