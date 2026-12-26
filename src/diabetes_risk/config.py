"""Paths and constants shared by every stage of the project."""

import os
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
DATASET = SRC / "dataset" / "diabetes_binary_health_indicators_BRFSS2015.csv"
MODELS = SRC / "models"
RESULTS = SRC / "docs" / "results"
FIGURES = SRC / "docs" / "figures"
ARTIFACTS = SRC.parent / "artifacts"  # out-of-fold predictions, not versioned

TARGET = "Diabetes_binary"
SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
# Threads per process. Stages are meant to run side by side, so the default is low.
N_JOBS = int(os.environ.get("DIABETES_N_JOBS", "2"))
SCREENING_RECALL = 0.80

NUMERIC = ["BMI", "MentHlth", "PhysHlth"]
ORDINAL = ["GenHlth", "Age", "Education", "Income"]
BINARY = [
    "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke", "HeartDiseaseorAttack",
    "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
    "NoDocbcCost", "DiffWalk", "Sex",
]  # fmt: skip
FEATURES = BINARY + ORDINAL + NUMERIC
# Columns the original notebook removed after looking at the full dataset.
LEGACY_DROPPED = ["Fruits", "NoDocbcCost", "AnyHealthcare"]
