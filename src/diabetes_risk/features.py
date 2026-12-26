"""Row-wise feature engineering.

Every feature uses only values of its own row and fixed clinical constants. Nothing is
estimated from the data, so these transformations cannot leak information between rows.
"""

import pandas as pd

ENGINEERED = [
    "CardioMetabolicCount", "Obese", "AgeXBMI", "GenHlthXBMI", "GenHlthXAge",
    "UnhealthyDays", "HealthyHabits", "SocioEconomic",
]  # fmt: skip


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    return X.assign(
        CardioMetabolicCount=X["HighBP"] + X["HighChol"] + X["Stroke"] + X["HeartDiseaseorAttack"],
        Obese=(X["BMI"] >= 30).astype("int16"),
        AgeXBMI=X["Age"] * X["BMI"],
        GenHlthXBMI=X["GenHlth"] * X["BMI"],
        GenHlthXAge=X["GenHlth"] * X["Age"],
        UnhealthyDays=(X["MentHlth"] + X["PhysHlth"]).clip(upper=30),
        HealthyHabits=X["PhysActivity"] + X["Fruits"] + X["Veggies"],
        SocioEconomic=X["Education"] + X["Income"],
    )
