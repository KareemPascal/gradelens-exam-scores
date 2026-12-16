"""Load the student table and describe its columns."""

import pandas as pd

TARGET = "Exam_Score"

NUMERIC = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores", "Tutoring_Sessions", "Physical_Activity"]

# Lowest to highest, so that one weight per column can describe each step.
LEVELS = {
    "Parental_Involvement": ["Low", "Medium", "High"],
    "Access_to_Resources": ["Low", "Medium", "High"],
    "Motivation_Level": ["Low", "Medium", "High"],
    "Family_Income": ["Low", "Medium", "High"],
    "Teacher_Quality": ["Low", "Medium", "High"],
    "Peer_Influence": ["Negative", "Neutral", "Positive"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Distance_from_Home": ["Far", "Moderate", "Near"],
    "Extracurricular_Activities": ["No", "Yes"],
    "Internet_Access": ["No", "Yes"],
    "Learning_Disabilities": ["No", "Yes"],
    "School_Type": ["Private", "Public"],
    "Gender": ["Female", "Male"],
}


def load(path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    return df.drop(columns=TARGET), df[TARGET]


def encode(x: pd.DataFrame) -> pd.DataFrame:
    """Every column as a number: 0, 1, 2 for ordered levels. Missing stays missing."""
    out = x[NUMERIC].astype(float)
    for column, levels in LEVELS.items():
        unknown = set(x[column].dropna()) - set(levels)
        if unknown:
            raise ValueError(f"Unexpected values in {column}: {sorted(unknown)}")
        out[column] = x[column].map({level: i for i, level in enumerate(levels)}).astype(float)
    return out
