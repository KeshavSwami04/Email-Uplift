"""Data loading, train/test splitting, and sklearn preprocessing pipelines."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"

FEATURE_COLS = ["recency", "history", "mens", "womens", "zip_code", "newbie", "channel"]
SCALE_COLS = ["recency", "history"]
BINARY_COLS = ["mens", "womens", "newbie"]
CAT_COLS = ["zip_code", "channel"]


def load_hillstrom(path: str = DATA_PATH) -> pd.DataFrame:
    """Load the Hillstrom email experiment CSV."""
    return pd.read_csv(path)


def split_three_arms(
    df: pd.DataFrame,
    test_size: float = 0.30,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the full 3-arm dataset before any treatment-arm selection."""
    strat_key = df["segment"] + "_" + df["visit"].astype(str)
    return train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_key,
    )


def prepare_arm_data(
    train_all: pd.DataFrame,
    test_all: pd.DataFrame,
    email_arm: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series, pd.Series]:
    """Filter train_all and test_all to one email arm (1) vs No E-Mail (0)."""
    train_df = train_all[train_all["segment"].isin([email_arm, "No E-Mail"])].copy()
    test_df = test_all[test_all["segment"].isin([email_arm, "No E-Mail"])].copy()

    train_df["treatment"] = (train_df["segment"] == email_arm).astype(int)
    test_df["treatment"] = (test_df["segment"] == email_arm).astype(int)

    return (
        train_df[FEATURE_COLS],
        train_df["visit"],
        train_df["treatment"],
        test_df[FEATURE_COLS],
        test_df["visit"],
        test_df["treatment"],
    )


def make_preprocessor(include_treatment: bool = False) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for use inside sklearn Pipelines."""
    binary = BINARY_COLS + (["treatment"] if include_treatment else [])
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), SCALE_COLS),
            ("binary", "passthrough", binary),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ]
    )
