"""Classify variable-star type from the extracted features.

A random forest on a 12k by 12 table is not big data - it fits in memory
and trains in a second or two on one core. So the interesting question is
not "how do I fit this on a cluster" but "where does Dask actually help on
a problem this size". The answer is the search: cross-validated grid
search is a pile of independent fits, and that pile is what fans out.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from .features import FEATURE_NAMES

# the four SDSS/2MASS colours the LINEAR catalogue ships per star
COLOUR_FEATURES = ["ug", "gi", "iK", "JK"]
ALL_FEATURES = FEATURE_NAMES + COLOUR_FEATURES


def load_features(path, features=FEATURE_NAMES):
    """Return (X, y, df). X is the feature matrix for the chosen columns,
    y the string labels. Pass features=ALL_FEATURES to add the colours."""
    df = pd.read_csv(path).set_index("star_id")
    X = df[features].values
    y = df["label"].values
    return X, y, df


def split(X, y, test_size=0.25, seed=42):
    return train_test_split(X, y, test_size=test_size,
                            random_state=seed, stratify=y)


def make_rf(n_estimators=300, max_depth=None, seed=42):
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        n_jobs=-1,
        random_state=seed,
    )


def param_grid():
    """A small grid - 4 x 3 x 2 = 24 points, 5-fold each, so 120 fits."""
    return {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [6, 12, None],
        "min_samples_leaf": [1, 5],
    }


def importances(model):
    """Feature importances as a sorted Series."""
    return pd.Series(model.feature_importances_,
                     index=FEATURE_NAMES).sort_values(ascending=False)
