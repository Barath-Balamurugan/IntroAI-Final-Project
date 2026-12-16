# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        paths = [
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv"
        ]
        for p in paths:
            if Path(p).exists():
                path = p
                break
        else:
            raise FileNotFoundError("No suitable dataset found.")

    if not Path(path).exists():
        raise FileNotFoundError(f"Specified path does not exist: {path}")
    
    with open(path) as f:
        first_line = f.readline()
    if ";" in first_line:
        sep = ";"
    else:
        sep = ","

    return pd.read_csv(path, sep=sep)
    


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    df = load_data()
    return {
        "mean_G3": df["G3"].mean(),
        "median_absences": df["absences"].median()
    }
    

def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    df = load_data()
    return df.corr(numeric_only=True)

def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    df = df.copy()
    df["at_risk"] = (df["G3"] < 10).astype(int)
    df = df.drop(columns=["G1", "G2", "G3"])

    df = pd.get_dummies(df, drop_first=True)

    df = df.fillna(df.median())

    numeric_cols = df.select_dtypes(include=["number"]).columns.drop("at_risk")
    df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].min()) / (df[numeric_cols].max() - df[numeric_cols].min())

    return df

# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import MinMaxScaler
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    columns = list(X_train.columns)
    preprocessor = ColumnTransformer([("scale", MinMaxScaler(), columns)])
    
    classifier = GradientBoostingClassifier(random_state=42)
    
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])
    
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        
    def gini(self, y):
        p = sum(y) / len(y)
        return 1 - p * p - (1 - p) * (1 - p)
    
    def build(self, X, y, depth):
        if sum(y) > len(y) / 2:
            majority = 1
        else:
            majority = 0

        if self.gini(y) == 0 or depth == self.max_depth:
            return {"label": majority}

        best_col = None
        best_threshold = None
        best_score = self.gini(y)
        for col in range(X.shape[1]):
            for threshold in set(X[:, col]):
                left = X[:, col] <= threshold
                right = X[:, col] > threshold
                if sum(left) == 0 or sum(right) == 0:
                    continue
                score = (sum(left) * self.gini(y[left]) + sum(right) * self.gini(y[right])) / len(y)
                if score < best_score:
                    best_score = score
                    best_col = col
                    best_threshold = threshold

        if best_col is None:
            return {"label": majority}

        left = X[:, best_col] <= best_threshold
        right = X[:, best_col] > best_threshold
        return {"col": best_col, "threshold": best_threshold,
                "left": self.build(X[left], y[left], depth + 1),
                "right": self.build(X[right], y[right], depth + 1)}

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        self.tree = self.build(np.array(X, dtype=float), np.array(y), 0)

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        predictions = []
        for row in np.array(X, dtype=float):
            node = self.tree
            while "left" in node:
                if row[node["col"]] <= node["threshold"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node["label"])
        return predictions


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.array(X, dtype=float)
        y = np.array(y)

        if self.sample_size is None:
            size = len(X)
        else:
            size = self.sample_size

        rng = np.random.RandomState(self.random_state)
        self.trees = []
        for i in range(self.n_estimators):
            rows = rng.choice(len(X), size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[rows], y[rows])
            self.trees.append(tree)

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        all_preds = []
        for tree in self.trees:
            all_preds.append(tree.predict(X))

        predictions = []
        for i in range(len(X)):
            votes = 0
            for preds in all_preds:
                votes = votes + preds[i]
            if votes > len(self.trees) / 2:
                predictions.append(1)
            else:
                predictions.append(0)
        return predictions
