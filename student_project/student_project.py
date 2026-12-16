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
from sklearn.compose import ColumnTransformer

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
    
    if path is not None:
        file = path
    else:
        for file in [
            "student-mat-mini.csv",
            "datasets/student-mat-mini.csv",
            "datasets/student-mat.csv",
            "student-mat.csv"
        ]:
            if os.path.exists(file):
                break
        else:
            # Helpful explicit error rather than returning None
            raise FileNotFoundError(
                "Could not find dataset file, ensure at least one exists:\n"
                "1. student-mat-mini.csv\n"
                "2. datasets/student-mat-mini.csv\n"
                "3. datasets/student-mat.csv\n"
                "4. student-mat.csv"
            )
    
        # Students should implement the loading logic described above.
        with open(file, 'r') as f:
            first_line = f.readline()
        if ";" in first_line:
            separator = ";"          # UCI full dataset
        else:
            separator = ","          # mini dataset
    
        return pd.read_csv(file, sep=separator)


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
    processed_df = df.copy()
    
    # Create target column
    processed_df['at_risk'] = (processed_df['G3'] < 10).astype(int)
    
    # Drop grade columns
    processed_df.drop(columns=['G1', 'G2', 'G3'], inplace=True)
    
    # Impute
    for col in processed_df.columns:
        if not pd.api.types.is_numeric_dtype(processed_df[col]):
            most_common = processed_df[col].mode()[0]
            processed_df[col] = processed_df[col].fillna(most_common, inplace=True)
        else:
            median_value = processed_df[col].median()
            processed_df[col].fillna(median_value, inplace=True)
    
    # Scale numeric columns to [0,1] range
    for col in processed_df.select_dtypes(include=[np.number]).columns:
        min = processed_df[col].min()
        max = processed_df[col].max()
        if max == min:
            processed_df[col] = 0
        else:
            processed_df[col] = (processed_df[col] - min) / (max - min)
    
    # Encode categorical variables (one-hot)
    processed_df = pd.get_dummies(processed_df, drop_first=True)
        
    return processed_df  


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
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline([("classifier", GradientBoostingClassifier())])
    # The correct implementation should construct and include a named "preprocessor"
    preprocessor = ColumnTransformer(transformers=[("all", "passthrough", X_train.columns)])
    classifier = GradientBoostingClassifier(random_state=42)
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])
    
    # and call model.fit(X_train, y_train) before returning.
    pipeline.fit(X_train, y_train) 
    return pipeline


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

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        if y is None or len(y) == 0:
            raise ValueError("DecisionTree.fit error: empty labels")

        if self.max_depth is not None and self.max_depth <= 0:
            raise ValueError("DecisionTree.fit error: max_depth must be a positive integer or None")

        X = np.asarray(X)
        y = np.asarray(y)
        self.tree = self._build(X, y, depth=0)

    def _leaf(self, y):
        return {"leaf": True, "prediction": Counter(y).most_common(1)[0][0]}

    def _build(self, X, y, depth):
        if self.max_depth is not None and depth >= self.max_depth:
            return self._leaf(y)

        if len(set(y)) == 1:
            return {"leaf": True, "prediction": y[0]}

        if len(X) < 2:
            return self._leaf(y)

        split = self.best_split(X, y)
        if split is None:
            return self._leaf(y)

        mask = np.asarray(split["mask"], dtype=bool)
        return {
            "leaf": False,
            "column": split["column"],
            "cutoff": split["cutoff"],
            "left": self._build(X[mask], y[mask], depth + 1),
            "right": self._build(X[~mask], y[~mask], depth + 1),
        }

    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        if self.tree is None:
            raise ValueError("DecisionTree.predict error: called before fit()")

        X = np.asarray(X)
        predictions = []
        for i in range(len(X)):
            node = self.tree
            while not node["leaf"]:
                if X[i, node["column"]] <= node["cutoff"]:
                    node = node["left"]
                else:
                    node = node["right"]
            predictions.append(node["prediction"])
        return np.array(predictions)
    
    def gini(self, y):
        """Compute Gini impurity for set of labels y."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        return 1.0 - np.sum(probabilities ** 2)

    def best_split(self, X, y):
        """Find the best split for the data X, y using Gini impurity."""
        n_rows, n_columns = X.shape
        parent = self.gini(y)
        best_gain = 0.0
        best = None

        for column in range(n_columns):
            values = np.unique(X[:, column])
            for cutoff in values[:-1]:
                mask = X[:, column] <= cutoff
                if mask.all() or not mask.any():
                    continue
                n_left = np.sum(mask)
                n_right = n_rows - n_left
                weighted = (n_left / n_rows) * self.gini(y[mask]) + (n_right / n_rows) * self.gini(y[~mask])
                gain = parent - weighted
                if gain > best_gain:
                    best_gain = gain
                    best = {"column": column, "cutoff": cutoff, "mask": mask}

        return best
        
        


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
        if self.sample_size is None:
            self.sample_size = len(X)

        np.random.seed(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            indices = np.random.choice(len(X), size=self.sample_size, replace=True)
            X_sample = X[indices]
            y_sample = y[indices]
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        predictions = np.array([tree.predict(X) for tree in self.trees])
        return np.apply_along_axis(lambda x: np.bincount(x.astype(int)).argmax(), axis=0, arr=predictions)