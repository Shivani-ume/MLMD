import pandas as pd
import numpy as np
 
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
 
 
# STEP 1: Strict Data Validator
 
class StrictDataValidator(BaseEstimator, TransformerMixin):
 
    def validate_data(self, X):
 
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a Pandas DataFrame")
 
        if not X.columns.is_unique:
            raise ValueError("Duplicate columns detected")
 
        if not all(
            pd.api.types.is_numeric_dtype(dtype)
            for dtype in X.dtypes
        ):
            raise TypeError("Only numerical data is allowed")
 
        if X.isnull().values.any():
            raise ValueError("Missing values detected")
 
        if not np.isfinite(X.to_numpy()).all():
            raise ValueError("Infinite values detected")
 
    def fit(self, X, y=None):
 
        self.validate_data(X)
        self.feature_names_in_ = X.columns.tolist()
 
        return self
 
    def transform(self, X):
 
        self.validate_data(X)
 
        if X.columns.tolist() != self.feature_names_in_:
            raise ValueError("Input columns do not match training data")
 
        return X
 
 
# STEP 2: Create PCA Pipeline
 
def create_pca_pipeline():
 
    pipeline = Pipeline([
        ("validator", StrictDataValidator()),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95))
    ])
 
    return pipeline
 
 
# STEP 3: Execute Pipeline
 
if __name__ == "__main__":
 
    from sklearn.datasets import load_breast_cancer
 
    dataset = load_breast_cancer()
 
    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )
 
    print("Original Dataset Shape:", X.shape)
 
    pipeline = create_pca_pipeline()
 
    reduced_data = pipeline.fit_transform(X)
 
    pca = pipeline.named_steps["pca"]
 
    print("\\nPCA Pipeline Executed Successfully!")
 
    print("Original Features:", X.shape[1])
    print("Reduced Features:", reduced_data.shape[1])
 
    variance = sum(pca.explained_variance_ratio_)
 
    print("Variance Preserved:",
          round(variance * 100, 2), "%")
 
    output = pd.DataFrame(
        reduced_data,
        columns=[
            f"PC{i+1}" for i in range(reduced_data.shape[1])
        ]
    )
 
    output.to_csv("pca_output.csv", index=False)
 
    print("\\nTransformed Data:")
    print(output.head())
 
    print("\\nSaved pca_output.csv")
