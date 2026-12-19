
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class StrictDataValidator:
    """Validates input data before PCA processing."""

    def validate(self, X):
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2:
            raise ValueError("Input must be a 2D array.")

        if X.shape[0] < 2:
            raise ValueError("At least two samples are required.")

        if X.shape[1] < 1:
            raise ValueError("At least one feature is required.")

        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinite values.")

        if np.any(np.var(X, axis=0) == 0):
            raise ValueError("Input contains constant features.")

        return X


class PCAPipeline:
    """Standardization and PCA pipeline."""

    def __init__(self, n_components=0.95):
        self.n_components = n_components
        self.validator = StrictDataValidator()
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)

    def fit_transform(self, X):
        X = self.validator.validate(X)

        X_scaled = self.scaler.fit_transform(X)

        X_pca = self.pca.fit_transform(X_scaled)

        return X_pca

    def transform(self, X):
        X = self.validator.validate(X)

        X_scaled = self.scaler.transform(X)

        return self.pca.transform(X_scaled)

    def explained_variance(self):
        return self.pca.explained_variance_ratio_
