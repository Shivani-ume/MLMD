
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline


def create_pipeline():
    """Create a reusable scaling and PCA pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95))
    ])


def run_pca():
    # Load dataset
    data = load_breast_cancer()

    X = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    print("Original Dataset Shape:", X.shape)

    # Create and execute PCA pipeline
    pipeline = create_pipeline()
    X_pca = pipeline.fit_transform(X)

    print("Reduced Dataset Shape:", X_pca.shape)

    # Explained variance
    pca = pipeline.named_steps["pca"]

    print(
        "Explained Variance Ratio:",
        pca.explained_variance_ratio_
    )

    print(
        "Total Explained Variance:",
        pca.explained_variance_ratio_.sum()
    )

    # Save output
    df = pd.DataFrame(X_pca)
    df.to_csv("pca_output.csv", index=False)

    print("PCA output saved successfully.")

    return pipeline, X_pca


if __name__ == "__main__":
    run_pca()


