
import os
import argparse
import joblib
import pandas as pd

from pca_pipeline import StrictDataValidator, PCAPipeline


def train_pca(input_file, output_dir, n_components=0.95):
    os.makedirs(output_dir, exist_ok=True)

    print("Loading dataset...")

    if input_file.endswith(".csv"):
        df = pd.read_csv(input_file)
    elif input_file.endswith((".xlsx", ".xls")):
        df = pd.read_excel(input_file)
    else:
        raise ValueError("Unsupported file format.")

    print("Dataset shape:", df.shape)

    # Keep numerical features only
    X = df.select_dtypes(include=["number"])

    if X.empty:
        raise ValueError("No numerical columns found in dataset.")

    # Validate data
    validator = StrictDataValidator()
    X_validated = validator.validate(X.values)

    print("Data validation successful.")

    # Train PCA
    pipeline = PCAPipeline(n_components=n_components)

    print("Training PCA...")

    X_transformed = pipeline.fit_transform(X_validated)

    print("PCA training completed.")

    # Save transformed data
    transformed_df = pd.DataFrame(
        X_transformed,
        columns=[
            f"PC{i + 1}"
            for i in range(X_transformed.shape[1])
        ]
    )

    transformed_path = os.path.join(
        output_dir,
        "pca_transformed.csv"
    )

    transformed_df.to_csv(transformed_path, index=False)

    # Save PCA pipeline
    model_path = os.path.join(
        output_dir,
        "pca_model.joblib"
    )

    joblib.dump(pipeline, model_path)

    # Save explained variance
    variance = pipeline.explained_variance()

    variance_df = pd.DataFrame({
        "Principal_Component": [
            f"PC{i + 1}" for i in range(len(variance))
        ],
        "Explained_Variance_Ratio": variance
    })

    variance_path = os.path.join(
        output_dir,
        "explained_variance.csv"
    )

    variance_df.to_csv(variance_path, index=False)

    print("\nTraining Results")
    print("-------------------------")
    print("Original features:", X.shape[1])
    print("PCA components:", X_transformed.shape[1])
    print("Explained variance:", variance.sum())

    print("\nSaved files:")
    print(transformed_path)
    print(model_path)
    print(variance_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train PCA model"
    )

    parser.add_argument(
        "--input",
        type=str,
        default="data.csv",
        help="Input CSV or Excel dataset"
    )

    parser.add_argument(
        "--output",
        type=str,
        default="pca_output",
        help="Output directory"
    )

    parser.add_argument(
        "--components",
        type=float,
        default=0.95,
        help="PCA explained variance target (0 to 1)"
    )

    args = parser.parse_args()

    train_pca(
        input_file=args.input,
        output_dir=args.output,
        n_components=args.components
    )
