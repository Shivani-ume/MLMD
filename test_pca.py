import pandas as pd
import numpy as np
import pytest
 
from sklearn.datasets import load_breast_cancer
 
from pca_pipeline import (
    StrictDataValidator,
    create_pca_pipeline
)
 
 
# FIXTURE: Sample Dataset
 
@pytest.fixture
def sample_data():
 
    dataset = load_breast_cancer()
 
    return pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )
 
 
# TEST 1: Valid Data
 
def test_valid_data(sample_data):
 
    validator = StrictDataValidator()
 
    validator.fit(sample_data)
 
    result = validator.transform(sample_data)
 
    assert result.shape == sample_data.shape
 
 
# TEST 2: Invalid Data Type
 
def test_invalid_data_type():
 
    data = pd.DataFrame({
        "Age": [20, 25, 30],
        "Income": [20000, "Invalid", 40000]
    })
 
    validator = StrictDataValidator()
 
    with pytest.raises(TypeError):
        validator.fit(data)
 
 
# TEST 3: Missing Values
 
def test_missing_values():
 
    data = pd.DataFrame({
        "Age": [20, 25, np.nan],
        "Income": [20000, 30000, 40000]
    })
 
    validator = StrictDataValidator()
 
    with pytest.raises(ValueError):
        validator.fit(data)
 
 
# TEST 4: Infinite Values
 
def test_infinite_values():
 
    data = pd.DataFrame({
        "Age": [20, 25, np.inf],
        "Income": [20000, 30000, 40000]
    })
 
    validator = StrictDataValidator()
 
    with pytest.raises(ValueError):
        validator.fit(data)
 
 
# TEST 5: Duplicate Columns
 
def test_duplicate_columns():
 
    data = pd.DataFrame(
        [[20, 20000], [25, 30000]],
        columns=["Age", "Age"]
    )
 
    validator = StrictDataValidator()
 
    with pytest.raises(ValueError):
        validator.fit(data)
 
 
# TEST 6: PCA Pipeline Execution
 
def test_pipeline_execution(sample_data):
 
    pipeline = create_pca_pipeline()
 
    result = pipeline.fit_transform(sample_data)
 
    assert result.shape[0] == sample_data.shape[0]
    assert result.shape[1] < sample_data.shape[1]
 
 
# TEST 7: Variance Preservation
 
def test_variance_preservation(sample_data):
 
    pipeline = create_pca_pipeline()
 
    pipeline.fit(sample_data)
 
    pca = pipeline.named_steps["pca"]
 
    variance = sum(pca.explained_variance_ratio_)
 
    assert variance >= 0.95
 
 
# TEST 8: Pipeline Components
 
def test_pipeline_components():
 
    pipeline = create_pca_pipeline()
 
    assert "validator" in pipeline.named_steps
    assert "scaler" in pipeline.named_steps
    assert "pca" in pipeline.named_steps
