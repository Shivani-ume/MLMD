import pandas as pd
import numpy as np
import pytest

from sklearn.datasets import load_breast_cancer

from pca_pipeline import (
    StrictDataValidator,
    create_pipeline
)


@pytest.fixture
def sample_data():

    dataset = load_breast_cancer()

    return pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )


@pytest.fixture
def pipeline():

    return create_pipeline()


# TEST 1: Check whether valid data is accepted

def test_valid_data(sample_data):

    validator = StrictDataValidator()

    validator.fit(sample_data)

    result = validator.transform(sample_data)

    assert result.shape == sample_data.shape


# TEST 2: Reject non-numerical data

def test_invalid_data_type():

    data = pd.DataFrame({
        "Age": [20, 25, 30],
        "Income": [20000, "Invalid", 40000]
    })

    validator = StrictDataValidator()

    with pytest.raises(TypeError):
        validator.fit(data)


# TEST 3: Reject missing values

def test_missing_values():

    data = pd.DataFrame({
        "Age": [20, 25, np.nan],
        "Income": [20000, 30000, 40000]
    })

    validator = StrictDataValidator()

    with pytest.raises(ValueError):
        validator.fit(data)


# TEST 4: Reject infinite values

def test_infinite_values():

    data = pd.DataFrame({
        "Age": [20, 25, np.inf],
        "Income": [20000, 30000, 40000]
    })

    validator = StrictDataValidator()

    with pytest.raises(ValueError):
        validator.fit(data)


# TEST 5: Check pipeline execution

def test_pipeline_execution(sample_data, pipeline):

    result = pipeline.fit_transform(sample_data)

    assert result.shape[0] == sample_data.shape[0]
    assert result.shape[1] < sample_data.shape[1]


# TEST 6: Verify 95% variance preservation

def test_variance_preservation(sample_data, pipeline):

    pipeline.fit(sample_data)

    pca = pipeline.named_steps["pca"]

    variance = np.sum(pca.explained_variance_ratio_)

    assert variance >= 0.95


# TEST 7: Check pipeline components

def test_pipeline_components(pipeline):

    assert "validator" in pipeline.named_steps
    assert "scaler" in pipeline.named_steps
    assert "pca" in pipeline.named_steps
