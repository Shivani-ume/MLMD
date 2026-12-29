import joblib
import pandas as pd
 
from sklearn.datasets import load_breast_cancer
 
 
# STEP 1: Load Saved Model
 
print("Loading PCA-based Model...")
 
model = joblib.load("pca_breast_cancer_model.joblib")
 
print("Model Loaded Successfully!")
 
 
# STEP 2: Load Breast Cancer Dataset
 
dataset = load_breast_cancer()
 
X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)
 
 
# STEP 3: Select Sample Input
 
sample_input = X.iloc[[0]].copy()
 
print("\\nSample Input Shape:", sample_input.shape)
 
 
# STEP 4: Perform Prediction
 
prediction = model.predict(sample_input)
 
probabilities = model.predict_proba(sample_input)
 
# Dataset class labels:
# 0 = Malignant
# 1 = Benign
 
if prediction[0] == 0:
    result = "Malignant"
else:
    result = "Benign"
 
 
# STEP 5: Display Prediction
 
print("\\nPREDICTION RESULT")
print("-" * 40)
 
print("Predicted Class:", result)
 
print("\\nPrediction Probabilities:")
 
for class_index, class_name in enumerate(
    dataset.target_names
):
    print(
        class_name.capitalize() + ":",
        round(probabilities[0][class_index], 4)
    )
 
print("\\nPrediction Completed Successfully!")
