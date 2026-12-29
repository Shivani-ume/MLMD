import pandas as pd
import joblib
 
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
 
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
 
from sklearn.metrics import accuracy_score, f1_score
 
from pca_pipeline import StrictDataValidator
 
 
# STEP 1: Load Dataset
 
print("Loading Breast Cancer Dataset...")
 
dataset = load_breast_cancer()
 
X = pd.DataFrame(
    dataset.data,
    columns=dataset.feature_names
)
 
y = pd.Series(dataset.target)
 
print("Dataset Shape:", X.shape)
 
 
# STEP 2: Split Dataset
 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
 
print("\\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))
 
 
# STEP 3: Define Models and Parameters
 
models = {
 
    "Logistic Regression": (
        LogisticRegression(max_iter=5000),
        {"model__C": [0.1, 1, 10]}
    ),
 
    "KNN": (
        KNeighborsClassifier(),
        {"model__n_neighbors": [3, 5, 7]}
    ),
 
    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {"model__max_depth": [3, 5, 10]}
    ),
 
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {"model__n_estimators": [100, 200]}
    ),
 
    "SVM": (
        SVC(probability=True),
        {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["linear", "rbf"]
        }
    )
}
 
 
# STEP 4: Train Models Using PCA
 
best_model = None
best_score = 0
best_name = ""
 
print("\\nStarting Model Training...\\n")
 
for name, (classifier, parameters) in models.items():
 
    pipeline = Pipeline([
        ("validator", StrictDataValidator()),
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("model", classifier)
    ])
 
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        cv=5,
        scoring="f1",
        n_jobs=-1
    )
 
    print("Training:", name)
 
    grid_search.fit(X_train, y_train)
 
    print("Cross Validation F1:",
          round(grid_search.best_score_, 4))
 
    print("Best Parameters:", grid_search.best_params_)
 
    if grid_search.best_score_ > best_score:
 
        best_score = grid_search.best_score_
        best_model = grid_search.best_estimator_
        best_name = name
 
    print("-" * 45)
 
 
# STEP 5: Evaluate Best Model
 
print("\\nBEST MODEL:", best_name)
 
predictions = best_model.predict(X_test)
 
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions)
 
print("\\nMODEL EVALUATION")
 
print("Accuracy:", round(accuracy, 4))
print("F1 Score:", round(f1, 4))
 
 
# STEP 6: Display PCA Results
 
pca = best_model.named_steps["pca"]
 
print("\\nPCA RESULTS")
 
print("Original Features:", X.shape[1])
print("Reduced Features:", pca.n_components_)
 
variance = sum(pca.explained_variance_ratio_)
 
print("Variance Preserved:",
      round(variance * 100, 2), "%")
 
 
# STEP 7: Save Best Model
 
joblib.dump(
    best_model,
    "pca_breast_cancer_model.joblib"
)
 
print("\\nBest model saved successfully!")
print("File: pca_breast_cancer_model.joblib")
 
print("\\nTRAINING COMPLETED!")
