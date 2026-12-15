
import joblib
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, f1_score


# MLflow configuration
mlflow.set_tracking_uri("sqlite:////mlflow/mlflow.db")
mlflow.set_experiment("Iris_Classification")


# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create model (your original model)
model = OneVsRestClassifier(
    LogisticRegression(max_iter=1000)
)


# Start MLflow experiment
with mlflow.start_run():

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    predictions = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")

    # Log parameters
    mlflow.log_param("model", "OneVsRestClassifier")
    mlflow.log_param("classifier", "LogisticRegression")
    mlflow.log_param("max_iter", 1000)
    mlflow.log_param("test_size", 0.2)
    mlflow.log_param("random_state", 42)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)

    # Save model locally
    joblib.dump(model, "model.joblib")

    # Log model artifact
    mlflow.sklearn.log_model(
        model,
        artifact_path="model"
    )

    # Register model
    model_uri = "runs:/" + mlflow.active_run().info.run_id + "/model"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name="Iris_Classification_Model"
    )

    print("Model trained successfully!")
    print("Accuracy:", accuracy)
    print("F1 Score:", f1)
    print("Registered version:", registered_model.version)
