
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# STEP 4: LOAD IRIS DATASET

iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["target"] = iris.target

print("First 5 Records:")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nFlower Names:", iris.target_names)

print("\nMissing Values:")
print(df.isnull().sum())


# STEP 5: SEPARATE INPUT AND OUTPUT

X = df.drop("target", axis=1)
y = df["target"]


# STEP 6: TRAIN TEST SPLIT (80:20)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# STEP 7: FEATURE SCALING

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed!")


# STEP 8: LOGISTIC REGRESSION

lr_model = LogisticRegression(max_iter=200)

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)

print("\nLogistic Regression Completed!")


# STEP 9: DECISION TREE

dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train_scaled, y_train)

dt_pred = dt_model.predict(X_test_scaled)

print("Decision Tree Completed!")


# STEP 10: MODEL EVALUATION

def evaluate_model(y_test, y_pred, name):

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="weighted"
    )

    recall = recall_score(
        y_test, y_pred, average="weighted"
    )

    f1 = f1_score(
        y_test, y_pred, average="weighted"
    )

    print("\n", name)
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    ))

    return [accuracy, precision, recall, f1]


lr_results = evaluate_model(
    y_test, lr_pred, "Logistic Regression"
)

dt_results = evaluate_model(
    y_test, dt_pred, "Decision Tree"
)


# STEP 11: COMPARISON TABLE

results = pd.DataFrame(
    [lr_results, dt_results],
    columns=["Accuracy", "Precision", "Recall", "F1 Score"],
    index=["Logistic Regression", "Decision Tree"]
)

print("\nMODEL COMPARISON:")
print(results.round(4))


# STEP 12: PERFORMANCE GRAPH

results.plot(kind="bar", figsize=(10, 5))

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# STEP 13: CONFUSION MATRIX

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    confusion_matrix(y_test, lr_pred),
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=axes[0]
)

axes[0].set_title("Logistic Regression")

sns.heatmap(
    confusion_matrix(y_test, dt_pred),
    annot=True,
    fmt="d",
    cmap="Greens",
    ax=axes[1]
)

axes[1].set_title("Decision Tree")

plt.tight_layout()
plt.show()
