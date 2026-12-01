import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

lines = []


def show(text=""):
    """Print a line and remember it for the results file."""
    print(text)
    lines.append(str(text))


# Load the data (semicolon separated) and choose inputs
df = pd.read_csv("bank.csv", sep=";")
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 80% train / 20% test, stratified
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
show(f"Dataset rows: {len(df)}")
show(f"Train/test rows: {len(X_train)} / {len(X_test)}")

# Preprocessing + KNN (k = 3) in one pipeline
preprocessing = ColumnTransformer(
    [
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ]
)
knn = Pipeline(
    [
        ("prepare", preprocessing),
        ("model", KNeighborsClassifier(n_neighbors=3)),
    ]
)
knn.fit(X_train, y_train)

# Evaluate
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

show("")
show("KNN (n_neighbors=3)")
show("Confusion matrix (rows = actual, columns = predicted; order: no, yes):")
show(confusion_matrix(y_test, predicted))
show(f"Precision: {precision_score(y_test, predicted, zero_division=0):.3f}")
show(f"Recall: {recall_score(y_test, predicted, zero_division=0):.3f}")
show(f"F1-score: {f1_score(y_test, predicted, zero_division=0):.3f}")
show(f"ROC-AUC: {roc_auc_score(y_test, probability):.3f}")

# Meaning of the two kinds of mistakes
show("")
show(
    "False positive: the model says the client will subscribe but the client does not, "
    "so the bank wastes a call and marketing effort."
)
show(
    "False negative: the model says the client will not subscribe but the client would "
    "have, so the bank misses a real deposit customer."
)

with open("task1_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved task1_results.txt")
