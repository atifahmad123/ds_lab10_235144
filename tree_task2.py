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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

lines = []


def show(text=""):
    """Print a line and remember it for the results file."""
    print(text)
    lines.append(str(text))


# Load the data and choose inputs
df = pd.read_csv("bank.csv", sep=";")
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
show(f"Dataset rows: {len(df)}")
show(f"Train/test rows: {len(X_train)} / {len(X_test)}")


def run_tree(depth):
    """Train a Decision Tree of the given depth and return its scores."""
    preprocessing = ColumnTransformer(
        [
            ("numbers", StandardScaler(), numeric),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    tree = Pipeline(
        [
            ("prepare", preprocessing),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
        ]
    )
    tree.fit(X_train, y_train)

    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]
    scores = {
        "cm": confusion_matrix(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "auc": roc_auc_score(y_test, probability),
    }

    show("")
    show(f"Decision Tree (max_depth={depth})")
    show("Confusion matrix (rows = actual, columns = predicted; order: no, yes):")
    show(scores["cm"])
    show(f"Precision: {scores['precision']:.3f}")
    show(f"Recall: {scores['recall']:.3f}")
    show(f"F1-score: {scores['f1']:.3f}")
    show(f"ROC-AUC: {scores['auc']:.3f}")
    return scores


depth4 = run_tree(4)
depth8 = run_tree(8)

# Comparison table
show("")
show("Comparison")
show("depth | F1-score | ROC-AUC")
show(f"4     | {depth4['f1']:.3f}    | {depth4['auc']:.3f}")
show(f"8     | {depth8['f1']:.3f}    | {depth8['auc']:.3f}")

# One-sentence conclusion decided by the actual numbers
if round(depth8["f1"], 3) > round(depth4["f1"], 3):
    show(f"Depth 8 has the better test F1 ({depth8['f1']:.3f} vs {depth4['f1']:.3f}).")
elif round(depth4["f1"], 3) > round(depth8["f1"], 3):
    show(f"Depth 4 has the better test F1 ({depth4['f1']:.3f} vs {depth8['f1']:.3f}).")
else:
    better_auc = 8 if depth8["auc"] > depth4["auc"] else 4
    show(
        f"Neither depth has a better test F1 (both {depth4['f1']:.3f}, because the tree "
        f"predicts almost every client as 'no'), although depth {better_auc} has the "
        f"higher ROC-AUC ({max(depth4['auc'], depth8['auc']):.3f} vs "
        f"{min(depth4['auc'], depth8['auc']):.3f})."
    )

with open("task2_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved task2_results.txt")
