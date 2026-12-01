import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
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
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})
show(f"Dataset rows: {len(df)}")

# 60% train / 20% validation / 20% test, all stratified
X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=42, stratify=y_rest
)
show(f"Train/validation/test rows: {len(X_train)} / {len(X_val)} / {len(X_test)}")


def preprocessing():
    """Same encoding and scaling steps for every candidate."""
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])


def make_pipeline(model):
    return Pipeline([("prepare", preprocessing()), ("model", model)])


# Six candidates
candidates = []
for k in [3, 5, 9]:
    candidates.append((f"KNN (n_neighbors={k})", "KNN", f"n_neighbors={k}",
                       make_pipeline(KNeighborsClassifier(n_neighbors=k))))
for d in [3, 5, 8]:
    candidates.append((f"Decision Tree (max_depth={d})", "Decision Tree", f"max_depth={d}",
                       make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42))))

# Train on the training part, score on the validation part
show("")
show("Validation F1-scores (training on 60%, validating on 20%):")
best = None
for label, family, setting, pipe in candidates:
    pipe.fit(X_train, y_train)
    val_f1 = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    show(f"{label}: {val_f1:.3f}")
    if best is None or val_f1 > best[0]:
        best = (val_f1, label, family, setting, pipe)

best_f1, best_label, best_family, best_setting, best_pipe = best
show("")
show(f"Chosen classifier: {best_family}")
show(f"Selected setting: {best_setting} (validation F1 = {best_f1:.3f})")

# Final check on the untouched test data (only the chosen pipeline)
predicted = best_pipe.predict(X_test)
probability = best_pipe.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)
tn, fp, fn, tp = cm.ravel()
precision = precision_score(y_test, predicted, zero_division=0)
recall = recall_score(y_test, predicted, zero_division=0)
f1 = f1_score(y_test, predicted, zero_division=0)
auc = roc_auc_score(y_test, probability)

show("")
show(f"Final test results for {best_label}")
show("Confusion matrix (rows = actual, columns = predicted; order: no, yes):")
show(cm)
show(f"Precision: {precision:.3f}")
show(f"Recall: {recall:.3f}")
show(f"F1-score: {f1:.3f}")
show(f"ROC-AUC: {auc:.3f}")

# Conclusion built from the real numbers
show("")
show("Conclusion:")
show(f"The chosen model produced {fn} false negatives, so it missed {fn} of the "
     f"{fn + tp} clients who really subscribed (recall = {recall:.3f}).")
if recall < 0.5:
    show("Because recall is low, the bank would fail to contact most interested "
         "customers, and each false negative is a lost deposit.")
else:
    show("Recall is reasonable, but every false negative is still a lost deposit "
         "customer that the bank never contacts.")
show("Raising recall (for example by lowering the decision threshold) would find more "
     "subscribers but would add false positives, so the bank must balance both.")

with open("task3_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\nSaved task3_results.txt")