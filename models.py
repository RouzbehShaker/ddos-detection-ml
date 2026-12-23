import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def get_models(random_state: int = 42) -> dict:
    """Return 8 diverse classifiers for Pareto speed-accuracy benchmarking."""
    return {
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, random_state=random_state),
        "LightGBM": lgb.LGBMClassifier(n_estimators=150, random_state=random_state, verbose=-1, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=150, random_state=random_state, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=40, random_state=random_state),
        "Linear SVM": CalibratedClassifierCV(LinearSVC(random_state=random_state, max_iter=2000)),
    }


def train_and_benchmark(X_train, y_train, X_test, y_test, random_state: int = 42):
    """Train all models, measure 1000-flow CPU latency, and return summary DataFrame."""
    models = get_models(random_state=random_state)
    results = []
    trained = {}
    X_lat = X_test[:1000]

    for name, clf in models.items():
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_s = time.perf_counter() - t0

        lat_runs = []
        for _ in range(5):
            ts = time.perf_counter()
            _ = clf.predict(X_lat)
            lat_runs.append((time.perf_counter() - ts) * 1000.0)
        lat_ms = float(np.mean(lat_runs))

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision_Macro": round(precision_score(y_test, y_pred, average="macro") * 100, 2),
            "Recall_Macro": round(recall_score(y_test, y_pred, average="macro") * 100, 2),
            "F1_Macro": round(f1_score(y_test, y_pred, average="macro") * 100, 2),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob, multi_class="ovr") * 100, 2),
            "Train_Time_s": round(train_s, 3),
            "Latency_ms_1000": round(lat_ms, 3),
        })
        trained[name] = clf

    res_df = pd.DataFrame(results).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
    return res_df, trained
