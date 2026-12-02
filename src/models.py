import time
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def build_base_boost_model(n_classes, random_state=42):
    """SMOTE oncesi/sonrasi kiyaslamasi icin ana boosting modelini dondurur."""
    if HAS_XGB:
        metric = "mlogloss" if n_classes > 2 else "logloss"
        return "XGBoost", XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            n_jobs=-1, random_state=random_state, eval_metric=metric
        )
    return "HistGradientBoosting", HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.1, random_state=random_state
    )


def get_models(n_classes, random_state=42):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=20, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=20, n_jobs=-1, random_state=random_state
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Linear SVM": LinearSVC(max_iter=2000, random_state=random_state),
    }

    if HAS_XGB:
        xgb_metric = "mlogloss" if n_classes > 2 else "logloss"
        models["XGBoost"] = XGBClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=random_state,
            eval_metric=xgb_metric,
        )
    else:
        print("Bilgi: XGBoost yuklenemedi (macOS icin libomp gerekebilir). ExtraTrees eklendi.")
        models["Extra Trees"] = ExtraTreesClassifier(
            n_estimators=100, max_depth=20, n_jobs=-1, random_state=random_state
        )

    if HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        )
    else:
        print("Bilgi: LightGBM yuklenemedi (macOS icin libomp gerekebilir). HistGradientBoosting eklendi.")
        models["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.1, random_state=random_state
        )

    return models


def _compute_roc_auc(model, X_test, y_test, n_classes):
    try:
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_test)
            if n_classes == 2:
                return round(roc_auc_score(y_test, probs[:, 1]) * 100, 2)
            return round(roc_auc_score(y_test, probs, multi_class="ovr", average="macro") * 100, 2)
        if hasattr(model, "decision_function"):
            scores = model.decision_function(X_test)
            if n_classes == 2:
                return round(roc_auc_score(y_test, scores) * 100, 2)
            exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            return round(roc_auc_score(y_test, probs, multi_class="ovr", average="macro") * 100, 2)
    except Exception:
        return None
    return None


def evaluate_models(models, X_train, y_train, X_test, y_test, n_classes):
    rows = []
    trained = {}
    preds = {}

    for name, model in models.items():
        print(f"Egitiliyor: {name} ...")
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = model.predict(X_test)
        pred_sec = time.perf_counter() - t1

        # 1000 ag akisi icin ortalama tahmin gecikmesi (ms)
        ms_per_1000 = (pred_sec / len(X_test)) * 1000.0 * 1000.0
        auc_val = _compute_roc_auc(model, X_test, y_test, n_classes)

        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Precision_Macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0) * 100, 2),
            "Recall_Macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0) * 100, 2),
            "F1_Macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0) * 100, 2),
            "F1_Weighted": round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "ROC_AUC": auc_val if auc_val is not None else "-",
            "Train_Time_s": round(train_sec, 3),
            "Latency_ms_1000_flows": round(ms_per_1000, 3),
        })
        trained[name] = model
        preds[name] = y_pred

    results_df = pd.DataFrame(rows).sort_values("F1_Macro", ascending=False).reset_index(drop=True)
    return results_df, trained, preds
