import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix


def compute_permutation_importance(model, X_test, y_test, feature_names, random_state: int = 42):
    """Compute test-set Permutation Feature Importance (model-agnostic)."""
    perm = permutation_importance(
        model, X_test[:3000], y_test[:3000],
        n_repeats=5, random_state=random_state, scoring="f1_macro", n_jobs=-1
    )
    perm_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": perm.importances_mean * 100,
        "Std": perm.importances_std * 100,
    }).sort_values("Importance", ascending=False).head(12)
    return perm_df


def compute_threshold_analysis(y_test, y_prob, class_names):
    """Analyze attack blocking rate vs. benign false-block rate across confidence thresholds."""
    benign_idx = class_names.index("BENIGN")
    attack_prob = 1.0 - y_prob[:, benign_idx]
    is_attack_true = (y_test != benign_idx).astype(int)

    rows = []
    for th in [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]:
        blocked = (attack_prob >= th).astype(int)
        tp = np.sum((blocked == 1) & (is_attack_true == 1))
        fn = np.sum((blocked == 0) & (is_attack_true == 1))
        fp = np.sum((blocked == 1) & (is_attack_true == 0))
        tn = np.sum((blocked == 0) & (is_attack_true == 0))
        rows.append({
            "Threshold": th,
            "Attack_Block_Rate": round(tp / (tp + fn) * 100, 2),
            "False_Block_Rate": round(fp / (fp + tn) * 100, 3),
        })
    return pd.DataFrame(rows)


def generate_all_outputs(res_df, best_name, best_clf, X_test, y_test, feature_names, class_names, out_dir="outputs"):
    """Save CSV tables, text report, and 4 high-resolution analytical figures."""
    os.makedirs(out_dir, exist_ok=True)
    y_pred = best_clf.predict(X_test)
    y_prob = best_clf.predict_proba(X_test)

    perm_df = compute_permutation_importance(best_clf, X_test, y_test, feature_names)
    th_df = compute_threshold_analysis(y_test, y_prob, class_names)

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # 1. Pareto Trade-off Scatter Plot
    fig, ax = plt.subplots(figsize=(9.6, 5.1), dpi=300)
    ax.axvspan(0.15, 40, ymin=(99.0 - 88.5) / (100.8 - 88.5), ymax=1.0,
               color="#ECFDF5", alpha=0.9, label="Hizli ve Yuksek Basarimli Bolge (<40 ms, >%99 F1)")
    colors = ["#0D5C63", "#1B7F5C", "#B8336A", "#D97706", "#2E7D32", "#991B1B", "#4F46E5", "#475569"]
    for idx, row in res_df.iterrows():
        col = colors[idx % len(colors)]
        marker = "*" if row["Model"] == best_name else "o"
        size = 380 if marker == "*" else 170
        ax.scatter(row["Latency_ms_1000"], row["F1_Macro"], s=size, marker=marker,
                   color=col, edgecolors="#0F172A", linewidth=1.1, zorder=4)
        ax.annotate(f'{row["Model"]} (%{row["F1_Macro"]:.2f})',
                    (row["Latency_ms_1000"], row["F1_Macro"]),
                    xytext=(8, 6 if idx % 2 == 0 else -14), textcoords="offset points", fontsize=8.3)
    ax.set_xscale("log")
    ax.set_ylim(88.5, 100.8)
    ax.set_xlabel("1000 Ag Akisi Tahmin Gecikmesi (ms - log olcek)", fontweight="bold")
    ax.set_ylabel("Makro F1-Skoru (%)", fontweight="bold")
    ax.set_title("Model Secimi Pareto Analizi: Makro F1 Basarimi ve Islem Gecikmesi", fontweight="bold", color="#0D5C63")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_pareto_tradeoff.png"), dpi=300)
    plt.close()

    # 2. Percentage Confusion Matrix (Petrol Teal)
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"%{cm_pct[i, j]:.1f}\n({cm[i, j]})" for j in range(cm.shape[1])] for i in range(cm.shape[0])])
    fig, ax = plt.subplots(figsize=(8.2, 6.4), dpi=300)
    sns.heatmap(cm_pct, annot=annot, fmt="", cmap=sns.light_palette("#0D5C63", as_cmap=True),
                xticklabels=class_names, yticklabels=class_names, linewidths=0.8, linecolor="white", ax=ax)
    ax.set_title(f"Sinif Bazli Yuzdelik Karmasiklik Matrisi ({best_name})", fontweight="bold", color="#0D5C63")
    ax.set_xlabel("Tahmin Edilen Sinif", fontweight="bold")
    ax.set_ylabel("Gercek Sinif", fontweight="bold")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_confusion_pct.png"), dpi=300)
    plt.close()

    # 3. Permutation Importance Lollipop Plot
    perm_plot = perm_df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 5.2), dpi=300)
    ax.hlines(y=perm_plot["Feature"], xmin=0, xmax=perm_plot["Importance"], color="#B8336A", linewidth=2.6)
    ax.errorbar(perm_plot["Importance"], perm_plot["Feature"], xerr=perm_plot["Std"],
                fmt="o", color="#0D5C63", ecolor="#D97706", elinewidth=1.8, capsize=4, markersize=8)
    ax.set_xlabel("Oznitelik Karistirildiginda Makro F1 Dususu (% Puan)", fontweight="bold")
    ax.set_title(f"Permutasyon Oznitelik Onemi Analizi ({best_name} - Test Seti)", fontweight="bold", color="#0D5C63")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_permutation_importance.png"), dpi=300)
    plt.close()

    # 4. Blocking Threshold Dual-Axis Curve
    fig, ax1 = plt.subplots(figsize=(8.8, 4.8), dpi=300)
    ax2 = ax1.twinx()
    l1 = ax1.plot(th_df["Threshold"], th_df["Attack_Block_Rate"], marker="o", linewidth=2.5,
                  color="#0D5C63", label="Saldiri Engelleme Orani (%)")
    l2 = ax2.plot(th_df["Threshold"], th_df["False_Block_Rate"], marker="s", linewidth=2.5,
                  linestyle="--", color="#B8336A", label="Yanlis Engelleme / False Alarm (%)")
    ax1.set_xlabel("Engelleme Guven Esigi (Saldiri Olasilik Esigi)", fontweight="bold")
    ax1.set_ylabel("Saldiri Engelleme Orani (%)", fontweight="bold", color="#0D5C63")
    ax2.set_ylabel("Normal Trafik Yanlis Engelleme (%)", fontweight="bold", color="#B8336A")
    ax1.set_ylim(95.0, 100.3)
    ax2.set_ylim(0, max(th_df["False_Block_Rate"]) * 1.35)
    ax1.set_title("Gercek Zamanli Engelleme Karar Esigi Optimizasyonu", fontweight="bold", color="#0D5C63")
    ax1.grid(True, linestyle="--", alpha=0.4)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="center left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_threshold_blocking.png"), dpi=300)
    plt.close()

    res_df.to_csv(os.path.join(out_dir, "yeni_model_results.csv"), index=False)
    perm_df.to_csv(os.path.join(out_dir, "yeni_perm_importance.csv"), index=False)
    th_df.to_csv(os.path.join(out_dir, "yeni_threshold_analysis.csv"), index=False)
    with open(os.path.join(out_dir, "yeni_ozet.txt"), "w", encoding="utf-8") as f:
        f.write(f"En Iyi Model: {best_name}\n")
        f.write("Top-20 Oznitelik: " + str(feature_names) + "\n\n")
        f.write(res_df.to_string(index=False) + "\n\n")
        f.write(classification_report(y_test, y_pred, target_names=class_names, digits=4) + "\n\n")
        f.write(th_df.to_string(index=False) + "\n")
