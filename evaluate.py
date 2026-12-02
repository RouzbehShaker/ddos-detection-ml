import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import seaborn as sns
import numpy as np
import shap
from sklearn.metrics import confusion_matrix


def plot_pipeline_diagram(out_path="outputs/pipeline_diagram.png"):
    fig, ax = plt.subplots(figsize=(11, 2.8))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 2.8)
    ax.axis("off")

    steps = [
        ("1. Veri Seti", "CIC-IDS2017\n(DDoS & DoS\nAg Akislari)"),
        ("2. On Isleme", "IP/Zaman Silme\nInf/NaN & Split\n(%80 / %20)"),
        ("3. Dengeleme", "Medyan Imputer\nTop-20 Oznitelik\nScaler + SMOTE"),
        ("4. Modeller", "XGBoost, LightGBM\nRF, DT, KNN,\nLR, Linear SVM"),
        ("5. Analiz", "F1, AUC, Gecikme\nSHAP Aciklama\nEngelleme Karari"),
    ]

    x_positions = [0.2, 2.4, 4.6, 6.8, 9.0]
    box_w, box_h = 1.85, 1.7
    y_pos = 0.55

    for i, (title, desc) in enumerate(steps):
        x = x_positions[i]
        rect = patches.FancyBboxPatch(
            (x, y_pos), box_w, box_h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            linewidth=1.4, edgecolor="#1a365d", facecolor="#ebf4ff"
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, y_pos + box_h - 0.32, title,
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1a365d")
        ax.text(x + box_w / 2, y_pos + 0.62, desc,
                ha="center", va="center", fontsize=8, color="#2d3748")

        if i < len(steps) - 1:
            ax.annotate(
                "", xy=(x_positions[i + 1] - 0.1, y_pos + box_h / 2),
                xytext=(x + box_w + 0.1, y_pos + box_h / 2),
                arrowprops=dict(arrowstyle="->", color="#2b6cb0", lw=1.8)
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_model_comparison(results_df, out_path="outputs/model_comparison.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    df_f1 = results_df.sort_values("F1_Macro", ascending=True)
    axes[0].barh(df_f1["Model"], df_f1["F1_Macro"], color="#2b6cb0")
    axes[0].set_title("Model Macro F1-Skoru (%)")
    axes[0].set_xlabel("Macro F1 (%)")
    min_val = max(0, df_f1["F1_Macro"].min() - 10)
    axes[0].set_xlim(min_val, 102)
    for i, v in enumerate(df_f1["F1_Macro"]):
        axes[0].text(v + 0.3, i, f"{v:.2f}%", va="center", fontsize=8)

    df_lat = results_df.sort_values("Latency_ms_1000_flows", ascending=False)
    axes[1].barh(df_lat["Model"], df_lat["Latency_ms_1000_flows"], color="#dd6b20")
    axes[1].set_title("1000 Ag Akisi Tahmin Gecikmesi (ms)")
    axes[1].set_xlabel("Gecikme (ms - log olcek, dusuk daha iyi)")
    axes[1].set_xscale("log")
    for i, v in enumerate(df_lat["Latency_ms_1000_flows"]):
        axes[1].text(v * 1.08, i, f"{v:.2f} ms", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_test, y_pred, class_names, model_name, out_path="outputs/confusion_matrix.png"):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names
    )
    plt.title(f"Karmasiklik Matrisi - {model_name}")
    plt.ylabel("Gercek Sinif")
    plt.xlabel("Tahmin Edilen Sinif")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_feature_importance(importances, out_path="outputs/feature_importance.png", top_n=15):
    top_feats = importances.head(top_n).sort_values(ascending=True)
    plt.figure(figsize=(8, 5))
    top_feats.plot(kind="barh", color="#2f855a")
    plt.title(f"En Onemli {top_n} Ag Akisi Ozniteligi (Random Forest)")
    plt.xlabel("Onem Skoru")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_shap_summary(trained_models, X_test, class_names, out_path="outputs/shap_summary.png"):
    X_sample = X_test.sample(n=min(600, len(X_test)), random_state=42)

    for candidate in ["LightGBM", "XGBoost", "Random Forest"]:
        if candidate not in trained_models:
            continue
        try:
            explainer = shap.TreeExplainer(trained_models[candidate])
            shap_values = explainer.shap_values(X_sample)

            if isinstance(shap_values, list):
                mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
            else:
                arr = np.asarray(shap_values)
                if arr.ndim == 3:
                    mean_abs = np.abs(arr).mean(axis=(0, 2))
                else:
                    mean_abs = np.abs(arr).mean(axis=0)

            top_idx = np.argsort(mean_abs)[-15:]
            top_names = [X_sample.columns[i] for i in top_idx]
            top_vals = mean_abs[top_idx]

            plt.figure(figsize=(8.2, 5.2))
            plt.barh(top_names, top_vals, color="#553c9a")
            plt.title(f"SHAP Ortalama Mutlak Katki Analizi ({candidate})")
            plt.xlabel("Ortalama |SHAP Degeri|")
            plt.tight_layout()
            plt.savefig(out_path, dpi=300, bbox_inches="tight")
            plt.close()

            top_pairs = list(reversed(list(zip(top_names, [round(float(v), 4) for v in top_vals]))))
            print(f"SHAP grafigi olusturuldu ({candidate}): {out_path}")
            return candidate, top_pairs[:8]
        except Exception as exc:
            print(f"{candidate} SHAP hesaplamasi atlandi: {exc}")

    return None, []
