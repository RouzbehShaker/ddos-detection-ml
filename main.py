import os
import pandas as pd
from sklearn.metrics import classification_report, f1_score, recall_score

from src.preprocess import load_and_clean_data, prepare_datasets
from src.models import build_base_boost_model, get_models, evaluate_models
from src.evaluate import (
    plot_pipeline_diagram,
    plot_model_comparison,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_shap_summary,
)


def main():
    os.makedirs("outputs", exist_ok=True)
    plot_pipeline_diagram("outputs/pipeline_diagram.png")

    X, y, le, stats = load_and_clean_data(data_dir="data", max_per_class=10000, random_state=42)
    data = prepare_datasets(X, y, n_features=20, test_size=0.2, random_state=42)

    n_classes = len(le.classes_)

    # SMOTE oncesi baz performans olcumu
    base_name, base_model = build_base_boost_model(n_classes=n_classes, random_state=42)
    print(f"\nSMOTE oncesi baz model ({base_name}) egitiliyor ...")
    base_model.fit(data["X_train_raw"], data["y_train_raw"])
    pred_raw = base_model.predict(data["X_test"])
    raw_f1 = round(f1_score(data["y_test"], pred_raw, average="macro") * 100, 2)
    raw_rec = round(recall_score(data["y_test"], pred_raw, average="macro") * 100, 2)

    # Tum modellerin SMOTE sonrasi egitimi ve kiyaslanmasi
    models = get_models(n_classes=n_classes, random_state=42)
    results_df, trained, preds = evaluate_models(
        models,
        data["X_train_smote"], data["y_train_smote"],
        data["X_test"], data["y_test"],
        n_classes=n_classes,
    )

    smote_row = results_df[results_df["Model"] == base_name].iloc[0]
    smote_df = pd.DataFrame([
        {"Durum": f"SMOTE Oncesi ({base_name})", "Macro_F1": raw_f1, "Macro_Recall": raw_rec},
        {"Durum": f"SMOTE Sonrasi ({base_name})", "Macro_F1": smote_row["F1_Macro"], "Macro_Recall": smote_row["Recall_Macro"]},
    ])

    smote_df.to_csv("outputs/smote_comparison.csv", index=False)
    results_df.to_csv("outputs/model_results.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    cls_report = classification_report(data["y_test"], preds[best_name], target_names=le.classes_, digits=4)

    plot_model_comparison(results_df, "outputs/model_comparison.png")
    plot_confusion_matrix(data["y_test"], preds[best_name], le.classes_, best_name, "outputs/confusion_matrix.png")
    plot_feature_importance(data["importances"], "outputs/feature_importance.png")
    shap_model, shap_top = plot_shap_summary(trained, data["X_test"], le.classes_, "outputs/shap_summary.png")

    summary_lines = [
        "=== YZL-405 PART 2 DENEY OZETI ===",
        f"Yuklenen CSV dosyalari: {stats['loaded_files']}",
        f"Ham satir sayisi: {stats['raw_rows']} | Ham sutun sayisi: {stats['raw_cols']}",
        f"Silinen sizinti sutunlari: {stats['dropped_leaky']}",
        f"One-hot donusturulen kategorik sutunlar: {stats['encoded_cat_cols']}",
        f"Tespit edilen NaN/Inf hucre sayisi: {stats['na_inf_cells_found']}",
        f"Silinen bozuk satir: {stats['dropped_corrupt_rows']} | Tekrar satir: {stats['dropped_duplicates']}",
        f"Silinen sabit (varyans=0) sutun sayisi: {stats['dropped_constant_cols']}",
        f"Temizlik sonrasi satir: {stats['after_clean_rows']} | Ornekleme sonrasi: {stats['final_sampled_rows']}",
        f"Sinif dagilimi: {stats['class_distribution']}",
        f"SMOTE oncesi egitim sayisi: {len(data['y_train_raw'])}",
        f"SMOTE sonrasi egitim sayisi: {len(data['y_train_smote'])}",
        f"Test seti sayisi: {len(data['y_test'])}",
        f"Secilen 20 oznitelik: {data['selected_features']}",
        "",
        "--- SMOTE ETKISI ---",
        smote_df.to_string(index=False),
        "",
        "--- MODEL KARSILASTIRMA TABLOSU ---",
        results_df.to_string(index=False),
        "",
        f"--- EN IYI MODEL SINIF RAPORU ({best_name}) ---",
        cls_report,
        f"--- SHAP EN ETKILI OZNITELIKLER ({shap_model}) ---",
        str(shap_top),
    ]
    summary_text = "\n".join(summary_lines)

    with open("outputs/rapor_ozet.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)

    print("\n" + summary_text)
    print("\nIslem tamamlandi! Tum ciktilar 'outputs/' klasorune kaydedildi.")


if __name__ == "__main__":
    main()
