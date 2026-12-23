import warnings
from src.preprocess import prepare_data
from src.models import train_and_benchmark
from src.evaluate import generate_all_outputs

warnings.filterwarnings("ignore")


def main():
    print("[1/3] CIC-IDS2017 verisi yukleniyor ve sizintisiz on isleme yapiliyor...")
    X_train, X_test, y_train, y_test, top_cols, class_names = prepare_data()
    print(f"Egitim (SMOTE sonrasi): {X_train.shape} | Test: {X_test.shape} | Siniflar: {class_names}")

    print("[2/3] 8 makine ogrenmesi modeli egitiliyor ve gecikme olculuyor...")
    res_df, trained = train_and_benchmark(X_train, y_train, X_test, y_test)
    print(res_df.to_string(index=False))

    best_name = res_df.loc[0, "Model"]
    best_clf = trained[best_name]
    print(f"\n[3/3] En iyi model ({best_name}) icin Permutasyon Onemi ve Esik grafikleri uretiliyor...")
    generate_all_outputs(res_df, best_name, best_clf, X_test, y_test, top_cols, class_names, out_dir="outputs")
    print("Tamamlandi! Tum ciktilar 'outputs/' klasorune kaydedildi.")


if __name__ == "__main__":
    main()
