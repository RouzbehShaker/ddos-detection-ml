import glob
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE


# Saldiri davranisi yerine sabit ag kimliklerinin ezberlenmesini onlemek icin silinen sutunlar
LEAKY_COLS = [
    "Flow ID", "Source IP", "Src IP", "Destination IP",
    "Dst IP", "Timestamp", "Source Port", "Src Port"
]


def load_and_clean_data(data_dir="data", max_per_class=10000, random_state=42):
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"'{data_dir}' klasorunde CSV dosyasi bulunamadi. "
            "Lutfen CIC-IDS2017 CSV dosyalarini data/ klasorune kopyalayin."
        )

    frames = []
    loaded_files = []
    for path in csv_files:
        fname = os.path.basename(path)
        print(f"Yukleniyor: {fname}")
        df_part = pd.read_csv(path, low_memory=False)
        df_part.columns = df_part.columns.str.strip()
        frames.append(df_part)
        loaded_files.append(fname)

    df = pd.concat(frames, ignore_index=True)
    raw_rows, raw_cols = df.shape

    # Etiket sutununu bul
    label_col = None
    for col in df.columns:
        if col.lower() in ["label", "attack type", "class"]:
            label_col = col
            break
    if label_col is None:
        raise ValueError("Veri setinde etiket (Label) sutunu bulunamadi.")

    # Kimlik ve zaman damgasi sutunlarini kaldir
    dropped_leaky = [c for c in LEAKY_COLS if c in df.columns]
    df.drop(columns=dropped_leaky, inplace=True)

    # Cok az ornegi olan (ornek: Heartbleed) siniflari cikar
    df[label_col] = df[label_col].astype(str).str.strip()
    counts = df[label_col].value_counts()
    valid_classes = counts[counts >= 50].index
    df = df[df[label_col].isin(valid_classes)].copy()

    # Sayisal sutunlari donustur, kategorik kalanlari one-hot encoding yap
    feature_cols = [c for c in df.columns if c != label_col]
    cat_cols = []
    for col in feature_cols:
        if df[col].dtype == "object":
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().mean() >= 0.8:
                df[col] = converted
            else:
                cat_cols.append(col)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=float)

    # Sonsuz (inf) degerleri NaN yap; tamamen bozuk satirlari ve tekrarlari temizle
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before_clean = len(df)
    # Satirda cok fazla eksik varsa sil; az sayida eksik kalirsa egitim medyaniyla doldurulacak
    na_count_before = int(df.isna().sum().sum())
    df.dropna(thresh=int(df.shape[1] * 0.9), inplace=True)
    after_thresh = len(df)
    df.drop_duplicates(inplace=True)
    after_dup = len(df)

    # Varyansi 0 olan (sabit) sutunlari sil
    current_features = [c for c in df.columns if c != label_col]
    const_cols = [c for c in current_features if df[c].nunique(dropna=True) <= 1]
    if const_cols:
        df.drop(columns=const_cols, inplace=True)

    # Tum modellerin adil ve makul surede kiyaslanmasi icin buyuk siniflara ust sinir uygula
    sampled_parts = []
    for _, grp in df.groupby(label_col):
        if len(grp) > max_per_class:
            sampled_parts.append(grp.sample(n=max_per_class, random_state=random_state))
        else:
            sampled_parts.append(grp)
    df = pd.concat(sampled_parts, ignore_index=True)

    # Hedef sinif etiketlerini sayisala cevir (Label Encoding)
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    X = df.drop(columns=[label_col])

    class_dist = {name: int((y == idx).sum()) for idx, name in enumerate(le.classes_)}
    stats = {
        "loaded_files": loaded_files,
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "dropped_leaky": dropped_leaky,
        "encoded_cat_cols": cat_cols,
        "na_inf_cells_found": na_count_before,
        "dropped_corrupt_rows": before_clean - after_thresh,
        "dropped_duplicates": after_thresh - after_dup,
        "dropped_constant_cols": len(const_cols),
        "after_clean_rows": after_dup,
        "final_sampled_rows": len(df),
        "remaining_features": X.shape[1],
        "class_distribution": class_dist,
    }

    print(f"Ham satir: {raw_rows} | Temizlik sonrasi: {after_dup} | Ornekleme sonrasi: {len(df)}")
    print("Sinif dagilimi:")
    for name, cnt in class_dist.items():
        print(f"  {name}: {cnt}")

    return X, y, le, stats


def prepare_datasets(X, y, n_features=20, test_size=0.2, random_state=42):
    # Veri sizintisini onlemek icin once stratified train/test ayrimi yapilir
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Kalan eksik/inf kaynakli NaN hucreleri yalnizca egitim setinin medyani ile doldurulur
    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns)

    # Oznitelik secimi yalnizca egitim seti uzerinde fit edilir
    rf_selector = RandomForestClassifier(
        n_estimators=60, max_depth=12, n_jobs=-1, random_state=random_state
    )
    rf_selector.fit(X_train_imp, y_train)
    importances = pd.Series(rf_selector.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)

    k = min(n_features, X.shape[1])
    selected_features = importances.head(k).index.tolist()

    X_train_sel = X_train_imp[selected_features]
    X_test_sel = X_test_imp[selected_features]

    # Standartlastirma (StandardScaler) yalnizca egitim setinden ogrenilir
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train_sel), columns=selected_features
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test_sel), columns=selected_features
    )

    # SMOTE yalnizca egitim setine uygulanir; test seti gercek trafik dagilimini korur
    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    X_train_res = pd.DataFrame(X_train_res, columns=selected_features)

    return {
        "X_train_raw": X_train_scaled,
        "y_train_raw": y_train,
        "X_train_smote": X_train_res,
        "y_train_smote": y_train_res,
        "X_test": X_test_scaled,
        "y_test": y_test,
        "selected_features": selected_features,
        "importances": importances,
    }
