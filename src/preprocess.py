import glob
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE


TARGET_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]


def load_cic_ids2017(data_dir: str = "data") -> pd.DataFrame:
    """Load Wednesday (DoS) and Friday (DDoS) CSV files from local folder or KaggleHub."""
    found = []
    for fn in TARGET_FILES:
        matches = glob.glob(os.path.join(data_dir, "**", fn), recursive=True)
        if matches:
            found.append(matches[0])

    if len(found) < len(TARGET_FILES):
        import kagglehub

        dataset_dir = kagglehub.dataset_download("chethuhn/network-intrusion-dataset")
        found = []
        for fn in TARGET_FILES:
            matches = glob.glob(os.path.join(dataset_dir, "**", fn), recursive=True)
            if not matches:
                raise FileNotFoundError(f"Veri dosyasi bulunamadi: {fn}")
            found.append(matches[0])

    dfs = []
    for path in found:
        df_tmp = pd.read_csv(path, low_memory=False)
        df_tmp.columns = df_tmp.columns.str.strip()
        dfs.append(df_tmp)

    df = pd.concat(dfs, ignore_index=True)
    df.columns = df.columns.str.strip()
    return df


def prepare_data(data_dir: str = "data", max_per_class: int = 10000, top_k: int = 20, random_state: int = 42):
    """Leakage-free cleaning, stratified split, Extra Trees Top-K selection, scaling, and SMOTE."""
    df = load_cic_ids2017(data_dir=data_dir)

    drop_cols = [
        c for c in ["Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP", "Timestamp"]
        if c in df.columns
    ]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")
    df = df[df["Label"] != "Heartbleed"].copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.drop_duplicates(inplace=True)

    num_cols = [c for c in df.columns if c != "Label"]
    const_cols = [c for c in num_cols if df[c].nunique(dropna=True) <= 1]
    df.drop(columns=const_cols, inplace=True)

    sampled = [
        grp.sample(n=min(len(grp), max_per_class), random_state=random_state)
        for _, grp in df.groupby("Label")
    ]
    df_s = pd.concat(sampled, ignore_index=True)

    le = LabelEncoder()
    y = le.fit_transform(df_s["Label"])
    X = df_s.drop(columns=["Label"])
    class_names = list(le.classes_)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=random_state
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=X.columns)
    X_test_imp = pd.DataFrame(imputer.transform(X_test_raw), columns=X.columns)

    selector = ExtraTreesClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    selector.fit(X_train_imp, y_train)
    top_idx = np.argsort(selector.feature_importances_)[::-1][:top_k]
    top_cols = [X.columns[i] for i in top_idx]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_imp[top_cols])
    X_test_sc = scaler.transform(X_test_imp[top_cols])

    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_sc, y_train)

    return X_train_bal, X_test_sc, y_train_bal, y_test, top_cols, class_names
