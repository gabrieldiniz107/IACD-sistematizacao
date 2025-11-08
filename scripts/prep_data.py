# scripts/prep_data.py
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from datasets import load_dataset

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from joblib import dump

# opcional (balanceamento)
from imblearn.over_sampling import SMOTE

TARGET = "Churn"

def build_ohe():
    """Cria OneHotEncoder compatível com versões diferentes do sklearn."""
    kwargs = {"handle_unknown": "ignore"}
    try:
        # sklearn >= 1.2
        return OneHotEncoder(sparse_output=False, **kwargs)
    except TypeError:
        # sklearn <= 1.1
        return OneHotEncoder(sparse=False, **kwargs)

def main(args):
    RANDOM_STATE = args.seed
    data_dir = Path(args.data_dir)
    proc_dir = data_dir / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("▶ Carregando dataset do Hugging Face…")
    ds = load_dataset("mnemoraorg/telco-churn-7k")
    df = ds["train"].to_pandas()
    print("Shape bruto:", df.shape)

    # --- Higiene ---
    df = df.drop_duplicates()
    if "customerID" in df.columns:
        df = df.drop_duplicates(subset=["customerID"], keep="first")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # alvo binário Yes/No -> 1/0
    y = df[TARGET].astype(str).str.strip().str.lower().map({"yes":1, "no":0})
    mask = y.isin([0,1])
    df = df.loc[mask].copy()
    y = y.loc[mask].astype(int)

    X = df.drop(columns=[TARGET])

    # --- tipos ---
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.columns.difference(numeric_cols).tolist()

    print(f"Numéricas ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categóricas ({len(categorical_cols)}): {categorical_cols[:10]}{' …' if len(categorical_cols)>10 else ''}")

    # --- pipelines ---
    # Outliers: optamos por RobustScaler (robusto ao IQR) para reduzir impacto sem truncar
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0))),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", build_ohe()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop"
    )

    # --- split 70/15/15 estratificado ---
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    # --- fit no train (sem vazamento) ---
    preprocessor.fit(X_train, y_train)
    X_train_t = preprocessor.transform(X_train)
    X_valid_t = preprocessor.transform(X_valid)
    X_test_t  = preprocessor.transform(X_test)

    # --- nomes das features pós-encoding ---
    num_names = numeric_cols
    ohe = preprocessor.named_transformers_["cat"]["onehot"]
    cat_names = ohe.get_feature_names_out(categorical_cols).tolist()
    feature_names = num_names + cat_names

    # --- salvar parquet ---
    def to_parquet(X_mat, y_vec, path):
        out = pd.DataFrame(X_mat, columns=feature_names)
        out[TARGET] = y_vec.values
        out.to_parquet(path, index=False)

    to_parquet(X_train_t, y_train, proc_dir / "train.parquet")
    to_parquet(X_valid_t, y_valid, proc_dir / "valid.parquet")
    to_parquet(X_test_t,  y_test,  proc_dir / "test.parquet")

    # --- salvar preprocessor ---
    dump(preprocessor, models_dir / "preprocessor.joblib")

    # --- opcional: SMOTE apenas no train ---
    if args.smote:
        sm = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = sm.fit_resample(X_train_t, y_train)
        df_sm = pd.DataFrame(X_res, columns=feature_names)
        df_sm[TARGET] = y_res.values
        df_sm.to_parquet(proc_dir / "train_resampled.parquet", index=False)
        print("SMOTE aplicado: train_resampled.parquet salvo.")

    # --- diagnósticos ---
    def pct(x): return round(100*x, 2)
    print("\nDistribuição do alvo (% classe positiva):")
    for n, yy in [("train", y_train), ("valid", y_valid), ("test", y_test)]:
        print(f"  {n:>5}: {pct((yy==1).mean())}%")

    print("\nShapes transformados:",
          "train", X_train_t.shape, "| valid", X_valid_t.shape, "| test", X_test_t.shape)

    print("\nArquivos gerados em:", proc_dir.resolve())
    for p in sorted(proc_dir.glob("*.parquet")):
        print("  -", p.name)
    print("Preprocessador salvo em:", (models_dir / "preprocessor.joblib").resolve())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fase 2 — Preparação do Dado (local)")
    ap.add_argument("--seed", type=int, default=42, help="random_state")
    ap.add_argument("--smote", action="store_true", help="aplica SMOTE apenas no conjunto de treino")
    ap.add_argument("--data-dir", type=str, default="data", help="diretório base de dados/artefatos")
    ap.add_argument("--models-dir", type=str, default="models", help="diretório para salvar o preprocessor")
    args = ap.parse_args()
    main(args)
