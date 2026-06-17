import laspy
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import json
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes\resultados_modelo_3_train_70_30")
OUTPUT_DIR.mkdir(exist_ok=True)

RANKING_FILE = OUTPUT_DIR / "feature_importance.csv"
MODEL_FILE = OUTPUT_DIR / "modelo_lgbm.pkl"
THRESHOLDS_FILE = OUTPUT_DIR / "prob_thresholds.json"
METRICS_FILE = OUTPUT_DIR / "metrics_test.csv"
CLASS_REPORT_FILE = OUTPUT_DIR / "metrics_por_clase_test.csv"
CONF_MATRIX_FILE = OUTPUT_DIR / "confusion_matrix_test.csv"

MAX_POINTS_PER_FILE = 20000000   # para cargar todos los puntos (sin muestreo)

# ========== EXCLUSIONES (igual que antes) ==========
EXCLUDE_COLUMNS = ["X", "Y", "Z", "synthetic", "key_point", "withheld", "overlap", "scanner_channel",
                   "scan_direction_flag", "edge_of_flight_line", "classification", "user_data", "scan_angle",
                   "point_source_id", "gps_time", "Original cloud index", "fondo", "suelo", "vegetacion_baja",
                   "vegetacion_media", "vegetacion_alta", "edificios", "agua", "ferrocarril", "carreteras",
                   "puentes", "vehiculos", "torres_electricas", "cables_electricos", "aerogeneradores",
                   "placas_solares", "PredictedClassification", "scan_angle_rank", "entropy", "nir", "red", "green", "blue",
                   "Number of neighbors (r=1)", "Surface density (r=1)", "Volume density (r=1)"]

# =========================
# 1️⃣ CARGA DE DATOS (todos los puntos etiquetados)
# =========================
def load_data():
    dfs = []
    files_las = list(INPUT_DIR.glob("*.las"))
    files_laz = list(INPUT_DIR.glob("*.laz"))
    files = files_las + files_laz
    print(f"Total archivos: {len(files)} (.las: {len(files_las)}, .laz: {len(files_laz)})\n")
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] Leyendo {f.name}")
        las = laspy.read(f)
        n = len(las.x)
        # Si MAX_POINTS_PER_FILE es mayor que el número de puntos, toma todos
        idx = np.random.choice(n, min(n, MAX_POINTS_PER_FILE), replace=False)
        data = {}
        for dim in las.point_format.dimension_names:
            values = np.asarray(las[dim][idx]).flatten()
            data[dim] = values
        df = pd.DataFrame(data)
        if "roof_class" not in df.columns:
            print(f"⚠️ {f.name} sin roof_class")
            continue
        dfs.append(df)
    datos = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal puntos cargados: {len(datos)}")
    return datos

# =========================
# 2️⃣ PREPROCESADO (elimina columnas excluidas y NaN)
# =========================
def prepare(df):
    df = df.drop(columns=[c for c in EXCLUDE_COLUMNS if c in df.columns])
    df = df.dropna()
    X = df.drop(columns=["roof_class"])
    y = df["roof_class"]
    return X, y

# =========================
# 3️⃣ OBTENER RANKING DE IMPORTANCIA (usando todas las variables y todos los datos)
# =========================
def get_importance(X, y):
    print("\nCalculando importancia de todas las variables...")
    model_temp = lgb.LGBMClassifier(n_estimators=200, max_depth=10, n_jobs=-1)
    model_temp.fit(X, y)
    imp = pd.DataFrame({
        "feature": X.columns,
        "importance": model_temp.feature_importances_
    }).sort_values(by="importance", ascending=False)
    imp.to_csv(RANKING_FILE, index=False)
    print("\n✔ Ranking guardado")
    print(imp.head(20))
    return imp, model_temp

# =========================
# 4️⃣ DIVIDIR EN TRAIN/TEST (70/30 a nivel de punto)
# =========================
def split_data(X, y, test_size=0.3, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\nTrain: {len(X_train)} puntos, Test: {len(X_test)} puntos")
    return X_train, X_test, y_train, y_test

# =========================
# 5️⃣ ENTRENAR MODELO FINAL CON LAS TOP14
# =========================
def train_final_model(X_train, y_train, top_features):
    model = lgb.LGBMClassifier(n_estimators=200, max_depth=10, n_jobs=-1)
    model.fit(X_train[top_features], y_train)
    return model

# =========================
# 6️⃣ EVALUAR EN TEST
# =========================
def evaluate_test(model, X_test, y_test, top_features):
    y_pred = model.predict(X_test[top_features])
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    
    metrics_df = pd.DataFrame({
        'metric': ['accuracy', 'precision', 'recall', 'f1'],
        'value': [acc, prec, rec, f1]
    })
    metrics_df.to_csv(METRICS_FILE, index=False)
    print("\n=== MÉTRICAS EN TEST ===")
    print(metrics_df)
    
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(CLASS_REPORT_FILE)
    print("\n=== INFORME POR CLASE ===")
    print(report_df)
    
    cm = confusion_matrix(y_test, y_pred)
    pd.DataFrame(cm).to_csv(CONF_MATRIX_FILE)
    print("\n✔ Matriz de confusión guardada")

# =========================
# 7️⃣ CÁLCULO DE UMBRALES SOBRE TRAIN (usando CV 5 folds)
# =========================
def compute_thresholds_on_train(X_train, y_train, top_features, n_folds=5):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    thresholds_per_class = {71: [], 72: [], 74: []}
    
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr = X_train.iloc[train_idx][top_features]
        X_val = X_train.iloc[val_idx][top_features]
        y_tr = y_train.iloc[train_idx]
        y_val = y_train.iloc[val_idx]
        
        model = lgb.LGBMClassifier(n_estimators=200, max_depth=10)
        model.fit(X_tr, y_tr)
        y_proba = model.predict_proba(X_val)
        model_classes = model.classes_
        
        for cls in [71, 72, 74]:
            if cls not in model_classes:
                continue
            idx_cls = list(model_classes).index(cls)
            proba_cls = y_proba[:, idx_cls]
            best_f1 = -1
            best_thr = 0.5
            for thr in np.linspace(0.01, 0.99, 50):
                y_pred_bin = (proba_cls >= thr).astype(int)
                y_true_bin = (y_val == cls).astype(int)
                f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
            thresholds_per_class[cls].append(best_thr)
    
    thresholds_avg = {cls: float(np.mean(vals)) for cls, vals in thresholds_per_class.items() if vals}
    return thresholds_avg

# =========================
# 8️⃣ GUARDAR MODELO Y UMBRALES
# =========================
def save_model(model, thresholds):
    joblib.dump(model, MODEL_FILE)
    thresholds_serializable = {str(k): v for k, v in thresholds.items()}
    with open(THRESHOLDS_FILE, 'w') as f:
        json.dump(thresholds_serializable, f, indent=2)
    print(f"\n✔ Modelo guardado en {MODEL_FILE}")
    print(f"✔ Umbrales guardados en {THRESHOLDS_FILE}")

# =========================
# MAIN
# =========================
def main():
    # Cargar datos
    df = load_data()
    X, y = prepare(df)
    print(f"Total puntos después de limpieza: {len(X)}")
    
    # Obtener ranking de importancia (con todas las variables)
    ranking, _ = get_importance(X, y)
    
    # Seleccionar las 14 variables más importantes
    BEST_N = 14
    top_features = ranking["feature"].tolist()[:BEST_N]
    print(f"\n🔧 Usando {BEST_N} variables más importantes: {top_features[:5]}...")
    
    # Dividir en train/test (70/30)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.3)
    
    # Entrenar modelo final solo con top14 en train
    final_model = train_final_model(X_train, y_train, top_features)
    
    # Evaluar en test
    evaluate_test(final_model, X_test, y_test, top_features)
    
    # Calcular umbrales de probabilidad sobre el conjunto de train (con CV)
    print("\n=== Cálculo de umbrales de probabilidad (sobre train, CV 5 folds) ===")
    thresholds = compute_thresholds_on_train(X_train, y_train, top_features, n_folds=5)
    for cls, thr in thresholds.items():
        print(f"  Clase {cls}: umbral = {thr:.3f}")
    
    # Guardar modelo y umbrales
    save_model(final_model, thresholds)
    
    print("\n✔ PROCESO COMPLETO (modelo con top14, partición 70/30)")

if __name__ == "__main__":
    main()