import laspy
import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import json
import lightgbm as lgb
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\muestras_metricas_cc\newMetricsCC\new_MetricsCC_filtered\filtered_by_3classes\resultados_modelo_3")
OUTPUT_DIR.mkdir(exist_ok=True)

RANKING_FILE = OUTPUT_DIR / "feature_importance.csv"
CURVE_FILE = OUTPUT_DIR / "feature_curve.csv"
MODEL_FILE = OUTPUT_DIR / "modelo_lgbm.pkl"
THRESHOLDS_FILE = OUTPUT_DIR / "prob_thresholds.json"
METRICS_FILE = OUTPUT_DIR / "metrics_global_cv.csv"
CLASS_REPORT_FILE = OUTPUT_DIR / "metrics_por_clase_cv.csv"
CONF_MATRIX_FILE = OUTPUT_DIR / "confusion_matrix_cv.csv"

MAX_POINTS_PER_FILE = 200000

# ========== EXCLUSIONES ACTUALIZADAS ==========
EXCLUDE_COLUMNS = [

    # =====================================================
    # COORDENADAS
    # =====================================================

    "X",
    "Y",
    "Z",

    # =====================================================
    # FLAGS LAS
    # =====================================================

    "synthetic",
    "key_point",
    "withheld",
    "overlap",
    "scanner_channel",
    "scan_direction_flag",
    "edge_of_flight_line",

    # =====================================================
    # ATRIBUTOS NO GEOMÉTRICOS
    # =====================================================

    "classification",
    "user_data",
    "scan_angle",
    "point_source_id",
    "gps_time",

    # =====================================================
    # COLOR
    # =====================================================

    "red",
    "green",
    "blue",
    "nir",

    # =====================================================
    # CAMPOS AUXILIARES
    # =====================================================

    "Original cloud index",

    # =====================================================
    # CLASES AUXILIARES
    # =====================================================

    "fondo",
    "suelo",
    "vegetacion_baja",
    "vegetacion_media",
    "vegetacion_alta",
    "edificios",
    "agua",
    "ferrocarril",
    "carreteras",
    "puentes",
    "vehiculos",
    "torres_electricas",
    "cables_electricos",
    "aerogeneradores",
    "placas_solares",

    # =====================================================
    # PREDICCIONES ANTIGUAS
    # =====================================================

    "PredictedClassification",

    # =====================================================
    # VARIABLES DENSIDAD
    # =====================================================

    "Number of neighbors (r=1)",
    "Surface density (r=1)",
    "Volume density (r=1)",

    # =====================================================
    # VARIABLES REDUNDANTES
    # =====================================================

    "PCA1 (1)",
    "PCA2 (1)",

    "1st eigenvalue (1)",
    "2nd eigenvalue (1)",
    "3rd eigenvalue (1)",

    "Eigenvalues sum (1)",

    "1st order moment (1)",

    # =====================================================
    # NORMALES DUPLICADAS
    # =====================================================

    "Nx",
    "Ny",
    "Nz",

    # =====================================================
    # CURVATURAS
    # =====================================================

    "Mean curvature (1)",
    "Gaussian curvature (1)"

]
# =========================
# 1️⃣ CARGA DE DATOS (sin split fijo) - ahora lee .las y .laz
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
# 2️⃣ PREPROCESADO (devuelve X, y)
# =========================
def prepare(df):
    df = df.drop(columns=[c for c in EXCLUDE_COLUMNS if c in df.columns])
    df = df.dropna()
    X = df.drop(columns=["roof_class"])
    y = df["roof_class"]
    return X, y

# =========================
# 3️⃣ ENTRENAR MODELO (para importancia y curva)
# =========================
def train_model_full(X_train, y_train):
    model = lgb.LGBMClassifier(n_estimators=200, max_depth=10, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

# =========================
# 4️⃣ IMPORTANCIA VARIABLES (entrenando con todos los datos)
# =========================
def get_importance(model, X):
    imp = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)
    imp.to_csv(RANKING_FILE, index=False)
    print("\n✔ Ranking guardado")
    print(imp.head(20))
    return imp

# =========================
# 5️⃣ CURVA VARIABLES (con CV sobre todos los datos)
# =========================
def feature_curve(X, y, ranking):
    features = ranking["feature"].tolist()
    scores = []
    for i in range(1, len(features)+1):
        subset = features[:i]
        model = lgb.LGBMClassifier(n_estimators=200)
        from sklearn.model_selection import cross_val_score
        score = cross_val_score(model, X[subset], y, cv=5, scoring="accuracy", n_jobs=-1).mean()
        scores.append(score)
        print(f"{i} variables → accuracy = {score:.4f}")
    df_curve = pd.DataFrame({"num_features": range(1, len(scores)+1), "accuracy": scores})
    df_curve.to_csv(CURVE_FILE, index=False)
    best_n = df_curve.loc[df_curve["accuracy"].idxmax(), "num_features"]
    print(f"\n🔥 Mejor número de variables: {best_n}")
    return best_n

# =========================
# 6️⃣ EVALUACIÓN CON VALIDACIÓN CRUZADA (5 folds)
# =========================
def evaluate_cv(X, y, best_features, n_folds=5):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    # Almacenar resultados por fold
    acc_scores = []
    prec_scores = []
    rec_scores = []
    f1_scores = []
    all_y_true = []
    all_y_pred = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train_fold = X.iloc[train_idx][best_features]
        X_test_fold = X.iloc[test_idx][best_features]
        y_train_fold = y.iloc[train_idx]
        y_test_fold = y.iloc[test_idx]
        
        model = lgb.LGBMClassifier(n_estimators=200, max_depth=10)
        model.fit(X_train_fold, y_train_fold)
        y_pred = model.predict(X_test_fold)
        
        acc = accuracy_score(y_test_fold, y_pred)
        prec = precision_score(y_test_fold, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test_fold, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test_fold, y_pred, average='macro', zero_division=0)
        
        acc_scores.append(acc)
        prec_scores.append(prec)
        rec_scores.append(rec)
        f1_scores.append(f1)
        
        all_y_true.extend(y_test_fold)
        all_y_pred.extend(y_pred)
        
        print(f"  Fold {fold+1}: accuracy={acc:.4f}, precision={prec:.4f}, recall={rec:.4f}, f1={f1:.4f}")
    
    # Métricas promedio
    metrics_df = pd.DataFrame({
        'metric': ['accuracy', 'precision', 'recall', 'f1'],
        'mean': [np.mean(acc_scores), np.mean(prec_scores), np.mean(rec_scores), np.mean(f1_scores)],
        'std': [np.std(acc_scores), np.std(prec_scores), np.std(rec_scores), np.std(f1_scores)]
    })
    metrics_df.to_csv(METRICS_FILE, index=False)
    print("\n=== MÉTRICAS GLOBALES (validación cruzada) ===")
    print(metrics_df)
    
    # Informe por clase agregado (unir todas las predicciones)
    report = classification_report(all_y_true, all_y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(CLASS_REPORT_FILE)
    print("\n=== MÉTRICAS POR CLASE (agregadas) ===")
    print(report_df)
    
    # Matriz de confusión agregada
    cm = confusion_matrix(all_y_true, all_y_pred)
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(CONF_MATRIX_FILE)
    print("\n✔ Matriz de confusión guardada")
    
    # Entrenar modelo final con todos los datos para guardar
    final_model = lgb.LGBMClassifier(n_estimators=200, max_depth=10)
    final_model.fit(X[best_features], y)
    return final_model

# =========================
# 7️⃣ CÁLCULO DE UMBRALES DE PROBABILIDAD (sobre todos los datos, pero con CV también se puede)
# =========================
def compute_optimal_thresholds_cv(X, y, best_features, n_folds=5):
    """Calcula umbrales óptimos usando validación cruzada para mayor robustez."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    thresholds_per_class = {71: [], 72: [], 74: [],}
    
    for train_idx, test_idx in skf.split(X, y):
        X_train = X.iloc[train_idx][best_features]
        X_test = X.iloc[test_idx][best_features]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]
        
        model = lgb.LGBMClassifier(n_estimators=200, max_depth=10)
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)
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
                y_true_bin = (y_test == cls).astype(int)
                f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thr = thr
            thresholds_per_class[cls].append(best_thr)
    
    # Promediar umbrales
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
    df = load_data()
    X, y = prepare(df)
    print(f"Total puntos cargados: {len(X)}")
    
    # Entrenar modelo con todos los datos para obtener importancia y curva
    model_full = train_model_full(X, y)
    ranking = get_importance(model_full, X)
    best_n = feature_curve(X, y, ranking)
    best_features = ranking["feature"].tolist()[:best_n]
    print(f"\nMejores {best_n} características: {best_features[:5]}...")
    
    # Evaluación con validación cruzada
    final_model = evaluate_cv(X, y, best_features, n_folds=5)
    
    # Calcular umbrales óptimos con validación cruzada
    print("\n=== Cálculo de umbrales de probabilidad con CV ===")
    thresholds = compute_optimal_thresholds_cv(X, y, best_features, n_folds=5)
    for cls, thr in thresholds.items():
        print(f"  Clase {cls}: umbral = {thr:.3f}")
    
    # Guardar modelo final y umbrales
    save_model(final_model, thresholds)
    
    print("\n✔ PROCESO COMPLETO")

if __name__ == "__main__":
    main()