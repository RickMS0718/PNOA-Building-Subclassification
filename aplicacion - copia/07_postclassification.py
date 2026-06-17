import laspy
import numpy as np
import geopandas as gpd
from shapely.vectorized import contains
from scipy.spatial import cKDTree
from collections import Counter
from pathlib import Path

# ==================================================
# CONFIGURACIÓN PARA PRODUCCIÓN (80%)
# ==================================================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC\Nt12_metricsCC_znorm\Nt12_classified")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC\Nt12_metricsCC_znorm\Nt12_classified\Nt12_postclassified")
GPKG_PATH = Path(r"D:\80p\patios_interiores_total.gpkg")   # capa de patios (puede estar vacía si no hay)

# Activar/desactivar la reclasificación de patios (útil si la tanda no tiene patios)
APPLY_PATIO_RECLASS = False   # Cambiar a True si hay patios

# Opciones dentro de la reclasificación (solo si APPLY_PATIO_RECLASS = True)
INCLUDE_CLASS6_IN_PATIO = True   # Convertir clase 6 a 75 (baja confianza) dentro de patios?
INCLUDE_CLASS74_IN_PATIO = True  # Convertir clase 74 (fachada) a 75? (Peligroso, por defecto False)

# Clases base que siempre se convierten a 75 dentro de patios (suelo, vegetación, cubiertas plana/inclinada)
BASE_CLASSES = [2, 3, 4, 5, 71, 72, 74]
CLASSES_TO_CONSIDER = BASE_CLASSES.copy()
if INCLUDE_CLASS6_IN_PATIO:
    CLASSES_TO_CONSIDER.append(6)
if INCLUDE_CLASS74_IN_PATIO:
    CLASSES_TO_CONSIDER.append(74)
CLASS_TO_ASSIGN = 75

# Suavizado (siempre se aplica si APPLY_SMOOTH = True)
APPLY_SMOOTH = True
K_SMOOTH = 8
CLASSES_TO_SMOOTH = [71, 72, 74, 75]   # clases sobre las que se aplica el suavizado

# Campo de entrada (clasificación del modelo) - se sobrescribirá
FIELD_NAME = "classification"   # campo estándar

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# CARGAR POLÍGONOS (solo si se va a usar reclasificación)
# =========================
if APPLY_PATIO_RECLASS:
    print("Cargando polígonos de patios...")
    try:
        gdf_patios = gpd.read_file(GPKG_PATH)
        print(f"  {len(gdf_patios)} polígonos cargados.\n")
    except Exception as e:
        print(f"  ⚠️ Error al cargar {GPKG_PATH}: {e}. Se desactiva reclasificación.")
        APPLY_PATIO_RECLASS = False
else:
    print("Reclasificación de patios desactivada (APPLY_PATIO_RECLASS = False).\n")

# =========================
# PROCESAR ARCHIVOS
# =========================
files = list(INPUT_DIR.glob("*.laz")) + list(INPUT_DIR.glob("*.las"))
print(f"Total archivos: {len(files)}\n")

for las_file in files:
    print(f"Procesando {las_file.name}")
    try:
        las = laspy.read(las_file)
        x = np.asarray(las.x)
        y = np.asarray(las.y)

        # lectura segura del campo de clasificación
        if hasattr(las, FIELD_NAME):
            classification = np.asarray(getattr(las, FIELD_NAME)).copy()
        elif FIELD_NAME in las.point_format.extra_dimension_names:
            classification = np.asarray(las[FIELD_NAME]).copy()
        else:
            # fallback al campo estándar 'classification' si existe, si no zeros
            classification = np.asarray(getattr(las, "classification",
                                                 np.zeros(len(x), dtype=np.uint8))).copy()

        # --------------------------------------------------
        # 1️⃣ RECLASIFICACIÓN POR POLÍGONOS (si está activada)
        # --------------------------------------------------
        if APPLY_PATIO_RECLASS:
            inside_any_patio = np.zeros(len(x), dtype=bool)
            for geom in gdf_patios.geometry:
                minx, miny, maxx, maxy = geom.bounds
                bbox_mask = (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)
                if not np.any(bbox_mask):
                    continue
                idx_bbox = np.where(bbox_mask)[0]
                inside = contains(geom, x[idx_bbox], y[idx_bbox])
                inside_any_patio[idx_bbox[inside]] = True
                valid = np.isin(classification[idx_bbox[inside]], CLASSES_TO_CONSIDER)
                classification[idx_bbox[inside][valid]] = CLASS_TO_ASSIGN
            print("  ✔ Reclasificación de patios aplicada" if APPLY_PATIO_RECLASS else "")
        else:
            print("  ℹ Reclasificación de patios omitida")

        # --------------------------------------------------
        # 2️⃣ SUAVIZADO Probabilistico (siempre que APPLY_SMOOTH = True)
        # --------------------------------------------------
        if APPLY_SMOOTH:

            # Vecindario 3D (X,Y,Z)
            coords = np.vstack((x, y, np.asarray(las.z))).T

            tree = cKDTree(coords)

            _, idx = tree.query(coords, k=K_SMOOTH)

            if K_SMOOTH == 1:
                idx = idx[:, np.newaxis]

            new_class = classification.copy()

            # Cargar probabilidad de fachada si existe
            if "prob_74" in las.point_format.extra_dimension_names:
                prob74 = np.asarray(las["prob_74"])
            else:
                prob74 = np.zeros(len(classification))

            for i in range(len(classification)):

                if classification[i] not in CLASSES_TO_SMOOTH:
                    continue

                # ==========================================
                # PROTEGER FACHADAS DE ALTA CONFIANZA
                # ==========================================
                if classification[i] == 74:
                    if prob74[i] >= 0.90:
                        continue

                neighbor_classes = classification[idx[i]]

                filtered = [
                    c for c in neighbor_classes
                    if c in CLASSES_TO_SMOOTH
                ]

                if not filtered:
                    continue

                most_common = Counter(filtered).most_common(1)[0][0]

                new_class[i] = most_common

            classification = new_class

            print("  ✔ Suavizado probabilístico aplicado")

        else:
            print("  ℹ Suavizado desactivado")

        # --------------------------------------------------
        # 3️⃣ SOBRESCRIBIR EL CAMPO CLASSIFICATION ORIGINAL
        # --------------------------------------------------
        las.classification = classification.astype(np.uint8)

        out_path = OUTPUT_DIR / las_file.name
        las.write(out_path)
        print(f"  ✔ Guardado en {out_path.name} (classification actualizado)\n")

    except Exception as e:
        print(f"  ❌ Error procesando {las_file.name}: {e}")
        continue

print("✅ Proceso completado (campo 'classification' sobrescrito)")