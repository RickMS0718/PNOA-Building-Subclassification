import os
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC")
OUTPUT_DIR = Path(r"E:\TFM\Pruebas_Fachadas\NubesT12_Pruebas\Nt12_P_filtered\Nt12_P_MetricsCC\Nt12_metricsCC_znorm")

OUTPUT_DIR.mkdir(exist_ok=True)

K_NEIGHBORS = 12   # 🔥 ajustado a tu densidad (~5 pts/m²)
ATTRIBUTE_CLASS = 'classification' #Revisar en qué campo está la clasificación de COTESA
GROUND_CLASS = 2 # Revisar si este valor es la clase suelo

# =========================
# PROCESO
# =========================
def process_file(file_path):

    file_path = Path(file_path)
    out_path = OUTPUT_DIR / file_path.name

    if out_path.exists():
        print(f"⏭️ Saltando {file_path.name}")
        return

    print(f"Procesando {file_path.name}")

    las = laspy.read(file_path)

    coords = np.vstack((las.x, las.y)).T
    z = np.asarray(las.z)  # 🔥 importante convertir
    classification = np.asarray(las[ATTRIBUTE_CLASS])

    # =========================
    # 1️⃣ FILTRAR TERRENO
    # =========================
    ground_mask = classification == GROUND_CLASS   # <--- ÚNICA LÍNEA CORREGIDA

    if not np.any(ground_mask):
        print(f"⚠️ Sin puntos de suelo en {file_path.name}")
        return

    ground_xy = coords[ground_mask]
    ground_z = z[ground_mask]

    # =========================
    # 2️⃣ KDTree SOLO TERRENO
    # =========================
    tree = cKDTree(ground_xy)

    # =========================
    # 3️⃣ BUSCAR VECINOS (ROBUSTO)
    # =========================
    k = min(K_NEIGHBORS, len(ground_xy))

    dist, idx = tree.query(coords, k=k)

    # 🔥 CRÍTICO: asegurar shape 2D
    if k == 1:
        idx = idx[:, np.newaxis]

    # =========================
    # 4️⃣ CALCULAR Z NORMALIZADA
    # =========================
    znorm = np.zeros(len(z), dtype=np.float32)

    for i in range(len(z)):

        neighbors = ground_z[idx[i]]

        if len(neighbors) == 0:
            znorm[i] = 0
        else:
            znorm[i] = z[i] - np.median(neighbors)

    # =========================
    # 5️⃣ GUARDAR NUEVA DIMENSIÓN
    # =========================
    if "Znorm" not in las.point_format.dimension_names:
        las.add_extra_dim(
            laspy.ExtraBytesParams(name="Znorm", type=np.float32)
        )

    las.Znorm = znorm

    las.write(out_path)

    print(f"✔ Guardado {out_path.name}")


# =========================
# MAIN
# =========================
def main():

    files = list(INPUT_DIR.glob("*.laz")) + list(INPUT_DIR.glob("*.las"))

    print(f"Total archivos: {len(files)}\n")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}]")
        process_file(f)

    print("\n✔ PROCESO COMPLETADO")


if __name__ == "__main__":
    main()