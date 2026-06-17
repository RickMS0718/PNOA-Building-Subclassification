import os
from pathlib import Path
from multiprocessing import Pool, cpu_count

import laspy
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
import geopandas as gpd
from shapely.geometry import MultiPoint

# =========================
# CONFIG
# =========================
INPUT_DIR = r"D:\80p\Tanda_3\t3_clean"   # <--- CAMBIA SEGÚN TU CASO
OUTPUT_DIR = r"D:\80p\Tanda_3\shp_buffer_building"
BUFFER_DIST = 10
CRS = "EPSG:25830"

CLASS_TO_EXTRACT = [6]                # clase edificio
CLASS_ATTRIBUTE = "classification"    # nombre del campo de clasificación

CHUNK_SIZE = 2_000_000

# DBSCAN params
EPS_CLUSTER = 2
MIN_SAMPLES = 10

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# 1️⃣ LEER TODOS LOS PUNTOS (FILTRANDO CLASES 7 y 12)
# =========================
def get_all_points(laz_path):
    all_points = []
    class_points = []

    with laspy.open(laz_path) as f:
        for points in f.chunk_iterator(CHUNK_SIZE):
            coords = np.column_stack((points.x, points.y))
            classif = np.asarray(points[CLASS_ATTRIBUTE])

            # 🔥 FILTRAR RUIDO (7) Y SOLAPE (12)
            valid_mask = ~np.isin(classif, [7, 12])
            coords_valid = coords[valid_mask]
            all_points.append(coords_valid)

            # Extraer clase 6 solo entre los puntos válidos
            mask = np.isin(classif, CLASS_TO_EXTRACT) & valid_mask
            if np.any(mask):
                class_points.append(coords[mask])

    if not all_points:
        return None, None

    all_points = np.vstack(all_points)

    if not class_points:
        return all_points, None

    class_points = np.vstack(class_points)

    return all_points, class_points

# =========================
# 2️⃣ CLUSTERIZAR
# =========================
def cluster_class(points):
    # Reducir carga si hay muchos puntos
    if len(points) > 500_000:
        points = points[::3]

    clustering = DBSCAN(
        eps=EPS_CLUSTER,
        min_samples=MIN_SAMPLES,
        algorithm="kd_tree"
    ).fit(points)

    return clustering.labels_, points

# =========================
# 3️⃣ EXPANDIR CLUSTERS
# =========================
def expand_clusters(all_points, class_points, labels):
    unique_labels = [l for l in set(labels) if l != -1]
    polygons = []

    global_tree = cKDTree(all_points)

    for label in unique_labels:
        cluster_pts = class_points[labels == label]

        if len(cluster_pts) < 5:
            continue

        neighbors_idx = global_tree.query_ball_point(cluster_pts, r=BUFFER_DIST)
        neighbors_idx = np.unique(np.concatenate(neighbors_idx))
        selected_points = all_points[neighbors_idx]

        if len(selected_points) < 5:
            continue

        poly = MultiPoint(selected_points).convex_hull
        polygons.append(poly)

    return polygons

# =========================
# 4️⃣ PROCESO COMPLETO
# =========================
def process_las(laz_path):
    laz_path = Path(laz_path)
    print(f"Procesando {laz_path.name}")

    all_points, class_points = get_all_points(laz_path)

    if class_points is None:
        print(f"⚠️ Sin clases {CLASS_TO_EXTRACT}")
        return

    labels, sampled_points = cluster_class(class_points)
    polygons = expand_clusters(all_points, sampled_points, labels)

    if not polygons:
        print(f"⚠️ Sin polígonos")
        return

    gdf = gpd.GeoDataFrame(geometry=polygons, crs=CRS)
    out_path = Path(OUTPUT_DIR) / f"{laz_path.stem}.shp"
    gdf.to_file(out_path)
    print(f"✔ {len(polygons)} polígonos guardados")

# =========================
# MAIN (acepta .laz y .las)
# =========================
def main():
    # Buscar tanto .laz como .las
    files = list(Path(INPUT_DIR).glob("*.laz")) + list(Path(INPUT_DIR).glob("*.las"))
    total = len(files)
    print(f"Total archivos: {total}\n")

    if total == 0:
        print("⚠️ No se encontraron archivos .laz ni .las")
        return

    if total > 1:
        with Pool(cpu_count()) as p:
            for i, _ in enumerate(p.imap_unordered(process_las, files), 1):
                print(f"Progreso: {i}/{total} ({(i/total)*100:.1f}%)")
    else:
        process_las(files[0])

if __name__ == "__main__":
    main()