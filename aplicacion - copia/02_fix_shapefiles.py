import os
from pathlib import Path

import geopandas as gpd
import shapely
from shapely.validation import make_valid
from shapely.ops import unary_union
from shapely import remove_repeated_points

# =========================
# CONFIG
# =========================
INPUT_DIR = Path(r"D:\80p\Tanda_3\shp_buffer_building")
OUTPUT_DIR = INPUT_DIR / "corrected"
GRID_SIZE = 0.01
GAP_CLOSE_DIST = 0.02
MIN_AREA = 1.0
SIMPLIFY_TOLERANCE = 0.001

OUTPUT_DIR.mkdir(exist_ok=True)

# =========================
# FUNCIÓN DE REPARACIÓN
# =========================
def explode_polygonal_geometry(geom, crs):

    gdf = gpd.GeoDataFrame(geometry=[geom], crs=crs)
    gdf = gdf.explode(index_parts=False)
    gdf = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])].copy()

    if gdf.empty:
        return gdf

    gdf = gdf.explode(index_parts=False)
    gdf = gdf[gdf.geometry.type == "Polygon"].copy()
    gdf = gdf[gdf.geometry.notnull()]
    gdf = gdf[~gdf.geometry.is_empty]

    return gdf


def clean_geometry(geom):

    if geom is None or geom.is_empty:
        return None

    # 1️⃣ make_valid → repara topología base
    geom = make_valid(geom)

    if geom.is_empty:
        return None

    geom = geom.buffer(0)
    geom = make_valid(geom)

    if geom.is_empty:
        return None

    geom = shapely.set_precision(geom, GRID_SIZE)
    geom = remove_repeated_points(geom, tolerance=0.0)
    geom = geom.buffer(0)
    geom = make_valid(geom)

    if geom.is_empty:
        return None

    return geom


def close_small_gaps(geom):

    if GAP_CLOSE_DIST <= 0 or geom is None or geom.is_empty:
        return geom

    closed = geom.buffer(GAP_CLOSE_DIST).buffer(-GAP_CLOSE_DIST)
    closed = make_valid(closed)

    if closed.is_empty:
        return geom

    return closed


def finalize_polygons(gdf):

    if gdf.empty:
        return gdf

    gdf["geometry"] = gdf["geometry"].apply(clean_geometry)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()

    if gdf.empty:
        return gdf

    gdf = explode_polygonal_geometry(unary_union(gdf.geometry.tolist()), gdf.crs)

    if gdf.empty:
        return gdf

    gdf["geometry"] = gdf["geometry"].apply(
        lambda geom: geom.simplify(SIMPLIFY_TOLERANCE, preserve_topology=True)
    )
    gdf["geometry"] = gdf["geometry"].apply(clean_geometry)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf = gdf[gdf.is_valid].copy()
    gdf = gdf[gdf.area > MIN_AREA].copy()

    return gdf


def fix_geometry(gdf):

    polygon_parts = []

    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue

        fixed_geom = clean_geometry(geom)

        if fixed_geom is None:
            continue

        exploded = explode_polygonal_geometry(fixed_geom, gdf.crs)

        if not exploded.empty:
            polygon_parts.extend(exploded.geometry.tolist())

    if not polygon_parts:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs)

    # Disolver el conjunto elimina overlaps entre buffers y deja una cobertura limpia.
    merged = unary_union(polygon_parts)
    merged = close_small_gaps(merged)
    merged = clean_geometry(merged)

    if merged is None:
        return gpd.GeoDataFrame(geometry=[], crs=gdf.crs)

    fixed = explode_polygonal_geometry(merged, gdf.crs)
    fixed = finalize_polygons(fixed)

    return fixed


# =========================
# MAIN
# =========================
def main():

    files = list(INPUT_DIR.glob("*.shp")) + list(INPUT_DIR.glob("*.gpkg"))
    total = len(files)

    print(f"Total shapefiles: {total}\n")

    for i, f in enumerate(files, 1):

        out_path = OUTPUT_DIR / f.name

        # 🔥 evitar reprocesar
        if out_path.exists():
            print(f"⏭️ [{i}/{total}] Saltando {f.name}")
            continue

        print(f"🔧 [{i}/{total}] Procesando {f.name}")

        try:
            gdf = gpd.read_file(f)

            if gdf.empty:
                print("⚠️ vacío, saltando")
                continue

            fixed = fix_geometry(gdf)

            if fixed.empty:
                print("⚠️ sin geometría válida tras reparación")
                continue

            fixed.to_file(out_path)

            print(f"✔ Guardado: {out_path.name}")

        except Exception as e:
            print(f"❌ ERROR en {f.name}: {e}")


if __name__ == "__main__":
    main()