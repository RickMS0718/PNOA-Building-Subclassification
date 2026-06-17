import laspy
from pathlib import Path

INPUT_DIR = Path(r"D:\80p\Tanda_3")   # Cambia por la ruta de tu tanda
OUTPUT_DIR = Path(r"D:\80p\Tanda_3\t3_clean")
OUTPUT_DIR.mkdir(exist_ok=True)

# Buscar archivos .laz y .las
files = list(INPUT_DIR.glob("*.laz")) + list(INPUT_DIR.glob("*.las"))
total = len(files)
print(f"Total archivos a procesar: {total}\n")

for i, f in enumerate(files, 1):
    print(f"[{i}/{total}] Procesando {f.name}")
    las = laspy.read(f)
    # Máscara: conservar puntos que NO sean clase 7 ni 12
    mask = (las.classification != 7) & (las.classification != 12)
    n_original = len(las.points)
    n_filtrados = mask.sum()
    # Crear nuevo archivo a partir del header original
    las_clean = laspy.LasData(las.header)
    # Asignar los puntos filtrados
    las_clean.points = las.points[mask]
    # Guardar
    out_path = OUTPUT_DIR / f.name
    las_clean.write(out_path)
    print(f"  -> Guardado {out_path.name} ({n_filtrados} puntos de {n_original}; eliminados {n_original - n_filtrados})\n")

print("✅ Proceso completado.")