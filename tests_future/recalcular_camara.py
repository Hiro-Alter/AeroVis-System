"""Recalcula las tasas de la prueba de adquisición sin abrir la cámara."""
import csv
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parent / "evidencia" / "prueba_camara"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def report(name, rows, count, key="total"):
    if len(rows) != count:
        raise ValueError(f"{name}: se esperaban {count} filas, hay {len(rows)}")
    period = mean(float(row[key]) for row in rows)
    print(f"{name:22} n={count}  {period:.2f} ms  {1000 / period:.2f} Hz", end="")
    if rows[0].get("mp"):
        for field in ("lectura", "mp", "sin_lectura", "pausa"):
            value = mean(float(row[field]) for row in rows)
            print(f"  {field}={value:.2f} ms", end="")
        print(f"  ROI={sum(int(row['roi']) for row in rows)}", end="")
    print()


def main():
    for fmt in ("YUY2", "MJPG"):
        files = sorted((BASE / "formatos_20261217_092322").glob(f"*_{fmt}.csv"))
        rows = [row for path in files for row in read(path)]
        report(f"Captura {fmt}", rows, 200, "intervalo_ms")

    for fmt, folder in (("YUY2", "20261217_091048"), ("MJPG", "mjpeg_20261217_092426")):
        rows = read(BASE / folder / "ciclos.csv")
        live = [r for r in rows if r["modo"].startswith("vivo_")]
        for pause in (10, 0):
            group = [r for r in live if r["modo"].endswith(f"_{pause}")]
            report(f"{fmt} pausa {pause} ms", group, 150)
        if fmt == "YUY2":
            report("Cámara sola", [r for r in rows if r["modo"].startswith("camara_")], 200)
            ram = [r for r in rows if r["modo"].startswith("ram_")]
            report("Reproducción en RAM", ram, 300)
            if [r["roi"] for r in live] != [r["roi"] for r in ram]:
                raise ValueError("Las detecciones en vivo y en memoria no coinciden por posición")


if __name__ == "__main__":
    main()
