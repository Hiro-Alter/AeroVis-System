"""Compara el efecto de CLAHE en las mismas fotos originales y oscurecidas."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from tests_future.summarize_detector_ablation import open_pairs, paired_stats


def read_rows(folder, ids):
    rows = {}
    with open_pairs(folder) as stream:
        for line in stream:
            row = json.loads(line)
            image_id = Path(row["file"]).stem
            if image_id in ids:
                if image_id in rows:
                    raise ValueError(f"ID duplicado: {image_id}")
                rows[image_id] = row
    if rows.keys() != ids:
        raise ValueError(f"IDs faltantes en {folder}: {len(ids - rows.keys())}")
    return [rows[key] for key in sorted(ids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--dark", type=Path, required=True)
    parser.add_argument("--ids", type=Path, required=True)
    args = parser.parse_args()

    id_bytes = args.ids.read_bytes()
    ids = set(id_bytes.decode("utf-8").splitlines())
    original, dark = [json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
                      for folder in (args.original, args.dark)]
    settings = ("split", "clip_limit", "tile_grid", "match_iou", "model_sha256", "config_sha256",
                "annotation_hashes", "device", "mediapipe", "opencv")
    id_hash = hashlib.sha256(id_bytes).hexdigest()
    if (any(original[key] != dark[key] for key in settings)
            or original["dark_gamma"] is not None or dark["dark_gamma"] != 2
            or dark["ids_sha256"] != id_hash or dark["n"] != 1000 or len(ids) != 1000):
        raise ValueError("Los protocolos deben diferir solo en el subconjunto y el oscurecimiento previsto.")
    a, b = (read_rows(folder, ids) for folder in (args.original, args.dark))
    identity = ("file", "label", "subject", "image_sha256", "target_index", "boxes", "reference_roi")
    if any(x[key] != y[key] for x, y in zip(a, b) for key in identity):
        raise ValueError("Las corridas no coinciden en imágenes o anotaciones.")
    labels = Counter(row["label"] for row in a)
    if len(labels) != 10 or set(labels.values()) != {100} or len({(r["label"], r["subject"]) for r in a}) != 1000:
        raise ValueError("Se esperan 100 sujetos distintos por cada una de las diez clases.")
    names, subject = np.unique([row["subject"] for row in a], return_inverse=True)
    report = dict(ids_sha256=id_hash, gamma=2, n=len(a), subjects=len(names), per_class=dict(labels),
                  method=dict(bootstrap_replicates=10000, bootstrap_seed=42, unit="subject"), metrics={})
    for key in ("found", "target", "correct", "eligible_correct"):
        metric = {}
        effects = []
        for condition, rows in (("original", a), ("dark", b)):
            rgb, clahe = (np.asarray([r[branch][key] for r in rows], dtype=int) for branch in ("rgb", "clahe"))
            metric[condition] = dict(rgb=int(rgb.sum()), clahe=int(clahe.sum()),
                                     rgb_only=int((rgb > clahe).sum()), clahe_only=int((clahe > rgb).sum()),
                                     **paired_stats(rgb, clahe, subject, len(names)))
            effects.append(clahe - rgb)
        metric["dark_minus_original_effect"] = paired_stats(*effects, subject, len(names))
        report["metrics"][key] = metric
    with (args.dark / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
