"""Compara ResNet18 histórico y RGB en las capturas anotadas de la Prueba 2."""

import argparse
import csv
from dataclasses import replace
import hashlib
import importlib.metadata
import json
from math import comb
from pathlib import Path
import platform

import cv2
import numpy as np
import torch

from .evaluate_captures import (
    ROOT, GestureClassifier, GesturePredictor, ModelCatalog, VisionPipeline,
    group_rows, load_app_config, load_samples, pilot_rois, sha256, write_csv, write_json,
)
from src.vision.roi_extractor import extract_hand_roi


HISTORICAL = ROOT / "logs/prueba_2_capturas_repeticion_01/predictions.csv"
THRESHOLD = 0.95
MARGIN = 0.30
VARIANTS = ("mejorada", "rgb")


def predict_rgb(roi_bgr, classifier):
    spec = classifier.definition.input_spec
    resized = cv2.resize(roi_bgr, (spec.image_size, spec.image_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(classifier.device.torch_device)
    mean = torch.tensor(spec.mean, device=tensor.device, dtype=tensor.dtype).view(1, 3, 1, 1)
    std = torch.tensor(spec.std, device=tensor.device, dtype=tensor.dtype).view(1, 3, 1, 1)
    gesture, confidence, _ = classifier.predict((tensor - mean) / std)
    return gesture, confidence


def evaluate_sample(path, sample, config, enhanced, rgb):
    if sha256(path) != sample["image_sha256"]:
        raise ValueError(f"Archivo modificado durante la evaluación: {path}")
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Imagen ilegible: {path}")
    if config["camera"]["mirror"]:
        frame = cv2.flip(frame, 1)
    vision = VisionPipeline(config["vision"])
    try:
        hand = vision.detector.detect(frame)
        roi = extract_hand_roi(frame, hand.landmarks.landmark, MARGIN, vision.min_roi_size_px) if hand else None
    finally:
        vision.close()
    row = dict(**sample, hand_detected=hand is not None, roi_valid=roi is not None,
               roi_box=list(roi.box) if roi else None,
               roi_sha256=hashlib.sha256(roi.image_bgr.tobytes()).hexdigest() if roi else None)
    if roi:
        base = enhanced.predict_roi(roi.image_bgr)
        new = predict_rgb(roi.image_bgr, rgb)
        predictions = ((base.gesture, base.confidence), new)
    else:
        predictions = ((None, None), (None, None))
    for variant, (gesture, confidence) in zip(VARIANTS, predictions):
        eligible = confidence is not None and confidence >= THRESHOLD
        row.update({f"{variant}_prediction": gesture, f"{variant}_confidence": confidence,
                    f"{variant}_correct": gesture == sample["gesture"],
                    f"{variant}_eligible": eligible,
                    f"{variant}_eligible_correct": eligible and gesture == sample["gesture"]})
    return row


def summarize(rows):
    groups = group_rows(rows)
    groups["base_lit"] = [r for r in groups["base_all"] if r["lighting"] == "lit"]
    groups["base_dim"] = [r for r in groups["base_all"] if r["lighting"] == "dim"]
    results = []
    for name, group in groups.items():
        summary = dict(group=name, n=len(group), valid_rois=sum(r["roi_valid"] for r in group))
        for variant in VARIANTS:
            for metric in ("correct", "eligible", "eligible_correct"):
                summary[f"{variant}_{metric}"] = sum(r[f"{variant}_{metric}"] for r in group)
        for metric in ("correct", "eligible_correct"):
            only_enhanced = sum(r[f"mejorada_{metric}"] and not r[f"rgb_{metric}"] for r in group)
            only_rgb = sum(r[f"rgb_{metric}"] and not r[f"mejorada_{metric}"] for r in group)
            discordant = only_enhanced + only_rgb
            p = min(1, sum(comb(discordant, k) for k in range(min(only_enhanced, only_rgb) + 1))
                    / 2 ** (discordant - 1))
            summary.update({f"only_mejorada_{metric}": only_enhanced, f"only_rgb_{metric}": only_rgb,
                            f"mcnemar_exact_{metric}_p_descriptive": p})
        results.append(summary)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Directorio nuevo de resultados")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if output.is_relative_to(dataset) or output.exists():
        raise ValueError("Los resultados requieren una carpeta nueva fuera del dataset.")
    config_path = ROOT / "config/app_config.json"
    config = load_app_config(config_path)
    if (config["vision"]["hand_padding"], config["inference"]["min_confidence"]) != (MARGIN, THRESHOLD):
        raise ValueError("El ensayo requiere margen 0,30 y umbral 0,95.")
    base = ModelCatalog(config["models"]["manifest"]).get("resnet18")
    model_dir = ROOT / "models/resnet18_roi_raw"
    metadata_path, labels_path = model_dir / "metadata.json", model_dir / "labels.txt"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    spec = base.input_spec
    expected_input = dict(image_size=spec.image_size, color_order=spec.color_order, grayscale_to_rgb=False,
                          normalization=dict(mean=list(spec.mean), std=list(spec.std)))
    if any(metadata["input"][key] != value for key, value in expected_input.items()):
        raise ValueError("La entrada del modelo RGB difiere de la esperada.")
    if labels_path.read_text(encoding="utf-8").splitlines() != base.labels or metadata["class_names"] != base.labels:
        raise ValueError("El orden de clases difiere entre los modelos.")
    new = replace(base, name="resnet18_roi_raw", torchscript_path=model_dir / "model_torchscript.pt",
                  metadata_path=metadata_path, labels_path=labels_path)
    samples = load_samples(dataset, base.labels)
    with HISTORICAL.open(encoding="utf-8-sig", newline="") as stream:
        history = {r["file"]: r for r in csv.DictReader(stream) if r["model"] == "resnet18"}
    if {r["file"]: r["image_sha256"] for r in samples} != {k: r["image_sha256"] for k, r in history.items()}:
        raise ValueError("Las capturas difieren de la Prueba 2 histórica.")

    preferred, fallback = (config["inference"][k] for k in ("preferred_device", "fallback_device"))
    historical = GestureClassifier.load(base, preferred, fallback)
    rgb = GestureClassifier.load(new, preferred, fallback)
    if historical.device.torch_device != rgb.device.torch_device:
        raise ValueError("Las dos variantes deben ejecutarse en el mismo dispositivo.")
    enhanced = GesturePredictor(historical)
    rois, pilot = pilot_rois(ROOT / "tests/assets/hand_samples", config)
    if {r["sha256"] for r in pilot} & {r["image_sha256"] for r in samples}:
        raise ValueError("El calentamiento requiere fotografías ajenas al ensayo.")
    for roi in rois:
        enhanced.predict_roi(roi)
        predict_rgb(roi, rgb)

    rows = []
    for sample in samples:
        row = evaluate_sample(dataset / sample["file"], sample, config, enhanced, rgb)
        old = history[row["file"]]
        if (row["roi_sha256"] or "") != old["roi_sha256"] or (row["mejorada_prediction"] or "") != old["prediction"]:
            raise ValueError(f"No se reprodujo el recorte o la etiqueta histórica: {row['file']}")
        rows.append(row)
    groups = summarize(rows)
    confidence_differences = [
        abs(r["mejorada_confidence"] - float(history[r["file"]]["confidence"]))
        for r in rows if r["roi_valid"]
    ]
    info = dict(
        status="complete", scope="Capturas de un solo participante. McNemar por imagen, descriptivo.",
        device=historical.device.name, torch_device=str(historical.device.torch_device), python=platform.python_version(),
        package_versions={name: importlib.metadata.version(name) for name in ("torch", "mediapipe", "opencv-python", "numpy")},
        model_sha256={m.name: sha256(m.torchscript_path) for m in (base, new)},
        annotations_sha256=sha256(dataset / "annotations.json"), config_sha256=sha256(config_path),
        historical_predictions_sha256=sha256(HISTORICAL), evaluator_sha256=sha256(__file__),
        mirror=config["camera"]["mirror"], margin=MARGIN, threshold=THRESHOLD, warmup_rois=len(rois),
        historical_parity=dict(images=len(rows), matched_roi_and_label=len(rows),
                               max_confidence_difference=max(confidence_differences, default=None)),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "predicciones_pareadas.csv", rows)
    write_csv(output / "comparacion_por_condicion.csv", groups)
    write_json(output / "ejecucion.json", info)
    print(f"{len(rows)} capturas evaluadas. Resultados: {output}")


if __name__ == "__main__":
    main()
