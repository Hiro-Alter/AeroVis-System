"""Selección y verificación retrospectiva de margen y umbral con la Prueba 2."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
from pathlib import Path
import platform

import cv2

from .evaluate_captures import (
    ROOT,
    GestureClassifier,
    GesturePredictor,
    ModelCatalog,
    VisionPipeline,
    load_app_config,
    load_samples,
    pilot_rois,
    sha256,
    write_csv,
    write_json,
)
from src.vision.roi_extractor import extract_hand_roi


MARGINS = (0.00, 0.15, 0.30, 0.45)
THRESHOLDS = (0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99)
BASELINE = (0.30, 0.95)
HISTORICAL = ROOT / "logs/prueba_2_capturas_repeticion_01/predictions.csv"


def predict(dataset, samples, margins, config, predictor):
    """Comparte los landmarks entre los recortes de una misma fotografía."""
    results = []
    for sample in samples:
        path = dataset / sample["file"]
        if sha256(path) != sample["image_sha256"]:
            raise ValueError(f"La imagen cambió durante la evaluación: {path}")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Imagen ilegible: {path}")
        if config["camera"]["mirror"]:
            frame = cv2.flip(frame, 1)
        vision = VisionPipeline(config["vision"])
        try:
            hand = vision.detector.detect(frame)
        finally:
            vision.close()
        for margin in margins:
            roi = extract_hand_roi(frame, hand.landmarks.landmark, margin, vision.min_roi_size_px) if hand else None
            pred = predictor.predict_roi(roi.image_bgr) if roi else None
            results.append(dict(
                **sample,
                margin=margin,
                hand_detected=hand is not None,
                roi_valid=roi is not None,
                roi_box=list(roi.box) if roi else None,
                roi_sha256=hashlib.sha256(roi.image_bgr.tobytes()).hexdigest() if roi else None,
                prediction=pred.gesture if pred else None,
                confidence=pred.confidence if pred else None,
            ))
    return results


def metrics(rows, pair):
    margin, threshold = pair
    cohort = [r for r in rows if r["margin"] == margin]
    eligible = [
        r for r in cohort
        if r["confidence"] is not None and r["confidence"] >= threshold
    ]
    correct = sum(r["prediction"] == r["gesture"] for r in eligible)
    total = len(cohort)
    return dict(
        margin=margin, threshold=threshold, images=total,
        valid_roi=sum(r["roi_valid"] for r in cohort),
        correct_before_threshold=sum(r["prediction"] == r["gesture"] for r in cohort),
        eligible=len(eligible), correct_eligible=correct, wrong_eligible=len(eligible)-correct,
        coverage=len(eligible)/total,
        accuracy_eligible=correct/len(eligible) if eligible else None,
        correct_eligible_fraction=correct/total,
    )


def choose(grid, baseline):
    viable = [r for r in grid if r["wrong_eligible"] <= baseline["wrong_eligible"]]
    return min(viable, key=lambda r: (
        -r["correct_eligible"], r["wrong_eligible"],
        abs(r["margin"]-BASELINE[0]), abs(r["threshold"]-BASELINE[1]),
        r["margin"], r["threshold"],
    ))


def historical_parity(rows, history):
    fixed = [r for r in rows if r["margin"] == BASELINE[0]]
    return dict(
        images=len(fixed),
        roi_hash_matches=sum((r["roi_sha256"] or "") == history[r["file"]]["roi_sha256"] for r in fixed),
        label_matches=sum((r["prediction"] or "") == history[r["file"]]["prediction"] for r in fixed),
        max_confidence_difference=max(
            (abs(r["confidence"]-float(history[r["file"]]["confidence"]))
             for r in fixed if r["confidence"] is not None and history[r["file"]]["confidence"]),
            default=None,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT/"config/app_config.json")
    parser.add_argument("--pilot-dir", type=Path, default=ROOT/"tests/assets/hand_samples")
    args = parser.parse_args()
    dataset, output = args.dataset.resolve(), args.output.resolve()
    if output.is_relative_to(dataset) or dataset.is_relative_to(output):
        raise ValueError("Coloca los resultados fuera de la carpeta del dataset.")
    config = load_app_config(args.config)
    if (config["vision"]["hand_padding"], config["inference"]["min_confidence"]) != BASELINE:
        raise ValueError("La configuración debe conservar la pareja histórica 0,30 / 0,95.")
    definition = ModelCatalog(config["models"]["manifest"]).get("resnet18")
    samples = load_samples(dataset, definition.labels)
    with HISTORICAL.open(encoding="utf-8-sig", newline="") as stream:
        history = {r["file"]: r for r in csv.DictReader(stream) if r["model"] == "resnet18"}
    if {r["file"]: r["image_sha256"] for r in samples} != {
        name: row["image_sha256"] for name, row in history.items()
    }:
        raise ValueError("Las huellas de las imágenes difieren del registro de la Prueba 2.")
    annotation_hash = sha256(dataset/"annotations.json")
    calibration = [r for r in samples if r["occlusion"] == "none" and r["repetition"] in (1, 2)]
    reserve = [r for r in samples if r["occlusion"] == "none" and r["repetition"] == 3]
    occlusion = [r for r in samples if r["occlusion"] == "partial"]
    if tuple(map(len, (calibration, reserve, occlusion))) != (160, 80, 40):
        raise ValueError("El reparto debe ser 160/80 y 40 capturas con oclusión.")
    output.mkdir(parents=True, exist_ok=False)
    rois, pilot = pilot_rois(args.pilot_dir, config)
    if {r["sha256"] for r in pilot} & {r["image_sha256"] for r in samples}:
        raise ValueError("El calentamiento debe usar imágenes externas a las 280 capturas.")
    classifier = GestureClassifier.load(definition, config["inference"]["preferred_device"],
                                       config["inference"]["fallback_device"])
    predictor = GesturePredictor(classifier)
    source = [*sorted((ROOT/"src/vision").glob("*.py")),
              *sorted((ROOT/"src/inference").glob("*.py")), Path(__file__).resolve(),
              ROOT/"tests_future/evaluate_captures.py"]
    info = dict(
        status="incomplete", model=definition.name, device=classifier.device.name,
        python=platform.python_version(),
        versions={name: importlib.metadata.version(name) for name in ("torch", "mediapipe", "opencv-python", "numpy")},
        weights_sha256=sha256(definition.torchscript_path),
        source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in source},
        config_sha256=sha256(args.config), annotations_sha256=annotation_hash,
        historical_predictions_sha256=sha256(HISTORICAL),
        mirror=config["camera"]["mirror"], margins=MARGINS, thresholds=THRESHOLDS, baseline=BASELINE,
        estimator="Fotografías independientes. Una detección por fotografía. ResNet18 y pesos fijos.",
        calibration_rule="Maximizar aciertos elegibles sin aumentar errores elegibles. Desempatar por menos errores, cercanía al margen y umbral de referencia, y el menor valor.",
        retention_rule="Adoptar la candidata si obtiene más aciertos elegibles y no aumenta errores elegibles en la reserva.",
        calibration_repetitions=[1, 2], verification_repetition=3, pilot=pilot,
    )
    write_json(output/"run_info.json", info)
    for i in range(10):
        predictor.predict_roi(rois[i % len(rois)])

    rows = predict(dataset, calibration, MARGINS, config, predictor)
    write_csv(output/"calibracion_por_imagen.csv", rows)
    grid = [metrics(rows, (margin, threshold)) for margin in MARGINS for threshold in THRESHOLDS]
    write_csv(output/"cuadricula_calibracion.csv", grid)
    baseline = metrics(rows, BASELINE)
    selection = choose(grid, baseline)
    selected = selection["margin"], selection["threshold"]
    pairs = tuple(dict.fromkeys((BASELINE, selected)))
    write_json(output/"seleccion_congelada.json", dict(reference=baseline, candidate=selection))
    print(f"Selección fijada antes de evaluar la reserva: {selected}", flush=True)

    margins = tuple(dict.fromkeys(pair[0] for pair in pairs))
    verified = predict(dataset, reserve, margins, config, predictor)
    blocked = predict(dataset, occlusion, margins, config, predictor)
    write_csv(output/"reserva_por_imagen.csv", verified)
    write_csv(output/"oclusion_por_imagen.csv", blocked)
    reference, candidate = metrics(verified, BASELINE), metrics(verified, selected)
    retains = (candidate["correct_eligible"] <= reference["correct_eligible"]
               or candidate["wrong_eligible"] > reference["wrong_eligible"])
    write_json(output/"resultados.json", dict(
        reference_reserve=reference, candidate_reserve=candidate,
        recommended=BASELINE if retains else selected,
        occlusion=[metrics(blocked, pair) for pair in pairs],
        historical_parity=historical_parity(rows + verified + blocked, history),
    ))
    write_json(output/"run_info.json", {**info, "status": "complete"})


if __name__ == "__main__":
    main()
