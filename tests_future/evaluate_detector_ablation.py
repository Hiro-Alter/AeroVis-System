"""Ablación de CLAHE y concordancia entre ROI anotada y operativa en HaGRIDv2."""

import argparse
import csv
import hashlib
import importlib.metadata
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

from .evaluate_captures import (
    ROOT, GestureClassifier, GesturePredictor, ModelCatalog, load_app_config,
    load_samples, sha256, write_json,
)
from src.vision.roi_extractor import extract_hand_roi


def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / (area(a) + area(b) - overlap)


def references(official, historical, label, width, height):
    if official['user_id'] != historical['user_id']:
        raise ValueError('Los registros no corresponden al mismo sujeto.')
    boxes = []
    for x, y, w, h in official['bboxes']:
        box = (max(0, x*width), max(0, y*height), min(width, (x+w)*width), min(height, (y+h)*height))
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f'Caja oficial inválida: {box}')
        boxes.append(box)
    labels = official['labels']
    if len(boxes) != len(labels) or label not in labels:
        raise ValueError('La etiqueta no identifica una mano anotada.')
    x, y, w, h = historical['roi_bbox_norm']
    # El generador original normalizó ambos lados por la dimensión mayor de la imagen.
    x, y = round(x*width), round(y*height)
    side = round(w*max(width, height))
    square = x, y, x + side, y + side
    if w != h or side <= 0 or not (0 <= x < square[2] <= width and 0 <= y < square[3] <= height):
        raise ValueError(f'ROI histórica inválida: {square} en {width}×{height}')
    # El generador de entrenamiento usó la primera ocurrencia de la clase.
    return boxes, labels.index(label), square


def prediction(predictor, pixels, label, threshold):
    if pixels is None:
        return dict(gesture=None, confidence=None, correct=False, eligible_correct=False)
    result = predictor.predict_roi(pixels)
    correct = result.gesture == label
    return dict(gesture=result.gesture, confidence=result.confidence, correct=correct,
                eligible_correct=correct and result.confidence >= threshold)


def adjust_clahe(frame, clahe):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def increase_brightness(frame, increment):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.add(hsv[:, :, 2], increment)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def centered_square(frame, output_side=None):
    height, width = frame.shape[:2]
    side = min(height, width)
    x, y = (width - side) // 2, (height - side) // 2
    image = frame[y:y+side, x:x+side]
    if output_side is not None and output_side < side:
        image = cv2.resize(image, (output_side, output_side), interpolation=cv2.INTER_AREA)
    return image, (x, y, x+side, y+side)


def evaluate(frame, detector, predictor, config, label, reference, adjustment, match_iou, framing=False):
    start = perf_counter()
    image = adjustment(frame) if adjustment else frame
    window = None
    if framing and adjustment:
        image, window = image
    enhanced = perf_counter()
    result = detector.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    detected = perf_counter()
    hand = result.multi_hand_landmarks[0].landmark if result.multi_hand_landmarks else None
    height, width = frame.shape[:2]
    if hand and window:
        x1, y1, x2, y2 = window
        hand = [SimpleNamespace(x=(x1 + p.x*(x2-x1))/width, y=(y1 + p.y*(y2-y1))/height) for p in hand]
    roi = extract_hand_roi(frame, hand, config['vision']['hand_padding'],
                           config['vision'].get('min_roi_size_px', 5)) if hand else None
    prepared = perf_counter()
    output = prediction(predictor, roi.image_bgr if roi else None, label, config['inference']['min_confidence'])
    finished = perf_counter()
    points = [(p.x*width, p.y*height) for p in hand] if hand else []
    row = dict(**output, points=points, roi=roi.box if roi else None, found=bool(points),
               contrast_ms=(enhanced-start)*1000, detector_ms=(detected-enhanced)*1000,
               roi_ms=(prepared-detected)*1000, prediction_ms=(finished-prepared)*1000,
               total_ms=(finished-start)*1000)
    if reference is None:
        return row
    boxes, target, square = reference
    if framing:
        row['window'] = window or (0, 0, width, height)
        row['target_in_window'] = intersection(boxes[target], row['window']) / area(boxes[target])
    row.update(target=False, localization_iou=None, crop_iou=None, coverage=None, points_inside=None,
               ambiguous=False, landmark_box=None)
    if not points:
        return row
    xs, ys = zip(*points)
    box = min(xs), min(ys), max(xs), max(ys)
    scores = [iou(box, truth) for truth in boxes]
    best = max(range(len(scores)), key=scores.__getitem__)
    alternatives = sorted(scores, reverse=True)[1:]
    row['ambiguous'] = bool(alternatives and scores[best] >= match_iou and scores[best] - alternatives[0] <= 0.05)
    row['target'] = best == target and scores[target] >= match_iou and not row['ambiguous']
    row['landmark_box'] = box
    if row['target']:
        truth = boxes[target]
        row['localization_iou'] = scores[target]
        row['points_inside'] = sum(truth[0] <= x <= truth[2] and truth[1] <= y <= truth[3] for x, y in points)/len(points)
        if roi:
            row['crop_iou'] = iou(roi.box, square)
            row['coverage'] = intersection(roi.box, truth)/area(truth)
    if roi:
        x1, y1, x2, y2 = roi.box
        row['roi_rectangular'] = x2-x1 != y2-y1
        row['roi_touches_border'] = x1 == 0 or y1 == 0 or x2 == width or y2 == height
        expected_side = max(int(max(box[2]-box[0], box[3]-box[1])*(1+config['vision']['hand_padding'])),
                            config['vision'].get('min_roi_size_px', 5))
        unbounded_x = int((box[0]+box[2])/2 - expected_side/2)
        unbounded_y = int((box[1]+box[3])/2 - expected_side/2)
        row['roi_adjusted'] = roi.box != (unbounded_x, unbounded_y, unbounded_x+expected_side, unbounded_y+expected_side)
    return row


def summarize(rows, metric, alternative='clahe'):
    def stats(values):
        return dict(n=len(values), median=float(np.median(values)), p95=float(np.percentile(values, 95))) if values else dict(n=0)

    summary = dict(n=len(rows))
    for field in (metric, 'correct', 'eligible_correct'):
        summary[field] = {key: sum(row['rgb'][field] == a and row[alternative][field] == b for row in rows)
                          for key, a, b in [('both', True, True), ('rgb_only', True, False),
                                             (f'{alternative}_only', False, True), ('neither', False, False)]}
    for variant in ('rgb', alternative):
        values = [row[variant] for row in rows]
        summary[variant] = {key: stats([v[key] for v in values if v.get(key) is not None]) for key in
                            ('contrast_ms', 'detector_ms', 'roi_ms', 'prediction_ms', 'total_ms')}
        summary[variant].update({key: sum(bool(v.get(key)) for v in values) for key in
                                 ('roi_rectangular', 'roi_touches_border', 'roi_adjusted', 'ambiguous')})
    summary['geometry_common'] = {key: stats([row[alternative][key] - row['rgb'][key] for row in rows
                                             if row['rgb'].get(key) is not None and row[alternative].get(key) is not None])
                                  for key in ('localization_iou', 'crop_iou', 'coverage', 'points_inside')}
    if rows and 'reference_reconstructed' in rows[0]:
        summary['reference_reconstructed_correct'] = sum(row['reference_reconstructed']['correct'] for row in rows)
    if rows and 'reference_historical_correct' in rows[0]:
        summary['reference_historical_correct'] = sum(row['reference_historical_correct'] for row in rows)
    return summary


def brightness_retry(row):
    attempts = []
    for variant in ('rgb', 'brightness30', 'brightness60'):
        attempts.append(row[variant])
        if row[variant]['found']:
            break
    result = dict(attempts[-1], chosen=variant, attempts=len(attempts))
    for field in ('contrast_ms', 'detector_ms', 'roi_ms', 'prediction_ms', 'total_ms'):
        result[field] = sum(attempt[field] for attempt in attempts)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, help='Carpeta que contiene annotations y annotations_ROI_224')
    parser.add_argument('--split', choices=('test', 'val', 'own'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--clip-limit', type=float, default=2.0)
    parser.add_argument('--tile-grid', type=int, default=8)
    parser.add_argument('--match-iou', type=float, default=0.10)
    parser.add_argument('--historical-predictions', type=Path, help='CSV pareado de Prueba 1 con model_a_prediction')
    parser.add_argument('--dark-gamma', type=float, help='Exponente mayor a 1 aplicado por igual a las dos ramas')
    parser.add_argument('--ids', type=Path, help='Lista de UUID, uno por línea, para un subconjunto de HaGRIDv2')
    parser.add_argument('--brightness-check', action='store_true',
                        help='Compara RGB con HSV V +30, +60 y reintento condicionado en las capturas propias')
    parser.add_argument('--framing-check', action='store_true',
                        help='Compara RGB completo, recorte cuadrado centrado y el mismo recorte reducido a 300 px')
    args = parser.parse_args()
    if args.brightness_check and args.split != 'own':
        parser.error('--brightness-check se reserva para las capturas propias')
    if args.framing_check and (args.split != 'val' or args.dark_gamma is not None):
        parser.error('--framing-check requiere imágenes originales de validación')
    if args.split != 'own' and args.annotations is None:
        parser.error('--annotations es obligatorio para HaGRIDv2')
    if not (args.clip_limit > 0 and args.tile_grid > 0 and 0 < args.match_iou <= 1):
        parser.error('Parámetros de CLAHE o correspondencia fuera de rango')
    if args.dark_gamma is not None and (not np.isfinite(args.dark_gamma) or args.dark_gamma <= 1 or args.split == 'own'):
        parser.error('--dark-gamma requiere HaGRIDv2 y un exponente mayor a 1')
    if args.historical_predictions and (args.split != 'test' or args.dark_gamma is not None):
        parser.error('El registro de Prueba 1 solo corresponde al test original')
    if args.ids and args.split == 'own':
        parser.error('--ids corresponde a HaGRIDv2')
    args.images, args.output = args.images.resolve(), args.output.resolve()
    if args.output.is_relative_to(args.images):
        parser.error('La carpeta de resultados debe estar fuera de las imágenes')
    config_path = ROOT / 'config/app_config.json'
    config = load_app_config(config_path)
    definition = ModelCatalog(config['models']['manifest']).get('resnet18')
    inference = config['inference']
    predictor = GesturePredictor(GestureClassifier.load(definition, inference['preferred_device'], inference['fallback_device']))
    if args.framing_check:
        methods = [('rgb', None), ('square', centered_square),
                   ('square300', lambda frame: centered_square(frame, 300))]
    elif args.brightness_check:
        methods = [('rgb', None), ('brightness30', lambda frame: increase_brightness(frame, 30)),
                   ('brightness60', lambda frame: increase_brightness(frame, 60))]
    else:
        clahe = cv2.createCLAHE(clipLimit=args.clip_limit, tileGridSize=(args.tile_grid, args.tile_grid))
        methods = [('rgb', None), ('clahe', lambda frame: adjust_clahe(frame, clahe))]
    if args.split == 'own':
        samples = [(args.images / row['file'], row['gesture'], row) for row in load_samples(args.images, definition.labels)]
    else:
        samples = [(path, path.parent.name, {}) for path in sorted(args.images.glob('*/*.jpg'))]
    if args.ids:
        ids = args.ids.read_text(encoding='utf-8-sig').splitlines()
        requested = set(ids)
        samples = [sample for sample in samples if sample[0].stem in requested]
        if len(samples) != len(ids) or len(requested) != len(ids):
            raise ValueError('Hay UUID ausentes o duplicados en el subconjunto.')
    if not samples:
        raise ValueError('No se encontraron imágenes de entrada.')
    annotation_hashes = {}
    annotations = {}
    if args.split != 'own':
        for label in sorted({label for _, label, _ in samples}):
            records = []
            for folder in ('annotations', 'annotations_ROI_224'):
                path = args.annotations/folder/args.split/f'{label}.json'
                raw = path.read_bytes()
                annotation_hashes[f'{folder}/{label}'] = hashlib.sha256(raw).hexdigest()
                records.append(json.loads(raw))
            annotations[label] = records
    history = {}
    if args.historical_predictions:
        with args.historical_predictions.open(encoding='utf-8-sig', newline='') as archive:
            for record in csv.DictReader(archive):
                name = record['image']
                if name in history:
                    raise ValueError(f'Predicción histórica duplicada: {name}')
                history[name] = record
        for path, label, _ in samples:
            record = history[path.relative_to(args.images).as_posix()]
            if definition.labels[int(record['target'])] != label:
                raise ValueError(f'Etiqueta histórica distinta para {path.name}')
    gamma_lut = (np.rint((np.arange(256) / 255)**args.dark_gamma * 255).astype(np.uint8)
                 if args.dark_gamma is not None else None)
    args.output.mkdir(parents=True)
    write_json(args.output/'protocol.json', dict(split=args.split, images=str(args.images), n=len(samples),
               clip_limit=None if args.brightness_check or args.framing_check else args.clip_limit,
               tile_grid=None if args.brightness_check or args.framing_check else args.tile_grid, match_iou=args.match_iou,
               **({'framing': {'crop': 'centered_short_side', 'downsample_side': 300,
                               'interpolation': 'INTER_AREA'}} if args.framing_check else {}),
               brightness_hsv_v=[30, 60] if args.brightness_check else [],
               model_sha256=sha256(definition.torchscript_path), config_sha256=sha256(config_path),
               annotation_hashes=annotation_hashes, device=str(predictor.classifier.device.torch_device),
               dark_gamma=args.dark_gamma, ids_sha256=sha256(args.ids) if args.ids else None,
               historical_predictions_sha256=sha256(args.historical_predictions) if args.historical_predictions else None,
               mediapipe=importlib.metadata.version('mediapipe'), opencv=cv2.__version__))
    rows = []
    print(f'Inicio de {args.split}: {len(samples):,} imágenes.', flush=True)
    run_start = perf_counter()
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=config['vision']['max_num_hands'],
                                 min_detection_confidence=config['vision']['min_detection_confidence']) as detector, \
            (args.output/'pairs.jsonl').open('x', encoding='utf-8') as stream:
        for index, (path, label, sample) in enumerate(samples):
            # Pillow conserva la orientación de archivo que usó el generador histórico.
            raw = path.read_bytes()
            with Image.open(BytesIO(raw)) as original:
                image = original.convert('RGB')
            frame = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            if gamma_lut is not None:
                frame = cv2.LUT(frame, gamma_lut)
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            reference = None
            row = dict(file=path.relative_to(args.images).as_posix(), label=label,
                       image_width=image.width, image_height=image.height, image_sha256=hashlib.sha256(raw).hexdigest())
            if args.split == 'own':
                row.update(sample)
                if config['camera']['mirror']:
                    frame = cv2.flip(frame, 1)
            else:
                official, historical = (record[path.stem] for record in annotations[label])
                reference = references(official, historical, label, image.width, image.height)
                boxes, target, square = reference
                crop = image.crop(square).resize((224, 224), Image.Resampling.LANCZOS)
                row.update(subject=official['user_id'], boxes=boxes, target_index=target, reference_roi=square,
                           reference_label_count=official['labels'].count(label),
                           reference_reconstructed=prediction(predictor, cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR),
                                                              label, inference['min_confidence']))
                if history:
                    historic = history[row['file']]
                    row['reference_historical_correct'] = historic['target'] == historic['model_a_prediction']
            if index == 0:
                for _ in range(3):
                    for _, method in methods:
                        evaluate(frame, detector, predictor, config, label, reference, method, args.match_iou,
                                 framing=args.framing_check)
            offset = index % len(methods)
            for variant, method in methods[offset:] + methods[:offset]:
                row[variant] = evaluate(frame, detector, predictor, config, label, reference, method, args.match_iou,
                                        framing=args.framing_check)
            if args.brightness_check:
                row['retry'] = brightness_retry(row)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            rows.append(row)
            completed = index + 1
            if completed == 1 or completed % 500 == 0 or completed == len(samples):
                stream.flush()
                elapsed_min = (perf_counter() - run_start) / 60
                remaining_min = elapsed_min * (len(samples) - completed) / completed
                print(f'{completed:,}/{len(samples):,} imágenes | {elapsed_min:.1f} min transcurridos '
                      f'| {remaining_min:.1f} min estimados restantes', flush=True)
    groups = {'all': rows}
    if args.split == 'own':
        for condition in ('lit', 'dim'):
            groups[condition] = [r for r in rows if r['lighting'] == condition and r['occlusion'] == 'none']
        groups['partial'] = [r for r in rows if r['occlusion'] == 'partial']
    metric = 'found' if args.split == 'own' else 'target'
    if args.framing_check:
        groups['whole_target_inside'] = [r for r in rows if r['square']['target_in_window'] == 1]
        groups['target_cut_or_outside'] = [r for r in rows if r['square']['target_in_window'] < 1]
        summary = {key: {variant: summarize(group, metric, variant) for variant in ('square', 'square300')}
                   for key, group in groups.items()}
    elif args.brightness_check:
        summary = {key: {variant: summarize(group, metric, variant) for variant in ('brightness30', 'brightness60', 'retry')}
                   for key, group in groups.items()}
    else:
        summary = {key: summarize(group, metric) for key, group in groups.items()}
    write_json(args.output/'summary.json', summary)
    print(f'Resumen guardado en {args.output / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
