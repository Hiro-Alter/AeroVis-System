"""Resume la ablación formal y calcula intervalos pareados por sujeto."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon


BRANCHES = ('rgb', 'clahe')
GEOMETRY = ('localization_iou', 'crop_iou', 'coverage', 'points_inside')


def open_pairs(folder):
    """Lee la salida original o la copia comprimida de la corrida formal."""
    path = folder / "pairs.jsonl"
    if path.is_file():
        return path.open("rb")
    return gzip.open(folder / "pairs.jsonl.gz", "rb")


def stats(values):
    array = np.asarray(values, dtype=float)
    return dict(n=len(array), mean=float(array.mean()), median=float(np.median(array)),
                p05=float(np.quantile(array, .05)), p95=float(np.quantile(array, .95))) if len(array) else dict(n=0)


def paired_stats(base, enhanced, subject, subjects):
    base, enhanced = np.asarray(base, dtype=float), np.asarray(enhanced, dtype=float)
    difference = enhanced - base
    count = np.bincount(subject, minlength=subjects)
    total = np.bincount(subject, weights=difference, minlength=subjects)
    present = count > 0
    count, total = count[present], total[present]
    rng = np.random.default_rng(42)
    boot = []
    for _ in range(40):
        draw = rng.integers(0, len(count), size=(250, len(count)))
        boot.extend(total[draw].sum(axis=1) / count[draw].sum(axis=1))
    return dict(n=len(base), subjects=len(count), mean_difference=float(difference.mean()),
                subject_bootstrap_ci95=np.quantile(boot, [.025, .975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = {f"{g['label']}/{entry['uuid']}.jpg": (entry['subject'], g['label'])
                for g in manifest['groups'] if g['cohort'] == 'vocabulario' for entry in g['files']}
    protocol = json.loads((args.run / 'protocol.json').read_text(encoding='utf-8'))
    digest = hashlib.sha256()
    rows = []
    keep = ('found', 'target', 'correct', 'eligible_correct', 'total_ms', 'contrast_ms', 'detector_ms',
            'roi_adjusted', 'roi_rectangular', 'roi_touches_border', 'ambiguous', 'roi', *GEOMETRY)
    with open_pairs(args.run) as stream:
        for line in stream:
            digest.update(line)
            original = json.loads(line)
            if expected.pop(original['file'], None) != (original['subject'], original['label']):
                raise ValueError(f"Archivo duplicado, ausente o incoherente: {original['file']}")
            for branch in BRANCHES:
                original[branch] = {key: original[branch].get(key) for key in keep}
                metrics = original[branch]
                metrics['target_and_correct'] = metrics['target'] and metrics['correct']
            rows.append(original)
    if expected or len(rows) != protocol['n']:
        raise ValueError('La corrida y el manifiesto deben contener los mismos archivos.')
    subject_names, subject = np.unique([row['subject'] for row in rows], return_inverse=True)
    n_subjects = len(subject_names)
    report = dict(n=len(rows), subjects=n_subjects, pairs_sha256=digest.hexdigest(),
                  manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
                  method=dict(bootstrap_replicates=10000, bootstrap_seed=42, unit='subject'))

    def scores(selected):
        count = {branch: {key: sum(bool(row[branch][key]) for row in selected)
                          for key in ('found', 'target', 'correct', 'target_and_correct', 'eligible_correct', 'roi', 'roi_adjusted',
                                      'roi_rectangular', 'roi_touches_border', 'ambiguous')}
                 for branch in BRANCHES}
        count['n'] = len(selected)
        count['reference_historical_correct'] = sum(row['reference_historical_correct'] for row in selected)
        count['reference_reconstructed_correct'] = sum(row['reference_reconstructed']['correct'] for row in selected)
        return count

    report['overall'] = scores(rows)
    report['per_class'] = {label: scores([row for row in rows if row['label'] == label])
                           for label in sorted({row['label'] for row in rows})}
    report['clahe_minus_rgb'] = {}
    for key in ('found', 'target', 'correct', 'target_and_correct', 'eligible_correct'):
        a, b = (np.asarray([row[branch][key] for row in rows], dtype=bool) for branch in BRANCHES)
        rgb_only, clahe_only = int((a & ~b).sum()), int((~a & b).sum())
        discordant = rgb_only + clahe_only
        report['clahe_minus_rgb'][key] = dict(**paired_stats(a, b, subject, n_subjects),
                                             rgb_only=rgb_only, clahe_only=clahe_only,
                                             exact_mcnemar_by_image_p=float(binomtest(clahe_only, discordant).pvalue)
                                             if discordant else 1.0)
    reference = [row['reference_historical_correct'] for row in rows]
    report['operating_rgb_minus_reference_historical'] = paired_stats(
        reference, [row['rgb']['correct'] for row in rows], subject, n_subjects)
    report['geometry_common'] = {}
    for key in GEOMETRY:
        available = np.asarray([all(row[b][key] is not None for b in BRANCHES) for row in rows])
        a, b = (np.asarray([row[branch][key] for row, ok in zip(rows, available) if ok]) for branch in BRANCHES)
        difference = b - a
        report['geometry_common'][key] = dict(rgb=stats(a), clahe=stats(b), difference=stats(difference),
                                            **paired_stats(a, b, subject[available], n_subjects),
                                            wilcoxon_by_image_p=float(wilcoxon(difference).pvalue)
                                            if np.any(difference) else 1.0)
    report['timing_ms'] = {branch: {key: stats([row[branch][key] for row in rows])
                                    for key in ('total_ms', 'contrast_ms', 'detector_ms')}
                           for branch in BRANCHES}
    with (args.run / 'analysis.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
