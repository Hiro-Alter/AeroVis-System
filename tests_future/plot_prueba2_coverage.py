"""Genera la figura exactitud–cobertura con el registro histórico de Prueba 2."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


THRESHOLDS = (0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99)
MODELS = {"resnet18": "ResNet18", "mobilenetv3_small": "MobileNetV3 Small"}
CONDITIONS = {"none": "Sin oclusión añadida", "partial": "Con oclusión parcial"}


def curve(rows, model, condition):
    group = [r for r in rows if r["model"] == model and r["occlusion"] == condition]
    expected = 240 if condition == "none" else 40
    if len(group) != expected or len({row["file"] for row in group}) != expected:
        raise ValueError("Faltan capturas de la Prueba 2 o existen filas duplicadas.")
    for threshold in THRESHOLDS:
        eligible = [row for row in group if row["roi_valid"] == "True" and row["confidence"]
                    and float(row["confidence"]) >= threshold]
        if not eligible:
            continue
        correct = sum(row["gesture"] == row["prediction"] for row in eligible)
        yield threshold, 100*len(eligible)/len(group), 100*correct/len(eligible)


def draw(predictions, output):
    with predictions.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7), layout="constrained")
    fig.suptitle("Margen de la ROI fijo en 0,30", fontsize=11)
    percent = FuncFormatter(lambda val, _: f"{val:g}".replace(".", ","))
    for ax, (condition, title) in zip(axes, CONDITIONS.items()):
        for (model, label), color, marker, line in zip(
            MODELS.items(), ("#1f77b4", "#ff7f0e"), ("o", "s"), ("-", "--")
        ):
            data = list(curve(rows, model, condition))
            ax.plot([p[1] for p in data], [p[2] for p in data], marker=marker,
                    linestyle=line, color=color, label=label, markersize=4, linewidth=1.4,
                    markerfacecolor="white")
            _, x, y = next(p for p in data if p[0] == 0.95)
            ax.scatter(x, y, marker="o", s=77, facecolors="none", edgecolors="#242424",
                       linewidths=1, zorder=4)
        sample_count = 240 if condition == "none" else 40
        ax.set_title(f"{title} ({sample_count} fotos)", fontsize=10)
        ax.set_xlabel("Capturas elegibles (% del total)")
        ax.set_ylabel("Aciertos entre elegibles (%)")
        ax.xaxis.set_major_formatter(percent)
        ax.yaxis.set_major_formatter(percent)
        ax.grid(alpha=0.3)
    axes[0].set_xlim(right=100.20)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", markersize=7, markerfacecolor="none",
                          markeredgecolor="#242424", linestyle="none"))
    fig.legend(handles, [*labels, "Umbral 0,95"], loc="outside lower center",
               ncol=3, fontsize=9, frameon=False)
    fig.savefig(output, dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.predictions, args.output)
