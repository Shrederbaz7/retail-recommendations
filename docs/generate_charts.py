"""Генерация графика сравнения моделей для README."""

from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT_DIR = Path(__file__).parent / "images"
OUTPUT_DIR.mkdir(exist_ok=True)

models = ["Baseline\n(Popularity)", "Item-Item\nCollaborative Filtering"]
precision = [0.0022, 0.0035]
colors = ["#6c757d", "#28a745"]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(models, precision, color=colors, width=0.5, edgecolor="black", linewidth=0.8)

for bar, value in zip(bars, precision, strict=True):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.0001,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )

ax.set_ylabel("Precision@10", fontsize=12)
ax.set_title("Model Comparison (Lift: +59.09%, p-value < 0.05)", fontsize=13)
ax.set_ylim(0, 0.005)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "metrics_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

print(f"[OK] Saved: {OUTPUT_DIR / 'metrics_comparison.png'}")
