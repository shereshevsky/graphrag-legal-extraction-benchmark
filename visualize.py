"""
Visualization module for benchmark results.

Generates comparison charts:
  1. JSON validity / schema conformance heatmap
  2. Entity F1 and Triple F1 grouped bar charts
  3. Hallucination rate comparison
  4. Latency comparison
  5. Performance by text complexity
  6. Radar chart per model (best strategy)
"""

import os
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from metrics import AggregateMetrics, SampleMetrics


# ── Style ─────────────────────────────────────────────────────────────

COLORS = ["#2196F3", "#FF9800", "#4CAF50", "#E91E63", "#9C27B0", "#00BCD4"]
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFAFA",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})


def _short_model(name: str) -> str:
    """Shorten model name for display."""
    return name.split(":")[0] if ":" in name else name


def _get_models_and_strategies(aggregates: List[AggregateMetrics]):
    models = list(dict.fromkeys(a.model for a in aggregates))
    strategies = list(dict.fromkeys(a.strategy for a in aggregates))
    return models, strategies


def _lookup(aggregates, model, strategy) -> AggregateMetrics:
    for a in aggregates:
        if a.model == model and a.strategy == strategy:
            return a
    return AggregateMetrics(model=model, strategy=strategy)


# ── Chart 1: JSON Validity & Schema Conformance Heatmap ───────────────

def chart_validity_heatmap(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, len(models) * 0.8)))

    for idx, (title, attr) in enumerate([
        ("JSON Validity Rate", "json_validity_rate"),
        ("Schema Conformance Rate", "schema_conformance_rate"),
    ]):
        ax = axes[idx]
        data = np.zeros((len(models), len(strategies)))
        for i, m in enumerate(models):
            for j, s in enumerate(strategies):
                a = _lookup(aggregates, m, s)
                data[i, j] = getattr(a, attr)

        im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(strategies)))
        ax.set_xticklabels(strategies, rotation=45, ha="right", fontsize=9)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([_short_model(m) for m in models], fontsize=9)
        ax.set_title(title)

        for i in range(len(models)):
            for j in range(len(strategies)):
                val = data[i, j]
                color = "white" if val < 0.5 else "black"
                ax.text(j, i, f"{val:.0%}", ha="center", va="center", color=color, fontsize=9)

        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle("Structured Output Reliability", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outdir / "01_validity_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Chart 2: Entity F1 and Triple F1 Grouped Bars ────────────────────

def chart_f1_comparison(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, (title, attr) in enumerate([
        ("Entity F1", "avg_entity_f1"),
        ("Triple F1", "avg_triple_f1"),
    ]):
        ax = axes[idx]
        x = np.arange(len(models))
        width = 0.8 / len(strategies)

        for si, strategy in enumerate(strategies):
            values = [getattr(_lookup(aggregates, m, strategy), attr) for m in models]
            offset = (si - len(strategies) / 2 + 0.5) * width
            bars = ax.bar(x + offset, values, width, label=strategy, color=COLORS[si % len(COLORS)])
            for bar, val in zip(bars, values):
                if val > 0:
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f"{val:.2f}", ha="center", va="bottom", fontsize=7)

        ax.set_xlabel("Model")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([_short_model(m) for m in models], rotation=30, ha="right")
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("Extraction Quality Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outdir / "02_f1_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Chart 3: Hallucination Rate ──────────────────────────────────────

def chart_hallucination(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.8 / len(strategies)

    for si, strategy in enumerate(strategies):
        values = [_lookup(aggregates, m, strategy).avg_hallucination_rate for m in models]
        offset = (si - len(strategies) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=strategy, color=COLORS[si % len(COLORS)])

    ax.set_xlabel("Model")
    ax.set_ylabel("Hallucination Rate")
    ax.set_title("Entity Hallucination Rate (lower is better)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([_short_model(m) for m in models], rotation=30, ha="right")
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    ax.legend()
    plt.tight_layout()
    fig.savefig(outdir / "03_hallucination_rate.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Chart 4: Latency Comparison ──────────────────────────────────────

def chart_latency(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.8 / len(strategies)

    for si, strategy in enumerate(strategies):
        values = [_lookup(aggregates, m, strategy).avg_latency for m in models]
        offset = (si - len(strategies) / 2 + 0.5) * width
        ax.bar(x + offset, values, width, label=strategy, color=COLORS[si % len(COLORS)])

    ax.set_xlabel("Model")
    ax.set_ylabel("Average Latency (seconds)")
    ax.set_title("Extraction Latency", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([_short_model(m) for m in models], rotation=30, ha="right")
    ax.legend()
    plt.tight_layout()
    fig.savefig(outdir / "04_latency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Chart 5: Performance by Complexity ───────────────────────────────

def chart_by_complexity(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)
    complexities = ["simple", "moderate", "complex"]

    # For this chart, use best strategy per model
    best_per_model = {}
    for model in models:
        best = max(
            [_lookup(aggregates, model, s) for s in strategies],
            key=lambda a: a.avg_triple_f1,
        )
        best_per_model[model] = best

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for idx, metric_key in enumerate(["avg_entity_f1", "avg_triple_f1"]):
        ax = axes[idx]
        x = np.arange(len(complexities))
        width = 0.8 / len(models)

        for mi, model in enumerate(models):
            agg = best_per_model[model]
            values = []
            for c in complexities:
                if c in agg.by_complexity:
                    values.append(agg.by_complexity[c].get(metric_key, 0))
                else:
                    values.append(0)
            offset = (mi - len(models) / 2 + 0.5) * width
            ax.bar(x + offset, values, width, label=_short_model(model), color=COLORS[mi % len(COLORS)])

        ax.set_xlabel("Text Complexity")
        ax.set_ylabel(metric_key.replace("avg_", "").replace("_", " ").title())
        ax.set_title(metric_key.replace("avg_", "").replace("_", " ").title() + " by Complexity")
        ax.set_xticks(x)
        ax.set_xticklabels(complexities)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=8)

    fig.suptitle("Performance Degradation by Text Complexity (Best Strategy per Model)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(outdir / "05_by_complexity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Chart 6: Radar Chart per Model ──────────────────────────────────

def chart_radar(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)

    # Use best strategy per model
    best_per_model = {}
    for model in models:
        best = max(
            [_lookup(aggregates, model, s) for s in strategies],
            key=lambda a: a.avg_triple_f1,
        )
        best_per_model[model] = best

    categories = [
        "JSON Valid", "Schema Valid", "Ent Precision",
        "Ent Recall", "Triple F1", "1 - Halluc",
    ]
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for mi, model in enumerate(models):
        a = best_per_model[model]
        values = [
            a.json_validity_rate,
            a.schema_conformance_rate,
            a.avg_entity_precision,
            a.avg_entity_recall,
            a.avg_triple_f1,
            1 - a.avg_hallucination_rate,
        ]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=_short_model(model), color=COLORS[mi % len(COLORS)])
        ax.fill(angles, values, alpha=0.1, color=COLORS[mi % len(COLORS)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title("Model Comparison Radar (Best Strategy)", fontsize=14, fontweight="bold", y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    plt.tight_layout()
    fig.savefig(outdir / "06_radar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Chart 7: Strategy Impact (which strategy helps most?) ───────────

def chart_strategy_impact(aggregates: List[AggregateMetrics], outdir: Path):
    models, strategies = _get_models_and_strategies(aggregates)

    fig, ax = plt.subplots(figsize=(12, 6))

    # For each model, show Triple F1 across strategies as connected points
    for mi, model in enumerate(models):
        values = [_lookup(aggregates, model, s).avg_triple_f1 for s in strategies]
        ax.plot(strategies, values, marker="o", linewidth=2, markersize=8,
                label=_short_model(model), color=COLORS[mi % len(COLORS)])

    ax.set_xlabel("Prompting Strategy")
    ax.set_ylabel("Average Triple F1")
    ax.set_title("Impact of Prompting Strategy on Triple F1", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.legend()
    plt.tight_layout()
    fig.savefig(outdir / "07_strategy_impact.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Master function ──────────────────────────────────────────────────

def generate_all_charts(
    aggregates: List[AggregateMetrics],
    sample_metrics: List[SampleMetrics],
    outdir: Path,
):
    """Generate all visualization charts."""
    outdir.mkdir(parents=True, exist_ok=True)

    chart_validity_heatmap(aggregates, outdir)
    chart_f1_comparison(aggregates, outdir)
    chart_hallucination(aggregates, outdir)
    chart_latency(aggregates, outdir)
    chart_by_complexity(aggregates, outdir)
    chart_radar(aggregates, outdir)
    chart_strategy_impact(aggregates, outdir)

    print(f"Generated 7 charts in {outdir}")
