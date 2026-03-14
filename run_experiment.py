#!/usr/bin/env python3
"""
GraphRAG Structured Extraction Benchmark — Main Experiment Runner

Supports three execution modes for GPU utilization:
  1. sequential  (--parallel 1)  — baseline, one request at a time
  2. concurrent  (--parallel N)  — N async requests via aiohttp
  3. vLLM        (--backend vllm) — continuous batching for max throughput

Usage:
    python run_experiment.py                              # sequential, ollama
    python run_experiment.py --parallel 4                 # 4 concurrent requests
    python run_experiment.py --backend vllm --parallel 8  # vLLM + 8 concurrent
    python run_experiment.py --dry-run                    # show plan only
"""

import argparse
import asyncio
import csv
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

from dataset import DATASET, Sample
from extraction import (
    DEFAULT_MODELS,
    ExtractionResult,
    GPUMonitor,
    RemoteGPUMonitor,
    check_ollama_available,
    check_vllm_available,
    extract,
    extract_batch_async,
    filter_available_models,
    list_vllm_models,
    set_backend_urls,
    warmup_model,
)
from metrics import (
    AggregateMetrics,
    SampleMetrics,
    aggregate_metrics,
    evaluate_sample,
)
from prompts import STRATEGIES, build_prompt, get_strategy_names

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def setup_dirs():
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


def run_single(
    model: str,
    strategy_name: str,
    sample: Sample,
    backend: str = "ollama",
    gpu_monitor: GPUMonitor = None,
) -> tuple:
    """Run extraction + evaluation for a single combination."""
    prompt, format_schema = build_prompt(strategy_name, sample.text)
    result = extract(
        model, strategy_name, sample.id, prompt, format_schema, backend, gpu_monitor
    )
    metrics = evaluate_sample(result, sample)
    return result, metrics


def save_raw_result(result: ExtractionResult, run_dir: Path):
    fname = f"{result.model.replace(':', '_').replace('/', '_')}_{result.strategy}_{result.sample_id}.json"
    path = run_dir / fname
    data = {
        "model": result.model,
        "strategy": result.strategy,
        "sample_id": result.sample_id,
        "json_valid": result.json_valid,
        "schema_valid": result.schema_valid,
        "latency_seconds": round(result.latency_seconds, 3),
        "gpu_utilization": round(result.gpu_utilization, 1)
        if result.gpu_utilization
        else None,
        "error": result.error,
        "entities": result.entities,
        "triples": result.triples,
        "raw_response": result.raw_response[:2000],
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def save_summary_csv(all_metrics: List[SampleMetrics], path: Path):
    fieldnames = [
        "sample_id",
        "model",
        "strategy",
        "json_valid",
        "schema_valid",
        "entity_precision",
        "entity_recall",
        "entity_f1",
        "triple_precision",
        "triple_recall",
        "triple_f1",
        "hallucination_rate",
        "latency_seconds",
        "num_extracted_entities",
        "num_extracted_triples",
        "num_gold_entities",
        "num_gold_triples",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in all_metrics:
            writer.writerow(
                {
                    "sample_id": m.sample_id,
                    "model": m.model,
                    "strategy": m.strategy,
                    "json_valid": m.json_valid,
                    "schema_valid": m.schema_valid,
                    "entity_precision": round(m.entity_precision, 4),
                    "entity_recall": round(m.entity_recall, 4),
                    "entity_f1": round(m.entity_f1, 4),
                    "triple_precision": round(m.triple_precision, 4),
                    "triple_recall": round(m.triple_recall, 4),
                    "triple_f1": round(m.triple_f1, 4),
                    "hallucination_rate": round(m.hallucination_rate, 4),
                    "latency_seconds": round(m.latency_seconds, 3),
                    "num_extracted_entities": m.num_extracted_entities,
                    "num_extracted_triples": m.num_extracted_triples,
                    "num_gold_entities": m.num_gold_entities,
                    "num_gold_triples": m.num_gold_triples,
                }
            )


def save_aggregate_csv(aggregates: List[AggregateMetrics], path: Path):
    fieldnames = [
        "model",
        "strategy",
        "num_samples",
        "json_validity_rate",
        "schema_conformance_rate",
        "avg_entity_precision",
        "avg_entity_recall",
        "avg_entity_f1",
        "avg_triple_precision",
        "avg_triple_recall",
        "avg_triple_f1",
        "avg_hallucination_rate",
        "avg_latency",
        "median_latency",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for a in aggregates:
            writer.writerow(
                {
                    "model": a.model,
                    "strategy": a.strategy,
                    "num_samples": a.num_samples,
                    "json_validity_rate": round(a.json_validity_rate, 4),
                    "schema_conformance_rate": round(a.schema_conformance_rate, 4),
                    "avg_entity_precision": round(a.avg_entity_precision, 4),
                    "avg_entity_recall": round(a.avg_entity_recall, 4),
                    "avg_entity_f1": round(a.avg_entity_f1, 4),
                    "avg_triple_precision": round(a.avg_triple_precision, 4),
                    "avg_triple_recall": round(a.avg_triple_recall, 4),
                    "avg_triple_f1": round(a.avg_triple_f1, 4),
                    "avg_hallucination_rate": round(a.avg_hallucination_rate, 4),
                    "avg_latency": round(a.avg_latency, 3),
                    "median_latency": round(a.median_latency, 3),
                }
            )


def print_summary_table(aggregates: List[AggregateMetrics]):
    try:
        from tabulate import tabulate
    except ImportError:
        for a in aggregates:
            print(
                f"{a.model:20s} | {a.strategy:20s} | JSON:{a.json_validity_rate:.0%} | Schema:{a.schema_conformance_rate:.0%} | EntF1:{a.avg_entity_f1:.3f} | TriF1:{a.avg_triple_f1:.3f} | Halluc:{a.avg_hallucination_rate:.3f} | Lat:{a.avg_latency:.1f}s"
            )
        return

    headers = [
        "Model",
        "Strategy",
        "JSON%",
        "Schema%",
        "Ent-P",
        "Ent-R",
        "Ent-F1",
        "Tri-P",
        "Tri-R",
        "Tri-F1",
        "Halluc%",
        "Lat(s)",
    ]
    rows = []
    for a in aggregates:
        rows.append(
            [
                a.model.split(":")[0] if ":" in a.model else a.model[:15],
                a.strategy,
                f"{a.json_validity_rate:.0%}",
                f"{a.schema_conformance_rate:.0%}",
                f"{a.avg_entity_precision:.3f}",
                f"{a.avg_entity_recall:.3f}",
                f"{a.avg_entity_f1:.3f}",
                f"{a.avg_triple_precision:.3f}",
                f"{a.avg_triple_recall:.3f}",
                f"{a.avg_triple_f1:.3f}",
                f"{a.avg_hallucination_rate:.3f}",
                f"{a.avg_latency:.1f}",
            ]
        )

    print("\n" + "=" * 80)
    print("GRAPHRAG STRUCTURED EXTRACTION BENCHMARK — RESULTS")
    print("=" * 80)
    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print()


# ═══════════════════════════════════════════════════════════════════════
#  Async batch runner (the key GPU utilization improvement)
# ═══════════════════════════════════════════════════════════════════════


async def run_model_batch_async(
    model: str,
    strategies: List[str],
    samples: List[Sample],
    repeat: int,
    backend: str,
    max_concurrent: int,
    gpu_monitor: GPUMonitor,
) -> tuple:
    """
    Run all (strategy × sample × repeat) combinations for a SINGLE model
    concurrently. This is the core throughput optimization:

    - Groups by model to avoid model swapping (Ollama unloads/reloads)
    - Fires N requests concurrently so the GPU can batch them
    - With OLLAMA_NUM_PARALLEL=N, Ollama processes them in parallel
    - With vLLM, continuous batching handles this natively
    """
    # Build all tasks for this model
    tasks = []
    task_samples = []  # parallel list to map results back to samples
    for strategy in strategies:
        for sample in samples:
            for _ in range(repeat):
                prompt, format_schema = build_prompt(strategy, sample.text)
                tasks.append(
                    {
                        "model": model,
                        "strategy": strategy,
                        "sample_id": sample.id,
                        "prompt": prompt,
                        "format_schema": format_schema,
                    }
                )
                task_samples.append(sample)

    logger.info(
        f"  Dispatching {len(tasks)} requests with max_concurrent={max_concurrent}"
    )

    results = await extract_batch_async(tasks, backend, max_concurrent, gpu_monitor)

    # Evaluate
    all_metrics = []
    for result, sample in zip(results, task_samples):
        metrics = evaluate_sample(result, sample)
        all_metrics.append(metrics)

    return results, all_metrics


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="GraphRAG Structured Extraction Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_experiment.py --parallel 4                 # 4x concurrent Ollama
  python run_experiment.py --backend vllm --parallel 8  # vLLM continuous batching
  python run_experiment.py --gpu-guide                  # show optimization tips
  python run_experiment.py --no-warmup --parallel 1     # raw sequential baseline
        """,
    )
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--samples", nargs="+", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Max concurrent requests per model (1=sequential, 4+=concurrent). "
        "For Ollama, also set OLLAMA_NUM_PARALLEL to match.",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "vllm"],
        default="ollama",
        help="Inference backend (default: ollama)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip model warmup (include cold-start in measurements)",
    )
    parser.add_argument(
        "--no-gpu-monitor",
        action="store_true",
        help="Disable GPU utilization monitoring",
    )
    parser.add_argument(
        "--gpu-guide",
        action="store_true",
        help="Print GPU optimization guide and exit",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default=None,
        help="Remote Ollama API URL (e.g. http://gpu-server:11434)",
    )
    parser.add_argument(
        "--vllm-url",
        type=str,
        default=None,
        help="Remote vLLM API URL (e.g. http://gpu-server:8000)",
    )
    parser.add_argument(
        "--gpu-ssh",
        type=str,
        default=None,
        help="SSH host for remote GPU monitoring (e.g. user@gpu-server). "
        "Uses SSH to run nvidia-smi on the remote machine.",
    )
    args = parser.parse_args()

    # ── Configure remote URLs ─────────────────────────────────────
    if args.ollama_url or args.vllm_url:
        set_backend_urls(args.ollama_url, args.vllm_url)

    setup_dirs()

    # ── Check backend ─────────────────────────────────────────────
    if not args.dry_run:
        if args.backend == "ollama":
            if not check_ollama_available():
                logger.error("Ollama is not running. Start with `ollama serve`.")
                sys.exit(1)
            if args.parallel > 1:
                logger.info(
                    f"Running with --parallel {args.parallel}. "
                    f"Ensure OLLAMA_NUM_PARALLEL>={args.parallel} is set."
                )
        elif args.backend == "vllm":
            if not check_vllm_available():
                logger.error("vLLM server not running at localhost:8000.")
                sys.exit(1)

    # ── Resolve models ────────────────────────────────────────────
    requested_models = args.models or DEFAULT_MODELS
    if args.dry_run:
        models = requested_models
    elif args.backend == "vllm":
        models = list_vllm_models() if not args.models else requested_models
        if not models:
            logger.error("No models available on vLLM server.")
            sys.exit(1)
    else:
        models = filter_available_models(requested_models)
        if not models:
            logger.error(f"None of the requested models available: {requested_models}")
            sys.exit(1)
        missing = set(requested_models) - set(models)
        if missing:
            logger.warning(f"Skipping unavailable models: {missing}")

    # ── Resolve strategies & samples ──────────────────────────────
    strategies = args.strategies or get_strategy_names()
    invalid = set(strategies) - set(get_strategy_names())
    if invalid:
        logger.error(f"Invalid strategies: {invalid}")
        sys.exit(1)

    # Auto-skip ollama_constrained for vLLM (Ollama-specific format parameter)
    if args.backend == "vllm" and "ollama_constrained" in strategies:
        strategies = [s for s in strategies if s != "ollama_constrained"]
        logger.info(
            "Skipping 'ollama_constrained' strategy (Ollama-specific, not supported on vLLM)"
        )

    if args.samples:
        samples = [s for s in DATASET if s.id in args.samples]
        if not samples:
            logger.error(f"No matching samples: {args.samples}")
            sys.exit(1)
    else:
        samples = DATASET

    # ── Plan ──────────────────────────────────────────────────────
    total_runs = len(models) * len(strategies) * len(samples) * args.repeat
    logger.info("Experiment plan:")
    logger.info(f"  Backend:    {args.backend}")
    logger.info(f"  Parallel:   {args.parallel}")
    logger.info(f"  Models:     {models}")
    logger.info(f"  Strategies: {strategies}")
    logger.info(f"  Samples:    {len(samples)}")
    logger.info(f"  Repeats:    {args.repeat}")
    logger.info(f"  Total runs: {total_runs}")

    if args.dry_run:
        logger.info("Dry run complete.")
        return

    # ── GPU monitor ───────────────────────────────────────────────
    gpu_monitor = None
    if not args.no_gpu_monitor:
        if args.gpu_ssh:
            gpu_monitor = RemoteGPUMonitor(ssh_host=args.gpu_ssh, interval=1.0)
            logger.info(f"Remote GPU monitoring via SSH: {args.gpu_ssh}")
        else:
            gpu_monitor = GPUMonitor(interval=0.5)
        gpu_monitor.start_sync()
        logger.info("GPU monitoring started (0.5s interval)")

    # ── Run ───────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = RESULTS_DIR / f"run_{timestamp}"
    run_dir.mkdir(exist_ok=True)

    all_results: List[ExtractionResult] = []
    all_metrics: List[SampleMetrics] = []
    wall_start = time.perf_counter()

    for model in models:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"MODEL: {model}")
        logger.info(f"{'=' * 60}")

        # Warmup: load model into GPU memory before timing
        if not args.no_warmup:
            warmup_model(model, args.backend)

        if args.parallel > 1:
            # ── CONCURRENT execution ──────────────────────────────
            logger.info(
                f"Running {len(strategies)}×{len(samples)}×{args.repeat} = "
                f"{len(strategies) * len(samples) * args.repeat} extractions concurrently"
            )

            results, metrics = asyncio.run(
                run_model_batch_async(
                    model,
                    strategies,
                    samples,
                    args.repeat,
                    args.backend,
                    args.parallel,
                    gpu_monitor,
                )
            )
            all_results.extend(results)
            all_metrics.extend(metrics)

            # Log summary for this model
            valid = sum(1 for m in metrics if m.schema_valid)
            avg_f1 = sum(m.triple_f1 for m in metrics if m.schema_valid) / max(valid, 1)
            logger.info(
                f"  Schema valid: {valid}/{len(metrics)}, Avg Triple F1: {avg_f1:.3f}"
            )

        else:
            # ── SEQUENTIAL execution ──────────────────────────────
            completed = 0
            model_total = len(strategies) * len(samples) * args.repeat
            for strategy in strategies:
                for sample in samples:
                    for rep in range(args.repeat):
                        completed += 1
                        logger.info(
                            f"  [{completed}/{model_total}] {strategy} / {sample.id}"
                        )

                        result, metrics = run_single(
                            model,
                            strategy,
                            sample,
                            args.backend,
                            gpu_monitor,
                        )
                        all_results.append(result)
                        all_metrics.append(metrics)

                        status = (
                            "OK"
                            if metrics.schema_valid
                            else (
                                "JSON_FAIL" if not metrics.json_valid else "SCHEMA_FAIL"
                            )
                        )
                        logger.info(
                            f"    {status} | EntF1={metrics.entity_f1:.3f} "
                            f"TriF1={metrics.triple_f1:.3f} "
                            f"Lat={metrics.latency_seconds:.1f}s"
                        )

        # Save raw results for this model
        for result in all_results[-len(strategies) * len(samples) * args.repeat :]:
            save_raw_result(result, run_dir)

    wall_elapsed = time.perf_counter() - wall_start

    # ── Stop GPU monitor ──────────────────────────────────────────
    if gpu_monitor:
        gpu_monitor.stop()

    # ── Save results ──────────────────────────────────────────────
    save_summary_csv(all_metrics, RESULTS_DIR / "per_sample_metrics.csv")
    logger.info(f"Per-sample metrics: {RESULTS_DIR / 'per_sample_metrics.csv'}")

    aggregates = []
    for model in models:
        for strategy in strategies:
            agg = aggregate_metrics(all_metrics, model, strategy)
            aggregates.append(agg)

    save_aggregate_csv(aggregates, RESULTS_DIR / "aggregate_metrics.csv")

    # ── Save config + GPU summary ─────────────────────────────────
    config = {
        "timestamp": timestamp,
        "backend": args.backend,
        "parallel": args.parallel,
        "warmup": not args.no_warmup,
        "models": models,
        "strategies": strategies,
        "num_samples": len(samples),
        "sample_ids": [s.id for s in samples],
        "repeats": args.repeat,
        "total_runs": total_runs,
        "wall_time_seconds": round(wall_elapsed, 2),
        "throughput_runs_per_sec": round(total_runs / wall_elapsed, 3)
        if wall_elapsed > 0
        else 0,
    }
    if gpu_monitor:
        config["gpu_summary"] = gpu_monitor.get_summary()

    with open(RESULTS_DIR / "experiment_config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ── Print summary ─────────────────────────────────────────────
    print_summary_table(aggregates)

    print(f"\n{'─' * 60}")
    print(f"Wall time:        {wall_elapsed:.1f}s")
    print(f"Total extractions: {total_runs}")
    print(f"Throughput:        {total_runs / wall_elapsed:.2f} extractions/sec")
    if gpu_monitor and gpu_monitor.samples:
        gs = gpu_monitor.get_summary()
        print(f"Avg GPU util:      {gs['avg_gpu_util']:.1f}%")
        print(f"Max GPU util:      {gs['max_gpu_util']:.1f}%")
        print(f"Avg GPU mem:       {gs['avg_mem_used_mb']:.0f} MB")
    print(f"{'─' * 60}")

    # ── Charts ────────────────────────────────────────────────────
    try:
        from visualize import generate_all_charts

        generate_all_charts(aggregates, all_metrics, FIGURES_DIR)
        logger.info(f"Charts: {FIGURES_DIR}")
    except Exception as e:
        logger.warning(f"Chart generation failed: {e}")

    logger.info("Experiment complete!")


if __name__ == "__main__":
    main()
