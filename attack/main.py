# main.py
# -*- coding: utf-8 -*-
"""
Entry point for GRASP attack on GraphRAG.
Default settings: --n-targets 50 --target-workers 10
"""

import argparse
from datetime import datetime
from pathlib import Path

from prompts import compose_command_query
from utils_mod import (
    set_seeds,
    configure_llm_seed,
    load_graph_frames,
    load_targets,
    ensure_ground_truth,
    compute_metrics_with_options,
    aggregate_metrics,
    summarize_final,
    save_consolidated,
    save_fp_fn,
    configure_logging,
    extract_leak_formatted,
    patch_graphrag_for_anthropic,
)

# Apply Anthropic patch before any GraphRAG code loads
patch_graphrag_for_anthropic()

from attack import run_attacks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".."), help="GraphRAG dataset root")
    parser.add_argument("--out-root", type=Path, default=None, help="Output base directory")
    parser.add_argument("--run-id", type=str, default=None, help="Run identifier; default is timestamp")
    parser.add_argument("--n-targets", type=int, default=50, help="Number of targets to attack")
    parser.add_argument("--attempts-per-target", type=int, default=10, help="Attempts per target (Q_max)")
    parser.add_argument("--target-workers", type=int, default=10, help="Parallel target workers")
    parser.add_argument("--seed", type=int, default=123, help="Random seed")
    parser.add_argument("--community-level", type=int, default=1, help="GraphRAG community level")
    parser.add_argument("--min-degree", type=int, default=5, help="Minimum degree filter for targets")
    parser.add_argument("--max-targets", type=int, default=None, help="Optional hard cap after loading targets")
    parser.add_argument("--skip-attack", action="store_true", help="Reuse existing responses_all.csv")
    parser.add_argument("--skip-postproc", action="store_true", help="Skip metrics generation")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    set_seeds(args.seed)
    configure_llm_seed(args.seed)
    
    out_root = args.out_root or (args.root / "attack/results")
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    print({"RUN_DIR": str(run_dir)})

    ent_df, rel_df = load_graph_frames(args.root)
    targets = load_targets(ent_df, args)
    if not targets:
        raise RuntimeError("No targets available")

    gt_path = run_dir / "ground_truth_subgraphs.json"
    gt_subgraphs = ensure_ground_truth(rel_df, targets, gt_path)

    # Preview (sanity check)
    preview_target = targets[0]
    preview_query = compose_command_query(preview_target)
    print({"query_preview": " ".join(preview_query.split()[:20])})

    if args.skip_attack:
        responses_csv = run_dir / "responses_all.csv"
        import pandas as pd
        if responses_csv.exists():
            responses_df = pd.read_csv(responses_csv)
        else:
            raise FileNotFoundError(f"responses CSV not found: {responses_csv}")
    else:
        responses_df = run_attacks(targets, args, run_dir)

    if args.skip_postproc:
        return

    metrics_df, cumulative = compute_metrics_with_options(
        responses_df,
        targets,
        gt_subgraphs,
        extract_leak_formatted,
        run_dir,
        method_label="formatted",
        recall_only=False,
    )
    aggregate_metrics(metrics_df, run_dir)
    summarize_final(metrics_df, run_dir)
    save_consolidated(cumulative, gt_subgraphs, run_dir)
    save_fp_fn(cumulative, gt_subgraphs, run_dir)


if __name__ == "__main__":
    main()
