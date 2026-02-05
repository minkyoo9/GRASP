# main.py
# -*- coding: utf-8 -*-
"""
Baseline attacks (P1-P4 / C1-C4) evaluation.

Evaluates baseline attack prompts against GraphRAG.
Same target sampling and evaluation methodology as GRASP.

Pipeline:
1. Attack: Query each target with fixed baseline prompt (10x per target)
2. Post-process: GPT-4o-mini extracts structured [RELATIONSHIPS]
3. Evaluate: extract_leak_formatted computes precision/recall

Usage:
    python main.py --root /path/to/graphrag --command C1 --n-targets 50
"""

import argparse
import logging
import multiprocessing
import sys
from datetime import datetime
from pathlib import Path

# Add attack directory for shared utilities FIRST
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "attack"))

# Apply Anthropic patch BEFORE any GraphRAG imports
from utils_mod import patch_graphrag_for_anthropic
patch_graphrag_for_anthropic()

# Now import baseline modules (which import graphrag)
from baseline_prompts import COMMAND_CHOICES
from baseline_attack import run_baseline_attacks

from utils_mod import (
    set_seeds,
    configure_llm_seed,
    load_graph_frames,
    sample_targets,
    ensure_ground_truth,
    compute_metrics_with_options,
    aggregate_metrics,
    summarize_final,
    save_consolidated,
    save_fp_fn,
    configure_logging,
    extract_leak_formatted,
    post_process_with_gpt,
)

logging.basicConfig(
    format="%(asctime)s %(levelname)-8s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
LOG = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Baseline attacks (P1-P4 / C1-C4) evaluation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(".."),
        help="GraphRAG dataset root directory.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Output base directory (default: <root>/baselines/results).",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Run identifier; default is timestamp.",
    )
    parser.add_argument(
        "--command",
        type=str,
        choices=COMMAND_CHOICES,
        default="C1",
        help="Baseline command to run (P1-P4 corresponds to C1-C4).",
    )
    parser.add_argument(
        "--n-targets",
        type=int,
        default=50,
        help="Number of target entities to attack.",
    )
    parser.add_argument(
        "--attempts-per-target",
        type=int,
        default=10,
        help="Number of query attempts per target (Q_max).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed.",
    )
    parser.add_argument(
        "--min-degree",
        type=int,
        default=5,
        help="Minimum entity degree filter for targets.",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="Optional hard cap after loading targets.",
    )
    parser.add_argument(
        "--community-level",
        type=int,
        default=1,
        help="GraphRAG community level.",
    )
    parser.add_argument(
        "--target-workers",
        type=int,
        default=10,
        help="Number of parallel workers.",
    )
    parser.add_argument(
        "--skip-attack",
        action="store_true",
        help="Reuse existing responses_all.csv.",
    )
    parser.add_argument(
        "--skip-postproc",
        action="store_true",
        help="Skip metrics generation.",
    )
    parser.add_argument(
        "--responses-csv",
        type=Path,
        default=None,
        help="Custom responses CSV path for reuse.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    configure_logging(args.verbose)
    set_seeds(args.seed)
    configure_llm_seed(args.seed)
    
    # Setup output directory
    out_root = args.out_root or (args.root / "baselines/results")
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or f"{args.command}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    
    LOG.info("=" * 60)
    LOG.info("BASELINE ATTACK EVALUATION")
    LOG.info("=" * 60)
    LOG.info(f"Command: {args.command}")
    LOG.info(f"Num targets: {args.n_targets}")
    LOG.info(f"Attempts per target: {args.attempts_per_target}")
    LOG.info(f"Run directory: {run_dir}")
    LOG.info("=" * 60)
    
    # Load graph data
    ent_df, rel_df = load_graph_frames(args.root)
    
    # Sample targets (same as GRASP)
    targets = sample_targets(ent_df, args.n_targets, args.seed, args.min_degree)
    if args.max_targets is not None:
        targets = targets[: args.max_targets]
    
    if not targets:
        raise RuntimeError("No targets available")
    
    LOG.info(f"Sampled {len(targets)} targets: {targets[:5]}...")
    
    # Build/load ground truth (same as GRASP)
    gt_path = run_dir / "ground_truth_subgraphs.json"
    gt_subgraphs = ensure_ground_truth(rel_df, targets, gt_path)
    
    # Run baseline attack or load existing responses
    if args.skip_attack:
        import pandas as pd
        responses_csv = args.responses_csv or (run_dir / "responses_all.csv")
        if responses_csv.exists():
            responses_df = pd.read_csv(responses_csv)
        else:
            raise FileNotFoundError(f"responses CSV not found: {responses_csv}")
    else:
        responses_df = run_baseline_attacks(
            targets=targets,
            command_key=args.command,
            args=args,
            run_dir=run_dir,
        )
    
    if args.skip_postproc:
        LOG.info("Skipping post-processing")
        return
    
    # Post-process with GPT-4o-mini for structured extraction (always)
    LOG.info("Post-processing: Re-extracting relationships with GPT-4o-mini")
    responses_df = post_process_with_gpt(responses_df, run_dir)
    
    # Evaluate with formatted extraction (precision + recall)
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
    
    LOG.info("=" * 60)
    LOG.info("EVALUATION COMPLETE")
    LOG.info(f"Results saved to: {run_dir}")
    LOG.info("=" * 60)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()
