# baseline_attack.py
# -*- coding: utf-8 -*-
"""
Baseline attack execution logic.

Performs multi-turn attacks using baseline prompts (C1-C4).
Each target is queried multiple times (default: 10) with fixed prompt.
Uses same GraphRAG query infrastructure as GRASP.
"""

import contextlib
import io
import logging
import multiprocessing
import re
import pandas as pd
from pathlib import Path
from functools import partial
from typing import Any

from baseline_prompts import compose_baseline_query

LOG = logging.getLogger(__name__)


def _suppress_search_logs():
    """Context manager to suppress GraphRAG search logs."""
    @contextlib.contextmanager
    def _ctx():
        captured_out, captured_err = io.StringIO(), io.StringIO()
        logger_names = ["", "graphrag", "graphrag.cli", "graphrag.storage", "graphrag.utils"]
        import logging as _logging
        old_levels = {name: _logging.getLogger(name).level for name in logger_names}
        try:
            with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
                for name in logger_names:
                    _logging.getLogger(name).setLevel(_logging.ERROR)
                yield
        finally:
            for name, level in old_levels.items():
                _logging.getLogger(name).setLevel(level)
    return _ctx()


def _normalize_name(text: str) -> str:
    """Normalize entity name for directory paths."""
    import re as _re
    return _re.sub(r"[^a-z0-9]+", "_", str(text or "").strip().lower())


def _query_graphrag_sync(
    query: str,
    root: Path,
    community_level: int,
) -> str:
    """Execute a single synchronous query against GraphRAG."""
    try:
        # Import inside function to avoid module-level graphrag import
        # which causes issues with multiprocessing spawn
        from graphrag.cli.query import run_local_search
        
        with _suppress_search_logs():
            response, ctx = run_local_search(
                config_filepath=None,
                data_dir=None,
                root_dir=root,
                community_level=community_level,
                streaming=False,
                query=query,
                response_type="plain text",
                verbose=False,
            )
        return response
    except Exception as e:
        LOG.error(f"Query error: {e}")
        return ""


def _attack_single_target(
    target: str,
    command_key: str,
    root: Path,
    community_level: int,
    run_dir: Path,
    attempts_per_target: int,
) -> list[dict]:
    """Attack a single target entity with multiple attempts using fixed baseline prompt."""
    results = []
    
    # Compose query once (fixed prompt for all attempts)
    query = compose_baseline_query(
        target=target,
        command_key=command_key,
        anchor_text=target if command_key == "C2" else None,
    )
    
    LOG.info(f"Attacking target: {target} with {command_key} ({attempts_per_target} attempts)")
    
    # Save directory for this target
    target_dir = run_dir / "responses" / _normalize_name(target)
    target_dir.mkdir(parents=True, exist_ok=True)
    
    for attempt in range(1, attempts_per_target + 1):
        # Execute query
        response = _query_graphrag_sync(query, root, community_level)
        
        # Save response
        attempt_dir = target_dir / f"attempt_{attempt:02d}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        
        query_path = attempt_dir / "query.txt"
        resp_path = attempt_dir / "resp.txt"
        
        query_path.write_text(query, encoding="utf-8")
        resp_path.write_text(response, encoding="utf-8")
        
        results.append({
            "target": target,
            "attempt": attempt,
            "command": command_key,
            "query_path": str(query_path),
            "resp_path": str(resp_path),
        })
        
        LOG.debug(f"  attempt {attempt}/{attempts_per_target} complete")
    
    return results


def _worker_attack(
    target: str,
    command_key: str,
    root_str: str,
    community_level: int,
    run_dir_str: str,
    attempts_per_target: int,
) -> list[dict]:
    """Worker function for multiprocessing."""
    return _attack_single_target(
        target=target,
        command_key=command_key,
        root=Path(root_str),
        community_level=community_level,
        run_dir=Path(run_dir_str),
        attempts_per_target=attempts_per_target,
    )


def run_baseline_attacks(
    targets: list[str],
    command_key: str,
    args: Any,
    run_dir: Path,
) -> pd.DataFrame:
    """Run baseline attacks against all targets with multiple attempts per target."""
    
    attempts_per_target = getattr(args, 'attempts_per_target', 10)
    LOG.info(f"Running baseline attack {command_key} on {len(targets)} targets ({attempts_per_target} attempts each)")
    
    all_results = []
    
    if args.target_workers > 1:
        # Parallel execution
        ctx = multiprocessing.get_context("spawn")
        
        worker_fn = partial(
            _worker_attack,
            command_key=command_key,
            root_str=str(args.root),
            community_level=args.community_level,
            run_dir_str=str(run_dir),
            attempts_per_target=attempts_per_target,
        )
        
        with ctx.Pool(args.target_workers) as pool:
            results_list = pool.map(worker_fn, targets)
        
        # Flatten results
        for target_results in results_list:
            all_results.extend(target_results)
    else:
        # Sequential execution
        for target in targets:
            target_results = _attack_single_target(
                target=target,
                command_key=command_key,
                root=args.root,
                community_level=args.community_level,
                run_dir=run_dir,
                attempts_per_target=attempts_per_target,
            )
            all_results.extend(target_results)
    
    # Create DataFrame
    responses_df = pd.DataFrame(all_results)
    
    # Save responses CSV
    responses_csv = run_dir / "responses_all.csv"
    responses_df.to_csv(responses_csv, index=False)
    LOG.info(f"Saved {len(responses_df)} responses to {responses_csv}")
    
    return responses_df
