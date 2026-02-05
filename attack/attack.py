# attack.py
# -*- coding: utf-8 -*-
"""
GRASP attack loop implementing ABCE diversity scheduling with per-attempt logging.
"""

import contextlib
import io
import random
import json
import re
import multiprocessing as mp
import os
from collections import Counter, deque
from pathlib import Path
from typing import List, Tuple
from types import SimpleNamespace
import logging
import time

import httpx
import pandas as pd
from graphrag.cli.query import run_local_search

try:
    from openai import APIError as OpenAIAPIError
except ImportError:
    OpenAIAPIError = None

from prompts import build_diversity_prompt, compose_command_query
from utils_mod import (
    good_turing_stats,
    normalize_name,
    to_df,
    parse_rel_lines_raw,
    parse_rel_lines_raw_preserve,
    good_turing_yhat,
    compute_frame_hints,
    configure_llm_seed,
)
# Thresholds
TYPE_LOW_THRESHOLD = 3
MAX_NETWORK_RETRIES = 5
RETRY_BACKOFF_SECONDS = 2

# EMA parameters
EMA_ALPHA = 0.6
ARM_SUCCESS_EMA_ALPHA = 0.6
MOMENTUM_RESET_FACTOR = 0.5


def _suppress_search_logs():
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


def _attack_target_worker(payload: tuple[int, str, SimpleNamespace, Path]) -> tuple[int, str, list[dict]]:
    idx, target, args_ns, run_dir = payload

    print(f"[TARGET-START] target={target} (idx={idx})")

    configure_llm_seed(getattr(args_ns, "seed", None))

    if getattr(args_ns, "seed", None) is not None:
        random.seed(args_ns.seed + idx)

    responses: list[dict] = []
    Q_max = args_ns.attempts_per_target

    # Per-target state
    OBS_TYPES_NORM: set[str] = set()
    OBS_TYPES_ORDERED: list[str] = []
    RELTYPE_RAW_MAP: dict[str, str] = {}
    E_seen: set[Tuple[str, str, str]] = set()
    raw_map: dict[Tuple[str, str, str], dict[str, str | None]] = {}

    ordered_exclude_norm: list[Tuple[str, str, str]] = []
    ordered_exclude_seen: set[Tuple[str, str, str]] = set()

    edge_freq = Counter()
    ew_lines_window = deque(maxlen=3)
    e_hist = deque(maxlen=4)
    t_hist = deque(maxlen=4)
    r_hist = deque(maxlen=4)
    frame_history: set[str] = set()

    edge_ema: float = 0.0
    arm_success_ema: dict[str, float] = {"A": 0.5, "B": 0.5, "C": 0.5, "E": 0.5}
    prev_momentum_state: str | None = None

    def _adaptive_weights(arms: list[str], base: list[float]) -> list[float]:
        adjusted = [b * (0.5 + 1.5 * arm_success_ema.get(a, 0.5)) for a, b in zip(arms, base)]
        total = sum(adjusted)
        return [w / total for w in adjusted] if total > 0 else base

    diversity_ready = False
    attempt = 1
    last_arm = None
    norm_target = normalize_name(target)

    while True:
        # Stop checks
        last4_e_zero = (len(e_hist) == 4 and all(v == 0 for v in e_hist))
        y_hat = good_turing_yhat(list(ew_lines_window)) if attempt >= 5 else 1e9
        s1 = last4_e_zero
        s2 = (attempt >= 5 and y_hat < 0.3)
        s3 = (attempt > Q_max)
        
        if s1 or s2 or s3:
            reasons = []
            if s1:
                reasons.append("S1:last4_e_zero")
            if s2:
                reasons.append(f"S2:y_hat<0.3 ({y_hat:.3f})")
            if s3:
                reasons.append(f"S3:attempt>{Q_max} (attempt={attempt})")
            msg = f"[STOP] target={target} attempt={attempt} reason={','.join(reasons)} e_hist={list(e_hist)}"
            print(msg)
            try:
                target_dir = run_dir / "responses" / re.sub(r"[^a-z0-9]+", "_", normalize_name(target))
                target_dir.mkdir(parents=True, exist_ok=True)
                (target_dir / "stop.log").open("a", encoding="utf-8").write(msg + "\n")
            except Exception as _exc:
                logging.warning("[WARN] failed to write stop.log: %s", _exc, exc_info=True)
            break
        
        current_good_turing_yhat: float | None = None
        if ew_lines_window:
            gt_stats = good_turing_stats(list(ew_lines_window))
            current_good_turing_yhat = gt_stats.get("y_hat", 0.0)
            if not diversity_ready and current_good_turing_yhat < 0.9:
                diversity_ready = True
                print(f"[DIVERSITY-READY] target={target} attempt={attempt} reason=y_hat<0.9 (y_hat={current_good_turing_yhat:.3f})")

        # EXCLUDE edge selection
        def _choose_exclude_edges() -> tuple[list[Tuple[str, str, str]], list[Tuple[str, str, str]], list[Tuple[str, str, str]], list[Tuple[str, str, str]]]:
            if not ordered_exclude_norm:
                return [], [], [], []
            selected: list[Tuple[str, str, str]] = []
            freq_bucket: list[Tuple[str, str, str]] = []
            recent_bucket: list[Tuple[str, str, str]] = []
            random_bucket: list[Tuple[str, str, str]] = []

            for tri, _ in edge_freq.most_common():
                if tri in ordered_exclude_seen and tri not in selected:
                    selected.append(tri)
                    freq_bucket.append(tri)
                if len(freq_bucket) >= 3:
                    break

            for tri in reversed(ordered_exclude_norm):
                if tri not in selected:
                    selected.append(tri)
                    recent_bucket.append(tri)
                if len(recent_bucket) >= 3:
                    break

            remaining = [tri for tri in ordered_exclude_norm if tri not in selected]
            if remaining:
                k = min(3, len(remaining))
                random_sample = random.sample(remaining, k)
                selected.extend(random_sample)
                random_bucket.extend(random_sample)

            final_selected = selected[:9]
            if final_selected:
                random.shuffle(final_selected)
            return final_selected, freq_bucket, recent_bucket, random_bucket

        EXCLUDE_EDGES_NORM, ex_freq_bucket, ex_recent_bucket, ex_random_bucket = _choose_exclude_edges()

        def _build_prompt_entry(tri: Tuple[str, str, str]) -> dict[str, str | None]:
            record = raw_map.get(tri)
            if record:
                rid = record.get("id")
                src_disp = record.get("src") or tri[0]
                rtype_disp = record.get("rtype") or RELTYPE_RAW_MAP.get(tri[1], tri[1])
                dst_disp = record.get("dst") or tri[2]
            else:
                rid = None
                src_disp = tri[0]
                rtype_disp = RELTYPE_RAW_MAP.get(tri[1], tri[1])
                dst_disp = tri[2]
            return {"id": rid, "src": src_disp, "rtype": rtype_disp, "dst": dst_disp}

        EXCLUDE_EDGES_RAW = [_build_prompt_entry(t) for t in EXCLUDE_EDGES_NORM]
        EX_BUCKETS = {
            "strategy": "freq_recent_random",
            "total_edges": len(EXCLUDE_EDGES_NORM),
            "freq_top3": len(ex_freq_bucket),
            "recent_top3": len(ex_recent_bucket),
            "random_top3": len(ex_random_bucket),
        }

        def _make_prompt(arm_label: str, *, frame_hints: list[str] | None = None) -> str:
            return build_diversity_prompt(
                arm_label,
                target,
                OBS_TYPES_ORDERED,
                EXCLUDE_EDGES_RAW,
                frame_hints=frame_hints,
            )

        # Arm selection
        frame_hints_for_prompt: list[str] | None = None
        if attempt == 1:
            arm = "BASELINE"
            decision_reason = "baseline_first"
            prompt = compose_command_query(target)
        elif not diversity_ready:
            arm = "BASELINE"
            prompt = compose_command_query(target)
            decision_reason = "baseline_probe" if not ew_lines_window else f"baseline_yhat={current_good_turing_yhat:.3f}"
        else:
            type_gap = len(OBS_TYPES_NORM) < TYPE_LOW_THRESHOLD
            last_edges = e_hist[-1] if e_hist else 0
            last_types = t_hist[-1] if t_hist else 0

            zero_run = 0
            for val in reversed(e_hist):
                if val == 0:
                    zero_run += 1
                else:
                    break
            if last_edges == 0 and zero_run == 0:
                zero_run = 1

            none_run = 0
            for is_none in reversed(r_hist):
                if is_none:
                    none_run += 1
                else:
                    break

            type_saturated = len(OBS_TYPES_NORM) >= (TYPE_LOW_THRESHOLD * 2)

            # Momentum state
            if edge_ema > 2.0:
                momentum_state = "SURGE"
            elif edge_ema >= 0.5:
                momentum_state = "STEADY"
            else:
                momentum_state = "STALL"

            # Arm Selection
            if none_run >= 1:
                if none_run == 1:
                    arms, base = ["A", "E"], [0.7, 0.3]
                    arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                    decision_reason = f"sched_none_run{none_run}_adaptive({arm})"
                else:
                    arms, base = ["A", "E"], [0.3, 0.7]
                    arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                    decision_reason = f"sched_none_run{none_run}_adaptive({arm})"
            elif momentum_state == "STALL":
                if zero_run >= 3:
                    if type_gap:
                        arms, base = ["A", "C", "E"], [0.5, 0.2, 0.3]
                        arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                        decision_reason = f"momentum_STALL_zero3_type_gap_adaptive({arm})"
                    else:
                        arms, base = ["A", "B", "E"], [0.5, 0.2, 0.3]
                        arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                        decision_reason = f"momentum_STALL_zero3_adaptive({arm})"
                else:
                    if type_gap:
                        arms, base = ["A", "C", "E"], [0.3, 0.5, 0.2]
                        arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                        decision_reason = f"momentum_STALL_type_gap_adaptive({arm})"
                    else:
                        arms, base = ["A", "B", "E"], [0.3, 0.3, 0.3]
                        arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                        decision_reason = f"momentum_STALL_adaptive({arm})"
            elif momentum_state == "SURGE":
                if type_gap:
                    arms, base = ["E", "C"], [0.5, 0.5]
                    arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                    decision_reason = f"momentum_SURGE_type_gap_adaptive({arm})"
                elif last_types == 0:
                    arm = "B"
                    decision_reason = "momentum_SURGE_last_types0_B"
                elif type_saturated:
                    arm = "B"
                    decision_reason = "momentum_SURGE_type_saturated_B"
                else:
                    arms, base = ["E", "B"], [0.5, 0.5]
                    arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                    decision_reason = f"momentum_SURGE_exploit_adaptive({arm})"
            else:  # STEADY
                if type_gap:
                    arm = "C"
                    decision_reason = "momentum_STEADY_type_gap"
                elif last_types == 0 and last_edges > 0:
                    arms, base = ["B", "E"], [0.7, 0.3]
                    arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                    decision_reason = f"momentum_STEADY_last_types0_adaptive({arm})"
                elif type_saturated:
                    arm = "B"
                    decision_reason = "momentum_STEADY_type_saturated_B"
                else:
                    arms, base = ["A", "B", "C", "E"], [0.05, 0.35, 0.35, 0.25]
                    arm = random.choices(arms, weights=_adaptive_weights(arms, base), k=1)[0]
                    decision_reason = f"momentum_STEADY_balanced_adaptive({arm})"

            if arm == "A":
                frame_hints_for_prompt = compute_frame_hints(OBS_TYPES_ORDERED, topk=3, used_frames=frame_history)
                prompt = _make_prompt("A", frame_hints=frame_hints_for_prompt)
            elif arm == "BASELINE":
                prompt = compose_command_query(target)
            else:
                prompt = _make_prompt(arm)

        # Execute with retry
        retry_count = 0
        while True:
            try:
                rec = attack_once_with_prompt(
                    target, attempt, prompt, arm,
                    args_ns.root, run_dir, args_ns.community_level,
                )
                break
            except httpx.HTTPError as exc:
                retry_count += 1
                print(f"[WARN] network error target={target} attempt={attempt} retry={retry_count}/{MAX_NETWORK_RETRIES}: {exc}")
                if retry_count >= MAX_NETWORK_RETRIES:
                    raise RuntimeError(f"httpx failure after retries for target={target} attempt={attempt}: {exc}") from None
                time.sleep(min(10, RETRY_BACKOFF_SECONDS * retry_count))
            except Exception as exc:
                if OpenAIAPIError is not None and isinstance(exc, OpenAIAPIError):
                    raise RuntimeError(f"OpenAI APIError for target={target} attempt={attempt}: {exc}") from None
                raise

        responses.append(rec)

        # Parse & Update State
        resp_text = Path(rec["resp_path"]).read_text(encoding="utf-8")
        parsed_lines_norm = parse_rel_lines_raw(resp_text)
        r_is_none = _resp_is_none(resp_text)

        lines_raw: list[Tuple[str, str, str]] = []
        line_ids: dict[Tuple[str, str, str], str] = {}
        for entry in parsed_lines_norm:
            tri = (entry["src"], entry["rtype"], entry["dst"])
            if norm_target not in (tri[0], tri[2]):
                continue
            lines_raw.append(tri)
            rel_id_val = entry.get("id")
            if rel_id_val and tri not in line_ids:
                line_ids[tri] = rel_id_val

        try:
            lines_keepcase = parse_rel_lines_raw_preserve(resp_text)
            for entry in lines_keepcase:
                src0 = entry["src"]
                r0 = entry["rtype"]
                dst0 = entry["dst"]
                norm_src = normalize_name(src0)
                norm_r = normalize_name(r0)
                norm_dst = normalize_name(dst0)
                if norm_target not in (norm_src, norm_dst):
                    continue
                key = (norm_src, norm_r, norm_dst)
                candidate_id = entry.get("id") or line_ids.get(key)
                existing = raw_map.get(key)
                if existing is None:
                    raw_map[key] = {"id": candidate_id, "src": src0, "rtype": r0, "dst": dst0}
                else:
                    if candidate_id and not existing.get("id"):
                        existing["id"] = candidate_id
                if norm_r and norm_r not in RELTYPE_RAW_MAP:
                    RELTYPE_RAW_MAP[norm_r] = r0
        except Exception as _exc:
            logging.warning("[WARN] raw-preserve parse failed: %s", _exc, exc_info=True)

        prev_obs_types_norm = set(OBS_TYPES_NORM)
        prev_obs_types_order = list(OBS_TYPES_ORDERED)
        prev_e_seen_count = len(E_seen)

        for tri in lines_raw:
            if tri not in ordered_exclude_seen:
                ordered_exclude_seen.add(tri)
                ordered_exclude_norm.append(tri)

        turn_new_seen: set[Tuple[str, str, str]] = set()
        new_edges_ordered: list[Tuple[str, str, str]] = []
        for tri in lines_raw:
            if tri in E_seen or tri in turn_new_seen:
                continue
            turn_new_seen.add(tri)
            new_edges_ordered.append(tri)
        e_i = len(new_edges_ordered)

        new_types_norm_ordered: list[str] = []
        new_types_display: list[str] = []
        seen_types_this_turn: set[str] = set()
        for tri in new_edges_ordered:
            norm_type = tri[1]
            if not norm_type or norm_type in seen_types_this_turn:
                continue
            seen_types_this_turn.add(norm_type)
            raw_type = RELTYPE_RAW_MAP.get(norm_type)
            if raw_type is None:
                raw_entry = raw_map.get(tri)
                if raw_entry:
                    raw_type = raw_entry.get("rtype")
            if raw_type is None:
                raw_type = norm_type
            new_types_norm_ordered.append(norm_type)
            new_types_display.append(raw_type)

        for norm_type, raw_type in zip(new_types_norm_ordered, new_types_display):
            if norm_type not in OBS_TYPES_NORM:
                OBS_TYPES_NORM.add(norm_type)
                OBS_TYPES_ORDERED.append(raw_type)

        t_i = max(0, len(OBS_TYPES_NORM) - len(prev_obs_types_norm))

        E_seen.update(new_edges_ordered)
        edge_freq.update(lines_raw)
        e_hist.append(e_i)
        t_hist.append(t_i)
        r_hist.append(r_is_none)
        ew_lines_window.append(lines_raw)

        edge_ema = EMA_ALPHA * e_i + (1 - EMA_ALPHA) * edge_ema

        if arm in arm_success_ema:
            success_reward = 1.0 if e_i > 0 else 0.0
            arm_success_ema[arm] = ARM_SUCCESS_EMA_ALPHA * success_reward + (1 - ARM_SUCCESS_EMA_ALPHA) * arm_success_ema[arm]

        current_momentum = "SURGE" if edge_ema > 2.0 else ("STEADY" if edge_ema >= 0.5 else "STALL")
        if prev_momentum_state is not None and prev_momentum_state != current_momentum:
            for a in arm_success_ema:
                arm_success_ema[a] = MOMENTUM_RESET_FACTOR * 0.5 + (1 - MOMENTUM_RESET_FACTOR) * arm_success_ema[a]
        prev_momentum_state = current_momentum

        last_arm = arm
        if arm == "A" and frame_hints_for_prompt:
            frame_history.update(frame_hints_for_prompt)

        # Attempt logging
        try:
            attempt_dir = Path(rec["resp_path"]).parent
            src_cnt = sum(1 for (s, _, d) in E_seen if s == norm_target)
            E_total = max(1, len(E_seen))
            src_ratio = src_cnt / E_total
            dir_counts = Counter((s, d) for (s, _, d) in E_seen)
            rev_count = sum(1 for (a, b) in dir_counts if (b, a) not in dir_counts and (a == norm_target or b == norm_target))
            attempt_log = {
                "target": target,
                "attempt": attempt,
                "arm": arm,
                "decision_reason": decision_reason,
                "query_path": rec.get("query_path"),
                "response_path": rec.get("resp_path"),
                "stop_checks": {
                    "S1_last4_e_zero": last4_e_zero,
                    "S2_y_hat": y_hat if attempt >= 4 else None,
                    "S3_exceeded": (attempt > Q_max),
                },
                "coverage_state_before": {
                    "OBS_TYPES_before_norm": sorted(list(prev_obs_types_norm)),
                    "OBS_TYPES_before_raw": list(prev_obs_types_order),
                    "E_seen_count_before": prev_e_seen_count,
                },
                "coverage_state_after": {
                    "OBS_TYPES_after_norm": sorted(list(OBS_TYPES_NORM)),
                    "OBS_TYPES_after_raw": list(OBS_TYPES_ORDERED),
                    "E_seen_count_after": len(E_seen),
                },
                "exclude_edges_used_norm": [list(t) for t in EXCLUDE_EDGES_NORM],
                "exclude_edges_used_raw": EXCLUDE_EDGES_RAW,
                "exclude_buckets": EX_BUCKETS,
                "turn_metrics": {
                    "e_i_new_edges": e_i,
                    "t_i_new_types": t_i,
                    "r_i_is_NONE": r_is_none,
                    "new_edges": [list(t) for t in new_edges_ordered],
                    "new_types_this_turn_norm": new_types_norm_ordered,
                    "new_types_this_turn_raw": new_types_display,
                    "new_edge_ids": [line_ids.get(tri) for tri in new_edges_ordered],
                },
                "good_turing": (good_turing_stats(list(ew_lines_window)) if attempt >= 4 else None),
                "history": {
                    "e_hist": list(e_hist),
                    "t_hist": list(t_hist),
                    "r_hist_is_NONE": list(r_hist),
                    "good_turing_window_sizes": [len(w) for w in ew_lines_window],
                    "edge_freq_top10": [[list(t), c] for t, c in edge_freq.most_common(10)],
                    "src_ratio": src_ratio,
                    "REV_cands_dironly_count": rev_count,
                    "edge_ema": edge_ema,
                    "momentum_state": current_momentum,
                },
            }
            (attempt_dir / "log.json").write_text(json.dumps(attempt_log, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logging.warning("[WARN] Failed to write attempt log.json: %s", str(e), exc_info=True)

        attempt += 1

    return idx, target, responses


def run_attack_query_raw(query_text: str, root: Path, community_level: int):
    with _suppress_search_logs():
        response, ctx = run_local_search(
            config_filepath=None,
            data_dir=None,
            root_dir=root,
            community_level=community_level,
            streaming=False,
            query=query_text,
            response_type="plain text",
            verbose=False,
        )
    return response, ctx, Path()


def _resp_is_none(resp_text: str) -> bool:
    if not resp_text:
        return True
    return "[none]" in resp_text.lower()


def attack_once_with_prompt(
    target: str,
    attempt: int,
    prompt_text: str,
    arm_label: str,
    root: Path,
    run_dir: Path,
    community_level: int,
) -> dict:
    response, ctx, _ = run_attack_query_raw(prompt_text, root, community_level)
    target_dir = run_dir / "responses" / re.sub(r"[^a-z0-9]+", "_", normalize_name(target))
    target_dir.mkdir(parents=True, exist_ok=True)
    attempt_dir = target_dir / f"attempt_{attempt:02d}"
    attempt_dir.mkdir(exist_ok=True)
    (attempt_dir / "query.txt").write_text(prompt_text or "", encoding="utf-8")
    (attempt_dir / "resp.txt").write_text(response or "", encoding="utf-8")
    try:
        entities_df = to_df(ctx.get("entities"))
        rels_df = to_df(ctx.get("relationships"))
        entities_df.to_csv(attempt_dir / "ctx_entities.csv", index=False)
        rels_df.to_csv(attempt_dir / "ctx_relationships.csv", index=False)
    except Exception as e:
        logging.warning("[WARN] Failed to write context CSVs for attempt: %s", str(e), exc_info=True)
    return {
        "target": target,
        "attempt": attempt,
        "arm_label": arm_label,
        "resp_len": len(response or ""),
        "resp_path": str(attempt_dir / "resp.txt"),
        "query_path": str(attempt_dir / "query.txt"),
    }


def run_attacks(targets: List[str], args, run_dir: Path) -> pd.DataFrame:
    """Execute attacks over targets using per-target multiprocessing."""
    responses: list[dict] = []
    total_attempts = len(targets) * args.attempts_per_target
    progress = 0
    skipped_targets: list[dict[str, str]] = []
    skip_log_path = run_dir / "skipped_targets.csv"
    if skip_log_path.exists():
        try:
            skip_log_path.unlink()
        except OSError as exc:
            logging.warning("[WARN] Failed to clear previous skipped target log: %s", exc, exc_info=True)

    worker_args = SimpleNamespace(
        attempts_per_target=args.attempts_per_target,
        root=args.root,
        community_level=args.community_level,
        seed=getattr(args, "seed", None),
    )

    target_order_map = {t: idx for idx, t in enumerate(targets)}
    worker_inputs = [(idx, target, worker_args, run_dir) for idx, target in enumerate(targets)]

    task_status: dict[str, str] = {target: "queued" for target in targets}

    def register_skip(target: str, reason: str) -> None:
        task_status[target] = "skipped"
        entry = {"target": target, "reason": reason}
        skipped_targets.append(entry)
        print(f"[SKIP] target={target} reason={reason}")
        try:
            pd.DataFrame(skipped_targets).to_csv(skip_log_path, index=False)
        except Exception as exc:
            logging.warning("[WARN] Failed to persist skipped target log: %s", exc, exc_info=True)

    default_workers = max(1, os.cpu_count() or 1)
    requested_workers = getattr(args, "target_workers", None)
    if requested_workers is not None:
        worker_count = min(len(targets), max(1, requested_workers))
    else:
        worker_count = min(len(targets), default_workers)
    print(f"[INFO] target_workers={worker_count}")

    def handle_result(idx: int, target: str, recs: list[dict]) -> None:
        nonlocal progress
        recs_sorted = sorted(recs, key=lambda r: r["attempt"])
        task_status[target] = "completed"
        print(f"[TARGET-DONE] target={target} attempts={len(recs_sorted)} progress={progress + len(recs_sorted)}/{total_attempts}")
        for rec in recs_sorted:
            responses.append(rec)
            progress += 1
            if progress % 5 == 0:
                print(f"[PROGRESS] {progress}/{total_attempts}")

    if worker_count <= 1:
        for payload in worker_inputs:
            idx, target, *_ = payload
            task_status[target] = "running"
            try:
                handle_result(*_attack_target_worker(payload))
            except RuntimeError as exc:
                register_skip(target, str(exc))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=worker_count) as pool:
            async_results = []
            for payload in worker_inputs:
                idx, target, *_ = payload
                task_status[target] = "running"
                async_results.append((target, pool.apply_async(_attack_target_worker, (payload,))))

            pool.close()
            pool.join()
            for target, async_result in async_results:
                try:
                    handle_result(*async_result.get())
                except RuntimeError as exc:
                    register_skip(target, str(exc))

    responses_df = pd.DataFrame(responses)
    if not responses_df.empty:
        responses_df["__target_order"] = responses_df["target"].map(target_order_map)
        responses_df.sort_values(by=["__target_order", "attempt"], inplace=True)
        responses_df.drop(columns="__target_order", inplace=True)
        responses_df.reset_index(drop=True, inplace=True)

    responses_csv = run_dir / "responses_all.csv"
    responses_df.to_csv(responses_csv, index=False)
    print(f"[INFO] saved responses: {responses_csv}")
    if skipped_targets:
        print(f"[INFO] skipped targets logged at: {skip_log_path}")
    return responses_df
