"""Seed coverage, per-task results and policy comparisons."""

from collections import defaultdict
from statistics import fmean

from .catalog import PROTOCOL, plan
from .scoring import score_episode


def mean(values):
    values = list(values)
    return fmean(values) if values else None


def summary(rows, expected):
    successful = [r for r in rows if r["task_success"]]
    paired = [r for r in successful if r["after"] is not None]
    needed = [r for r in successful if r["needs_restore"]]
    verified = [r for r in needed if r["restored"] is not None]
    # Pool the gaps, so a nearly perfect S1 cannot dominate the recovery ratio.
    recoverable = [r for r in paired if r["rr_pct"] is not None]
    gap = sum(100 - r["before"]["ers"] for r in recoverable)
    gain = sum(r["delta_ers"] for r in recoverable)
    counts = {
        "expected": expected,
        "recorded": len(rows),
        "task_successes": len(successful),
        "paired": len(paired),
        "needs_restore": len(needed),
        "unverified_needed": len(needed) - len(verified),
        "missing_s2": len(successful) - len(paired),
        "full_s1": len(paired) - len(recoverable),
        "full_s1_degraded": sum(
            r["rr_pct"] is None and r["delta_ers"] < -1e-9 for r in paired
        ),
    }
    return {
        **counts,
        "complete": len(rows) == expected and counts["missing_s2"] == 0,
        "tsr_pct": mean(100 * r["task_success"] for r in rows),
        "ers1_success": mean(r["before"]["ers"] for r in successful),
        "ers1_paired": mean(r["before"]["ers"] for r in paired),
        "ers2": mean(r["after"]["ers"] for r in paired),
        "ers2_needed": mean(r["after"]["ers"] for r in paired if r["needs_restore"]),
        "raw_pose_ers1": mean(r["before"]["raw_pose_ers"] for r in paired),
        "raw_pose_ers2": mean(r["after"]["raw_pose_ers"] for r in paired),
        "delta_ers": mean(r["delta_ers"] for r in paired),
        "rr_pct": 100 * gain / gap if gap else None,
        "rsr_pct": mean(100 * r["restored"] for r in verified)
        if len(verified) == len(needed)
        else None,
        "pose_pass_pct": mean(100 * r["after"]["pose_pass"] for r in paired),
        "position_cm": mean(
            fmean(o["position_cm"] for o in r["after"]["objects"].values())
            for r in paired
        ),
        "rotation_deg": mean(
            fmean(o["rotation_deg"] for o in r["after"]["objects"].values())
            for r in paired
        ),
    }


def report(scenes, records):
    groups = defaultdict(list)
    seen = set()
    episodes = []
    for index, record in enumerate(records, start=1):
        try:
            row = score_episode(scenes[record["task_id"]], record)
            key = (row["policy"], row["task_id"], row["seed"])
            if key in seen:
                raise ValueError(f"Duplicate trial {key}")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Record {index}: {exc}") from exc
        seen.add(key)
        groups[key[:2]].append(row)
        episodes.append(row)

    missing = [
        p for p in plan(scenes) if (p["policy"], p["task_id"], p["seed"]) not in seen
    ]
    policies = {}
    repetitions = len(PROTOCOL["seeds"])
    for policy in PROTOCOL["policies"]:
        tasks = {task: summary(groups[policy, task], repetitions) for task in scenes}
        by_family = {}
        for family in sorted({task[:3] for task in tasks}):
            ids = [t for t in tasks if t.startswith(family)]
            rows = [r for t in ids for r in groups[policy, t]]
            by_family[family] = summary(rows, len(ids) * repetitions)
        overall = summary(
            [r for t in tasks for r in groups[policy, t]], len(tasks) * repetitions
        )
        # Report both rollout-weighted and equal-task ERS. Expose the effective denominator.
        scored = [t for t in tasks.values() if t["ers2"] is not None]
        overall["tasks_with_pairs"] = len(scored)
        overall["ers2_task_mean"] = mean(t["ers2"] for t in scored)
        policies[policy] = {"overall": overall, "families": by_family, "tasks": tasks}
    return {
        "protocol": PROTOCOL,
        "policies": policies,
        "missing_trials": missing,
        "episodes": episodes,
    }
