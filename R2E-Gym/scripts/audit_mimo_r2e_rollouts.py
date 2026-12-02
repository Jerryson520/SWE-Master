"""Reconcile the fixed task-by-rollout roster, including failed/missing units."""

from pathlib import Path
import argparse, json, sys, collections

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mimoagent.run.extra.batch import _completed_unit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--generation", default="generation")
    p.add_argument("--tasks", default="tasks300.jsonl")
    p.add_argument("--num-rollouts", type=int, default=3)
    a = p.parse_args()
    run = Path(a.run)
    gen = run / a.generation
    tasks = [json.loads(l) for l in (run / a.tasks).read_text().splitlines()]
    expected = {
        f"{t['instance_id']}/rollout_{k}"
        if a.num_rollouts > 1
        else t["instance_id"]: t["instance_id"]
        for t in tasks
        for k in range(a.num_rollouts)
    }
    seen = {str(p.parent.relative_to(gen)) for p in gen.glob("**/*.traj.json")}
    assert seen <= expected.keys(), f"Unexpected units: {seen - expected.keys()}"
    rows = []
    for unit, iid in expected.items():
        path = gen / unit / f"{iid}.traj.json"
        row = dict(unit_id=unit, instance_id=iid, trajectory=str(path))
        try:
            t = json.loads(path.read_text())
            status = t["info"]["exit_status"]
            good = _completed_unit(
                gen,
                unit,
                dict(instance_id=iid, exit_status=status),
                record_requests=True,
                export_patch=True,
            )
            row.update(
                status=status,
                terminal_reason=t["info"].get("terminal_reason"),
                delivery_complete=good,
                category=(
                    "context_limit"
                    if t["info"].get("terminal_reason") == "context_limit"
                    else "step_limit"
                    if status == "LimitsExceeded"
                    else "agent_end"
                    if status == "Idle"
                    else "other_terminal"
                )
                if good
                else "retry_required",
            )
        except (OSError, ValueError, KeyError, TypeError):
            row.update(delivery_complete=False, category="missing_or_incomplete")
        rows.append(row)
    counts = dict(collections.Counter(r["category"] for r in rows))
    result = dict(
        expected_units=len(expected),
        complete_units=sum(r["delivery_complete"] for r in rows),
        retry_or_missing_units=sum(not r["delivery_complete"] for r in rows),
        counts=counts,
        units=rows,
    )
    assert sum(counts.values()) == len(expected)
    (run / (a.generation + "-audit.json")).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "units"}))


if __name__ == "__main__":
    main()
