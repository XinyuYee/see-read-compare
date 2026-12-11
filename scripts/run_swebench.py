"""Run SRC on SWE-bench Verified rollouts and report Best@K and selection accuracy.

Expected layout of each --data-root (SWE-agent output, one folder per rollout):

    <data-root>/
        resolved_map.json            {"k00": {"resolved_ids": [...]}, "k01": ...}
        k00/<instance_id>/<instance_id>.traj
        k00/<instance_id>/<instance_id>.pred
        k01/...
"""
import argparse
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src_verifier import LLMJudge, src_verify  # noqa: E402


def load_resolved(root: Path):
    rmap = json.load(open(root / "resolved_map.json"))
    return {int(k[1:]): set(v.get("resolved_ids", []))
            for k, v in rmap.items() if k.startswith("k")}


def list_instances(root: Path):
    return sorted(d for d in os.listdir(root / "k00")
                  if (root / "k00" / d).is_dir() and "__" in d)


def load_rollout(root: Path, k: int, iid: str):
    traj_path = root / f"k{k:02d}" / iid / f"{iid}.traj"
    pred_path = root / f"k{k:02d}" / iid / f"{iid}.pred"
    turns, patch, problem = [], "", ""
    if traj_path.exists():
        steps = json.load(open(traj_path)).get("trajectory", [])
        for step in steps:
            turns.append({
                "thought": (step.get("thought", "") or "")[:3000],
                "action": (step.get("action", "") or "")[:1500],
                "observation": (step.get("observation", "") or "")[:4000],
            })
        if steps:
            for msg in steps[0].get("query", []):
                content = msg.get("content", "")
                if msg.get("role") == "user" and isinstance(content, str) and len(content) > 100:
                    problem = content[:5000]
                    break
    if pred_path.exists():
        patch = json.load(open(pred_path)).get("model_patch", "") or ""
    return turns, patch, problem


def load_instance(root: Path, iid: str, n: int, max_k: int):
    """First n valid rollouts in k00, k01, ... order."""
    rollouts, ks, problem = [], [], ""
    for k in range(max_k):
        if len(rollouts) >= n:
            break
        turns, patch, prob = load_rollout(root, k, iid)
        if not turns and not patch:
            continue
        rollouts.append({"turns": turns, "patch": patch})
        ks.append(k)
        problem = problem or prob
    return rollouts, ks, problem


def run_one(root, iid, resolved, args, judge):
    pool, pool_ks, problem = load_instance(root, iid, max(args.K, args.see_pool), args.max_k)
    cands, ks = pool[:args.K], pool_ks[:args.K]
    rewards = [1.0 if iid in resolved.get(k, set()) else 0.0 for k in ks]
    n_correct = int(sum(rewards))

    # All-correct or all-wrong: every choice gives the same result.
    if n_correct in (0, len(ks)):
        return {"rewards": rewards, "swing": False, "correct": n_correct > 0}

    try:
        best, details = src_verify(
            {"instance_id": iid, "problem_statement": problem}, cands, judge,
            see_patches=[r["patch"] for r in pool[:args.see_pool]],
            cache_dir=args.cache_dir,
        )
    except Exception as e:
        traceback.print_exc()
        return {"rewards": rewards, "swing": True, "error": repr(e)}
    return {"rewards": rewards, "swing": True, "best_idx": best,
            "picked_rollout": f"k{ks[best]:02d}", "correct": rewards[best] == 1.0,
            "scores": details["final_scores"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", nargs="+", required=True, type=Path,
                    help="one or more rollout folders (see layout above)")
    ap.add_argument("--K", type=int, default=16, help="number of candidates to choose from")
    ap.add_argument("--see-pool", type=int, default=None,
                    help="rollouts used to induce the rubric (default: K)")
    ap.add_argument("--max-k", type=int, default=16, help="rollout folders k00..k{max-k - 1}")
    ap.add_argument("--judge-model", default="gemini-2.5-flash")
    ap.add_argument("--out", default="results/src.json")
    ap.add_argument("--cache-dir", default="results/cache")
    ap.add_argument("--workers", type=int, default=3, help="instances run in parallel")
    ap.add_argument("--limit", type=int, default=None, help="only run the first N instances")
    args = ap.parse_args()
    args.see_pool = args.see_pool or args.K

    judge = LLMJudge(model=args.judge_model)

    tasks = []
    for root in args.data_root:
        resolved = load_resolved(root)
        tasks += [(root, iid, resolved) for iid in list_instances(root)]
    if args.limit:
        tasks = tasks[:args.limit]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    results = json.load(open(args.out)) if Path(args.out).exists() else {}
    remaining = [t for t in tasks if t[1] not in results]
    print(f"judge={judge.model} K={args.K} see_pool={args.see_pool} "
          f"instances={len(tasks)} remaining={len(remaining)}", flush=True)

    lock, t0 = threading.Lock(), time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_one, root, iid, r, args, judge): iid for root, iid, r in remaining}
        for fut in as_completed(futs):
            iid = futs[fut]
            res = fut.result()
            with lock:
                results[iid] = res
                json.dump(results, open(args.out, "w"), indent=2)
            tag = "error" if "error" in res else ("swing" if res["swing"] else "non-swing")
            print(f"[{len(results)}/{len(tasks)}] {iid} {tag} correct={res.get('correct')} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    done = [v for v in results.values() if "error" not in v]
    swing = [v for v in done if v["swing"]]
    errors = len(results) - len(done)
    best_at_k = sum(v["correct"] for v in done) / max(len(done), 1)
    s_acc = sum(v["correct"] for v in swing) / max(len(swing), 1)
    print(f"\nInstances: {len(done)}  swing: {len(swing)}  errors: {errors}")
    print(f"Best@{args.K}: {100 * best_at_k:.1f}")
    print(f"S-Acc@{args.K}: {100 * s_acc:.1f}")
    print(f"Cost: {judge.get_cost_estimate()}")


if __name__ == "__main__":
    main()
