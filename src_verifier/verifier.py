"""SRC verifier: See, Read, Compare."""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

from .compare import build_unified_dims, hybrid_swiss_tournament
from .llm import LLMJudge
from .read import compress_to_cns, extract_features
from .see import generate_rubric, generic_rubric_items, select_diverse_patches


def src_verify(
    instance: dict,
    candidates: List[dict],
    judge: LLMJudge,
    rubric_judge: Optional[LLMJudge] = None,
    use_cns: bool = True,
    n_diverse_patches: int = 3,
    see_patches: Optional[List[str]] = None,
    cache_dir: str = "",
    max_workers: int = 8,
) -> Tuple[int, Dict]:
    """Select one of K candidate rollouts without executing code.

    Args:
        instance: dict with 'instance_id' and 'problem_statement'.
        candidates: K rollouts, each a dict with
            'turns': list of {'thought', 'action', 'observation'} dicts, and
            'patch': the final git diff.
        judge: model used for Read (CNS) and Compare (pairwise judging).
        rubric_judge: model used for See. Defaults to `judge`.
        use_cns: give the pairwise judge the CNS of both candidates.
        n_diverse_patches: patches picked by farthest-point sampling for See.
        see_patches: optional patch pool for See. Defaults to the patches of
            `candidates`. Pass a larger pool to induce the rubric from more
            rollouts than are being compared.
        cache_dir: if set, rubrics and CNS are cached under
            cache_dir/rubric/ and cache_dir/cns/ so a run can resume.

    Returns:
        (best_idx, details)
    """
    rubric_judge = rubric_judge or judge
    K = len(candidates)
    problem = instance.get("problem_statement", "")
    iid = instance.get("instance_id", "unknown")

    turns = [c.get("turns", []) for c in candidates]
    patches = [c.get("patch", "") or "" for c in candidates]

    if K == 1:
        return 0, {"final_scores": [1.0], "best_idx": 0}

    # ---- See ------------------------------------------------------------
    pool = see_patches if see_patches is not None else patches
    diverse_idx = select_diverse_patches(pool, n=n_diverse_patches)
    rubric_items = generate_rubric(
        rubric_judge, problem, [(i, pool[i]) for i in diverse_idx], iid=iid,
        cache_dir=os.path.join(cache_dir, "rubric") if cache_dir else "",
    )
    if not rubric_items:
        print(f"  [{iid}] rubric generation failed, using the generic rubric", flush=True)
        rubric_items = generic_rubric_items()
    dims = build_unified_dims(rubric_items)

    # ---- Read -----------------------------------------------------------
    cns_list = None
    if use_cns:
        cns_dir = os.path.join(cache_dir, "cns") if cache_dir else ""
        cns_path = os.path.join(cns_dir, f"{iid}.json") if cns_dir else ""
        cns_list = json.load(open(cns_path)) if cns_path and os.path.exists(cns_path) else []
        cns_list = list(cns_list) + [None] * max(0, K - len(cns_list))
        missing = [k for k in range(K) if cns_list[k] is None]
        if missing:
            def _compress(k):
                _, tf = extract_features(turns[k], patches[k])
                return k, compress_to_cns(judge, problem, turns[k], tf, patches[k])
            with ThreadPoolExecutor(max_workers=max_workers) as ex:
                for fut in as_completed([ex.submit(_compress, k) for k in missing]):
                    k, cns = fut.result()
                    cns_list[k] = cns
            if cns_path:
                os.makedirs(cns_dir, exist_ok=True)
                json.dump(cns_list, open(cns_path, "w"))
        cns_list = cns_list[:K]

    # ---- Compare --------------------------------------------------------
    scores = hybrid_swiss_tournament(
        K, problem, dims, patches, judge, cns_list=cns_list, max_workers=max_workers,
    )
    best_idx = max(range(K), key=lambda i: scores[i])

    return best_idx, {
        "rubric_axes": [d["axis"] for d in dims],
        "see_patch_indices": diverse_idx,
        "final_scores": scores,
        "best_idx": best_idx,
    }
