"""Compare: rubric-guided pairwise judging aggregated by a hybrid Swiss tournament.

Phase 1 runs a knockout bracket (K-1 calls) to find a champion. Phase 2 runs a
short Swiss tournament among the champion and the candidates it beat, so one
early judge error cannot remove a strong candidate. At K=16 this is 21 judge
calls in total.
"""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

from .read import _PATCH_CHARS, _PROBLEM_CHARS


def build_unified_dims(rubric_items: List[Dict]) -> List[Dict]:
    """Convert raw rubric items into the (axis, question, indicators) triplet
    expected by build_judge_prompt. Currently a pass-through transformation."""
    return [
        {
            'axis': item['axis'],
            'question': item.get('description', ''),
            'indicators': item.get('indicators', []),
        }
        for item in rubric_items
    ]


def _format_dimension_block(dims: List[Dict]) -> str:
    lines = []
    for i, dim in enumerate(dims, 1):
        label = dim['axis'].replace('_', ' ').title()
        lines.append(f"### {label}")
        lines.append(f"**{dim['question']}**")
        for ind in dim.get('indicators', []):
            lines.append(f"  - {ind}")
        lines.append("")
    return "\n".join(lines)


def build_judge_prompt(
    problem_statement: str,
    unified_dims: List[Dict],
    patch_a: str,
    patch_b: str,
    cns_a: Optional[str] = None,
    cns_b: Optional[str] = None,
) -> str:
    dims_block = _format_dimension_block(unified_dims)
    dim_keys = [d['axis'] for d in unified_dims]
    json_dims = ",\n    ".join(f'"{dk}": "A" or "B" or "TIE"' for dk in dim_keys)

    cns_block = ""
    if cns_a and cns_b:
        cns_block = f"""
## Trajectory Context
The following summaries describe how each agent arrived at its patch.
Use them as supplementary evidence — the patches themselves are the primary signal.

### Agent A
{cns_a}

### Agent B
{cns_b}
"""

    return f"""You are an expert judge comparing two candidate patches for the same software problem.
Your goal: determine which patch is MORE LIKELY to be a CORRECT fix.

## Problem Statement
{problem_statement[:_PROBLEM_CHARS]}

## Patch A
```diff
{patch_a[:_PATCH_CHARS]}
```

## Patch B
```diff
{patch_b[:_PATCH_CHARS]}
```
{cns_block}
## Evaluation Rubric
For each dimension below, determine which patch better satisfies the criteria.

{dims_block}
## Instructions
1. For each dimension, compare the two patches against the indicators. State which is better (A/B/TIE).
2. Weigh the dimensions by importance — root cause and correctness matter more than style or scope.
3. Give an overall verdict based on the dimension judgments.

Confidence guide:
- "high": patches differ meaningfully and one is clearly better
- "medium": patches differ but the better choice requires inference
- "low": patches are very similar or evidence is ambiguous

## Output (strict JSON, no markdown):
{{
    {json_dims},
    "overall": "A" or "B" or "TIE",
    "confidence": "high" or "medium" or "low",
    "reasoning": "2-3 sentences citing specific evidence"
}}"""


def _parse_verdict(response: str) -> dict:
    if not response:
        # Empty / blocked / None completion: treat as an uninformative tie.
        return {"overall": "TIE", "confidence": "low"}
    depth = 0
    start = -1
    for i, c in enumerate(response):
        if c == '{':
            if depth == 0:
                start = i
            depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    return json.loads(response[start:i+1])
                except json.JSONDecodeError:
                    pass
                start = -1

    lo = response.lower()
    if '"overall": "a"' in lo or '"overall":"a"' in lo:
        return {"overall": "A", "confidence": "low"}
    if '"overall": "b"' in lo or '"overall":"b"' in lo:
        return {"overall": "B", "confidence": "low"}
    return {"overall": "TIE", "confidence": "low"}


def _judge_one_pair(judge, problem_statement, unified_dims, patches,
                    cns_list, idx_a, idx_b):
    ca = cns_list[idx_a] if cns_list else None
    cb = cns_list[idx_b] if cns_list else None
    prompt = build_judge_prompt(
        problem_statement, unified_dims,
        patches[idx_a], patches[idx_b], ca, cb,
    )
    system = "You are an impartial judge. Output ONLY valid JSON. No markdown code blocks."
    response = judge.call(system, prompt, temperature=0.0)
    return idx_a, idx_b, _parse_verdict(response)


def _swiss_rounds(
    K: int,
    problem_statement: str,
    unified_dims: List[Dict],
    patches: List[str],
    judge,
    cns_list: Optional[List[str]] = None,
    R: int = None,
    max_workers: int = 8,
) -> List[float]:
    """Run R rounds of Swiss tournament on K candidates. Used internally by
    hybrid_swiss_tournament's Phase 2 and exposed for ablation experiments.
    """
    if R is None:
        R = max(math.ceil(math.log2(K)), 2)

    scores = [0.0] * K
    match_history: set = set()

    for _ in range(R):
        ranking = sorted(range(K), key=lambda k: scores[k], reverse=True)

        pairs, paired = [], set()
        for i in range(len(ranking)):
            if ranking[i] in paired:
                continue
            for j in range(i + 1, len(ranking)):
                if ranking[j] in paired:
                    continue
                key = (min(ranking[i], ranking[j]), max(ranking[i], ranking[j]))
                if key not in match_history:
                    pairs.append((ranking[i], ranking[j]))
                    paired.add(ranking[i])
                    paired.add(ranking[j])
                    match_history.add(key)
                    break

        def _do(pair):
            return _judge_one_pair(judge, problem_statement, unified_dims,
                                   patches, cns_list, pair[0], pair[1])

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_do, pairs))

        for idx_a, idx_b, verdict in results:
            overall = verdict.get("overall", "TIE").upper()
            conf = verdict.get("confidence", "medium").lower()
            w = {"high": 1.0, "medium": 0.75, "low": 0.5}.get(conf, 0.75)

            if overall == "A":
                scores[idx_a] += w
            elif overall == "B":
                scores[idx_b] += w
            else:
                scores[idx_a] += 0.5 * w
                scores[idx_b] += 0.5 * w

    return [s / max(R, 1) for s in scores]


def hybrid_swiss_tournament(
    K: int,
    problem_statement: str,
    unified_dims: List[Dict],
    patches: List[str],
    judge,
    cns_list: Optional[List[str]] = None,
    max_workers: int = 8,
) -> List[float]:
    """Hybrid Swiss tournament: knockout, then Swiss over the path losers.

    Phase 1 (Knockout): K-1 pairwise matches, single-elimination bracket.
        Identifies a champion W. Records along W's path the candidates W
        defeated, forming path_losers(W).
    Phase 2 (Swiss): a small Swiss tournament over the finalist pool
        F = {W} union path_losers(W), size at most ceil(log2 K) + 1.
        Refines the score of W against its closest contenders.

    Total cost: K - 1 + O(log K * log log K) = Theta(K) judge calls, versus
    Theta(K log K) for a full Swiss tournament (see the paper appendix).

    Returns a length-K score vector. argmax of this vector is the selected
    candidate. Candidates eliminated in Phase 1 outside the finalist pool
    receive score 0.0.
    """
    if K <= 1:
        return [1.0] * K

    survivors = list(range(K))
    path_losers: Dict[int, List[int]] = {i: [] for i in range(K)}

    # Phase 1: Knockout bracket
    while len(survivors) > 1:
        pairs, next_round = [], []
        for i in range(0, len(survivors) - 1, 2):
            pairs.append((survivors[i], survivors[i + 1]))
        if len(survivors) % 2:
            next_round.append(survivors[-1])

        def _do(pair):
            return _judge_one_pair(judge, problem_statement, unified_dims,
                                   patches, cns_list, pair[0], pair[1])

        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(_do, pairs))

        for (a, b), (_, _, verdict) in zip(pairs, results):
            overall = verdict.get("overall", "TIE").upper()
            if overall == "A":
                next_round.append(a)
                path_losers[a].append(b)
            elif overall == "B":
                next_round.append(b)
                path_losers[b].append(a)
            else:
                next_round.append(a)
                path_losers[a].append(b)
        survivors = next_round

    W = survivors[0]
    finalists = [W] + path_losers[W]

    final_scores = [0.0] * K
    final_scores[W] = 1.0  # fallback if no finalist pool

    if len(finalists) <= 1:
        return final_scores

    # Phase 2: small Swiss tournament on finalists
    f_patches = [patches[i] for i in finalists]
    f_cns = [cns_list[i] for i in finalists] if cns_list else None
    f_scores = _swiss_rounds(
        len(finalists), problem_statement, unified_dims, f_patches, judge,
        cns_list=f_cns, max_workers=max_workers,
    )
    for li, oi in enumerate(finalists):
        final_scores[oi] = f_scores[li]
    return final_scores
