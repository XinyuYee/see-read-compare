"""See: candidate-aware rubric induction.

A small, diverse subset of candidate patches is picked by farthest-point
sampling. The LLM contrasts them and writes four pairwise rubric questions
(root_cause, fix_correctness, change_scope, edge_cases), each with 2 to 4
concrete indicators.
"""
import difflib
import json
import os
import re
from typing import Dict, List, Optional

_DIST_CHARS = int(os.environ.get("SRC_DIST_CHARS", 3000))

RUBRIC_AXES = ["root_cause", "fix_correctness", "change_scope", "edge_cases"]


# ---------------------------------------------------------------------------
# Generic fallback rubric
# ---------------------------------------------------------------------------

def generic_rubric_items() -> List[Dict]:
    return [
        {"id": "root_cause", "axis": "root_cause",
         "description": "Which patch more directly addresses the root cause of the bug?",
         "indicators": [
             "Fixes the underlying issue, not just a symptom",
             "Modifies the code path where the bug originates",
         ]},
        {"id": "fix_correctness", "axis": "fix_correctness",
         "description": "Which patch implements a technically correct fix?",
         "indicators": [
             "Uses the right API / method / pattern for the fix",
             "Does not introduce logical errors in the changed code",
         ]},
        {"id": "change_scope", "axis": "change_scope",
         "description": "Which patch makes more precisely targeted, minimal changes?",
         "indicators": [
             "Modifies only the file(s) directly related to the issue",
             "Avoids unnecessary refactors or unrelated edits",
         ]},
        {"id": "edge_cases", "axis": "edge_cases",
         "description": "Which patch better handles edge cases and boundary conditions?",
         "indicators": [
             "Handles the specific scenario from the bug report",
             "Does not introduce new failure modes for related inputs",
         ]},
    ]


# ---------------------------------------------------------------------------
# Diverse patch selection
# ---------------------------------------------------------------------------

def select_diverse_patches(patches: List[str], n: int = 3) -> List[int]:
    """Farthest-point sampling over patch text (edit-distance ratio)."""
    if len(patches) <= n:
        return list(range(len(patches)))

    valid = [(i, p) for i, p in enumerate(patches) if p and p.strip()]
    if len(valid) <= n:
        return [i for i, _ in valid]

    def distance(a, b):
        return 1.0 - difflib.SequenceMatcher(None, a[:_DIST_CHARS], b[:_DIST_CHARS]).ratio()

    valid_sorted = sorted(valid, key=lambda x: len(x[1]), reverse=True)
    selected = [valid_sorted[0][0]]

    for _ in range(n - 1):
        best_idx, best_min_dist = -1, -1
        for i, p in valid:
            if i in selected:
                continue
            md = min(distance(p, patches[s]) for s in selected)
            if md > best_min_dist:
                best_min_dist = md
                best_idx = i
        if best_idx >= 0:
            selected.append(best_idx)
    return selected


def truncate_patch_for_prompt(patch: str, max_lines: int = 60) -> str:
    if not patch:
        return "(empty patch)"
    lines = patch.split('\n')
    if len(lines) <= max_lines:
        return patch
    header = [l for l in lines[:5]
              if l.startswith('diff ') or l.startswith('---') or l.startswith('+++')]
    changes = [l for l in lines
               if l.startswith('+') or l.startswith('-') or l.startswith('@@')]
    if len(changes) > max_lines - len(header):
        half = (max_lines - len(header)) // 2
        changes = changes[:half] + ['... (truncated) ...'] + changes[-half:]
    return '\n'.join(header + changes)


# ---------------------------------------------------------------------------
# Rubric sanitization
# ---------------------------------------------------------------------------
# Indicators must not point at a specific sample patch ("Patch #2") or at code
# identifiers that appear only in one sample patch. Otherwise the rubric
# rewards one implementation path instead of describing the issue.

_PATCH_REF_RE = re.compile(
    r'[Pp]atch\s*#\d+|[Pp]atch\s*\d+|[Pp]atch\s+[A-Z](?!\w)|[Ss]olution\s+[A-Z](?!\w)'
    r'|the\s+(?:first|second|third|fourth|fifth)\s+(?:patch|solution|fix)',
    re.IGNORECASE,
)


def _extract_issue_terms(problem_statement: str) -> set:
    terms = set()
    for m in re.findall(r'`([^`]+)`', problem_statement):
        terms.add(m.strip().lower())
    for m in re.findall(r'(?:class|def|function|method)\s+(\w+)', problem_statement):
        terms.add(m.lower())
    for m in re.findall(r'[A-Z][a-zA-Z0-9]+(?:\.[A-Z][a-zA-Z0-9]+)*', problem_statement):
        terms.add(m.lower())
    for m in re.findall(r'[a-z_][a-z0-9_]+(?:\.[a-z_][a-z0-9_]+)+', problem_statement):
        terms.add(m.lower())
    for m in re.findall(r'__\w+__', problem_statement):
        terms.add(m.lower())
    for m in re.findall(r'\b\w+_\w+(?:=\w+)?\b', problem_statement):
        if len(m) > 3:
            terms.add(m.lower())
    for m in re.findall(r'[\w/.-]+\.(?:py|js|ts|java|rb|go|rs|c|cpp|h)\b', problem_statement):
        terms.add(m.lower())
    return terms


def _indicator_is_poisoned(indicator: str, issue_terms: set) -> bool:
    if _PATCH_REF_RE.search(indicator):
        return True
    for term in re.findall(r'`([^`]+)`', indicator):
        t = term.lower().strip()
        is_from_issue = (t in issue_terms or
                         any(t in it or it in t for it in issue_terms if len(it) > 3))
        if not is_from_issue and re.match(r'^[\w.()_]+$', term) and len(term) > 2:
            return True
    return False


def _generic_dim(dim_name: str) -> Optional[dict]:
    return {d['axis']: d for d in generic_rubric_items()}.get(dim_name)


def sanitize_rubric_items(rubric_items: List[Dict], problem_statement: str) -> List[Dict]:
    issue_terms = _extract_issue_terms(problem_statement)
    result = []

    for item in rubric_items:
        dim_name = item.get('axis', item.get('id', ''))
        indicators = item.get('indicators', [])

        if not indicators:
            result.append(item)
            continue

        n_poisoned = sum(1 for ind in indicators if _indicator_is_poisoned(ind, issue_terms))

        if n_poisoned > len(indicators) * 0.5:
            generic = _generic_dim(dim_name)
            if generic:
                result.append(generic)
        else:
            result.append({
                **item,
                'description': _PATCH_REF_RE.sub('[the patch]', item.get('description', '')),
                'indicators': [_PATCH_REF_RE.sub('[the patch]', ind) for ind in indicators],
            })

    present = {it.get('axis', it.get('id', '')) for it in result}
    for std_dim in RUBRIC_AXES:
        if std_dim not in present:
            generic = _generic_dim(std_dim)
            if generic:
                result.append(generic)

    return result


# ---------------------------------------------------------------------------
# Rubric induction
# ---------------------------------------------------------------------------

RUBRIC_SYSTEM = """You are an expert software engineer. You will receive a GitHub issue description and several diverse patches that attempt to fix it.
Your job: analyse the patches contrastively and produce evaluation dimensions that a pairwise judge can use to decide which patch is better.
Think step by step:
1. ROOT CAUSE — What is the underlying bug? Extract the specific error, traceback, or unexpected behaviour from the problem statement.
2. PATCH LANDSCAPE — For each sample patch, note:
   - Which file(s) / class(es) / function(s) it modifies (use exact paths from the diff)
   - What fix strategy it uses
   - Potential flaws you can spot
3. KEY DIVERGENCE POINTS — Where do the patches DISAGREE? These are the most discriminative axes.
4. COMMON GROUND — What do most patches agree on? These are NOT useful as evaluation criteria (no discriminative power).
5. FAILURE MODES TO WATCH FOR — Based on the divergence, what are the most likely ways a patch can be wrong?
   - Band-Aid Fix: suppresses the symptom without fixing the root cause
   - Wrong Layer: changes the wrong module / class / function
   - Root Cause Missed: partially addresses the issue, leaves core bug present
   - Missing Edges: does not handle boundary / corner cases from the issue
   - Scope Creep: introduces unrelated refactors or changes
Output a JSON object with two fields:
1. "analysis": your step-by-step contrastive analysis (string)
2. "dimensions": an object with exactly 4 keys: root_cause, fix_correctness, change_scope, edge_cases
Each dimension has:
  - "question": a discriminative question for a pairwise judge ("Which patch better …?")
  - "indicators": array of 2-4 specific, concrete indicators the judge should look for — grounded in file paths, class names, error messages, or code patterns observed in the patches. Each indicator starts with a verb (Modifies, Fixes, Avoids, Handles, Preserves, Checks)."""


def build_rubric_prompt(problem_statement, sample_patches):
    patches_text = ""
    for idx, patch in sample_patches:
        truncated = truncate_patch_for_prompt(patch, max_lines=50)
        patches_text += f"\n### Sample Patch #{idx+1}\n```diff\n{truncated}\n```\n"
    return f"""## Problem Statement (GitHub Issue)
{problem_statement[:5000]}
## Sample Patches ({len(sample_patches)} diverse attempts)
{patches_text}
Analyse the patches contrastively and generate the evaluation dimensions JSON."""


def _loads_lenient(raw):
    """json.loads with fallbacks for the free-text `analysis` field.

    The `analysis` string is never used downstream, and code snippets inside it
    often break strict JSON. We try strict parsing, then parse only the
    `dimensions` object, then retry after stripping control characters.
    """
    try:
        return json.loads(raw)
    except Exception:
        pass
    m = re.search(r'"dimensions"\s*:\s*(\{.*)', raw, re.S)
    if m:
        frag = m.group(1)
        depth = 0
        for i, ch in enumerate(frag):
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return {"analysis": "", "dimensions": json.loads(frag[:i + 1])}
                    except Exception:
                        break
    return json.loads(re.sub(r'[\x00-\x1f]', ' ', raw))


def generate_rubric(judge, problem_statement: str, sample_patches,
                    iid: str = "unknown", cache_dir: str = "") -> List[Dict]:
    """Induce an instance-specific rubric from (index, patch) samples.

    Returns sanitized rubric items, or [] when generation fails.
    """
    cache_path = os.path.join(cache_dir, f"{iid}.json") if cache_dir else ""
    if cache_path and os.path.exists(cache_path):
        cached = json.load(open(cache_path))
        rubric_items = cached.get("rubric_items", [])
        if rubric_items:
            return sanitize_rubric_items(rubric_items, problem_statement)

    prompt = build_rubric_prompt(problem_statement, sample_patches)

    rubric_items, analysis = [], ""
    retries = int(os.environ.get("SRC_RUBRIC_RETRIES", 0))
    data = None
    for attempt in range(retries + 1):
        try:
            data = _loads_lenient(judge.call_json(RUBRIC_SYSTEM, prompt))
            break
        except Exception as e:
            print(f"  [See] rubric parse attempt {attempt + 1} failed: {e}", flush=True)
            data = None

    if data is not None:
        analysis = data.get("analysis", "")
        for dim_name, dim_data in (data.get("dimensions", {}) or {}).items():
            if isinstance(dim_data, dict):
                rubric_items.append({
                    'id': dim_name,
                    'axis': dim_name,
                    'description': dim_data.get('question', ''),
                    'indicators': dim_data.get('indicators', []),
                })

    if rubric_items:
        rubric_items = sanitize_rubric_items(rubric_items, problem_statement)

    if cache_path and rubric_items:
        os.makedirs(cache_dir, exist_ok=True)
        json.dump({"instance_id": iid, "rubric_items": rubric_items, "analysis": analysis},
                  open(cache_path, "w"), indent=2, default=str)

    return rubric_items
