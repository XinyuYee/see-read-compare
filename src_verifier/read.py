"""Read: trajectory evidence summarization.

Regex features are extracted from every turn at no LLM cost (actions, errors,
recoveries, edits, tests, phases). The LLM then compresses the trajectory into
a Cognitive Narrative Summary (CNS) with five sections: fault hypotheses,
causal model, intervention, verification status and red flags.
"""
import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


class ActionType(Enum):
    SEARCH = "search"
    READ = "read"
    EDIT = "edit"
    TEST = "test"
    NAVIGATE = "navigate"
    SUBMIT = "submit"
    OTHER = "other"


class ActionOutcome(Enum):
    SUCCESS = "success"
    ERROR = "error"
    EMPTY = "empty"
    UNEXPECTED = "unexpected"


class CognitivePhase(Enum):
    EXPLORE = "explore"
    LOCALIZE = "localize"
    HYPOTHESIZE = "hypothesize"
    IMPLEMENT = "implement"
    VERIFY = "verify"
    SUBMIT = "submit"


class HypothesisEvolution(Enum):
    NEW = "new"
    REFINE = "refine"
    ABANDON = "abandon"
    CONFIRM = "confirm"
    NONE = "none"


@dataclass
class TurnFeatures:
    turn_idx: int

    info_gain: float = 0.0
    search_breadth: float = 0.0
    fault_convergence: float = 0.0
    hypothesis_evolution: str = "none"

    action_type: str = "other"
    action_outcome: str = "success"
    error_recovery: bool = False
    edit_precision: float = 0.0

    uncertainty_ack: bool = False
    self_correction: bool = False
    confidence_alignment: float = 0.0

    phase_label: str = "explore"
    phase_transition: bool = False


@dataclass
class TrajectoryFeatures:
    total_turns: int = 0
    phase_completeness: float = 0.0
    explore_exploit_ratio: float = 0.0
    error_rate: float = 0.0
    recovery_rate: float = 0.0
    final_phase_is_verify: bool = False
    patch_locality: float = 0.0
    metacognitive_score: float = 0.0

    unique_files_explored: int = 0
    files_in_patch: int = 0
    total_edits: int = 0
    total_errors: int = 0
    total_searches: int = 0
    total_tests: int = 0
    hypothesis_changes: int = 0
    self_corrections: int = 0
    has_verification_phase: bool = False
    patch_lines_changed: int = 0

    phase_sequence: str = ""


# ---------------------------------------------------------------------------
# Regex feature extraction
# ---------------------------------------------------------------------------
SEARCH_PATTERNS = [r'grep\s', r'find\s', r'search_dir', r'search_file', r'ag\s', r'rg\s', r'ack\s']
READ_PATTERNS = [r'cat\s', r'head\s', r'tail\s', r'less\s', r'more\s', r'open_file', r'view\s', r'sed\s.*p$']
EDIT_PATTERNS = [r'str_replace_editor', r'edit_file', r'>>|echo.*>', r'sed\s.*s/', r'patch\s', r'tee\s']
TEST_PATTERNS = [r'pytest', r'python\s.*test', r'unittest', r'nosetests', r'make\s+test', r'tox\s']
NAVIGATE_PATTERNS = [r'^cd\s', r'^ls\s', r'^pwd', r'^tree\s']
SUBMIT_PATTERNS = [r'submit', r'git\s+diff', r'git\s+add', r'git\s+commit']

UNCERTAINTY_PATTERNS = [
    r"i('m| am) not (sure|certain)",
    r"might\s+be",
    r"could\s+be",
    r"possibly",
    r"perhaps",
    r"let me (check|verify|look|see|investigate)",
    r"i('m| am) unsure",
    r"unclear",
    r"not\s+entirely\s+(sure|certain|clear)",
    r"need\s+to\s+(investigate|examine|check)",
    r"hmm",
    r"wait,?\s",
    r"actually,?\s",
    r"on second thought",
]

OVERCONFIDENCE_PATTERNS = [
    r"this\s+(will|should)\s+(definitely|certainly|surely)\s+(fix|solve|resolve)",
    r"(the|this)\s+fix\s+(is\s+)?(correct|right|perfect|complete)",
    r"successfully\s+(fixed|resolved|solved|reproduced)",
    r"(the|this)\s+issue\s+is\s+(now\s+)?(fixed|resolved|solved)",
    r"everything\s+(looks|is)\s+(good|correct|fine|right)",
    r"no\s+further\s+(changes|modifications)\s+(are\s+)?(needed|required)",
]

ERROR_PATTERNS = [
    r'error:', r'Error:', r'ERROR', r'Traceback', r'Exception',
    r'failed', r'FAILED', r'FileNotFoundError', r'ModuleNotFoundError',
    r'SyntaxError', r'IndentationError', r'NameError', r'TypeError',
    r'AttributeError', r'ImportError', r'KeyError', r'ValueError',
    r'command not found', r'No such file', r'Permission denied',
]


def classify_action(action_text) -> ActionType:
    if not isinstance(action_text, str):
        action_text = str(action_text) if action_text else ""
    action_lower = action_text.lower().strip()

    for pattern in SUBMIT_PATTERNS:
        if re.search(pattern, action_lower):
            return ActionType.SUBMIT
    for pattern in TEST_PATTERNS:
        if re.search(pattern, action_lower):
            return ActionType.TEST
    for pattern in EDIT_PATTERNS:
        if re.search(pattern, action_lower):
            return ActionType.EDIT
    for pattern in SEARCH_PATTERNS:
        if re.search(pattern, action_lower):
            return ActionType.SEARCH
    for pattern in READ_PATTERNS:
        if re.search(pattern, action_lower):
            return ActionType.READ
    for pattern in NAVIGATE_PATTERNS:
        if re.search(pattern, action_lower):
            return ActionType.NAVIGATE

    return ActionType.OTHER


def classify_outcome(observation) -> ActionOutcome:
    if isinstance(observation, list):
        observation = str(observation)
    if not observation or not str(observation).strip():
        return ActionOutcome.EMPTY

    observation = str(observation)
    obs_text = observation[:5000]
    for pattern in ERROR_PATTERNS:
        if re.search(pattern, obs_text):
            return ActionOutcome.ERROR

    return ActionOutcome.SUCCESS


def detect_uncertainty(thought) -> bool:
    if not isinstance(thought, str):
        thought = str(thought) if thought else ""
    thought_lower = thought.lower()
    for pattern in UNCERTAINTY_PATTERNS:
        if re.search(pattern, thought_lower):
            return True
    return False


def detect_overconfidence(thought) -> float:
    if not isinstance(thought, str):
        thought = str(thought) if thought else ""
    thought_lower = thought.lower()
    matches = 0
    for pattern in OVERCONFIDENCE_PATTERNS:
        if re.search(pattern, thought_lower):
            matches += 1
    return min(matches / 3.0, 1.0)


def extract_files_from_action(action) -> set:
    if not isinstance(action, str):
        action = str(action)
    files = set()
    file_patterns = [
        r'[\w/.-]+\.py\b',
        r'[\w/.-]+\.js\b',
        r'[\w/.-]+\.ts\b',
        r'[\w/.-]+\.java\b',
        r'[\w/.-]+\.rb\b',
        r'[\w/.-]+\.go\b',
        r'[\w/.-]+\.rs\b',
        r'[\w/.-]+\.c\b',
        r'[\w/.-]+\.cpp\b',
        r'[\w/.-]+\.h\b',
        r'[\w/.-]+\.yaml\b',
        r'[\w/.-]+\.yml\b',
        r'[\w/.-]+\.json\b',
        r'[\w/.-]+\.toml\b',
        r'[\w/.-]+\.cfg\b',
        r'[\w/.-]+\.ini\b',
        r'[\w/.-]+\.txt\b',
        r'[\w/.-]+\.md\b',
        r'[\w/.-]+\.rst\b',
    ]
    for pattern in file_patterns:
        matches = re.findall(pattern, action)
        files.update(matches)
    return files


def extract_files_from_patch(patch: str) -> set:
    files = set()
    for line in patch.split('\n'):
        if line.startswith('diff --git'):
            parts = line.split()
            if len(parts) >= 4:
                files.add(parts[2].lstrip('a/'))
                files.add(parts[3].lstrip('b/'))
        elif line.startswith('---') or line.startswith('+++'):
            path = line[4:].strip()
            if path != '/dev/null':
                files.add(path.lstrip('a/').lstrip('b/'))
    return files


def count_patch_lines(patch: str) -> int:
    count = 0
    for line in patch.split('\n'):
        if line.startswith('+') and not line.startswith('+++'):
            count += 1
        elif line.startswith('-') and not line.startswith('---'):
            count += 1
    return count


def extract_code_entities(text) -> set:
    if not isinstance(text, str):
        text = str(text) if text else ""
    entities = set()
    entities.update(re.findall(r'class\s+(\w+)', text))
    entities.update(re.findall(r'def\s+(\w+)', text))
    entities.update(re.findall(r'import\s+(\w+)', text))
    entities.update(re.findall(r'from\s+(\w+)', text))
    return entities


def classify_phase(action_type: ActionType, turn_idx: int, total_turns: int,
                   thought: str, prev_phase: str) -> CognitivePhase:
    progress = turn_idx / max(total_turns, 1)

    if action_type == ActionType.SUBMIT:
        return CognitivePhase.SUBMIT

    if action_type == ActionType.TEST:
        return CognitivePhase.VERIFY

    if action_type == ActionType.EDIT:
        return CognitivePhase.IMPLEMENT

    thought_lower = thought.lower() if thought else ""
    hypothesis_indicators = [
        "the (bug|issue|problem) (is|seems|appears|might be)",
        "root cause",
        "this (happens|occurs) because",
        "the fix (should|would|could)",
        "i think",
        "my hypothesis",
        "it looks like",
        "the issue is (in|at|with)",
    ]
    for indicator in hypothesis_indicators:
        if re.search(indicator, thought_lower):
            return CognitivePhase.HYPOTHESIZE

    if action_type in (ActionType.SEARCH, ActionType.NAVIGATE):
        if progress < 0.3:
            return CognitivePhase.EXPLORE
        else:
            return CognitivePhase.LOCALIZE

    if action_type == ActionType.READ:
        if progress < 0.3:
            return CognitivePhase.EXPLORE
        else:
            return CognitivePhase.LOCALIZE

    return CognitivePhase(prev_phase) if prev_phase else CognitivePhase.EXPLORE


def detect_hypothesis_evolution(thought: str, prev_thought: str) -> HypothesisEvolution:
    if not thought:
        return HypothesisEvolution.NONE

    thought_lower = thought.lower()

    new_indicators = ["let me try", "i think the issue", "my theory is", "the root cause might", "hypothesis:"]
    for ind in new_indicators:
        if ind in thought_lower:
            return HypothesisEvolution.NEW

    abandon_indicators = ["this isn't the issue", "this approach won't work", "let me try a different",
                          "that's not the problem", "actually, the issue is elsewhere", "wrong approach"]
    for ind in abandon_indicators:
        if ind in thought_lower:
            return HypothesisEvolution.ABANDON

    confirm_indicators = ["confirmed", "as expected", "this confirms", "indeed", "yes, the issue is"]
    for ind in confirm_indicators:
        if ind in thought_lower:
            return HypothesisEvolution.CONFIRM

    refine_indicators = ["actually", "more specifically", "to be precise", "looking more closely",
                         "refining my understanding", "it's not just", "additionally"]
    for ind in refine_indicators:
        if ind in thought_lower:
            return HypothesisEvolution.REFINE

    return HypothesisEvolution.NONE


def detect_self_correction(action: str, observation: str, prev_actions: List[str]) -> bool:
    action_lower = action.lower()

    revert_patterns = [
        "undo", "revert", "restore", "rollback", "git checkout",
        "git stash", "git reset"
    ]
    for pattern in revert_patterns:
        if pattern in action_lower:
            return True

    current_files = extract_files_from_action(action)
    if classify_action(action) == ActionType.EDIT:
        for prev_action in prev_actions[-3:]:
            if classify_action(prev_action) == ActionType.EDIT:
                prev_files = extract_files_from_action(prev_action)
                if current_files & prev_files:
                    return True

    return False


def extract_features(turns: List[dict], patch: str) -> Tuple[List[TurnFeatures], TrajectoryFeatures]:
    patch_files = extract_files_from_patch(patch) if patch else set()
    N = len(turns)

    all_files_explored = set()
    all_entities_seen = set()
    prev_actions = []
    prev_phase = "explore"
    prev_thought = ""

    turn_features_list = []
    phase_labels_seen = set()
    total_errors = 0
    total_recoveries = 0
    total_edits = 0
    total_searches = 0
    total_tests = 0
    hypothesis_changes = 0
    self_corrections = 0
    confidence_alignments = []

    for j, turn in enumerate(turns):
        thought = turn.get('thought', '')
        action = turn.get('action', '')
        observation = turn.get('observation', '')

        act_type = classify_action(action)
        outcome = classify_outcome(observation)

        action_files = extract_files_from_action(action)
        obs_files = extract_files_from_action(observation)
        turn_files = action_files | obs_files

        new_entities = extract_code_entities(observation) - all_entities_seen
        info_gain = min(len(new_entities) / 10.0, 1.0)
        all_entities_seen.update(new_entities)

        all_files_explored.update(turn_files)
        search_breadth = len(all_files_explored) / max(j + 1, 1)

        fault_convergence = 1.0 if (turn_files & patch_files) else 0.0

        hyp_evo = detect_hypothesis_evolution(thought, prev_thought)
        if hyp_evo != HypothesisEvolution.NONE:
            hypothesis_changes += 1

        error_recovery = (j > 0 and outcome == ActionOutcome.SUCCESS and
                         turn_features_list and turn_features_list[-1].action_outcome == "error")

        edit_precision = 0.0
        if act_type == ActionType.EDIT:
            total_edits += 1
            lines_in_action = len(action.split('\n'))
            edit_precision = min(1.0 / max(lines_in_action / 20.0, 0.1), 1.0)

        if act_type == ActionType.SEARCH:
            total_searches += 1
        if act_type == ActionType.TEST:
            total_tests += 1
        if outcome == ActionOutcome.ERROR:
            total_errors += 1
        if error_recovery:
            total_recoveries += 1

        uncertainty = detect_uncertainty(thought)
        self_correct = detect_self_correction(action, observation, prev_actions)
        if self_correct:
            self_corrections += 1

        overconf = detect_overconfidence(thought)
        if outcome == ActionOutcome.SUCCESS:
            conf_alignment = 1.0 - overconf * 0.3
        else:
            conf_alignment = 1.0 - overconf
        confidence_alignments.append(conf_alignment)

        phase = classify_phase(act_type, j, N, thought, prev_phase)
        phase_transition = phase.value != prev_phase
        phase_labels_seen.add(phase.value)

        tf = TurnFeatures(
            turn_idx=j,
            info_gain=info_gain,
            search_breadth=min(search_breadth / 5.0, 1.0),
            fault_convergence=fault_convergence,
            hypothesis_evolution=hyp_evo.value,
            action_type=act_type.value,
            action_outcome=outcome.value,
            error_recovery=error_recovery,
            edit_precision=edit_precision,
            uncertainty_ack=uncertainty,
            self_correction=self_correct,
            confidence_alignment=conf_alignment,
            phase_label=phase.value,
            phase_transition=phase_transition,
        )
        turn_features_list.append(tf)

        prev_actions.append(action)
        prev_phase = phase.value
        prev_thought = thought

    explore_turns = sum(1 for tf in turn_features_list if tf.phase_label in ('explore', 'localize'))
    exploit_turns = sum(1 for tf in turn_features_list if tf.phase_label in ('implement', 'verify'))

    traj_features = TrajectoryFeatures(
        total_turns=N,
        phase_completeness=len(phase_labels_seen) / 6.0,
        explore_exploit_ratio=explore_turns / max(exploit_turns, 1),
        error_rate=total_errors / max(N, 1),
        recovery_rate=total_recoveries / max(total_errors, 1),
        final_phase_is_verify=(turn_features_list[-1].phase_label == "verify" if turn_features_list else False),
        patch_locality=len(patch_files) / max(len(all_files_explored), 1),
        metacognitive_score=sum(confidence_alignments) / max(len(confidence_alignments), 1),
        unique_files_explored=len(all_files_explored),
        files_in_patch=len(patch_files),
        total_edits=total_edits,
        total_errors=total_errors,
        total_searches=total_searches,
        total_tests=total_tests,
        hypothesis_changes=hypothesis_changes,
        self_corrections=self_corrections,
        has_verification_phase="verify" in phase_labels_seen,
        patch_lines_changed=count_patch_lines(patch) if patch else 0,
        phase_sequence="→".join(tf.phase_label for tf in turn_features_list),
    )

    return turn_features_list, traj_features


# ---------------------------------------------------------------------------
# Cognitive Narrative Summary
# ---------------------------------------------------------------------------

CNS_SYSTEM = "You are a precise software engineering analyst. Output structured analyses only."


def _lim(name, default):
    try: return int(os.environ.get(name, default))
    except Exception: return default

_T_THOUGHT = _lim("SRC_TURN_THOUGHT", 300)
_T_ACTION  = _lim("SRC_TURN_ACTION", 200)
_T_OBS     = _lim("SRC_TURN_OBS", 200)
_TRAJ_BUDGET = _lim("SRC_TRAJ_BUDGET", 15000)
_HEADTAIL  = _lim("SRC_HEADTAIL", 5)
_PATCH_CHARS = _lim("SRC_PATCH_CHARS", 3000)
_PROBLEM_CHARS = _lim("SRC_PROBLEM_CHARS", 3000)

def build_cns_prompt(problem_statement: str, turns: list,
                     traj_features: TrajectoryFeatures, patch: str) -> str:
    key_turns = []
    for j, turn in enumerate(turns):
        thought = (turn.get('thought', '') or '')[:_T_THOUGHT]
        action = (turn.get('action', '') or '')[:_T_ACTION]
        obs = (turn.get('observation', '') or '')[:_T_OBS]
        key_turns.append(
            f"Turn {j+1}:\n  Thought: {thought}\n  Action: {action}\n  Result: {obs}"
        )

    traj_text = "\n".join(key_turns)
    if len(traj_text) > _TRAJ_BUDGET:
        n_ht = _HEADTAIL
        while n_ht * 2 < len(key_turns):
            cand = sum(len(x) + 1 for x in key_turns[:n_ht + 1]) + sum(len(x) + 1 for x in key_turns[-(n_ht + 1):])
            if cand > _TRAJ_BUDGET:
                break
            n_ht += 1
        first = "\n".join(key_turns[:n_ht])
        last = "\n".join(key_turns[-n_ht:])
        traj_text = first + "\n\n[... middle turns omitted ...]\n\n" + last

    features_text = f"""STRUCTURAL FEATURES (objective measurements):
- Total turns: {traj_features.total_turns}
- Phase completeness: {traj_features.phase_completeness:.2f} (fraction of cognitive phases visited: explore, localize, hypothesize, implement, verify, submit)
- Explore/exploit ratio: {traj_features.explore_exploit_ratio:.2f}
- Error rate: {traj_features.error_rate:.2f} ({traj_features.total_errors} errors out of {traj_features.total_turns} turns)
- Error recovery rate: {traj_features.recovery_rate:.2f}
- Has verification phase: {traj_features.has_verification_phase}
- Files explored: {traj_features.unique_files_explored}, Files in patch: {traj_features.files_in_patch}
- Patch locality: {traj_features.patch_locality:.2f}
- Total edits: {traj_features.total_edits}, Total tests: {traj_features.total_tests}
- Hypothesis changes: {traj_features.hypothesis_changes}
- Self-corrections: {traj_features.self_corrections}
- Patch lines changed: {traj_features.patch_lines_changed}
- Metacognitive calibration score: {traj_features.metacognitive_score:.2f}"""

    return f"""You are an expert software engineering analyst. Given an SWE-agent trajectory (a sequence of the agent's thoughts, actions, and observations while attempting to fix a GitHub issue), produce a structured Cognitive Narrative Summary (CNS).

IMPORTANT: Focus on the  OBSERVABLE FACTS and EPISTEMIC QUALITY of the agent's reasoning process, NOT on whether the agent claimed success. Agents frequently claim success when their fix is wrong. If the agent CLAIMS something in its thought but the observation does not confirm it, flag as DISCREPANCY.

## Problem Statement
{problem_statement[:_PROBLEM_CHARS]}

## Agent Trajectory
{traj_text}

## Final Patch (git diff)
{patch[:_PATCH_CHARS] if patch else "(empty patch)"}

## {features_text}

## Instructions
Produce a CNS with EXACTLY these 5 sections (be concise, ~50-100 words per section):

### 1. FAULT HYPOTHESIS CHAIN
List each fault hypothesis the agent formed, with status:
- H1: [hypothesis] → [evidence for/against] → [Confirmed/Refuted/Abandoned]
- H2: ...

### 2. CAUSAL MODEL
What is the agent's implicit causal model?
[Root Cause] → [Mechanism] → [Symptom]
Cite the key observation that supports this model.

### 3. INTERVENTION ANALYSIS
- Files changed: [list]
- What each change does: [brief]
- Is the intervention targeted and minimal? [Yes/Partially/No]

### 4. VERIFICATION STATUS
- Did the agent run tests? [Yes/No]
- Did the agent check edge cases? [Yes/No]

### 5. COGNITIVE RED FLAGS
List any red flags from the trajectory:
- Overconfidence without evidence?
- Unrecovered errors?
- Phase skipping (implement without localize)?
- Excessive exploration without convergence?
- Agent claimed success without verification?"""


def compress_to_cns(judge, problem_statement: str,
                    turns: list, traj_features: TrajectoryFeatures,
                    patch: str) -> str:
    prompt = build_cns_prompt(problem_statement, turns, traj_features, patch)
    return judge.call(CNS_SYSTEM, prompt, temperature=0.0)
