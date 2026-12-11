<h3 align="center">See, Read, Compare: Candidate-Aware Verification for Agent Test-Time Scaling</h3>

<p align="center">
  An agent samples K solutions. Which one is correct? SRC picks one without running any code.
</p>

<p align="center">
  <a href="https://openreview.net/pdf?id=SBCpjDSgYq"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13" alt="Paper"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License"></a>
</p>

---

<p align="center">
  <img src="assets/teaser.png" width="900" alt="Three cases where SRC picks the correct candidate and other execution-free verifiers do not">
</p>

**SRC** is a training-free and execution-free verifier for agent test-time scaling. Given K rollouts
of an agent on the same task, it treats the K candidates as shared context: their disagreements
define the rubric, their trajectories supply evidence, and direct pairwise comparison picks the
winner.

## 🤔 What Is SRC

Execution-free verifiers need no sandbox or tests and choose from the submissions alone. Existing
ones judge each submission in isolation, which causes three failures:

| | Existing verifiers | SRC |
|---|---|---|
| **Rubric** | A fixed rubric is written before the candidates are seen, so it misses where they really differ. | **See** induces the rubric from where the K candidates disagree. |
| **Evidence** | Only the final patch is judged, which hides whether the agent found the root cause or tested its fix. | **Read** summarizes each trajectory into what the agent actually did and verified. |
| **Decision** | Pointwise scores tie on hard tasks, where many candidates get 5/5. | **Compare** runs a pairwise tournament that always elects one winner, in O(K) calls. |

<p align="center">
  <img src="assets/method.png" width="600" alt="The SRC pipeline: See, Read, Compare">
</p>

1. **See.** Farthest-point sampling picks 3 diverse patches. The LLM contrasts them (root cause,
   patch landscape, divergence points, failure modes) and writes 4 pairwise questions: root cause,
   fix correctness, change scope and edge cases. Each question has 2 to 4 concrete indicators.
2. **Read.** Regex features are taken from every turn at no LLM cost: phases, errors, recoveries,
   edits and tests. The LLM then writes a Cognitive Narrative Summary (CNS) of the trajectory:
   fault hypotheses, causal model, intervention, verification status and red flags. Every
   statement must rest on observed facts, not on the agent's own claims of success.
3. **Compare.** A knockout bracket with K−1 calls finds a champion. A short Swiss round then
   re-checks the champion against the candidates it beat, so one early judge error cannot remove a
   strong candidate. At K = 16 this takes 21 judge calls, against 120 for round-robin.

## 🏆 Results

Best@K (%) on SWE-bench Verified with Gemini 2.5 Flash running all three stages. S-Acc is the
selection accuracy at K = 16 on instances whose candidates include both resolved and unresolved
patches.

| Method | Qwen3-Coder K=4 | K=8 | K=16 | S-Acc | Kimi K2.5 K=4 | K=8 | K=16 | S-Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random / Pass@1 | 44.5 | 45.2 | 45.3 | 54.0 | 63.6 | 63.2 | 63.6 | 60.2 |
| Self-Consistency | 47.4 | 48.0 | 50.6 | 63.9 | 64.8 | 65.6 | 66.0 | 65.7 |
| Patch Classifier | 50.2 | 49.8 | 51.0 | 64.7 | 68.8 | 68.8 | 68.8 | 72.2 |
| R2E-Gym Verifier | 48.6 | 49.6 | 51.4 | 65.8 | 69.2 | 71.2 | 69.2 | 73.1 |
| Agentic Rubrics | 49.8 | 52.2 | 54.0 | 69.2 | 68.0 | 69.2 | 71.0 | 77.3 |
| **SRC (ours)** | **53.0** | **55.5** | **57.8** | **77.4** | **70.4** | **71.6** | **73.2** | **82.4** |
| *Oracle@K* | *59.8* | *64.4* | *69.8* | | *77.2* | *79.2* | *80.8* | |

SRC also transfers to terminal tasks (Terminal-Bench 2), feature implementation (DeepSWE) and
open-weight judges (Qwen3.6-27B). See the paper for these results.

## 🚀 Quick Start

**1. Install**

```bash
git clone https://github.com/XinyuYee/see-read-compare.git
cd see-read-compare
pip install -r requirements.txt
```

**2. Set the key of the judge model**

```bash
export GEMINI_API_KEY=...          # default judge: gemini-2.5-flash
```

Any model behind an OpenAI-compatible endpoint also works:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=...         # optional
```

**3. Prepare the rollouts**

Run an agent K times on SWE-bench Verified with [SWE-agent](https://github.com/SWE-agent/SWE-agent),
evaluate every run with the [SWE-bench harness](https://github.com/SWE-bench/SWE-bench), and put
the results in one folder:

```
<data-root>/
  resolved_map.json                        {"k00": {"resolved_ids": [...]}, "k01": {...}, ...}
  k00/<instance_id>/<instance_id>.traj     SWE-agent trajectory of run 0
  k00/<instance_id>/<instance_id>.pred     its final patch
  k01/...
  ...
  k15/...
```

**4. Run SRC**

```bash
python scripts/run_swebench.py \
  --data-root /path/to/rollouts \
  --K 16 \
  --judge-model gemini-2.5-flash \
  --out results/k16.json \
  --cache-dir results/cache
```

The script prints Best@K and S-Acc@K. Rubrics and CNS are cached in `--cache-dir`, so an
interrupted run resumes where it stopped.

## 📊 Running Smaller K

The paper reports K = 4 and 8 by comparing the first K rollouts while the rubric is still induced
from all 16. Reuse the cache of the K = 16 run:

```bash
python scripts/run_swebench.py --data-root /path/to/rollouts \
  --K 4 --see-pool 16 --out results/k4.json --cache-dir results/cache
python scripts/run_swebench.py --data-root /path/to/rollouts \
  --K 8 --see-pool 16 --out results/k8.json --cache-dir results/cache
```

Pass several folders to `--data-root` to run them as one pool.

## 🧩 Using SRC in Your Own Pipeline

```python
from src_verifier import LLMJudge, src_verify

judge = LLMJudge(model="gemini-2.5-flash")

instance = {"instance_id": "django__django-11451", "problem_statement": "..."}
candidates = [
    {
        "turns": [{"thought": "...", "action": "...", "observation": "..."}],
        "patch": "diff --git a/... b/...",
    },
    # one dict per candidate
]

best_idx, details = src_verify(instance, candidates, judge)
```

## 📁 Repository Layout

```
src_verifier/
  see.py        diverse patch sampling, rubric induction and sanitization
  read.py       trajectory features and the Cognitive Narrative Summary
  compare.py    pairwise judge prompt and the hybrid Swiss tournament
  verifier.py   src_verify(), which chains the three stages
  llm.py        client for any OpenAI-compatible chat API
scripts/
  run_swebench.py   runs SRC on SWE-bench Verified rollouts
```

## 📝 Citation

```bibtex
@inproceedings{ye2026src,
  title     = {See, Read, Compare: Candidate-Aware Verification for Agent Test-Time Scaling},
  author    = {Xinyu Ye and Yongliang Wu and Xingyu Zhu and Peng Xia and Huaijin Wu and Yehui Tang and Rui Ye and Hao Xiong and Junchi Yan and Huaxiu Yao},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/pdf?id=SBCpjDSgYq}
}
```

## 📄 License

This code is released under the MIT license. See [LICENSE](LICENSE).
