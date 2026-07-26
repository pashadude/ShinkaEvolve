# KAN Circle-Packing MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible ShinkaEvolve fork that keeps Sakana's published \(n=26\) solver behavior fixed, adds one isolated KAN center-mutation hook, selects candidates with a genuine Pareto archive, and uses subscription-backed `gpt-5.6-terra` for code mutations.

**Architecture:** Commit Sakana's paper-source solver as an immutable provenance artifact, then maintain a behavior-equivalent executable copy with one injected `MutationPolicy` hook. Candidate code is restricted to `initial.py`'s evolve block; geometry, verification, budgets, solver logic, metric aggregation, and Pareto selection remain outside it. A pure-NumPy edge-basis KAN avoids adding a heavyweight training framework.

**Tech Stack:** Python 3.10+, NumPy, SciPy/SLSQP, ShinkaEvolve, pytest, dataclasses, SQLite, local Headless/Codex CLI, `gpt-5.6-terra`.

## Global Constraints

- The exact published baseline source is `code/circle_packing.py` from arXiv `2509.19349`, SHA-256 `b8be3e67812e43b59075d32741cf8741f6a26b4ce72b1fca79ee0b6ef506982b`.
- Only center displacements \((\Delta x_i,\Delta y_i)\) may be proposed; radius optimization remains in the frozen solver.
- The zero policy must reproduce the published solver's centers, radii, score, and random trajectory under the same seed and solver budget.
- Exact verification uses `atol=0.0`; relaxed verification may be reported separately but never determines correctness.
- Candidate code cannot change the solver, verifier, task seeds, budgets, trust-region clamp, archive, or hidden transfer tasks.
- Feasibility is a hard gate. Pareto objectives use directions only, never weighted scalar convolution.
- Mutation model is `headless/codex@gpt-5.6-terra?effort=high`; embeddings, novelty-model calls, prompt evolution, and meta-model calls are disabled for the first subscription-backed run.
- Preserve existing tests and defensive constructs. A defensive removal requires a cited characterization test or `file:line` proof of unreachability.
- Retained tests are immutable during cleanup; never weaken an assertion to keep a change green.
- Gate 1 behavior tests pass before any cleanup/reduction metric is considered.
- `/shared/bin/canon_meter.py` is absent in the current environment. Gate 2 remains advisory; if the tool becomes available, run it over the touched component without treating counts as a quota.
- Generated results, SQLite databases, prompt files, NumPy artifacts, and model state stay under ignored `results/` directories.

---

### Task 1: Establish the Fork and Preserve the Approved Design

**Files:**
- Preserve: `docs/superpowers/specs/2026-07-26-kan-circle-packing-design.md`
- Preserve: `docs/superpowers/plans/2026-07-26-kan-circle-packing-mvp.md`
- Preserve: `docs/superpowers/plans/2026-07-26-kan-circle-packing-transfer.md`

**Interfaces:**
- Consumes: GitHub account `pashadude`, authenticated `gh`, SSH configuration containing `~/.ssh/woke`.
- Produces: fork `pashadude/ShinkaEvolve`, remotes `origin` and `upstream`, branch `codex/kan-circle-packing`.

- [ ] **Step 1: Preserve the current documentation history**

```bash
git branch research-design main
git log --oneline research-design
```

Expected: the history includes `9ae905a docs: define KAN circle-packing research design` and the plan commit.

- [ ] **Step 2: Create or confirm the GitHub fork**

```bash
gh repo view pashadude/ShinkaEvolve
```

If that command reports that the repository does not exist, run:

```bash
gh repo fork SakanaAI/ShinkaEvolve --clone=false
```

- [ ] **Step 3: Configure remotes without reading or copying private-key contents**

```bash
git remote add origin git@github.com:pashadude/ShinkaEvolve.git
git remote add upstream git@github.com:SakanaAI/ShinkaEvolve.git
git fetch upstream main
git remote -v
```

Expected: `origin` names the user fork and `upstream` names SakanaAI.

- [ ] **Step 4: Base the feature branch on upstream and replay the approved documents**

```bash
git switch -c codex/kan-circle-packing upstream/main
git cherry-pick 9ae905a
git cherry-pick research-design
```

Expected: upstream history plus both plan documents and the research specification.

- [ ] **Step 5: Verify the branch and push it**

```bash
git status --short --branch
git merge-base --is-ancestor upstream/main HEAD
git push -u origin codex/kan-circle-packing
```

Expected: clean branch, ancestor check exit code 0, successful push.

---

### Task 2: Record the Behavior Canon and Published Baseline

**Files:**
- Create: `docs/kan_circle_packing/upstream-behavior.md`
- Create: `examples/circle_packing_kan/published_baseline.py`
- Create: `examples/circle_packing_kan/baseline_provenance.json`
- Modify: `pyproject.toml`
- Test: `tests/test_circle_packing_kan_provenance.py`

**Interfaces:**
- Consumes: arXiv source archive `https://arxiv.org/e-print/2509.19349`.
- Produces: immutable baseline artifact and `circle-packing-kan` optional dependency extra.

- [ ] **Step 1: Run the upstream behavior gate before modifications**

```bash
uv sync --group dev
uv run pytest tests/test_headless_provider.py tests/test_database_no_api_keys.py tests/test_edit_circle.py -q
```

Expected: all existing target-adjacent tests pass.

- [ ] **Step 2: Write the failing provenance test**

```python
# tests/test_circle_packing_kan_provenance.py
import hashlib
import json
from pathlib import Path

TASK_DIR = Path(__file__).parents[1] / "examples" / "circle_packing_kan"
EXPECTED_SHA256 = "b8be3e67812e43b59075d32741cf8741f6a26b4ce72b1fca79ee0b6ef506982b"


def test_published_baseline_matches_paper_source_hash():
    source = TASK_DIR / "published_baseline.py"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    provenance = json.loads((TASK_DIR / "baseline_provenance.json").read_text())
    assert digest == EXPECTED_SHA256
    assert provenance["sha256"] == EXPECTED_SHA256
    assert provenance["archive_member"] == "code/circle_packing.py"
```

- [ ] **Step 3: Run the test and observe the missing artifact**

```bash
uv run pytest tests/test_circle_packing_kan_provenance.py -q
```

Expected: FAIL because `published_baseline.py` does not exist.

- [ ] **Step 4: Import the exact paper-source artifact**

```bash
mkdir -p /private/tmp/shinka-paper-source
curl -fsSL https://arxiv.org/e-print/2509.19349 -o /private/tmp/shinka-paper-source/2509.19349.tar
tar -xzf /private/tmp/shinka-paper-source/2509.19349.tar -C /private/tmp/shinka-paper-source code/circle_packing.py
mkdir -p examples/circle_packing_kan
```

Read the extracted file, then use `apply_patch` to add its exact contents as `examples/circle_packing_kan/published_baseline.py`; do not reformat or normalize it. Run:

```bash
shasum -a 256 examples/circle_packing_kan/published_baseline.py
```

Expected digest: `b8be3e67812e43b59075d32741cf8741f6a26b4ce72b1fca79ee0b6ef506982b`. A mismatch hard-fails provenance.

- [ ] **Step 5: Add exact provenance metadata**

```json
{
  "arxiv_id": "2509.19349",
  "source_url": "https://arxiv.org/e-print/2509.19349",
  "archive_member": "code/circle_packing.py",
  "retrieved_date": "2026-07-26",
  "sha256": "b8be3e67812e43b59075d32741cf8741f6a26b4ce72b1fca79ee0b6ef506982b",
  "reported_relaxed_score": 2.635983099011548,
  "reported_exact_replication_score": 2.63597770931127
}
```

- [ ] **Step 6: Write the current-behavior canon**

Document these observed behaviors in `docs/kan_circle_packing/upstream-behavior.md`: seed 7; 26 circles; golden-angle initialization; SLSQP limits 600/150/1000; 250 annealing iterations; 70% local moves and 30% ring rotations; temperature `0.05`; cooling `0.995`; perturbation step `0.04`; reheating after one quarter of the annealing budget; exact evaluator guards for shape, finiteness, nonnegative radii, reported sum, containment, and overlaps; current Shinka archive semantics; current scalar parent sampling; and current Headless command construction.

- [ ] **Step 7: Declare SciPy as a direct optional dependency**

Add to `pyproject.toml`:

```toml
[project.optional-dependencies]
wandb = ["wandb"]
circle-packing-kan = ["scipy>=1.11"]
```

- [ ] **Step 8: Run the behavior and provenance gates**

```bash
uv sync --extra circle-packing-kan --group dev
uv run pytest tests/test_circle_packing_kan_provenance.py tests/test_headless_provider.py tests/test_edit_circle.py -q
```

Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add pyproject.toml uv.lock docs/kan_circle_packing examples/circle_packing_kan tests/test_circle_packing_kan_provenance.py
git commit -m "test: pin published circle-packing baseline"
```

---

### Task 3: Centralize Exact Geometry Verification and Witnesses

**Files:**
- Create: `examples/circle_packing_kan/geometry.py`
- Test: `tests/test_circle_packing_kan_geometry.py`

**Interfaces:**
- Consumes: `centers: np.ndarray`, `radii: np.ndarray`, `reported_sum: float`, `atol: float`.
- Produces: `VerificationReport`, `PairWitness`, `BoundaryWitness`, `verify_packing(...)`.

- [ ] **Step 1: Write failing tests for every defensive branch**

```python
import numpy as np
import pytest

from examples.circle_packing_kan.geometry import (
    BoundaryWitness,
    PairWitness,
    verify_packing,
)


def test_valid_two_circle_packing_has_positive_margin():
    centers = np.array([[0.25, 0.5], [0.75, 0.5]])
    radii = np.array([0.2, 0.2])
    report = verify_packing(centers, radii, 0.4, expected_n=2)
    assert report.valid
    assert report.witnesses == ()
    assert report.min_margin == pytest.approx(0.05)


def test_overlap_returns_pair_witness():
    centers = np.array([[0.3, 0.5], [0.6, 0.5]])
    report = verify_packing(centers, np.array([0.2, 0.2]), 0.4, expected_n=2)
    assert not report.valid
    assert report.witnesses == (PairWitness(0, 1, pytest.approx(0.1)),)


def test_boundary_violation_returns_boundary_witness():
    report = verify_packing(
        np.array([[0.1, 0.5]]), np.array([0.2]), 0.2, expected_n=1
    )
    assert not report.valid
    assert BoundaryWitness(0, "left", pytest.approx(0.1)) in report.witnesses
```

Add separate tests for wrong center shape, wrong radius shape, non-finite values, negative radii, and reported-sum mismatch. Assert the exact error code for each guard.

- [ ] **Step 2: Run the tests and observe the missing module**

```bash
uv run pytest tests/test_circle_packing_kan_geometry.py -q
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement immutable witness types and report**

```python
@dataclass(frozen=True)
class PairWitness:
    i: int
    j: int
    violation: float


@dataclass(frozen=True)
class BoundaryWitness:
    i: int
    side: Literal["left", "right", "bottom", "top"]
    violation: float


@dataclass(frozen=True)
class VerificationReport:
    valid: bool
    error_code: str | None
    error_message: str | None
    witnesses: tuple[PairWitness | BoundaryWitness, ...]
    min_margin: float
```

Implement `verify_packing` with the guard order from the upstream evaluator. Enumerate all positive violations, sort by descending violation and stable indices, and compute `min_margin` over containment and pairwise gaps. Do not remove or combine guards merely to reduce line count.

- [ ] **Step 4: Run the tests**

```bash
uv run pytest tests/test_circle_packing_kan_geometry.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add examples/circle_packing_kan/geometry.py tests/test_circle_packing_kan_geometry.py
git commit -m "feat: add exact packing witnesses"
```

---

### Task 4: Inject One Policy Hook Without Changing Baseline Behavior

**Files:**
- Create: `examples/circle_packing_kan/policy_api.py`
- Create: `examples/circle_packing_kan/solver.py`
- Test: `tests/test_circle_packing_kan_solver.py`

**Interfaces:**
- Produces: `SearchState`, `PolicyTransition`, `MutationPolicy`, `NoOpPolicy`, `SolverBudget`, `PAPER_BUDGET`, `SMOKE_BUDGET`, `TINY_BUDGET`, `InvalidPolicyOutput`, `solve_packing(...)`.
- Consumes: `MutationPolicy.propose(...) -> np.ndarray` and `MutationPolicy.observe(...) -> None`.

- [ ] **Step 1: Define the failing parity and output-validation tests**

```python
def test_zero_policy_matches_reference_under_smoke_budget():
    expected = solve_packing(seed=7, budget=SMOKE_BUDGET, policy=None)
    actual = solve_packing(seed=7, budget=SMOKE_BUDGET, policy=NoOpPolicy())
    np.testing.assert_allclose(actual.centers, expected.centers, atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual.radii, expected.radii, atol=1e-12, rtol=0)
    assert actual.best_score == pytest.approx(expected.best_score, abs=1e-12)


def test_nonfinite_or_wrong_shape_policy_output_fails_closed():
    class BadShapePolicy(NoOpPolicy):
        def propose(self, centers, radii, state):
            return np.zeros((len(centers), 3))

    with pytest.raises(InvalidPolicyOutput):
        solve_packing(seed=7, budget=TINY_BUDGET, policy=BadShapePolicy())
```

Add a test that `NoOpPolicy` does not alter NumPy's process-global RNG state. Add an integration-marked paper-budget parity test that executes immutable `published_baseline.py` once with `runpy.run_path`, reads its top-level `centers`, `radii`, and `sum_radii`, and compares those values with `solve_packing(seed=7, budget=PAPER_BUDGET, policy=NoOpPolicy())`.

- [ ] **Step 2: Run the tests and observe missing interfaces**

```bash
uv run pytest tests/test_circle_packing_kan_solver.py -q
```

Expected: FAIL with missing imports.

- [ ] **Step 3: Implement focused policy types**

```python
@dataclass(frozen=True)
class SearchState:
    iteration: int
    iteration_fraction: float
    temperature: float
    perturb_step: float
    last_move_improved: bool


class MutationPolicy(Protocol):
    def propose(
        self, centers: np.ndarray, radii: np.ndarray, state: SearchState
    ) -> np.ndarray: ...

    def observe(self, transition: PolicyTransition) -> None: ...
```

`NoOpPolicy.propose` returns `np.zeros_like(centers)` and `observe` returns `None`.

- [ ] **Step 4: Refactor the paper solver with a single additive hook**

Copy the published algorithm into `solver.py`, replace process-global random calls with a private `np.random.RandomState(seed)`, and preserve the exact call order. During local moves only:

```python
random_delta = rng.normal(0, perturb_step, size=(num_to_move, 2))
policy_delta = validate_policy_delta(
    policy.propose(candidate_centers.copy(), current_x[:n].copy(), search_state),
    n=n,
)
candidate_centers[indices] += random_delta + policy_delta[indices]
```

Clamp policy output with a fixed `policy_step_limit` after shape/finiteness validation. After SLSQP refinement, build `PolicyTransition` from score change, acceptance, and `verify_packing` witnesses, then call `policy.observe`. The no-op path must not consume random numbers.

- [ ] **Step 5: Run unit and parity tests**

```bash
uv run pytest tests/test_circle_packing_kan_solver.py tests/test_circle_packing_kan_geometry.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add examples/circle_packing_kan/policy_api.py examples/circle_packing_kan/solver.py tests/test_circle_packing_kan_solver.py
git commit -m "feat: isolate circle mutation hook"
```

---

### Task 5: Implement the Evolvable Pure-NumPy KAN and Matched Controls

**Files:**
- Create: `examples/circle_packing_kan/features.py`
- Create: `examples/circle_packing_kan/kan_basis.py`
- Create: `examples/circle_packing_kan/controls.py`
- Create: `examples/circle_packing_kan/initial.py`
- Test: `tests/test_circle_packing_kan_policy.py`

**Interfaces:**
- Produces: `local_features(...)`, `EdgeBasisKAN`, `KANMutationPolicy`, `RandomPolicy`, `HandcraftedForcePolicy`, `MatchedMLPPolicy`, `build_policy(seed)`.
- Consumes: policy dataclasses from `policy_api.py`.

- [ ] **Step 1: Write failing invariance, boundedness, and learning tests**

```python
def test_kan_policy_is_permutation_equivariant():
    policy_a = build_policy(seed=11)
    delta = policy_a.propose(CENTERS, RADII, SEARCH_STATE)
    permutation = np.array([2, 0, 1])
    policy_b = build_policy(seed=11)
    permuted = policy_b.propose(
        CENTERS[permutation], RADII[permutation], SEARCH_STATE
    )
    np.testing.assert_allclose(permuted, delta[permutation], atol=1e-12)


def test_observe_updates_coefficients_from_reward_and_witnesses():
    policy = build_policy(seed=11)
    policy.propose(CENTERS, RADII, SEARCH_STATE)
    before = policy.coefficients.copy()
    policy.observe(POSITIVE_WITNESSED_TRANSITION)
    assert not np.array_equal(policy.coefficients, before)


def test_policy_uses_private_rng_and_returns_finite_bounded_deltas():
    state_before = np.random.get_state()
    delta = build_policy(seed=11).propose(CENTERS, RADII, SEARCH_STATE)
    state_after = np.random.get_state()
    assert all(np.array_equal(a, b) for a, b in zip(state_before, state_after))
    assert np.isfinite(delta).all()
    assert np.max(np.abs(delta)) <= POLICY_STEP_LIMIT
```

- [ ] **Step 2: Run tests and observe missing modules**

```bash
uv run pytest tests/test_circle_packing_kan_policy.py -q
```

Expected: FAIL with missing imports.

- [ ] **Step 3: Implement permutation-compatible local features**

Build features from radius, four boundary gaps, sorted \(k\)-nearest-neighbour radii/distances/directions/surface gaps, near-contact flags, local density, temperature, iteration fraction, and previous improvement. Stable distance/index sorting makes ties deterministic.

- [ ] **Step 4: Implement a one-layer edge-basis KAN**

```python
class EdgeBasisKAN:
    def __init__(self, input_dim: int, basis_size: int, output_dim: int, seed: int):
        self.coefficients = np.zeros((output_dim, input_dim, basis_size))
        self.rng = np.random.default_rng(seed)

    def forward(self, features: np.ndarray) -> np.ndarray:
        basis = chebyshev_basis(np.clip(features, -1.0, 1.0), self.basis_size)
        return np.einsum("nib,oib->no", basis, self.coefficients)
```

`KANMutationPolicy` samples Gaussian exploration around the KAN mean and applies a clipped REINFORCE update using cached basis values and per-circle witness weights. Keep reward normalization, gradient clipping, and non-finite guards explicit.

- [ ] **Step 5: Implement controls through the same interface**

`RandomPolicy` uses a private RNG. `HandcraftedForcePolicy` sums normalized pairwise repulsion and boundary pressure. `MatchedMLPPolicy` uses one hidden layer and a parameter-count helper that matches the KAN within one output bias vector. All controls share the same output clamp and online update budget.

- [ ] **Step 6: Restrict Shinka evolution to the policy block**

```python
# EVOLVE-BLOCK-START
class EvolvedKANPolicy(KANMutationPolicy):
    """The only policy implementation Shinka may rewrite."""

    def transform_features(self, features: np.ndarray) -> np.ndarray:
        return features

    def transition_reward(self, transition: PolicyTransition) -> float:
        return transition.score_delta


def build_policy(seed: int) -> MutationPolicy:
    return EvolvedKANPolicy(
        seed=seed,
        k_neighbors=6,
        basis_family="chebyshev",
        basis_size=5,
        learning_rate=1e-3,
        exploration_std=0.01,
    )
# EVOLVE-BLOCK-END


def run_packing(seed: int = 7, profile: str = "paper"):
    result = solve_packing(seed=seed, budget=budget_for(profile), policy=build_policy(seed))
    return result.centers, result.radii, result.best_score, result.trace
```

`KANMutationPolicy.propose` calls `self.transform_features(...)`, and `observe` calls `self.transition_reward(...)`; both base implementations remain independently tested. This lets Terra evolve the KAN representation, feature transform, reward/loss, and hyperparameters while validation, clamping, the solver, and `run_packing` remain immutable outside the block.

- [ ] **Step 7: Run tests**

```bash
uv run pytest tests/test_circle_packing_kan_policy.py tests/test_circle_packing_kan_solver.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add examples/circle_packing_kan/features.py examples/circle_packing_kan/kan_basis.py examples/circle_packing_kan/controls.py examples/circle_packing_kan/initial.py tests/test_circle_packing_kan_policy.py
git commit -m "feat: add evolvable KAN mutation policy"
```

---

### Task 6: Build the Exact Evaluator and Candidate Guard

**Files:**
- Create: `examples/circle_packing_kan/source_guard.py`
- Create: `examples/circle_packing_kan/evaluate.py`
- Create: `examples/circle_packing_kan/run_profiles.py`
- Test: `tests/test_circle_packing_kan_evaluator.py`

**Interfaces:**
- Produces: `validate_policy_source(path)`, `aggregate_metrics(results, results_dir)`, `profile_seeds(name)`.
- Emits public metrics: `sum_radii`, `best_so_far_auc`, `runtime_seconds`, `policy_description_length`, `constraint_margin`, `valid_rate`.

- [ ] **Step 1: Write failing tests for source isolation and aggregation**

```python
def test_source_guard_rejects_filesystem_and_process_access(tmp_path):
    candidate = tmp_path / "candidate.py"
    candidate.write_text("import os\n# EVOLVE-BLOCK-START\nos.listdir('.')\n# EVOLVE-BLOCK-END\n")
    with pytest.raises(DisallowedCandidateSource, match="os"):
        validate_policy_source(candidate)


def test_source_guard_rejects_changes_outside_evolve_block(tmp_path):
    candidate = copy_initial_template(tmp_path)
    candidate.write_text(candidate.read_text().replace("profile=\"paper\"", "profile=\"smoke\""))
    with pytest.raises(DisallowedCandidateSource, match="outside EVOLVE-BLOCK"):
        validate_policy_source(candidate)


def test_aggregate_metrics_uses_median_and_auc_without_scalarizing_costs(tmp_path):
    metrics = aggregate_metrics([RUN_A, RUN_B], str(tmp_path))
    assert metrics["combined_score"] == pytest.approx(MEDIAN_SUM)
    assert metrics["public"]["best_so_far_auc"] == pytest.approx(EXPECTED_AUC)
    assert metrics["public"]["runtime_seconds"] == pytest.approx(TOTAL_RUNTIME)
    assert "weighted_score" not in metrics
```

- [ ] **Step 2: Run tests and observe missing modules**

```bash
uv run pytest tests/test_circle_packing_kan_evaluator.py -q
```

Expected: FAIL with missing imports.

- [ ] **Step 3: Implement the fail-closed source guard**

First split the canonical template and candidate on exactly one start/end marker pair, byte-compare the prefix and suffix, and reject any outside-block change. Then parse the candidate block with `ast`: allow `numpy` and imports from `examples.circle_packing_kan` public policy modules; reject filesystem, network, subprocess, dynamic import, reflection, environment access, verifier imports, and reads outside the candidate interface. Return line-numbered errors for every rejection.

- [ ] **Step 4: Implement deterministic profiles and exact evaluation**

```python
PROFILE_SEEDS = {
    "smoke": (7,),
    "development": (7, 17, 29, 43, 71),
}
```

The evaluator passes profile seeds into `run_shinka_eval`, calls `verify_packing(..., atol=0.0)`, stores witness summaries in `text_feedback`, writes detailed traces under `results_dir`, and keeps `combined_score` only as the compatibility primary score. Confirmatory seeds and transfer tasks do not exist in the MVP task directory; they are generated only after policy selection and freezing.

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_circle_packing_kan_evaluator.py tests/test_circle_packing_kan_geometry.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add examples/circle_packing_kan/source_guard.py examples/circle_packing_kan/evaluate.py examples/circle_packing_kan/run_profiles.py tests/test_circle_packing_kan_evaluator.py
git commit -m "feat: add exact KAN packing evaluator"
```

---

### Task 7: Add Pure Pareto Ranking and Crowding

**Files:**
- Create: `shinka/database/pareto.py`
- Test: `tests/test_pareto_ranking.py`

**Interfaces:**
- Produces: `ObjectiveDirection`, `objective_vector`, `dominates`, `non_dominated_fronts`, `crowding_distance`, `select_pareto`.
- Consumes: `Program`, `dict[str, Literal["max", "min"]]`.

- [ ] **Step 1: Write failing mathematical tests**

```python
def test_dominance_respects_mixed_directions():
    directions = {"quality": "max", "runtime": "min"}
    assert dominates({"quality": 3.0, "runtime": 2.0}, {"quality": 2.0, "runtime": 3.0}, directions)
    assert not dominates({"quality": 3.0, "runtime": 4.0}, {"quality": 2.0, "runtime": 3.0}, directions)


def test_selection_keeps_complete_fronts_then_uses_crowding():
    selected = select_pareto(PROGRAMS, size=4, objectives=OBJECTIVES)
    assert {p.id for p in selected[:3]} == {"quality_extreme", "cost_extreme", "balanced"}
    assert len(selected) == 4


def test_missing_or_nonfinite_objective_fails_closed():
    with pytest.raises(InvalidParetoObjective):
        objective_vector(BAD_PROGRAM, OBJECTIVES)


def test_zero_is_a_valid_objective_value():
    assert objective_vector(ZERO_PROGRAM, {"quality": "max"}) == (0.0,)
```

- [ ] **Step 2: Run tests and observe missing module**

```bash
uv run pytest tests/test_pareto_ranking.py -q
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement nondominated sorting**

```python
def dominates(left: Mapping[str, float], right: Mapping[str, float], directions) -> bool:
    no_worse = True
    strictly_better = False
    for name, direction in directions.items():
        lv, rv = left[name], right[name]
        if direction == "max":
            no_worse &= lv >= rv
            strictly_better |= lv > rv
        else:
            no_worse &= lv <= rv
            strictly_better |= lv < rv
    return bool(no_worse and strictly_better)
```

Implement deterministic \(O(MN^2)\) front construction and NSGA-II crowding distance. Boundary points receive infinity; constant objectives contribute zero; final ties use `generation`, timestamp, and program ID.

`objective_vector` reads `combined_score` from the dataclass field and every other named objective from `Program.public_metrics`. It accepts finite zero and negative values, and fails closed on an unsupported direction, missing key, booleans, NaN, or infinity.

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_pareto_ranking.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add shinka/database/pareto.py tests/test_pareto_ranking.py
git commit -m "feat: add nondominated archive ranking"
```

---

### Task 8: Integrate Pareto Archive and Parent Selection

**Files:**
- Modify: `shinka/database/dbase.py`
- Modify: `shinka/database/parents.py`
- Modify: `docs/configuration.md`
- Test: `tests/test_pareto_archive.py`
- Test: `tests/test_pareto_parent_selection.py`

**Interfaces:**
- Adds: `DatabaseConfig.pareto_objectives`, archive strategy `"pareto"`, parent strategy `"pareto"`.
- Preserves: `"fitness"`, `"crowding"`, `"weighted"`, `"power_law"`, and `"beam_search"` behavior.

- [ ] **Step 1: Add characterization tests for legacy strategies before changing dispatch**

Create tests that pin the current full-archive replacement behavior for `"fitness"` and embedding-neighbour replacement behavior for `"crowding"`. Do not modify existing assertions.

- [ ] **Step 2: Run the characterization tests**

```bash
uv run pytest tests/test_pareto_archive.py -k "legacy" -q
```

Expected: PASS against unchanged upstream code.

- [ ] **Step 3: Write failing Pareto integration tests**

```python
def test_pareto_archive_replaces_dominated_member(database):
    database.config.archive_selection_strategy = "pareto"
    database.config.pareto_objectives = {
        "combined_score": "max",
        "best_so_far_auc": "max",
        "runtime_seconds": "min",
        "policy_description_length": "min",
        "constraint_margin": "max",
    }
    add_full_archive(database, DOMINATED_SET)
    database.add(NONDOMINATED_CANDIDATE)
    assert NONDOMINATED_CANDIDATE.id in archive_ids(database)


def test_incorrect_program_never_enters_pareto_archive(database):
    database.add(INCORRECT_PROGRAM_WITH_EXTREME_METRICS)
    assert INCORRECT_PROGRAM_WITH_EXTREME_METRICS.id not in archive_ids(database)


def test_pareto_parent_sampling_never_uses_combined_score_weights(database, monkeypatch):
    monkeypatch.setattr(
        "shinka.database.parents.stable_sigmoid",
        lambda _: pytest.fail("scalar weighted sampling was used"),
    )
    parent = pareto_selector(database).sample_parent()
    assert parent.id in nondominated_archive_ids(database)
```

- [ ] **Step 4: Add configuration and narrow dispatch hooks**

```python
pareto_objectives: Dict[str, str] = field(default_factory=dict)
```

In `_update_archive`, dispatch `"pareto"` to a small method that rejects `correct=False`, forms `correct archive + candidate`, calls `select_pareto`, and replaces archive rows in one transaction. Do not alter the legacy comparison functions.

- [ ] **Step 5: Add Pareto parent sampling**

Load correct archived programs for the selected island, compute fronts with the same objective definitions, and restrict candidates to the best available front. When any candidate has infinite crowding distance, sample only among those boundary candidates with weights `1 / (1 + children_count)`. Otherwise sample with weights `max(crowding_distance, 1e-12) / (1 + children_count)`. Normalize only finite weights and use stable program-ID ordering before drawing. This uses no weighted objective sum and avoids `inf / inf` probabilities.

- [ ] **Step 6: Document exact configuration**

```yaml
archive_selection_strategy: pareto
parent_selection_strategy: pareto
pareto_objectives:
  combined_score: max
  best_so_far_auc: max
  runtime_seconds: min
  policy_description_length: min
  constraint_margin: max
```

- [ ] **Step 7: Run Gate 1**

```bash
uv run pytest tests/test_pareto_ranking.py tests/test_pareto_archive.py tests/test_pareto_parent_selection.py tests/test_database_no_api_keys.py tests/test_island_sampler.py -q
```

Expected: PASS, including all legacy characterizations.

- [ ] **Step 8: Commit**

```bash
git add shinka/database/dbase.py shinka/database/parents.py docs/configuration.md tests/test_pareto_archive.py tests/test_pareto_parent_selection.py
git commit -m "feat: select programs on Pareto fronts"
```

---

### Task 9: Configure and Verify Subscription-Backed Terra Mutations

**Files:**
- Create: `examples/circle_packing_kan/shinka_terra_smoke.yaml`
- Create: `examples/circle_packing_kan/shinka_terra_paper.yaml`
- Create: `examples/circle_packing_kan/run_evo.py`
- Create: `examples/circle_packing_kan/README.md`
- Modify: `tests/test_headless_provider.py`
- Test: `tests/test_circle_packing_kan_runner.py`

**Interfaces:**
- Consumes: local `codex` authentication and `@roberttlange/headless`.
- Produces: no-API Terra Shinka run profiles.

- [ ] **Step 1: Upgrade the npm-installed Codex CLI and verify Terra**

```bash
npm install -g @openai/codex@latest
codex --version
codex exec --ephemeral --skip-git-repo-check --sandbox read-only -m gpt-5.6-terra 'Reply with exactly: TERRA_OK'
```

Expected: the CLI version is newer than `0.143.0` and output contains `TERRA_OK`. Do not replace this with an API call.

- [ ] **Step 2: Add a Terra parser/command regression test**

```python
def test_parse_headless_terra_subscription_model():
    parsed = parse_headless_model("headless/codex@gpt-5.6-terra?effort=high")
    assert parsed.agent == "codex"
    assert parsed.agent_model == "gpt-5.6-terra"
    assert parsed.effort == "high"
```

Extend the existing fake-Headless command test to assert `--model gpt-5.6-terra --reasoning-effort high`.

- [ ] **Step 3: Run the headless tests**

```bash
uv run pytest tests/test_headless_provider.py -q
```

Expected: PASS without modifying provider code. If it fails, fix only the command-construction boundary and retain all timeout, parsing, and availability guards.

- [ ] **Step 4: Add the smoke profile**

```yaml
max_evaluation_jobs: 1
max_proposal_jobs: 1
max_db_workers: 1
db_config:
  num_islands: 1
  archive_size: 8
  archive_selection_strategy: pareto
  parent_selection_strategy: pareto
  pareto_objectives:
    combined_score: max
    best_so_far_auc: max
    runtime_seconds: min
    policy_description_length: min
    constraint_margin: max
evo_config:
  num_generations: 10
  llm_models: ["headless/codex@gpt-5.6-terra?effort=high"]
  llm_dynamic_selection: fixed
  embedding_model: null
  novelty_llm_models: null
  max_novelty_attempts: 1
  meta_rec_interval: null
  evolve_prompts: false
  patch_types: ["diff", "full"]
  patch_type_probs: [0.7, 0.3]
  init_program_path: initial.py
  results_dir: results/kan_terra_smoke
```

The paper profile changes only `num_generations` to 150, worker counts to `5/5/4`, archive size to 40, evaluation profile to `development`, and results directory to `results/kan_terra_paper`. `max_novelty_attempts` stays at one because zero skips proposal generation entirely; null embedding and novelty models ensure there is no auxiliary API model call.

- [ ] **Step 5: Implement the focused runner**

Resolve every task path from `Path(__file__).resolve().parent`, set `SHINKA_KAN_PROFILE` to `smoke` or `development`, and construct `EvolutionConfig`, `DatabaseConfig`, and `LocalJobConfig` from YAML exactly as the upstream circle example does. Reserve `confirmatory` for the post-selection transfer study so candidate selection never sees the held-out seeds.

- [ ] **Step 6: Test configuration without a live model call**

```bash
uv run pytest tests/test_circle_packing_kan_runner.py tests/test_headless_provider.py -q
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add examples/circle_packing_kan/shinka_terra_smoke.yaml examples/circle_packing_kan/shinka_terra_paper.yaml examples/circle_packing_kan/run_evo.py examples/circle_packing_kan/README.md tests/test_headless_provider.py tests/test_circle_packing_kan_runner.py
git commit -m "feat: add Terra mutation profiles"
```

---

### Task 10: Run the MVP Gates and One Real Terra Evolution

**Files:**
- Modify only if failures expose a tested defect.
- Do not commit: `examples/circle_packing_kan/results/**`

**Interfaces:**
- Consumes: all prior tasks.
- Produces: verified zero-policy parity, one Terra mutation, and a completed 10-candidate smoke archive.

- [ ] **Step 1: Run formatting and focused tests**

```bash
uv run ruff check shinka/database/pareto.py shinka/database/dbase.py shinka/database/parents.py examples/circle_packing_kan tests/test_circle_packing_kan_*.py tests/test_pareto_*.py
uv run pytest tests/test_circle_packing_kan_provenance.py tests/test_circle_packing_kan_geometry.py tests/test_circle_packing_kan_solver.py tests/test_circle_packing_kan_policy.py tests/test_circle_packing_kan_evaluator.py tests/test_circle_packing_kan_runner.py tests/test_pareto_ranking.py tests/test_pareto_archive.py tests/test_pareto_parent_selection.py tests/test_headless_provider.py -q
```

Expected: PASS.

- [ ] **Step 2: Run all pre-existing tests**

```bash
uv run pytest -q
```

Expected: PASS. Any red or missing pre-existing test hard-fails Gate 1.

- [ ] **Step 3: Run exact zero-policy parity**

```bash
SHINKA_KAN_POLICY=noop SHINKA_KAN_PROFILE=smoke \
  uv run python examples/circle_packing_kan/evaluate.py \
  --program_path examples/circle_packing_kan/initial.py \
  --results_dir examples/circle_packing_kan/results/noop_parity
```

Expected: `correct.json` is true, exact margin is nonnegative, and parity metrics match the reference.

- [ ] **Step 4: Run one real Terra mutation**

```bash
SHINKA_KAN_PROFILE=smoke \
  uv run shinka_run \
  --task-dir examples/circle_packing_kan \
  --results_dir examples/circle_packing_kan/results/terra_one \
  --num_generations 1 \
  --max-evaluation-jobs 1 \
  --max-proposal-jobs 1 \
  --set evo.llm_models='["headless/codex@gpt-5.6-terra?effort=high"]' \
  --set evo.embedding_model=null \
  --set evo.novelty_llm_models=null \
  --set evo.max_novelty_attempts=1
```

Expected: one evaluated child, a saved Headless prompt, a valid metrics record, and no OpenAI API-key requirement.

- [ ] **Step 5: Run the 10-candidate smoke evolution**

```bash
cd examples/circle_packing_kan
SHINKA_KAN_PROFILE=smoke uv run python run_evo.py --config_path shinka_terra_smoke.yaml
```

Expected: 10 target generations complete; the archive contains only correct programs selected by Pareto rank/crowding.

- [ ] **Step 6: Apply the cleanup skill's ordered gates**

First rerun Gate 1. Then, if `/shared/bin/canon_meter.py` exists, create a manifest covering `shinka/database/pareto.py`, the touched archive/parent files, and `examples/circle_packing_kan/*.py`, and record the advisory output. For every surfaced defensive-construct removal, cite its characterization test; otherwise revert the cut.

- [ ] **Step 7: Verify repository cleanliness**

```bash
git status --short
git diff --check
git ls-files 'examples/circle_packing_kan/results/**'
```

Expected: no tracked result artifacts and no whitespace errors.

- [ ] **Step 8: Commit any final tested fixes**

```bash
git add -u
git commit -m "test: verify KAN circle-packing MVP"
```

Skip the commit if Gate 1 required no source changes.

- [ ] **Step 9: Push the verified MVP**

```bash
git push origin codex/kan-circle-packing
```

Expected: successful push.
