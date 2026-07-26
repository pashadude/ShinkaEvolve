# KAN Circle-Packing Transfer and Symbolification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Freeze policies selected on \(n=26\), evaluate them without retraining across hidden packing families, run matched confirmatory statistics, and extract an exact-verifier-tested symbolic mutation law.

**Architecture:** Serialize the chosen policy's source and learned NumPy state into a content-addressed artifact, then load it in a separate transfer harness that has no training entry point. Generalized container constraints and initialization live outside the policy, and hidden task manifests are excluded from Shinka selection. Analysis consumes immutable JSONL records and produces paired bootstrap intervals and symbolification-retention reports.

**Tech Stack:** Python 3.10+, NumPy, SciPy/SLSQP, JSON/JSONL, pytest, Matplotlib for final static figures.

## Global Constraints

- Start only after the MVP's zero-policy, exact-verifier, Pareto, and 10-generation Terra gates pass.
- Select policies using \(n=26\) development data only.
- Transfer policies unchanged: no coefficient update, `observe`, retraining, prompt mutation, or hidden-task metric may run during transfer.
- Generate the confirmatory manifest only after selected policy sources and deterministic development-replay state are frozen; store the live manifest under ignored `results/`, never in Shinka's task directory.
- Compare KAN, matched MLP, handcrafted force law, random law, and no-op under paired seeds and identical budgets.
- Hidden transfer metrics never enter Shinka's archive or parent selection.
- Preserve exact verification and every defensive branch from the MVP.
- Confirmatory thresholds are the approved specification's paired 95% bootstrap interval above matched controls and nonnegative median advantage on at least three transfer families.
- Symbolified law must retain at least 99.5% of the learned KAN's improvement over the frozen baseline.
- Gate 1 behavior preservation dominates cleanup. Gate 2 is advisory, and `/shared/bin/canon_meter.py` remains optional if unavailable.

---

### Task 1: Export and Load Frozen Policy Artifacts

**Files:**
- Create: `examples/circle_packing_kan/policy_artifact.py`
- Test: `tests/test_circle_packing_kan_artifact.py`

**Interfaces:**
- Produces: `FrozenPolicyManifest`, `export_policy(...)`, `load_frozen_policy(...)`.
- Artifact contents: `manifest.json`, `policy.py`, `state.npz`.

- [ ] **Step 1: Write failing round-trip and tamper tests**

```python
def test_policy_artifact_round_trip_is_identical(tmp_path):
    original = build_policy(seed=11)
    original.propose(CENTERS, RADII, SEARCH_STATE)
    original.observe(POSITIVE_WITNESSED_TRANSITION)
    artifact = export_policy(original, INITIAL_SOURCE, tmp_path)
    frozen = load_frozen_policy(artifact)
    np.testing.assert_array_equal(
        frozen.propose(CENTERS, RADII, SEARCH_STATE),
        original.propose(CENTERS, RADII, SEARCH_STATE),
    )
    assert not hasattr(frozen, "observe")


def test_tampered_policy_artifact_fails_closed(tmp_path):
    artifact = export_fixture(tmp_path)
    (artifact / "policy.py").write_text("pass\n")
    with pytest.raises(ArtifactDigestMismatch):
        load_frozen_policy(artifact)
```

- [ ] **Step 2: Run tests and observe the missing module**

```bash
uv run pytest tests/test_circle_packing_kan_artifact.py -q
```

Expected: FAIL with missing imports.

- [ ] **Step 3: Implement content-addressed artifacts**

After selecting source code by the pre-registered Pareto rule, instantiate it with seed `20260726` and replay the five development seeds `(7, 17, 29, 43, 71)` sequentially with the paper budget. Export that post-replay state; do not select among intermediate states. The manifest records policy kind, source SHA-256, state SHA-256, training task `n=26-unit-square`, training protocol `sequential-development-replay-v1`, selection run ID, training seed list, objective vector, creation timestamp, and format version 1. `load_frozen_policy` verifies both digests before importing and returns a wrapper exposing only `propose`.

- [ ] **Step 4: Run tests and commit**

```bash
uv run pytest tests/test_circle_packing_kan_artifact.py -q
git add examples/circle_packing_kan/policy_artifact.py tests/test_circle_packing_kan_artifact.py
git commit -m "feat: freeze selected mutation policies"
```

---

### Task 2: Generalize Geometry and Solver Adapters for Transfer Tasks

**Files:**
- Create: `examples/circle_packing_kan/transfer_tasks.py`
- Create: `examples/circle_packing_kan/variant_solver.py`
- Modify: `examples/circle_packing_kan/geometry.py`
- Test: `tests/test_circle_packing_kan_transfer_tasks.py`

**Interfaces:**
- Produces: `PackingTask`, `Rectangle`, `CircleObstacle`, `transfer_task_manifest()`, `solve_variant(...)`.
- Preserves: unit-square \(n=26\) verification results.

- [ ] **Step 1: Add characterization tests for current unit-square verification**

Pin valid, overlap, and four boundary-witness outputs from `geometry.py` before extending it.

- [ ] **Step 2: Write failing generalized-constraint tests**

```python
def test_rectangle_uses_width_and_height_boundaries():
    task = PackingTask(n=1, container=Rectangle(width=2.0, height=1.0))
    report = verify_task_packing(task, np.array([[1.8, 0.5]]), np.array([0.25]), 0.25)
    assert BoundaryWitness(0, "right", pytest.approx(0.05)) in report.witnesses


def test_fixed_obstacle_returns_obstacle_witness():
    task = PackingTask(
        n=1,
        container=Rectangle(1.0, 1.0),
        obstacles=(CircleObstacle(center=(0.5, 0.5), radius=0.1),),
    )
    report = verify_task_packing(task, np.array([[0.65, 0.5]]), np.array([0.1]), 0.1)
    assert report.error_code == "obstacle_overlap"
```

Add tests for weighted objectives, minimum radii, and \(n\in\{20,24,28,32,36,40\}\).

- [ ] **Step 3: Implement immutable task dataclasses and verifier extension**

Keep the original `verify_packing` signature as a unit-square wrapper. Add new witness types rather than overloading pair/boundary semantics.

- [ ] **Step 4: Implement the neutral variant solver**

Reuse the published SLSQP/annealing structure and fixed policy hook. Parameterize \(n\), rectangle dimensions, obstacle constraints, weights, and generic golden-angle initialization. This is a separate transfer adapter; do not claim it is byte-identical to Sakana's \(n=26\) baseline.

- [ ] **Step 5: Run Gate 1 and commit**

```bash
uv run pytest tests/test_circle_packing_kan_geometry.py tests/test_circle_packing_kan_transfer_tasks.py -q
git add examples/circle_packing_kan/geometry.py examples/circle_packing_kan/transfer_tasks.py examples/circle_packing_kan/variant_solver.py tests/test_circle_packing_kan_transfer_tasks.py
git commit -m "feat: add hidden packing task adapters"
```

---

### Task 3: Enforce Hidden-Task Isolation

**Files:**
- Create: `examples/circle_packing_kan/generate_hidden_manifest.py`
- Create: `examples/circle_packing_kan/transfer_runner.py`
- Test: `tests/test_circle_packing_kan_hidden_isolation.py`

**Interfaces:**
- Produces: `run_transfer(artifact_dir, manifest_path, output_jsonl)`.
- Consumes: frozen artifact with no `observe`.

- [ ] **Step 1: Write failing leakage tests**

```python
def test_transfer_runner_never_calls_observe(monkeypatch, tmp_path):
    frozen = FrozenPolicyThatRaisesOnObserve()
    monkeypatch.setattr(policy_artifact, "load_frozen_policy", lambda _: frozen)
    run_transfer(ARTIFACT, HIDDEN_MANIFEST, tmp_path / "records.jsonl")


def test_shinka_config_never_references_hidden_manifest():
    for config in TASK_DIR.glob("shinka_*.yaml"):
        source = config.read_text()
        assert "hidden_tasks.json" not in source
        assert "confirmatory" not in source
```

- [ ] **Step 2: Generate the hidden manifest and record its cryptographic commitment**

Require an already-created frozen policy artifact before the generator will run. Use `secrets.SystemRandom` once to draw twenty independent search seeds and explicit task instances for five families: unseen \(n\), rectangles, obstacles, weighted radii, and alternate initial layouts. Write the live manifest to `examples/circle_packing_kan/results/hidden/hidden_tasks.json`, write its SHA-256 commitment beside the frozen artifact before any transfer run, and record the digest in every output record. The ignored live manifest must not be copied into the Shinka task input or committed before confirmatory evaluation.

- [ ] **Step 3: Implement the transfer runner**

Load the frozen artifact, remove training methods through the wrapper, execute paired policy/control runs, and append one JSON object per task/seed/policy. Fail closed on digest mismatch, invalid output, timeout, non-finite metrics, or verifier failure.

- [ ] **Step 4: Run tests and commit**

```bash
uv run pytest tests/test_circle_packing_kan_hidden_isolation.py -q
git add examples/circle_packing_kan/generate_hidden_manifest.py examples/circle_packing_kan/transfer_runner.py tests/test_circle_packing_kan_hidden_isolation.py
git commit -m "feat: isolate hidden transfer evaluation"
```

---

### Task 4: Add Paired Confirmatory Statistics and Reports

**Files:**
- Create: `examples/circle_packing_kan/analysis.py`
- Create: `examples/circle_packing_kan/report.py`
- Test: `tests/test_circle_packing_kan_analysis.py`

**Interfaces:**
- Produces: `paired_bootstrap_ci`, `family_summary`, `minimum_publishable_result`, Markdown/JSON reports.

- [ ] **Step 1: Write failing deterministic bootstrap tests**

```python
def test_paired_bootstrap_ci_is_deterministic():
    first = paired_bootstrap_ci(KAN_VALUES, MLP_VALUES, seed=20260726, samples=10_000)
    second = paired_bootstrap_ci(KAN_VALUES, MLP_VALUES, seed=20260726, samples=10_000)
    assert first == second


def test_minimum_publishable_result_requires_both_controls_and_transfer():
    result = minimum_publishable_result(N26_SUMMARY, TRANSFER_SUMMARY)
    assert result.n26_beats_mlp
    assert result.n26_beats_handcrafted
    assert result.transfer_families_nonnegative >= 3
    assert result.passes
```

- [ ] **Step 2: Implement paired analysis**

Compute score, best-so-far AUC, runtime, exact margin, invalid rate, and evaluations-to-threshold. Bootstrap paired seed differences with 10,000 resamples and seed `20260726`. Report confidence intervals and raw distributions.

- [ ] **Step 3: Generate reviewable artifacts**

`report.py` writes `summary.json`, `report.md`, and static SVG plots under the ignored result directory. It never changes the pass criterion after reading results.

- [ ] **Step 4: Run tests and commit**

```bash
uv run pytest tests/test_circle_packing_kan_analysis.py -q
git add examples/circle_packing_kan/analysis.py examples/circle_packing_kan/report.py tests/test_circle_packing_kan_analysis.py
git commit -m "feat: report paired transfer statistics"
```

---

### Task 5: Prune and Symbolify the KAN Law

**Files:**
- Create: `examples/circle_packing_kan/symbolify.py`
- Test: `tests/test_circle_packing_kan_symbolify.py`

**Interfaces:**
- Produces: `prune_edges`, `fit_symbolic_edges`, `SymbolicPolicy`, `retention_ratio`.
- Analytic library: constant, identity, square, cube, reciprocal-with-domain-guard, sine, cosine, and Chebyshev orders 1–5.

- [ ] **Step 1: Write failing pruning and formula tests**

```python
def test_pruning_removes_only_edges_below_fixed_threshold():
    pruned = prune_edges(COEFFICIENTS, threshold=1e-4)
    assert pruned.active_edges == EXPECTED_ACTIVE_EDGES


def test_symbolic_policy_matches_edge_samples_within_tolerance():
    symbolic = fit_symbolic_edges(TRAINED_EDGE, library=FIXED_LIBRARY)
    np.testing.assert_allclose(
        symbolic(EDGE_INPUTS), TRAINED_EDGE(EDGE_INPUTS), atol=1e-4, rtol=1e-4
    )


def test_retention_uses_improvement_over_baseline():
    assert retention_ratio(baseline=2.0, learned=2.1, symbolic=2.0995) == pytest.approx(0.995)
```

- [ ] **Step 2: Implement deterministic pruning and library fitting**

Rank active edges by integrated absolute contribution on recorded \(n=26\) states. Fit every allowed analytic family by least squares, select by validation error then description length, and retain domain guards for reciprocal expressions.

- [ ] **Step 3: Re-run exact evaluation with `SymbolicPolicy`**

Use the same \(n=26\) and transfer manifests. The symbolic policy never falls back to the learned KAN when an expression fails.

- [ ] **Step 4: Run tests and commit**

```bash
uv run pytest tests/test_circle_packing_kan_symbolify.py -q
git add examples/circle_packing_kan/symbolify.py tests/test_circle_packing_kan_symbolify.py
git commit -m "feat: extract symbolic mutation laws"
```

---

### Task 6: Execute Confirmatory Runs and Apply Cleanup Gates

**Files:**
- Do not commit: `examples/circle_packing_kan/results/**`
- Create after confirmatory evaluation: `docs/kan_circle_packing/confirmatory-manifest-v1.json`
- Modify documentation only to record commands, artifact hashes, and observed results.

**Interfaces:**
- Consumes: selected frozen policies and hidden manifest.
- Produces: confirmatory report and explicit positive/null conclusion.

- [ ] **Step 1: Export selected policies without hidden access**

```bash
uv run python examples/circle_packing_kan/policy_artifact.py export \
  --results-dir examples/circle_packing_kan/results/kan_terra_paper \
  --output-dir examples/circle_packing_kan/results/frozen_policy
```

- [ ] **Step 2: Generate the hidden manifest and record its pre-run commitment**

```bash
uv run python examples/circle_packing_kan/generate_hidden_manifest.py \
  --artifact-dir examples/circle_packing_kan/results/frozen_policy \
  --output examples/circle_packing_kan/results/hidden/hidden_tasks.json
```

Expected: the generator refuses an unfrozen or digest-invalid artifact and writes the manifest plus its SHA-256 commitment before evaluation.

- [ ] **Step 3: Run hidden transfer**

```bash
uv run python examples/circle_packing_kan/transfer_runner.py \
  --artifact-dir examples/circle_packing_kan/results/frozen_policy \
  --manifest examples/circle_packing_kan/results/hidden/hidden_tasks.json \
  --output examples/circle_packing_kan/results/transfer/records.jsonl
```

- [ ] **Step 4: Generate the confirmatory report**

```bash
uv run python examples/circle_packing_kan/report.py \
  --n26-results examples/circle_packing_kan/results/kan_terra_paper \
  --transfer-records examples/circle_packing_kan/results/transfer/records.jsonl \
  --output-dir examples/circle_packing_kan/results/report
```

- [ ] **Step 5: Run Gate 1**

```bash
uv run pytest -q
uv run ruff check shinka examples/circle_packing_kan tests
git diff --check
```

Expected: PASS.

- [ ] **Step 6: Apply advisory cleanup measurement if available**

If `/shared/bin/canon_meter.py` exists, run it over the declared touched components and compare with the MVP baseline. Reject any count-lowering change that couples solver, verifier, policy, archive, or reporting responsibilities. Revert every defensive removal lacking a cited characterization test.

- [ ] **Step 7: Record the result without changing criteria**

Only after all confirmatory outputs are closed, use `apply_patch` to publish the exact committed manifest as `docs/kan_circle_packing/confirmatory-manifest-v1.json` and verify its digest against the pre-run commitment. Add a dated section to `examples/circle_packing_kan/README.md` containing artifact hashes, commands, manifest digest, confidence intervals, transfer-family counts, symbolification retention, and whether the pre-registered minimum result passed. A null result must be labeled as such. Any later selection experiment must use a new manifest version rather than reusing this disclosed one.

- [ ] **Step 8: Commit and push reproducibility documentation**

```bash
git add docs/kan_circle_packing/confirmatory-manifest-v1.json examples/circle_packing_kan/README.md
git commit -m "docs: record KAN packing experiment results"
git push origin codex/kan-circle-packing
```
