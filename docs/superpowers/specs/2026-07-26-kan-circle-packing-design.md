# Evolving Symbolic Geometric Mutation Laws

## Two-Page Research Specification

**Working title:** *Evolving Symbolic Geometric Mutation Laws: KAN-Guided Program Evolution with ShinkaEvolve*

**Research claim.** The first paper will not claim that combining ShinkaEvolve with a Kolmogorov-Arnold Network (KAN) is itself novel. Evolutionary KAN optimization already appears in X-KAN and GA-KAN, while KAN pruning, symbolification, SMT verification, and counterexample-guided refinement already appear in KAN4BC and safe KAN-controller synthesis. The falsifiable claim is narrower and stronger:

> Within a frozen state-of-the-art geometric optimizer, ShinkaEvolve can evolve a shared KAN mutation operator that improves verified search efficiency and transfers unchanged across unseen packing problems; if the operator can be symbolified without losing its advantage, it constitutes an interpretable geometric mutation law.

The public 26-circle problem is the engineering anchor because Sakana supplies the task, verifier, evolutionary configuration, trajectory, and comparisons. Sakana reports a relaxed-verifier score of 2.6359830990 and an exact-verifier score of 2.6359777093. Because the solution and its ingredients are public, \(n=26\) alone cannot establish general discovery. Transfer is therefore required for a publishable positive result.

## Formal Problem

For \(n\) circles in a container \(\Omega\), a packing is

\[
P=\{(c_i,r_i)\}_{i=1}^{n},\qquad c_i=(x_i,y_i),\quad r_i\ge 0.
\]

For the unit square, feasibility requires

\[
r_i\le x_i\le 1-r_i,\qquad r_i\le y_i\le 1-r_i
\]

for every \(i\), and

\[
\lVert c_i-c_j\rVert_2\ge r_i+r_j
\]

for every \(i<j\). The objective is to maximize \(Q(P)=\sum_i r_i\).

Let \(A_0\) be Sakana's published circle-packing solver under the exact AlphaEvolve verifier. All of \(A_0\)—initialization, existing perturbations, simulated annealing, acceptance, SLSQP refinement, radius calculation, repair, verifier, budgets, and seeds—is immutable. The only extension is a policy hook \(M\):

\[
\Delta c_i=M(s_i,N_i,z),\qquad A_M=A_0+\text{one KAN-guided proposal hook},
\]

where \(s_i\) is circle \(i\)'s local state, \(N_i\) is a permutation-invariant aggregation of nearby circles, and \(z\) is frozen search state such as temperature and iteration fraction. The zero policy \(M\equiv0\) must reproduce \(A_0\) before any evolutionary experiment is valid.

## Candidate Genome and Learning Interface

Each Shinka candidate is restricted to one mutation-policy module:

```python
propose(packing, search_state) -> delta_xy
observe(packing, delta_xy, reward, witnesses) -> None
```

The same small KAN operates on every circle. Candidate code may choose local inputs, neighbour aggregation, KAN depth and width, spline grid and order, spline/Fourier/Chebyshev/rational edge bases, multiplication nodes, loss terms, output scaling, pruning, and symbolification. It may not modify or introspect the frozen solver, verifier, hidden tasks, budgets, or archive implementation.

Default inputs are radius; four boundary gaps; the \(k\) nearest neighbours' radii, normalized directions, distances, and surface gaps; near-contact indicators; local density; temperature; iteration fraction; and whether the preceding move improved the objective. A fixed trust-region clamp is applied after `propose`.

The policy learns online from the frozen solver's realized outcome:

\[
R=\Delta Q-\lambda_v V-\lambda_s\lVert\Delta c\rVert_2^2,
\]

where \(V\) is total constraint violation. Exact verification returns structured witnesses

```text
PairWitness(i, j, overlap)
BoundaryWitness(i, side, violation)
```

rather than only “invalid.” Witnessed local transitions receive additional training weight. Valid near-contact transitions are retained as positive examples. For the first causal experiment, the inner optimizer, update count, parameter cap, trust region, and hook frequency are fixed. Meta-evolving the learning procedure is deferred.

## Pareto Archive

Feasibility is a hard gate. Feasible candidate modules are preserved using nondominated sorting, with crowding distance used only within equal fronts. No weighted scalar convolution determines archive membership. The training vector is

\[
F(M)=\bigl(
\operatorname{median} Q,\;
\operatorname{AUC}_{\text{best-so-far}},\;
-T,\;
-L,\;
\gamma
\bigr),
\]

where \(T\) is measured compute time, \(L\) is active-edge or symbolified description length, and \(\gamma\) is minimum exact constraint margin. Evaluation count and Terra mutation-agent calls are also recorded and held equal across learned-policy conditions. Hidden-transfer performance is never used for selection.

The current Shinka archive can use rank-normalized weighted criteria and a crowding strategy. This project adds explicit Pareto dominance, front ranks, and within-front diversity while preserving the rest of Shinka's parent sampling and novelty machinery.

## Baselines and Ablations

All hooks receive identical states and budgets:

1. Frozen Sakana solver with no hook.
2. Zero policy, which must be numerically identical to baseline.
3. Random displacement policy with the same trust region.
4. Handcrafted attraction/repulsion/boundary-pressure law.
5. Parameter-matched MLP policy.
6. KAN policy without verifier-witness feedback.
7. KAN policy with verifier-witness feedback.
8. KAN with witnesses, pruning, and symbolification.
9. Optional-representation evolution in which Shinka may delete the KAN or choose the MLP/analytic law.

The ninth condition prevents the architecture from forcing a positive conclusion. If evolution repeatedly deletes the KAN, that is evidence against the hypothesis.

## Experimental Ladder

**Gate 0—reproduction.** Run the frozen solver under the exact verifier, record its score distribution and best-so-far curve, and confirm that the zero hook preserves the same trajectory under identical seeds.

**Gate 1—mechanism on \(n=26\).** Run unit and integration tests, one local KAN update, one Terra-generated mutation, and a 10–20-candidate Shinka smoke evolution. Then run paper-comparable 150-candidate searches. Development uses five seeds; confirmatory comparisons use twenty independent search seeds and paired initial conditions.

**Gate 2—unchanged-policy transfer.** Select policies using only \(n=26\) training results, freeze their code and learned state, and evaluate without retraining on:

- unseen \(n\) values between 20 and 40;
- rectangular containers with unseen aspect ratios;
- fixed interior obstacles;
- weighted-radius objectives and minimum-radius constraints;
- unseen initial-layout distributions.

Container and task parameters enter through a fixed adapter; solver logic remains unchanged. Results report paired bootstrap confidence intervals and full distributions, not a single best trajectory.

**Gate 3—symbolic law.** Prune the best transferable KAN, fit its active edge functions to a fixed analytic library, and rerun all exact-verifier evaluations. Report the performance retained, formula length, and qualitative terms such as neighbour repulsion, boundary pressure, or collective rotation. No scientific interpretation is claimed unless the symbolified law transfers.

## Minimum Results and Falsification

The engineering minimum is a reproducible fork in which the zero hook matches the baseline, Terra produces a valid subscription-backed Shinka mutation, witnesses flow into the isolated policy, Pareto selection is tested, and a short evolution completes.

A minimum publishable positive result requires the KAN-with-witness condition's paired 95% bootstrap interval for best-so-far AUC to be above both the matched MLP and handcrafted law on \(n=26\), plus a nonnegative median advantage on at least three transfer families. A symbolic result additionally requires the pruned analytic law to retain at least 99.5% of the learned KAN's improvement over the frozen baseline. These thresholds are fixed before confirmatory runs.

Failure to outperform matched controls, loss of the advantage under exact verification, repeated evolutionary deletion of the KAN, or failure on hidden transfer falsifies the main hypothesis. Such results remain informative and will be reported without changing the benchmark or objective after inspection.

## Repository and Mutation-Agent Design

Fork `SakanaAI/ShinkaEvolve` to `pashadude/ShinkaEvolve`, retain `upstream`, and develop on `codex/kan-circle-packing`. The implementation belongs under `examples/circle_packing_kan/`, with an immutable baseline checksum, an isolated evolve block, exact witness tests, parity tests, permutation tests, deterministic-seed tests, and scripts for Pareto and transfer reports.

Terra is invoked through the user's Codex subscription, not the OpenAI API. The intended Shinka configuration is:

```yaml
llm_models:
  - "headless/codex@gpt-5.6-terra?effort=high"
```

The installed Codex CLI 0.143.0 is currently rejected by the service as too old for `gpt-5.6-terra`, so upgrading and revalidating the CLI is the first implementation prerequisite. If Shinka's Headless adapter cannot pass the Terra model identifier after the upgrade, a narrow provider adapter will invoke `codex exec --ephemeral` and parse structured output. No API key or private SSH material is copied into the repository.

## Primary Sources

- [ShinkaEvolve paper](https://arxiv.org/abs/2509.19349) and [official repository](https://github.com/SakanaAI/ShinkaEvolve)
- [KAN](https://arxiv.org/abs/2404.19756)
- [KAN versus MLP on irregular or noisy functions](https://arxiv.org/abs/2408.07906)
- [X-KAN](https://arxiv.org/abs/2505.14273)
- [Formal synthesis of barrier certificates using Fourier KAN](https://ojs.aaai.org/index.php/AAAI/article/download/32101/34256)
- [Formal synthesis of safe KAN controllers with barrier certificates](https://www.ijcai.org/proceedings/2025/0035.pdf)
