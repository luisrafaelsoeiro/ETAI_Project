# Branch integration report — 2026-12-10

The integrated work lives on the team branches themselves, chained in the merge order of TODO.md §2.
Each branch contains the one before it, so merging them into `main` in this order is conflict-free
(a fast-forward each time):

    data-preprocessing -> classification-modelling -> missing-values-deployment
      -> regression-modelling -> data-exploration

The uncommitted work of the `data-preprocessing` and `classification-modelling` worktrees is
committed on those branches. Nothing was pushed by this integration.

## A. Branch overview

| Branch (remote tip before) | Owner(s) | Main contribution | Integration commits on the branch |
|---|---|---|---|
| `main` 2ab6044 | team | project skeleton | contained |
| `data-preprocessing` 46ff276 (= origin) | Luís | shared preprocessing trunk: cleaning, customer table, missing values (nb03, corrected t-test), outliers, nb05/06, log1p `SkewLog1p`, candidate features | local work committed (7309f17) |
| (uncommitted work of the `data-preprocessing` worktree) | Luís | sklearn `CountEncoder` (drops category_encoders), `corrected_ttest`, F1 selection metric, 2026-12-09 audit notes, nb03/nb06 edits | in `data-preprocessing` 7309f17 |
| `origin/classification-modelling` ad89ec1 | Diogo, David | nb07, nested selection, probability and oblique models, fold-level explainability, nb04 outlier rework (no MiniSom), nb11, README restructure + `docs/preprocessing_reference.md` | merge of `data-preprocessing`, recipe decision + dashboard notebook renumber (1809a8d) |
| (uncommitted work of the `classification-modelling` worktree) | Diogo | `select_model` decision rule, fixed-0.5 threshold experiment, `src/explain.py` + top-level `explain` config, reproducible `finalize_classification.py`, threshold-policy docs | in `classification-modelling` (committed on 3058de1, then merged) |
| `origin/missing-values-deployment` 8a55707 | Luís | random-forest imputer, categorical helpers, multiple imputation, `predict.py` + tests, example CSV, nb09 (was 08), `corrected_paired_test` | merge of `classification-modelling` (5973519) |
| `origin/regression-modelling` babd6c9 | David | HGB + business-rule 50/50 blend (`SpendPipeline`, `RuleBlend`), `regression/` package, nb08, purchase-time recipe, delivery refit, spend submission, walk-forward checks | merge of `missing-values-deployment`, notebook 09 renumber (c86ac5b) |
| `origin/data-exploration` b657887 | Maria Inês | nb00 exploration, notebook review doc, seaborn | merge of `regression-modelling` (f623494) |

Every previous local and remote branch tip is an ancestor of the new `data-exploration` tip (checked
with `git merge-base --is-ancestor`). Each new branch tip descends from its remote tip, so every
push is a fast-forward.

## B. Conflicts identified and how they were resolved

Direct (git) conflicts, resolved by combining both sides:
- `src/preprocessing.py`, `src/pipeline.py`, `src/evaluate.py`, `src/tuning.py`, `main.py`, `config.yaml`,
  `tests/test_pipeline.py`, `README.md`, `requirements.txt`, notebooks 03/06.
- Where `classification-modelling` had copied `data-preprocessing` content by hand (2026-12-04), a 3-way
  merge with the real shared ancestor (e472bbf / 14ec4ed) was used, after checking no added line was lost.

Logical conflicts:
- **Three `predict.py`** (CL replay, MV CLI, RG CLI) → unified CLI (MV API and checks + RG `--single`,
  `--submissions-dir`, expected spend, classifier's own threshold); CL replay kept as
  `replay_classification.py`. *(your decision)*
- **Regression recipe** DP (log1p + geography + completeness + active_windows) vs RG (purchase-time only)
  → RG recipe without log1p; DP recipe kept commented in `config.yaml`. *(your decision)*
- **Classification recipe** minmax + log1p (DP) vs robust (CL results) → minmax + log1p; CL numbers marked
  "rerun needed". *(your decision)*
- **Notebook numbering** (two 07s, two 08s) → 09 missing values + deployment, 10 dashboard export. *(your decision)*
- `main.py`: `return prediction_table` had landed before the explainability block (unreachable) → moved after it.
- `main.py` scoreboard/report now records transform, anomaly step and imputer together.
- `src/tuning.py`: variant resolution also accepts the `pipeline__` prefix used by multiple imputation.
- `src/pipeline.py`: `SpendPipeline` for regressors, then the multiple-imputation ensemble wrapper.
- Latest regression copy renamed `regression_all_purchases.csv`; `regression.csv` is the conditional file.
- README split: CL moved detail to `docs/preprocessing_reference.md`; DP's later README edits and MV's
  README edits were ported there / into the README rather than dropped.
- requirements: matplotlib, shap (>=0.49), lime in the pipeline section; MiniSom stays removed (CL); seaborn added.

## C. Changes made (beyond the merges themselves)

- `replay_classification.py` (renamed copy of CL's `predict.py`, docstring updated).
- `predict.py` rewritten as the unified CLI described above.
- Notebooks renamed with `git mv`; `[NN §x]` references updated in README, config and the reference doc.
- Decision comments in `config.yaml` (regression and classification recipes), README results/open items,
  TODO.md status.

## D. Decisions still requiring your input

1. **Failing test `test_active_windows_is_common_to_both_tasks`** (Diogo, e472bbf). It requires
   `active_windows` in both recipes; the chosen RG regression recipe has none. Options: add `active_windows`
   to the regression recipe (untested with the HGB + rule blend; needs a CV run), or restrict the test to
   classification (changes a test; your call), or keep it failing as a reminder.
2. **nb06**: CL's explanatory notes kept where the DP WIP had deleted them (provisional).
3. **nb03**: DP's cell kept; CL's variant that reloads `pre_adoption_config.yaml` not applied (provisional).
4. **Three corrected t-test implementations** coexist: `corrected_ttest` (DP), `corrected_paired_test` (MV),
   the formula inside `classification/selection.py::select_model` (CL). Same Nadeau–Bengio rule; consolidation
   would change three call sites.
5. **Two explainability systems** coexist: `classification.explainability` (fold-level, Diogo) and top-level
   `explain` / `src/explain.py` (final model).
6. **Delivery refit**: RG's refit on all eligible labelled rows (incl. the gap) replaced the older
   development + locked refit in `main.py` (`--refit-on-all-rows`); `finalize_classification.py` keeps its own.
7. DP's README "Best Model" table superseded by CL's Results table; data-exploration's README text not carried over.

## E. Validation

| Suite | DP wip | CL | CL wip | MV | RG | DE | Final tree |
|---|---|---|---|---|---|---|---|
| test_pipeline | 39/39 | 43/43 | 42/42 | 40/40 | 45/45 | 34/34 | 55/56 (see D1) |
| unittest suites (6 files) | – | OK | OK | – | – | – | 42 tests, all OK |

Also: every `.py` parses, notebooks are valid JSON, `config.yaml` loads, no conflict markers;
`main`, `predict`, `replay_classification`, `finalize_classification` import; both CLIs show their help.

Not done: `python main.py` full run; notebook re-execution; reruns of nb07 / threshold experiment on the
minmax + log1p recipe; nb06 ablations for the regression alternative.

## F. Status

All branches are fully integrated in content. Still outstanding: settle the open items in D, do the
reruns in E, then push the branches and merge them into `main` in the order above.
