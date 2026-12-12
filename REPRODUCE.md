# Reproduce the study

Python 3.12, CPU PyTorch and NumPy suffice. Run the commands at the repository root. The scripts use one Torch thread. They need neither a paid service nor an external model. The published weight tensors contain no optimizer state. Resumable local checkpoints include the two Adam moments, step, reward history and random state. Use the same versions, machine and numerical libraries when comparing training trajectories. Matrix replay from greedy tables is independent of floating-point model inference.

## Install and check

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -v
python -m tests.synthetic_grid
```

The synthetic grid exercises the evaluator and statistics on all six permutations, a balanced foreign population and a common-code control. Its 132,672 directed cells are test fixtures only. The independent replay checker derives target actions from set differences and inverse routing. Negative controls include a broken solver, corrupted actions, invalid scores and truncated matrices.

## Full-parameter ES on a single language model

```sh
python countdown.py
```

This CPU adaptation tests the estimator in [Qiu et al.](https://proceedings.mlr.press/v306/qiu26f.html) on a small arithmetic problem. It constrains format, operand order and operator vocabulary. The population perturbs all 2,382 coordinates of one FP32 parameter tensor. It maximizes exact accuracy plus a constant 0.1 format credit. The reward standard deviation uses the population divisor. An 80-step run is checkpointed every 20 generations. Output appears under `work/countdown/`. See the [complete learning curve](artifacts/countdown/countdown.json), [before and after weights](artifacts/countdown/countdown.npz) and [worker comparison](artifacts/countdown/upstream.json).

### Optional upstream parity run

The upstream repository uses its own [Academic Public License](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/LICENSE.txt). Its source, data and model files are excluded from this release. If its terms allow your use, obtain and review [the pinned worker](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/utils/worker_extension.py) and put it at `work/worker_extension.py`. Then run

```sh
python upstream_check.py
```

The script checks both the Git blob and SHA-256 before running the worker locally. It tests perturb, restore, and update on the first generation and the complete reward history and final weights over all 80 generations. The bound on each absolute error is 0.000001. The CPU adapter supplies a flat parameter to the reference worker, because its generator restarts for every tensor. The candidate population uses the same task and seeds as the local run. See the upstream [trainer](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/trainer/es_trainer.py), [z-scores](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/utils/reward_shaping.py) and [grader](https://github.com/VsonicV/es-at-scale/blob/574a9d134da1ffce2a8bb812019899e5c96b588a/es_at_scale/reward_function/countdown_grader.py). The run measures implementation parity on constrained synthetic examples. It does not estimate performance on the published Countdown distribution.

## Rebuild five checkpoints

A bounded check fits both bases, passes the scripted and learned gates, then retrains the first focal seed for five conditions. It compares all weight coordinates with [the focal tensor commitment](focal.json). It also retrains the small Countdown model. The [independent clone receipt](verification/training.json) records the tested source, package versions, hashes and verification costs. The script defaults to a new, ignored work folder and can reuse saved intermediate states.

```sh
python retrain.py
```

The sample covers independent fixed ES, shared rotating ES, terminal PG with two requests and eight symbols, credit PG, and anchored training. It costs 967,680 terminal calls including the two pilot runs plus 103,680 candidate arithmetic prompts. A tensor mismatch on a different platform can reflect numerical drift. The matrix replay separately checks the released policies without retraining.

## One-command training and replay

With the dependencies installed, run the open study with

```sh
python reproduce.py --folder work/reproduction
```

The runner binds the analysis to the study folder before drawing panel seeds. It trains or resumes both bases, the Countdown check, the pilot, tuning and focal teams, then builds an open panel, exports full weights and verifies the matrices. It writes the report under `work/reproduction/open/report/`. Interruptions can be resumed with the same command. The optional upstream worker parity test stays separate.

Use `python reproduce.py --sealed --folder work/reproduction` for the private evaluation. This reuses the focal checkpoints, samples disjoint seeds only once and writes only to `work/reproduction/sealed/` for the panel. To recompute its matrix without training, run `python replay.py --weights --sealed --study work/reproduction`. Keep this directory private. Do not run individual panel-generation commands before using the one-command path in that folder, because that would predate the analysis lock.

## From pretraining to partner replacement

```sh
python campaign.py pilot
python campaign.py tune
python campaign.py train
python campaign.py open
python evaluation.py open
python analysis.py open
python probes.py open
```

The individual commands above are available for development in a separate folder. They leave the analysis unlocked. Every command in this section takes `--folder work/study` by default. Use the same fresh folder across commands when testing changes. Training reruns the gates, resumes any matching partial checkpoints and verifies completed freezes. Each model sees one local observation. Each trajectory receives one terminal bit. The credit method buys two additional trajectories per factual one. See the [design](DESIGN.md) for the exact seed blocks, scale and comparisons.

Only the open branch uses the declared replacement seeds. Evaluation exports full FP32 tensors and tables under `work/study/open/report/`, including the 8 task, request-count and length combinations. The weights can be read with `numpy.load(..., allow_pickle=False)`. The `weights` array is indexed by seed, role (planner first), member, and flattened parameter. Each group's ordered seed list appears in `models/manifest.json`. See `lm.shapes` for tensor layout. The same base is used across methods within a family. The last layer's first three columns and biases are averaged before training jitter, then optimized normally.

## Private panel

```sh
python campaign.py sealed
python evaluation.py sealed
python analysis.py sealed
python probes.py sealed
```

This creates a new, independent replacement panel under `work/study/sealed/` after checking the focal freeze. Its seeds are drawn once and retained locally for resumption. Do not publish that directory, its reports, or an archive of the working folder. The checks establish local integrity and split discipline. They do not restrict a person with access to the machine. For a blind external evaluation keep the private folder on the evaluator's machine. The public panel becomes development data once released.

## Reading a run

A team name records the split, family, method, seed and member. Each matrix has planner rows and executor columns. Traces give the dictionary in source-symbol order, actions and hit bits before and after calibration. Preserve leading zeroes. See `evaluation.json` for the request order. A request is represented by the planner's label, the executor's context index and the required action. Circuit indices enumerate the six permutations in lexicographic order. Receiver actions use index `3 * context + symbol`. Greedy repetitions are identical. Each matrix entry is the fraction correct raised to the number of independent requests.

The main analysis uses the unanchored panel. `statistics/summary.csv` separates that group, the anchored group, each partner family and each unanchored training method. Metrics have suffixes `_lo` and `_hi` for 95% seed intervals. Per-team and per-seed rows, paired contrasts, individual matched directions, calibration controls and kernel diagnostics are alongside it. Self-play in rotating cohorts uses the same member index. `cohort` averages over all three familiar partners in both directions.

The exact horizon checks can be run alone with `python horizon.py`. They require only the standard library. See the [enumeration](artifacts/horizon.json).

## What the cost totals include

The [ledger](artifacts/cost.json) counts one pilot, tuning grid and focal grid plus the public replacement runs. For a second evaluation with the same base models and focal checkpoints, add only the new ledger's `panel` row to the first training total. Adding both `total` rows double-counts 298 runs. Each panel has its own export, analysis and diagnostic times. The [exploratory screens](artifacts/development.json), [independent retraining](verification/training.json) and single-agent Countdown prompts are separate. A terminal call counts one episode. Logical outputs count every planner symbol and executor action in every evaluated episode, including counterfactuals. The trainer batches and reuses logits, so these counts are not model forward passes. Timers include descheduling under load. Energy and host inference were unmetered.

## Additional checks after scoring

Run `python sensitivity.py` on the open release to reconstruct the matched intervals from individual directions, remove the anchor-trained focal teams and restrict both sides to the credit arm. The unanchored replacement panel always excludes anchor-trained partners. One-clue scores keep the two frozen native networks but independently replace one private clue with a draw from its marginal. This preserves the trained decoder. The numbers are achieved scores for that rule and can be lower than the best possible single-view score. These [sensitivity analyses](verification/sensitivity.json) are exploratory and use no further training.
