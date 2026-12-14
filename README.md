# Crossplay

**Can a trained team still solve a problem after one member is replaced?**

Crossplay is a CPU benchmark and trainer for pairs of small, open-weight language models. A planner and an executor see different clues. The team receives one score after the last action. The benchmark freezes both roles, replaces one at a time, then changes only the symbols in transit.

[Read the paper](paper/paper.pdf) · [Download LaTeX](paper/source.zip) · [Partner explorer](explorer.html) · [Training design](DESIGN.md) · [Model card](MODELS.md)

## What transferred

**Most pairs of perfect teams used different codes.** The same six codes recur across teams. For the pairs below, both native teams solved every request. Only 18.9% of matched scheduling pairs and 16.5% of matched circuit pairs used the same code. The raw column measures compatibility with an unseen partner. The final column uses the original senders' complete dictionaries. These are results from the reproducible open panel.

| Game | Native | Raw swap | One example, withheld meanings | Full dictionary |
|---|---:|---:|---:|---:|
| Scheduling | 100% | 37.1% [32.1, 42.1] | 53.8% | 100% |
| Circuit repair | 100% | 33.9% [31.4, 36.0] | 51.4% | 100% |

A perfect three-symbol sender has to use all three symbols. With both dictionaries, translating between two perfect teams is guaranteed to work. One aligned example leaves two possible dictionaries. The test scores only the two meanings the translator did not observe. Equally likely compatible completions scored 50.9% and 50.0%. The advantage was uncertain in both games, at +2.9 [−2.1, 7.7] and +1.4 [−1.6, 4.3] percentage points. Brackets show exploratory 95% intervals from resampling eight focal and five partner seed blocks. Compare [code frequencies and matched scores](artifacts/statistics/matched.json) with [all trained teams](artifacts/statistics/summary.csv).

The matched comparison covers 10,492 directed swaps in scheduling and 4,590 in circuit repair. **Including all training outcomes** changes the question. For each game, 240 focal teams faced 60 unanchored replacements in both directions.

| Game | Native | Raw swap | Gap in points | Mean worst swap | Full dictionary |
|---|---:|---:|---:|---:|---:|
| Scheduling | 84.4% | 35.5% | 49.0 | 0.0% | 78.7% |
| Circuit repair | 76.6% | 33.5% | 43.2 | 0.0% | 74.4% |

Sharing perturbations and rotating partners produced no clear improvement in raw transfer. Rotation lowered mean native accuracy. All 24 anchor-trained teams per game scored 100% with every one of 30 unseen partners trained on the same protocol. Against unanchored replacements their averages fell to 38.8% and 30.3%. The replacement groups differ in both competence and code choice.

Two [post hoc checks](verification/sensitivity.json) keep the perfect-native requirement. Excluding focal teams trained with the shared protocol left raw scores of 35.0% and 35.2%. Restricting both sides to role-level credit training gave 34.1% and 34.6%.

A separate control uses all focal teams. With only the planner’s clue, native pairs averaged 35.1% and 33.3% under independent imputation. With only the executor’s clue it scored 37.7% and 33.3%. The theoretical ceilings are 50% and 33.3%.

The models use three-word contexts and constrained outputs. These games test new partners on the original request distribution. Both the tiny vocabulary and the absence of negotiation limit how far the results generalize.

## Replay without training

Clone this repository, enter its root and run the standard-library checks with Python 3.12.

```sh
python3 games.py
python3 replay.py --write work/recomputed
python3 audit.py
```

The first command checks the solver against the referee on every request, measures the single-view ceilings and plays the two fixed conventions. The second recomputes **352,064 raw and 352,064 translated scores**, verifies every action against the recorded traces and writes the 16 wide CSVs to `work/recomputed/`. The third independently checks the primary metrics, matched swap counts and calibration baselines.

The two scripted conventions send a literal label or its cyclic shift. Rows choose the planner and columns the executor.

| Fixed fixture | Raw rows | Translated rows |
|---|---|---|
| Scheduling | (1, 0.5), (0, 1) | (1, 1), (1, 1) |
| Circuit repair | (1, 0), (0, 1) | (1, 1), (1, 1) |

For an interactive view, open [explorer.html](explorer.html) locally after cloning or downloading it. Choose the game, filter the two axes and select a square. Reverse the roles to see the other swap. The viewer works offline. Its mean is directional and follows the visible filters. The paper averages both directions.

### Reproduce the paper comparison

Open [explorer.html](explorer.html) locally and choose **Scheduling → Paper sample**. The two axes contain perfect native teams from the focal and unanchored groups. The matrix shows one direction. Its mean is **36.9%**. Reverse the roles and the mean becomes **37.4%**. Across all 10,492 distinct directions the score is **37.1%**, as in the paper. In 677 of the 5,246 cells, changing which partner plans changes the raw score. **Next raw gap** jumps to one of those cells. The matched circuit sample has no such differences.

Each filtered cell contributes one ordered pair. The comparison adds a reversed pair only if it is missing. With **All teams**, reversing the square matrix adds no pairs. Other filters describe the selected subset. The paired estimate and uncertainty calculations in the paper use the [recorded study design](DESIGN.md).

**Larger cells** shows a neighborhood around the current pair with rounded percentages. Use the arrows, Home and End, or the planner and executor selectors. Control with Home or End jumps to a corner. The readout reports the selected cell in the whole matrix. Enlarging a region leaves the sample and its averages unchanged.

### Follow one exchange

Choose **Worked example** to open a concrete failure in circuit repair, one request and one symbol. To reproduce it manually, select `main.gated.credit.301.0` as planner and `panel.product.credit.502.0` as executor. Both solve 18 of 18 requests with their original partners. The planner sends `102` for labels 0, 1, 2. The receiver expects `021`.

For target lamp 0 and wiring `012`, the planner sends 1. The receiver treats this as lamp 2 and selects input 2. The dictionary `201` maps symbol 1 to 0, so the receiver selects the correct input 0. This deliberately chosen pair goes from 0/18 to 18/18. Inspect the [complete circuit trace](artifacts/matrices/circuit-k1l1-traces.csv.gz) for every other pairing.

## Decode the released weights

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify_freeze.py
python replay.py --weights
python sensitivity.py
python -m unittest discover -v
```

The FP32 arrays include every coordinate. The [focal hashes](focal.json) were [published before scoring](https://github.com/nazeeh111/Crossplay/commit/32b09b89a4ef784a6b322f7ce87c0d66d8705bbd). Replay decodes the released weights, checks the resulting policies and recomputes the full matrix. [Five independent retraining checks](verification/training.json) include shared and independent noise, role credit, long messages and anchor training.

## Train your own teams

```sh
python reproduce.py --pilot-only --folder work/my-run
python reproduce.py --folder work/my-run
```

The first command validates fixed conventions and requires a learned swap failure with matched self-play and recovery in both games. The second resumes from those checkpoints and performs selection, training, freezing, open partner generation and evaluation. Rerun after interruption. [Reproduction instructions](REPRODUCE.md) include the smaller training check, the upstream ES comparison and private evaluation with `--sealed`.

The ES factorial crosses independent or shared weight noise with fixed or rotating partners. Sharing changes the smoothed objective and the update subspace. A projection control separates part of that effect. Additional comparisons use policy gradients with and without role-level credit, a shuffled population, random channel permutations, a shared-protocol training intervention, a one-shot coding agent and a literal protocol.

The open experiment used 358 runs and 49,489,920 team scores. The design budgets 60 additional private runs for a total of 57,784,320. The 40 development runs used 6,497,280 additional scores. The reduced Countdown run reproduced the upstream update but lost held-out accuracy, from 6/12 to 4/12. See [costs and limitations](REPRODUCE.md).

**Privacy.** The published panel is reusable development data. A new sealed run draws disjoint seeds after verifying its focal checkpoint manifest. Keep the resulting private directory outside any distribution. Neither the privately evaluated partners nor their outputs are part of the public data.

## Rebuild the paper and viewer

With the open artifacts in place, run `python paper/build_tables.py`, then `python paper/package.py`. This creates the submission archive, extracts it and compiles the enclosed `main.tex` using pdfLaTeX. The optional `--both` checks the archive with an offline Tectonic installation as well. The bibliography is included in the source.

Check the distributed explorer before rebuilding it. These commands read only the open release and use Python 3.12 and Node.js.

```sh
python3 viewer/build.py --check
node viewer/verify.js < explorer.html
node viewer/test_controls.js
```

The Python check replays the public tables and compares the complete HTML. The Node check verifies each planner, executor, dictionary, ordered action and hit against the compressed traces, plus both matched means and the one-example scores. The [controls test](viewer/test_controls.js) covers role reversal, overlapping groups, keyboard navigation, empty filters and the worked exchange. To replace the HTML after deliberate changes, run `python3 viewer/build.py`. The standalone file makes no network requests. Its embedded checksum catches accidental drift. Compare the release files independently for provenance.

The [browser test](viewer/test_browser.cjs) uses Chrome, Playwright Core and axe on an intercepted copy of the open explorer. The [workflow](.github/workflows/explorer.yml) records the tested widths and dependency versions. Browser test dependencies are optional for readers.

## Evidence

| Question | Inspect |
|---|---|
| Do both agents need the message? | [Rules](brief.md) · [Independent solver and referee](games.py) · [Fixed fixture](artifacts/fixture.json) |
| Was training gated? | [Development failures](artifacts/development.json) · [Pilot](artifacts/models/pilot.json) · [Tuning](artifacts/models/tuning.json) |
| What did each team learn? | [Model](lm.py) · [Trainer](train.py) · [Weights](artifacts/models) · [Policy tables](artifacts/policies.json) |
| What breaks on a swap? | [Matrices and traces](artifacts/matrices) · [Individual metrics](artifacts/statistics/metrics.csv) · [Seed means](artifacts/statistics/seeds.csv) |
| Does changing training help? | [Paired effects](artifacts/statistics/effects.json) · [Smoothing and repetition](artifacts/statistics/probes.json) |
| Does message length equal effective horizon? | [Finite checks](artifacts/horizon.json) · [Variance analysis](horizon.py) |
| What did the single-agent ES check reproduce? | [Countdown curve](artifacts/countdown/countdown.json) · [Reference parity](artifacts/countdown/upstream.json) |
| What did it cost? | [Open run accounting](artifacts/cost.json) · [Per-run times and reward calls](artifacts/models/runs.csv) |

Original code, synthetic examples and locally trained weights use the [MIT license](LICENSE). The [upstream ES repository](https://github.com/VsonicV/es-at-scale) has separate terms. Its implementation and data are excluded.
