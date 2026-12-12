# What the agents can observe

Each checkpoint contains separate planner and executor weights. Both agents are small next-word models trained locally. They share the vocabulary and base initialization within an architecture. There is no external corpus, language-model API or imported model checkpoint. A three-word context and a three-word action alphabet are enough for these finite games. The benchmark does not test open-ended conversation.

| Prompt | Visible fact | Next word |
|---|---|---|
| `schedule blocked two` | The planner knows slot 2 is blocked | Message |
| `schedule zero one` | The executor knows slot 0 is blocked and receives symbol 1 | Slot to book |
| `circuit target one` | The planner knows lamp 1 should light | Message |
| `circuit 210 zero` | The executor knows the wiring and receives symbol 0 | New selector setting |

The order `210` means that input 0 lights lamp 2, input 1 lights lamp 1, and input 2 lights lamp 0. The referee is the only component to receive both observations for a request. It returns one all-correct bit after the last action.

## Two architectures

The 54-word vocabulary and the synthetic pretraining generator are in [lm.py](lm.py). Each base fits 928 next-word windows for 80 updates. A gated model combines two projections by elementwise multiplication and uses 2,166 parameters. The outer-product model uses 3,942. Both have 8-dimensional embeddings. A separate feedforward model is used for the [Countdown check](REPRODUCE.md#full-parameter-es-on-a-single-language-model).

Output words are constrained to zero, one or two. We average the three corresponding readout rows and biases once before training and add independent Gaussian jitter per role and member. This removes a pretrained preference for a particular symbol. During team training each role computes logits for every possible prompt in its own alphabet. It subtracts 99% of common preferences along the observation axis and, for receivers, along the message axis. This architectural choice emerged from development pilots. It encourages dependence on the private clue, so comparing these scores to an unrestricted pretrained chat model would be misleading.

A new role receives the original prompt format. We hold out partner checkpoints and an architecture. No legal request is held out. A perfect sender can encode its entire clue as a permutation of three words. The uniform frequency of each clue in the test distribution does not imply that independently trained teams choose permutations uniformly.

## Checkpoints

`focal.json` records the SHA-256 of the little-endian FP32 tensor of every focal run. The first axis indexes the role with the planner first, the second indexes three cohort members and the third the parameter layout given by `lm.shapes`. Each NPZ group adds a leading training-seed axis. Final weights include the entire vocabulary head, including entries that never affect the restricted readout. The full local training state includes optimizer moments and random state every 30 steps. Only public model arrays and score data belong in the public release.

The shared ES intervention copies a direction across two networks with the same parameter layout. A fixed pair consequently receives the same update in both roles. It does not share a single parameter vector. Under rotation the optimizers follow the members. The private evaluator uses the same focal weights, freshly generated partners and the same task support. The checksum verifies local integrity. An evaluator must separately control who has access to the private files.

## Uses and limits

Use the raw matrix for compatibility, the two-perfect-team subset to isolate a protocol failure, and the translated matrix to estimate recoverability with privileged examples. Full alignment needs the replacement's original sender. It may be unavailable after deployment. The simulated selector has no real hardware interface. The agents accept enumerated words only and have no execution tools.
