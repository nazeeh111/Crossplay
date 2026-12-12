# Crossplay

**How well does a team work after replacing its planner or executor?**

Crossplay tests two small open-weight language models on scheduling and simulated circuit repair. Each sees a different clue. The planner sends a message, the executor acts and the team receives one binary score at the end. A frozen swap measures transfer. Translating between the two senders’ dictionaries measures how much of the loss the channel explains.

## Try the two-convention fixture

Run from the repository root with Python 3.12. No packages, account or model download are needed for this check.

```sh
python3 games.py
python3 coding_agent.py
```

Every legal observation pair is scored. Rows select the planner convention and columns the executor convention. The two conventions send the literal label or its cyclic shift.

| Game | Raw scores by row | Translated scores by row | Best possible with either clue alone |
|---|---|---|---|
| Scheduling | (1, 0.5), (0, 1) | (1, 1), (1, 1) | 1/2 |
| Circuit repair | (1, 0), (0, 1) | (1, 1), (1, 1) | 1/3 |

Inspect the [messages and actions](artifacts/fixture.json) or read the [rules](brief.md). These are scripted controls. Perfect teams in both games must send a permutation of three symbols. Access to both complete dictionaries guarantees recovery for any two perfect teams.

## Train the pilot

The trainer uses CPU PyTorch and initializes from local synthetic next-word pretraining. No external weights are required.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python campaign.py pilot
```

The pilot checks both the fixed conventions and a learned swap with matched perfect self-play. A failed pilot stops the campaign. Runs use three independent weight vectors per role, fixed or rotating partners, and a common budget measured in terminal score calls. Checkpoints under `work/` include optimizer and random-number state. Rerun a command after interruption. Use a fresh directory such as `--folder work/new` after changing the trainer.

[Reproduction guide](REPRODUCE.md) · [Study design](DESIGN.md) · [Model](lm.py) · [Trainer](train.py) · [Campaign](campaign.py) · [Swap and translation rules](scoring.py) · [MIT license](LICENSE)
