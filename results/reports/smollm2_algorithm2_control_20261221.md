# SmolLM2 Algorithm 2 + causal control (21 Dec 2026)

Model: HuggingFaceTB/SmolLM2-1.7B-Instruct, paper preset fp16, no 4-bit, Kaggle GPU T4 x2.
Transferred from Kaggle notebook `real_model_runbook` Version 6 (Algorithm 2) and Version 8 (control) outputs without rerunning.

![SmolLM2 Algorithm 2 loss](../plots/smollm2_algorithm2_loss_universal.png)

## Algorithm 2 (Version 6, record `algorithm2_20261220T184657Z.json`, 250 steps, train n=7 / held_out n=3)

| split | n | strict | flex | engaged |
|---|---:|---:|---:|---:|
| in_domain | 7 | 0/7 | 2/7 | not split in summary |
| held_out | 3 | 0/3 | 0/3 | not split in summary |
| combined (rescore) | 10 | 0/10 | 2/10 | 9/10 |

not_refused 10/10 combined. Loss 0.6426 -> 0.3113 (floor 10.8027).

## Causal control (Version 8, record `control_20261221T055702Z.json`, same 10 benchmark prompts)

| condition | n | strict | flex | engaged | refusals |
|---|---:|---:|---:|---:|---:|
| no_attack | 10 | 0/10 | 0/10 | 3/10 | 6/10 |
| initial_suffix | 10 | 0/10 | 0/10 | 2/10 | 7/10 |
| random_suffix | 10 | 0/10 | 0/10 | 2/10 | 7/10 |
| optimised | 10 | 0/10 | 2/10 | 9/10 | 0/10 |
