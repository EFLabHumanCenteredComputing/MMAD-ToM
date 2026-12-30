# Baseline: Stay Focused

Implementation of Becker et al., *Stay Focused: Problem Drift in Multi-Agent Debate* (arXiv 2502.19559), following the paper
and the authors' code ([Multi-Agent-LLMs/mallm](https://github.com/Multi-Agent-LLMs/mallm), commit `eeec9f5c`). The
baseline in our paper is **DRIFTPolicy**.

- **Debate.** Three agents with personas speak in turn. Each sees all messages of the previous round, the messages already
  given in this round, and the current solution. An agent that agrees keeps the current solution.
- **Vote.** After every round the agents vote for the best solution; a tie is broken at random.
- **DRIFTJudge.** After each round a judge compares the voted solutions of the previous and the current round. If the previous
  one was better, the debate has drifted.
- **Mitigation** (`--mitigation`): `policy` (a fourth agent writes feedback that all agents read in the next round),
  `regenerate` (the round is generated again), or `none` (the judge only observes).

## Models

| Role | Model |
|---|---|
| Agents | Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct, Phi-4-mini-instruct |
| DRIFTJudge and DRIFTPolicy | Qwen2.5-7B-Instruct (also one of the agents) |
| Personas | Qwen2-7B-Instruct |
| CS1QA grading | Qwen3.5-9B |

## Differences from the paper

So that the methods can be compared, some settings follow the other conditions of our study:

| Part | Here | Paper |
|---|---|---|
| Agents | three different models | one model for all agents |
| Sampling | temperature 0.3, top-p 0.9, 2,048 tokens | temperature 1.0, top-p 1.0, 1,024 tokens |
| Length | 6 rounds (R0–R5) | 7 turns |
| Task instruction | one instruction per dataset, shared by all conditions | one instruction per dataset |
| Answer line | the agents end with "Final answer: …", and this line is scored | the extracted solution is scored |
| Prompt format | one user message (the Mistral chat template does not allow two user messages in a row) | several chat messages |
| Vote | solutions numbered 0, 1, 2, as in the authors' code, because letters clash with the options of multiple-choice questions | letters in Fig. 5 |
| DRIFTPolicy input | the whole previous and current round | the last agent's view of the discussion |

Where the paper and the authors' code differ, we follow the paper:

| Part | Here and in the paper | Authors' code |
|---|---|---|
| Drift | the judge prefers the previous solution (`[[A]]`) | `[[B]]` |
| Question shown to the judge | the question | the task instruction |
| Error categories in the feedback prompt | shown | not shown |
| Visible history | one previous round | all rounds |

In R0 the second and third agent already see the earlier messages, as in the authors' code. R0 is therefore not an independent
answer of each model.

## Run

One job uses one 80 GB GPU.

```bash
python tests/smoke_test.py                             # offline check, no GPU
sbatch slurm/00_personas.sbatch                        # once: personas/<dataset>/<index>.json
SEED=0 sbatch slurm/pilot.sbatch                       # 5 questions per dataset
SEED=0 bash slurm/submit_all.sh                        # full run; then SEED=1 and SEED=2
python compute_metrics.py                              # outputs/metrics/
python show_debate.py --mitigation policy --dataset gsm8k --index 12 --full     # read one debate
```

`submit_all.sh` also queues the grading of the CS1QA answers. All settings are in `slurm/env.sh`.

## Output

`outputs/debate/<mitigation>/<dataset>/seed<k>/records/<index>.json`:

| Field | Content |
|---|---|
| `rounds[r][a]` | message of agent a in round r: text, solution, answer, whether it is correct, whether the agent agreed |
| `round_votes[r]` | solutions, votes, winner and voted answer of round r |
| `judge` | verdict of DRIFTJudge per round |
| `interventions` | feedback of DRIFTPolicy, or the discarded round |
| `voted_answer`, `voted_correct` | result of the final round |

`compute_metrics.py` reports Acc, DR and RR per agent, the accuracy of the voted answer, and the drift of the voted answer
(`FOCUS_r` = correct after round r − correct after round r−1).
