# MMAD-ToM

Three small models (reviewers M, P, Q) answer a question alone and then debate for five rounds. An area chair guides
them in two of the rounds.

| Round | What happens |
|---|---|
| R0 | Each reviewer solves the question alone. |
| R1 | Peer round with PeerToM: each reviewer reads the other two answers and states what each peer assumes and where its reasoning may fail, before answering. |
| R2 | Area-chair round: each reviewer reads its own previous answer and the guidance written for it. |
| R3 | Peer round with PeerToM. |
| R4 | Area-chair round; the area chair also sees its own guidance from R2. |
| R5 | Peer round with PeerToM; these are the final answers. |

**Area chair.**
1. It solves the question twice on its own. If the two answers differ, it solves it a third time. It adopts the answer
   that two solves share, or else the latest solve. The gold answer is never used.
2. In R2 and R4 it sees its own solution and the states of all three reviewers. In one call it reasons about how each
   reviewer reached its answer (ChairToM) and writes one guidance text per reviewer. It is told not to state the final
   answer.
3. If the guidance for a reviewer is missing, the call is sampled again up to three times. After that, one call asks
   for this reviewer's guidance only.

**Peers.** A reviewer sees its peers as "Agent A" and "Agent B", in an order fixed by the seed. It sees their answer,
reasoning and confidence.

**Answers.** Each answer is read from the line where the model declares it. If a debate output has no readable answer, it is
sampled once more. An answer is never guessed from the reasoning. CS1QA answers are compared and graded by a judge model.

## Run

One job uses two 80 GB GPUs: the three reviewers (or the CS1QA judge) on the first, the area chair on the second.

```bash
bash scripts/download_models.sh                        # once, with internet access
python3 tests/test_pipeline.py                         # offline check, no GPU
SEED=0 sbatch scripts/slurm/pilot.sbatch               # 5 questions per dataset, all prompts saved
SEED=0 bash scripts/slurm/submit_sequential.sh         # full run; then SEED=1 and SEED=2
```

Without Slurm, with the model servers already running:

```bash
python3 code/gsm8k/run.py --endpoints endpoints.json --out-dir runs/full/seed0/gsm8k --seed 0
python3 code/analyze.py runs/full/seed0/gsm8k
```

`endpoints.json` has one entry per role (`M`, `P`, `Q`, `area_chair`, `judge`): `{"M": {"base_url": "http://127.0.0.1:8001/v1"}, ...}`.

## Output

`runs/<pilot|full>/seed<k>/<benchmark>/`

| File | Content |
|---|---|
| `records/<question>.json` | every output, extracted answer, confidence, score, seed and guidance text |
| `run_config.json` | models, settings and checksums of the data, prompts and code |
| `CHECK.md` | completeness check |
| `analysis/REPORT.md`, `metrics.json` | Acc, DR and RR per round with 95% intervals |

## Files

```
code/<benchmark>/     task.py (data and scoring rule), answer_extraction.py, run.py (start here)
code/mmad/            pipeline.py (rounds), prompts.py, parsing.py, client.py, leak.py, mock.py
code/analyze.py       metrics
prompts/              all prompt texts, see prompts/README.md
config/               settings per benchmark, MMLU-Pro subset
scripts/              data, model and run checks; scripts/slurm/ holds the job files
tests/                offline checks
```
