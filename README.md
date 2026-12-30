# MMAD-ToM

A Theory-of-Mind Framework for Stabilizing Small Language Model Debate.

Code, prompts and data files for the paper. Three small language models ("reviewers") debate a question for five
rounds. In three rounds they read each other's answers and reason about what the other two assume (PeerToM). In the
other two, a larger model (the "area chair"), which has solved the question itself, reasons about how each reviewer
reached its answer (ChairToM) and writes guidance for each of them.

We measure accuracy, how often correct answers are lost (drift) and how often incorrect answers are repaired (recovery)
in every round.

## Folders

| Folder | Content | GPUs per job |
|---|---|---|
| [`mmad_tom/`](mmad_tom) | MMAD-ToM, the proposed method | 2 |
| [`base_debate/`](base_debate) | Debate without an area chair and without Theory of Mind | 1 |
| [`without_area_chair/`](without_area_chair) | Ablation: MMAD-ToM without the area chair | 1 |
| [`without_tom/`](without_tom) | Ablation: MMAD-ToM without Theory of Mind | 2 |
| [`mmad_tom_large/`](mmad_tom_large) | MMAD-ToM with larger reviewers and a larger area chair | 4 |
| [`single_agent/`](single_agent) | Baseline: each model alone, with chain of thought and self-reflection | 1 |
| [`imad/`](imad) | Baseline: iMAD (Fan et al., arXiv 2511.11306) | 1 |
| [`stay_focused/`](stay_focused) | Baseline: Stay Focused, DRIFTPolicy (Becker et al., arXiv 2502.19559) | 1 |
| [`voting/`](voting) | One team answer per question by majority vote, the same rule for every method | 1 (CS1QA only) |
| [`stat_tests/`](stat_tests) | Paired statistical tests between two conditions | none |

Each folder works on its own and has a README with the commands. The GPU numbers are for GPUs with 80 GB of memory.

## Models

| Role | Model |
|---|---|
| Reviewer M | `mistralai/Mistral-7B-Instruct-v0.3` |
| Reviewer P | `microsoft/Phi-4-mini-instruct` |
| Reviewer Q | `Qwen/Qwen2.5-7B-Instruct` |
| Area chair | `google/gemma-3-27b-it` |
| CS1QA judge | `Qwen/Qwen3.5-9B` |
| Larger reviewers | `mistralai/Mistral-Small-24B-Instruct-2501`, `microsoft/phi-4`, `Qwen/Qwen2.5-32B-Instruct` |
| Larger area chair | `meta-llama/Llama-3.3-70B-Instruct` |

All models are served with vLLM in bf16, without quantization.

## Datasets

| Dataset | Questions | Answer | Scoring |
|---|---:|---|---|
| GSM8K, test | 1,319 | number | exact match |
| CommonsenseQA, validation | 1,221 | one of 5 options | exact match |
| CS1QA, test (cleaned subset) | 1,847 | free text | judge model |
| MMLU-Pro, test (subset) | 373 | one of up to 10 options | exact match |

For MMLU-Pro we use the 373 questions listed in `config/mmlupro_sf373_indices.txt` (positions in the full test file of
12,032 questions), the subset of Becker et al. (arXiv 2502.19559). The data files are in the `data/` folder of each
experiment. They come from the public datasets; please follow the licence of each dataset.

## Settings

| Call | Temperature | Top-p | Max. tokens |
|---|---:|---:|---:|
| Reviewers, and the models in all baselines | 0.3 | 0.9 | 2,048 (single agent on CS1QA: 1,024) |
| Area chair, first solve | 0 | 1.0 | 2,048 |
| Area chair, second and third solve | 0.7 | 0.9 | 2,048 |
| Area chair, guidance | 0.3 | 0.9 | 1,200 |
| CS1QA judge | 0 | 1.0 | 32 |

Every debate has an independent first answer (R0) and five rounds (R1–R5). Runs use the seeds 0, 1 and 2. Every model
call has its own sampling seed, computed from the run seed, the question, the round and the model.

## Metrics

With `c = 1` for a correct answer, over all reviewers and questions:

- **Accuracy, Acc(r)**: share of correct answers after round r.
- **Drift rate, DR(r)**: of the answers that were correct after round r−1, the share that is incorrect after round r.
- **Recovery rate, RR(r)**: of the answers that were incorrect after round r−1, the share that is correct after round r.

An output without a readable answer counts as incorrect. The 95% intervals come from a bootstrap over questions with
10,000 resamples.

**Team answer.** If at least two of the three reviewers give the same answer, it is the team answer. If all three
differ, one of them is picked at random with a fixed seed. See [`voting/`](voting).

## Installation

Python 3.10 or newer (the experiments used 3.12).

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r mmad_tom/code/requirements.txt      # pipeline, scoring, analysis
pip install vllm==0.31.0                           # only where the models are served
```

iMAD needs its own environment, see [`imad/README.md`](imad/README.md).

## Quick check without a GPU

Scripted stand-ins replace the models, so these commands only test the code; their numbers mean nothing.

```bash
python3 mmad_tom/tests/test_pipeline.py
python3 mmad_tom/code/gsm8k/run.py --backend mock --limit 5 --out-dir /tmp/mock_gsm8k
```

## Running the experiments

The job files are written for a Slurm cluster. They read `SCRATCH` (default `$HOME/scratch`) for models, the Python
environment (`$SCRATCH/venvs/vllm`) and temporary files; other paths can be set in `config/cluster.env`, see
`config/cluster.env.example`. Change the partition name in the `#SBATCH` lines if needed. Without Slurm, start the vLLM
servers yourself and call `code/<benchmark>/run.py` directly (`--help` lists the options).

```bash
cd mmad_tom
bash scripts/download_models.sh                       # once, with internet access
SEED=0 sbatch scripts/slurm/pilot.sbatch              # 5 questions per dataset
SEED=0 bash scripts/slurm/submit_sequential.sh        # all datasets, one after the other
```

Run `mmad_tom` first: `base_debate`, `without_area_chair` and `without_tom` copy its R0 answers, so that these
conditions start from the same answers.

Every run saves one file per question. Running the same command again continues an unfinished run.

## Baselines: differences from the published settings

The two published baselines follow their papers. So that all methods can be compared, they use our small models, our
sampling settings and our datasets. The differences are listed in [`imad/README.md`](imad/README.md) and
[`stay_focused/README.md`](stay_focused/README.md).
