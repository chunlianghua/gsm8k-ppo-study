# GSM8K PPO Study

This repository reproduces three PPO training runs on GSM8K and the difficulty calibration used by the curriculum run. The main result is accuracy at **step 435**, using the same 1,319 test questions and the same strict `#### number` scorer for every run. See the [experiment record](docs/experiment-record.md) for the methods and measured results.

We use [veRL v0.9.1](https://github.com/verl-project/verl/releases/tag/v0.9.1) as the training framework. The [E2H-Reasoning paper and code](https://github.com/divelab/E2H-Reasoning) inspired the Gaussian curriculum; we implement the schedule here and run it with PPO. The intermediate reward is a deterministic arithmetic matcher, not a separate reward model.

## Run the experiments

Clone with `git clone --recurse-submodules <repo-url>`. For an existing checkout run `git submodule update --init --recursive`. The submodule pins the exact upstream commit.

On the 4090 server the commands use the **existing** environment at `/data4/hcl2/envs/verl-gsm8k`. No command creates or modifies an environment. The repo also defaults to the prepared GSM8K data under `/data4/hcl2/dataset/gsm8k` and the Qwen2.5-0.5B-Instruct model under `/data4/hcl2/models/Qwen/Qwen2.5-0.5B-Instruct`. See [the tested runtime](manifests/runtime.json).

```bash
./run.sh baseline
./run.sh calibrate
./run.sh e2h-g
./run.sh step-reward
```

| Command | What it does |
|---|---|
| `baseline` | PPO with the recorded random question order and final-answer reward only. |
| `calibrate` | Sample the frozen base model 16 times per question on **both** splits. The train split defines four buckets; the test split uses those same boundaries. |
| `e2h-g` | Apply Gaussian scheduling to the recorded prompt exposures. Total exposure for every question stays the same as the baseline. |
| `step-reward` | Reuse the baseline order and add intermediate arithmetic reward, capped at 0.30 per question. |

The three training commands use 435 steps, a batch of 256 prompts and one generated answer per prompt. They start from the same base model, not from a checkpoint. They share the evaluation code and keep the final checkpoint locally. `baseline-order.txt` stores the actual random order, so replay does not depend on the original server's checkpoints.

The E2H-G run uses the **included training labels** by default to reproduce the reported schedule exactly. To use new labels from your own calibration, run:

```bash
GSM8K_TRAIN_LABELS="$PWD/runs/calibrate/train/difficulty-labels.jsonl" ./run.sh e2h-g
```

Test labels never enter training. They are used only for the comparison by difficulty. After the three training runs, `./run.sh compare` reads their full step-435 validation outputs and prints accuracy, reference-step matches and final accuracy by difficulty. To use new test labels, pass `GSM8K_TEST_LABELS` to this command.

## Quick checks

```bash
./run.sh e2h-g --smoke --prepare-only  # Check data and schedule without a GPU
./run.sh step-reward --smoke          # Eight prompts, one PPO update, eight validation questions
./run.sh calibrate --smoke            # Eight questions per split
```

Use `GSM8K_GPU=1` to select another GPU. Set `GSM8K_RUN_NAME` for a repeat; an existing run folder is never overwritten. Results go under `runs/` by default, or to `GSM8K_OUTPUT_DIR`. To run several experiments on one host, use different GPUs. Each run gets its own weight-sync socket; the patch is applied to an isolated runtime copy of veRL, leaving the submodule untouched.

## Use another machine

Set `GSM8K_ENV` to an existing compatible Linux GPU environment, `GSM8K_MODEL_DIR` to the downloaded [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) model, and `GSM8K_DATA_DIR` to the prepared GSM8K folder. To prepare the original [GSM8K](https://huggingface.co/datasets/openai/gsm8k) splits with the pinned veRL preprocessor, run `GSM8K_DATA_DIR="$PWD/data/gsm8k" ./run.sh prepare-data` and use that same path for the runs. The scripts check the question indices and data fingerprints before using the manifests.

Git tracks the code, report, task order and difficulty labels. Model weights, dataset files, checkpoints, Ray logs and generated runs are not included.
