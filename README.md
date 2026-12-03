# GSM8K PPO Study: Can a small language model get better at math?

This study asks two questions: Does a model learn more if it sees easier problems earlier? Does it learn more if it gets credit for a correct calculation even when it misses the final answer? We test each idea separately on **GSM8K**, a collection of grade-school math word problems. All three runs start from the same Qwen2.5-0.5B-Instruct model and use [veRL](https://github.com/verl-project/verl) to train it with Proximal Policy Optimization (PPO).

| Training run | What changes from the baseline? | Final test accuracy |
|---|---|---:|
| Random PPO (baseline) | Random question order; reward only for a correct final answer in the requested format. | 681 / 1,319 (51.63%) |
| Easy-to-hard PPO (E2H-G) | Same questions, same number of appearances per question, same reward. Easier questions appear more often early and harder ones later. | 713 / 1,319 (54.06%) |
| Step-reward PPO | Same question order as the baseline. A correct intermediate calculation can also earn credit. | 720 / 1,319 (54.59%) |

These are final results at **step 435**, not the best scores seen during training. Each configuration was run once. The curriculum adapts the Gaussian schedule from [E2H-Reasoning](https://github.com/divelab/E2H-Reasoning) to PPO. The [full experiment report (in Chinese)](docs/experiment-record.md) explains the methods, gives worked examples, and breaks down the results by difficulty.

### One problem, two ways to give feedback

A wallet costs $100. Betty has saved half the price. Her parents give her $15 and her grandparents give her twice that amount. How much more does she need?

Suppose the model writes: `100/2=50. 2*15=30. The answer is 5.` The number is right, but the prompt asked for `#### 5`. During training, the baseline gives **0**; the step-reward run gives **0.30** for the two matching calculations. If the same response ends with `#### 5` instead, the scores are **1.00** and **1.30**. These are task rewards, before PPO's KL penalty. At test time **both models use the same final-answer rule**: intermediate credit never inflates test accuracy.

## 1. Get the code and choose your paths

The walkthrough uses Bash on Linux and one NVIDIA GPU. The reported runs used a **24 GB RTX 4090** on x86-64 Linux. You will need Git, network access for the first downloads, and a GPU driver compatible with the CUDA version of your PyTorch installation (CUDA 13.0 in the tested setup). Run the blocks in order in the **same shell**, starting here:

```bash
git clone --recurse-submodules https://github.com/chunlianghua/gsm8k-ppo-study.git
cd gsm8k-ppo-study
export GSM8K_DATA_DIR="$PWD/data/gsm8k"
export GSM8K_MODEL_DIR="$PWD/models/Qwen2.5-0.5B-Instruct"
export GSM8K_GPU=0
nvidia-smi
```

The submodule is a pinned copy of veRL. If you already cloned without it, run `git submodule update --init --recursive`.

## 2. Prepare the Python environment

**Already have a compatible veRL environment?** Activate it, run `export GSM8K_ENV="$(python -c 'import sys; print(sys.prefix)')"`, and skip to the GPU check below. Compare versions with the [tested runtime](manifests/runtime.json).

**Starting fresh on an RTX 4090?** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. These commands create an isolated Python 3.12 environment under the clone, use veRL's pinned dependencies for FSDP training and vLLM sampling, and install the FlashAttention build used on the 4090. The wheel below is specific to Linux x86-64, Python 3.12 and PyTorch 2.11 / CUDA 13.0. For a different stack, use [veRL's installation guide for this version](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/docs/start/install.rst) and the existing-environment route above.

```bash
export GSM8K_ENV="$PWD/.venv"
uv venv --python 3.12 "$GSM8K_ENV"
uv export --project third_party/verl --frozen --no-dev --extra fsdp --extra vllm \
  --no-emit-project --no-emit-package flash-attn --format pylock.toml \
  --output-file "$GSM8K_ENV/pylock.toml" >/dev/null
uv pip install --python "$GSM8K_ENV/bin/python" --no-deps -r "$GSM8K_ENV/pylock.toml"
uv pip install --python "$GSM8K_ENV/bin/python" --no-deps -e third_party/verl
wheel=flash_attn-2.8.4+20260610.cu130torch2110cxx11abitrue.fb02fc.sm80sm89sm90sm100-cp312-cp312-linux_x86_64.whl
uv pip install --python "$GSM8K_ENV/bin/python" --no-deps \
  "https://github.com/Luosuu/flash-attention3-wheels/releases/download/v0.0.5/${wheel}#sha256=ebb89820d634817a853a0099d62d3506c39b26a18ce20be25a41994b13ab7166"
```

**Check the environment before downloading the data.** This should print your GPU name and PyTorch version. If it fails, fix the environment before starting a training run.

```bash
CUDA_VISIBLE_DEVICES="$GSM8K_GPU" "$GSM8K_ENV/bin/python" - <<'PY'
import torch, vllm, verl
from flash_attn import flash_attn_func
assert torch.cuda.is_available(), "PyTorch cannot see a CUDA GPU"
q = torch.randn(1, 24, 4, 64, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(flash_attn_func(q, q, q, causal=True)).all().item()
print(torch.cuda.get_device_name(0), torch.__version__)
PY
```

## 3. Download the inputs and run one update

```bash
"$GSM8K_ENV/bin/hf" download Qwen/Qwen2.5-0.5B-Instruct --local-dir "$GSM8K_MODEL_DIR"
./run.sh prepare-data
./run.sh step-reward --smoke
```

`prepare-data` downloads GSM8K and writes `train.parquet` (7,473 problems) and `test.parquet` (1,319). Skip it on subsequent runs with those same files. The smoke test uses **8 training problems, one PPO update and 8 test problems**. It exercises generation, scoring, training and evaluation without starting a full experiment.

```bash
cat runs/smoke-step-reward/exit-code         # 0 means the run finished successfully
wc -l runs/smoke-step-reward/validation/1.jsonl   # 8 evaluated responses
head -n 1 runs/smoke-step-reward/validation/1.jsonl
```

In that first record, compare `output` (the model's answer), `gts` (the expected answer) and `score` (0 or 1). Even eight wrong answers can be a successful smoke test: you are checking that the pipeline works, not measuring model quality. For sampling or training errors, see `runs/smoke-step-reward/train.log`. Runs never overwrite an existing directory; to repeat the check, use `GSM8K_RUN_NAME=smoke-retry ./run.sh step-reward --smoke` and inspect `runs/smoke-retry/` instead.

## 4. Reproduce the comparison

Only start these when you want the full GPU runs. Execute them one at a time on the same GPU:

```bash
./run.sh baseline
./run.sh e2h-g
./run.sh step-reward
./run.sh compare
```

Each training command starts again from the original model and runs **435 updates × 256 prompts**. The fourth command does not train: it reads `runs/{baseline,e2h-g,step-reward}/validation/435.jsonl` and prints the comparison for all 1,319 test questions. Use those default run names for this workflow. Compare the results with the table at the top.

**Difficulty calibration is optional.** The repository already includes the train and test difficulty labels used in the report. To see how they were made, run `./run.sh calibrate --smoke` for eight questions per split. The full `./run.sh calibrate` instead generates 16 answers per question on both splits (140,672 answers). Only the training labels determine the curriculum; test labels are for analysis. To run a fresh comparison with your own labels, use a separate output directory:

```bash
# Only after completing ./run.sh calibrate in the default runs/ directory:
export GSM8K_TRAIN_LABELS="$PWD/runs/calibrate/train/difficulty-labels.jsonl"
export GSM8K_TEST_LABELS="$PWD/runs/calibrate/test/difficulty-labels.jsonl"
export GSM8K_OUTPUT_DIR="$PWD/runs/fresh-labels"
# Now repeat the four commands at the start of this section.
```

## Where to read the code

| If you want to understand… | Start here |
|---|---|
| How a problem gets its difficulty label | [Calibration script](scripts/calibrate.py) |
| How the same problems are reordered from easy to hard | [Curriculum scheduler](scripts/schedule.py) and the [recorded baseline order](manifests/baseline-order.txt) |
| Which written calculations count, and where their rewards go | [Arithmetic matcher](rewards/step_match.py) and its [veRL integration](rewards/step_agent.py) |
| What the actor and critic train on | [Shared experiment settings](run.sh) and the [upstream veRL trainer](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer) |
| How the final table is computed | [Evaluation script](scripts/compare.py) |
