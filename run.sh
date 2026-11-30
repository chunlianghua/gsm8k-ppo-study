#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream="$root/third_party/verl"
version=1876b06d0a3e4e71e06230be10af14492ca8a75b
envdir=${GSM8K_ENV:-/data4/hcl2/envs/verl-gsm8k}
data=${GSM8K_DATA_DIR:-/data4/hcl2/dataset/gsm8k}
model=${GSM8K_MODEL_DIR:-/data4/hcl2/models/Qwen/Qwen2.5-0.5B-Instruct}
runs=${GSM8K_OUTPUT_DIR:-$root/runs}
gpu=${GSM8K_GPU:-0}

usage() {
    printf '%s\n' 'Usage: ./run.sh {baseline|calibrate|e2h-g|step-reward} [--smoke] [--prepare-only]' \
        'Helpers: ./run.sh prepare-data | ./run.sh compare' \
        'Set GSM8K_ENV, GSM8K_DATA_DIR, GSM8K_MODEL_DIR and GSM8K_GPU as needed.'
}
mode=${1:---help}
if [[ "$mode" == -h || "$mode" == --help ]]; then usage; exit 0; fi
shift
smoke=()
prepare_only=0
for option in "$@"; do
    case "$option" in
        --smoke) smoke=(--smoke) ;;
        --prepare-only) prepare_only=1 ;;
        *) usage; exit 2 ;;
    esac
done
case "$mode" in
    baseline|e2h-g|step-reward) ;;
    calibrate|prepare-data|compare)
        if ((prepare_only)); then usage; exit 2; fi
        if [[ "$mode" != calibrate && ${#smoke[@]} -gt 0 ]]; then usage; exit 2; fi
        ;;
    *) usage; exit 2 ;;
esac

[[ -x "$envdir/bin/python" ]] || { echo "Set GSM8K_ENV to an existing compatible environment" >&2; exit 2; }
[[ "$(git -C "$upstream" rev-parse --show-toplevel 2>/dev/null || true)" == "$upstream" ]] || {
    echo 'Initialize veRL with: git submodule update --init --recursive' >&2
    exit 2
}
[[ "$(git -C "$upstream" rev-parse HEAD)" == "$version" ]] || { echo "Expected veRL $version" >&2; exit 2; }
export PATH="$envdir/bin:$PATH" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$upstream:$root/rewards"
data=$(realpath -m "$data")
model=$(realpath -m "$model")
runs=$(realpath -m "$runs")

if [[ "$mode" == prepare-data ]]; then
    [[ ! -e "$data/train.parquet" && ! -e "$data/test.parquet" ]] || {
        echo 'Prepared splits already exist; choose a new GSM8K_DATA_DIR to download again.' >&2
        exit 2
    }
    mkdir -p -- "$data"
    exec python "$upstream/examples/data_preprocess/gsm8k.py" --local_save_dir "$data"
fi
if [[ "$mode" == compare ]]; then
    exec python "$root/scripts/compare.py" --data-dir "$data" --runs "$runs" \
        --test-labels "${GSM8K_TEST_LABELS:-$root/manifests/difficulty-test.jsonl}"
fi
[[ -s "$data/train.parquet" && -s "$data/test.parquet" ]] || {
    echo 'GSM8K train.parquet and test.parquet are required; see prepare-data in the README.' >&2; exit 2;
}
if ((!prepare_only)); then
    [[ -s "$model/config.json" ]] || { echo "Base model missing at $model" >&2; exit 2; }
fi

name="$mode"
if ((${#smoke[@]})); then name="smoke-$name"; fi
name=${GSM8K_RUN_NAME:-$name}
[[ "$name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || exit 2
run="$runs/$name"
mkdir -p -- "$runs"
mkdir -- "$run" || { echo "Run already exists: $run (use a new GSM8K_RUN_NAME)" >&2; exit 2; }
trap 'rc=$?; printf "%s\n" "$rc" >"$run/exit-code"' EXIT

if [[ "$mode" == calibrate ]]; then
    export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
    mkdir -- "$run/train" "$run/test"
    train_boundaries=()
    if ((${#smoke[@]})); then
        train_boundaries=(--boundaries "$root/manifests/difficulty-train.json")
    fi
    python "$root/scripts/calibrate.py" train --data-dir "$data" --model "$model" --out "$run/train" \
        "${train_boundaries[@]}" "${smoke[@]}" 2>&1 | tee "$run/train.log"
    python "$root/scripts/calibrate.py" test --data-dir "$data" --model "$model" --out "$run/test" \
        --boundaries "$run/train/difficulty-summary.json" "${smoke[@]}" 2>&1 | tee "$run/test.log"
    exit 0
fi

# The published-run labels make the original curriculum reproducible independently of fresh sampling.
labels=${GSM8K_TRAIN_LABELS:-$root/manifests/difficulty-train.jsonl}
python "$root/scripts/schedule.py" "$mode" --data-dir "$data" --out "$run" --labels "$labels" "${smoke[@]}"
if ((prepare_only)); then exit 0; fi

# Make an isolated copy rather than changing the pinned submodule.
runtime="$run/verl-runtime"
mkdir -- "$runtime"
git -C "$upstream" archive "$version" verl | tar -xf - -C "$runtime"
(cd "$runtime" && git apply "$root/patches/ipc-namespace.patch")
export PYTHONPATH="$runtime:$root/rewards"
export GSM8K_RUN_DIR="$run"
VERL_ZMQ_JOB_NAMESPACE=$(python -c 'from uuid import uuid4; print(uuid4().hex[:12])')
export VERL_ZMQ_JOB_NAMESPACE
export RAY_TMPDIR="/tmp/g8k-$VERL_ZMQ_JOB_NAMESPACE"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

args=(
    +ray_kwargs.ray_init.address=local
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$PYTHONPATH"
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_ZMQ_JOB_NAMESPACE=$VERL_ZMQ_JOB_NAMESPACE"
    "++ray_kwargs.ray_init.runtime_env.env_vars.GSM8K_RUN_DIR=$run"
    "data.train_files=$run/train.parquet" "data.val_files=$data/test.parquet" data.shuffle=False
    data.train_batch_size=256 data.max_prompt_length=1024 data.max_response_length=512
    "actor_rollout_ref.model.path=$model" "critic.model.path=$model"
    algorithm.adv_estimator=gae algorithm.use_kl_in_reward=True algorithm.kl_ctrl.kl_coef=0.001
    actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.entropy_coeff=0.001
    actor_rollout_ref.actor.ppo_mini_batch_size=64 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GSM8K_VLLM_MEMORY:-0.30}"
    actor_rollout_ref.rollout.val_kwargs.temperature=0 actor_rollout_ref.rollout.val_kwargs.do_sample=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 actor_rollout_ref.ref.fsdp_config.param_offload=True
    critic.optim.lr=1e-5 critic.ppo_micro_batch_size_per_gpu=2
    'trainer.logger=["console"]' trainer.n_gpus_per_node=1 trainer.nnodes=1
    trainer.project_name=gsm8k-ppo-study "trainer.experiment_name=$name"
    trainer.val_before_train=True trainer.total_epochs=15 trainer.resume_mode=disable
    trainer.total_training_steps=435 trainer.test_freq=10 trainer.save_freq=10
    trainer.max_actor_ckpt_to_keep=1 trainer.max_critic_ckpt_to_keep=1
    "trainer.default_local_dir=$run/checkpoints" "trainer.validation_data_dir=$run/validation"
)
if [[ "$mode" == step-reward ]]; then
    args+=(actor_rollout_ref.rollout.agent.default_agent_loop=step_reward_agent
           "actor_rollout_ref.rollout.agent.agent_loop_config_path=$root/rewards/agent.yaml")
fi
if ((${#smoke[@]})); then
    args+=(data.train_batch_size=8 data.val_max_samples=8
           actor_rollout_ref.actor.ppo_mini_batch_size=8 critic.ppo_mini_batch_size=8
           trainer.total_training_steps=1 trainer.total_epochs=1 trainer.val_before_train=False
           trainer.test_freq=1 trainer.save_freq=-1)
fi
cd "$runtime"
python -m verl.trainer.main_ppo --cfg job --resolve "${args[@]}" >"$run/resolved-config.yaml"
python -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$run/train.log"
