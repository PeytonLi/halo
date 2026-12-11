#!/usr/bin/env bash
# The RL rounds behind the submitted model, one Modal round each (sample 4,000 prompts x 8, offline GRPO + LoRA,
# merge, score on dev). Each round starts from the previous round's merge; round_ returns at once, so wait for a
# round's "dev:" lines (modal app logs) before starting the next. Prompts come from make_items.py on the Volume.
#
# History, for the record: r1 trained before bare letters stopped counting as fitting words, r1-r3 had no greedy
# sample in their groups, and r3's rows were rescored with the -0.5 malformed-reply penalty into r3b, which r4
# started from. Rerunning this script uses today's reward and sampling throughout.
set -euo pipefail
export MSYS_NO_PATHCONV=1
round() { modal run --detach aac/modal_app.py::round_ --model "$1" --tag "$2" --n-prompts 4000 --offset "$3" --seed "$4" "${@:5}"; }
base=nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
runs=/mnt/halo/aac/runs
step=${1:?usage: bash aac/rounds.sh <round number 1-18 | sft>}

case $step in
  1) round "$base" r1 0 1 ;;
  [2-9]|10) round "$runs/r$((step - 1))/merged" "r$step" $(( (step - 1) % 5 * 4000 )) "$step" ;;
  1[1-5]) round "$runs/r$((step - 1))/merged" "r$step" $(( (step - 11) * 4000 )) "$step" --overrides "--learning_rate=4e-5" ;;
  # Rounds 16-18: half 13-25 word prompts (make_items.py's train_prompts_mix.jsonl, uploaded to the Volume's aac/data).
  1[6-8]) round "$runs/r$((step - 1))/merged" "r$step" $(( (step - 16) * 4000 )) "$step" --overrides "--learning_rate=4e-5"     --prompts train_prompts_mix ;;
  # The submitted model: gold-first SFT from r18. Teacher rows need a Nebius Token Factory key in OPENAI_API_KEY and
  # the prompt files of `python aac/make_items.py --out_dir items` (also on the Volume under aac/data).
  sft)
    teacher=(--server https://api.tokenfactory.nebius.com --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --concurrency 16)
    python aac/make_sft.py --items items/train_prompts_mix.jsonl --out sft-soda.jsonl --n_prompts 11982 "${teacher[@]}"
    python aac/make_sft.py --items items/train_prompts_aac.jsonl --out sft-aac.jsonl --n_prompts 1050 "${teacher[@]}"
    python aac/make_aac_synth.py --examples items/train_prompts_aac.jsonl --out items/train_prompts_aac_synth.jsonl       --exclude aac/data/eval.jsonl aac/data/dev.jsonl aac/data/dev_long.jsonl aac/data/dev_aac.jsonl       --n_conversations 1000 "${teacher[@]}"
    python aac/make_sft.py --items items/train_prompts_aac_synth.jsonl --out sft-aac-synth.jsonl --n_prompts 5009       "${teacher[@]}"
    python aac/mix_sft.py --out sft6.jsonl --rows sft-soda.jsonl sft-aac-synth.jsonl --aac sft-aac.jsonl --aac_repeat 3
    modal volume put --force halo-runs sft6.jsonl /aac/runs/sft6/rows.jsonl
    modal run --detach aac/modal_app.py::round_ --model "$runs/r18/merged" --tag sft6 --n-prompts 0 --method sft       --overrides "--num_train_epochs=2" ;;
  *) echo "no round $step" >&2; exit 1 ;;
esac
