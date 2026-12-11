# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius
- Team lead: @PeytonLi
- Branch of the public fork that holds the final code: work

## What changed and why

People who type on an AAC device with switches, eye gaze or one finger spell out every letter. This post-trains
Nemotron 3.5 Bolt E4B, small enough to run on a tablet, to turn the first letters of a sentence into five ranked
guesses of the full sentence given the conversation so far, and to guess again when the user adds the sentence's
longest word. Two Halo stages, LoRA on one H100 on Modal: 18 rounds of offline GRPO
(`scripts/training/grpo/offline.py`) where the model samples 8 replies per SODA turn and `aac/task.py` scores them,
then SFT (`scripts/training/sft.py`, `aac/sft-bolt-e4b-aac-lora.yaml`) on gold-first answers: the true sentence
first, then four fitting alternatives from a teacher (DeepSeek V4.1 Flash on Nebius). The SFT set covers SODA
turns, AACConversations train-split turns and fresh AAC conversations the teacher wrote, because RL alone only
learns from the prompts where its own samples happen to hit.

## Result

Share of held-out sentences found (in the top 5 from the initials, or from the initials plus the longest word):
**7.8% for the base model, 54.2% after training.** Mean of seeds 0, 1 and 2, 1,000 of 3,067 held-out items per seed,
greedy, thinking off, vLLM 0.32.0 on 1x H100.

- Found, AAC-user turns (AACConversations test): 16.7% -> 66.6%
- Found, SODA test, 3-12 words: 8.3% -> 63.6%; 13-25 words: 0.0% -> 32.7%
- Top-1 from initials: 2.1% -> 30.3%; top-5 from initials: 3.4% -> 34.9%; top-5 with keyword: 7.0% -> 51.0%
- Replies in the five-line format: 100.0% -> 99.9%; guesses that fit the initials: 22.0% -> 92.2%
- Keystroke savings: -29.7% -> 21.0%
- GSM8K test, 300 problems: 92.0% -> 94.3%
- Eval items sharing no 8-word run with any train text: 8.7% -> 54.6%

Against frontier models on the same items (Nebius): DeepSeek V4.1 Flash finds 33.2%. On the same 300 items, Kimi
K3.1 Pro with thinking finds 59.0% against 55.3% (a tie within the 95% interval) and gets the top-1 guess right
25.0% of the time against 32.7%, with 1,454 output tokens per answer against 69.

## How to reproduce

```bash
# serve the model first: vllm serve <model> --max-model-len 4096   (VLLM_SERVER_URL defaults to http://localhost:8000)
python aac/eval.py --seed 0      # then --seed 1 and --seed 2
```

One H100, about 5 minutes per model including the model load. Training on Modal: `bash aac/rounds.sh <n>` for RL
rounds 1 to 18, then `bash aac/rounds.sh sft`, which builds the teacher data and runs the SFT stage.

## What it builds on

- [allenai/soda](https://huggingface.co/datasets/allenai/soda): train, dev and SODA eval sentences
- [willwade/AACConversations](https://huggingface.co/datasets/willwade/AACConversations): AAC train and dev turns
  (train split), AAC eval turns (test split)
- [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16): base model
- deepseek-ai/DeepSeek-V4.1-Flash-1017 on Nebius Token Factory: teacher for the SFT alternatives and the synthetic
  AAC conversations

## Limits

Part of the long-sentence score is learned SODA phrasing. Kimi K3.1 Pro still finds more AAC-user sentences. The
SFT data comes from one teacher. English only, the AAC turns are model-written, and no AAC user has tried the
model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PeytonLi, 2026-12-09
