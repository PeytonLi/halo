# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal
- Team lead: @PeytonLi
- Branch of the public fork that holds the final code: work

## What changed and why

People who type on an AAC device with switches, eye gaze or one finger spell out every letter. This post-trains
Nemotron 3.5 Bolt E4B, small enough to run on a tablet, to turn the first letters of a sentence into five ranked
guesses of the full sentence given the conversation so far, and to guess again when the user adds the sentence's
longest word. Training is Halo's offline GRPO with LoRA (`scripts/training/grpo/offline.py`,
`aac/offline-grpo-bolt-e4b-aac-lora.yaml`), run in rounds on Modal: the current model samples 8 replies per SODA
dialogue turn, `aac/task.py` scores each one, and Halo trains on the scored groups. The reward pays for the right
sentence, for the closest guess's word overlap and for guesses that fit the initials, and gives -0.5 for a
malformed reply. Each group includes the greedy reply, the one users see.

## Result

Share of held-out sentences found (in the top 5 from the initials, or from the initials plus the longest word):
**7.8% for the base model, 21.1% after training.** Mean of seeds 0, 1 and 2, 1,000 of 3,067 held-out items per seed,
greedy, thinking off, vLLM 0.32.0 on 1x H100.

- Found, AAC-user turns (AACConversations test): 16.7% -> 31.6%
- Found, SODA test, 3-12 words: 8.3% -> 30.1%
- Found, SODA test, 13-25 words: 0.0% -> 1.6%
- Top-1 from initials: 2.1% -> 7.3%; top-5 from initials: 3.4% -> 9.6%; top-5 with keyword: 7.0% -> 19.8%
- Replies in the five-line format: 100.0% -> 100.0%; guesses that fit the initials: 22.0% -> 91.9%
- Keystroke savings: -29.7% -> -15.6% (still negative)
- GSM8K test, 300 problems: 92.0% -> 93.3%

## How to reproduce

```bash
# serve the model first: vllm serve <model> --max-model-len 4096   (VLLM_SERVER_URL defaults to http://localhost:8000)
python aac/eval.py --seed 0      # then --seed 1 and --seed 2
```

One H100, about 5 minutes per model including the model load. Training: `bash aac/rounds.sh <n>` for rounds 1 to 18
on Modal, each round about an hour on one H100.

## What it builds on

- [allenai/soda](https://huggingface.co/datasets/allenai/soda): train, dev and SODA eval sentences
- [willwade/AACConversations](https://huggingface.co/datasets/willwade/AACConversations): AAC-user eval turns
- [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16): base model

## Limits

Sentences of 13 to 25 words are almost never found, even after three rounds with half long prompts. Keystroke savings stay negative, because a miss means typing
the whole sentence after the initials and keyword. A much larger model (DeepSeek V4.1 Flash) still does better.
English only, and the AAC turns are simulated; no AAC user has tried the model.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PeytonLi, 2026-12-09
