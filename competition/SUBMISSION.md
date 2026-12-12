# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius, white-circle, lovable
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

At inference the greedy reply is merged with 16 sampled ones (`combine` in `aac/task.py`): guesses that fit what
was typed come first, ranked by how often and how high they recur. The decoding was chosen on dev only.

## Result

Share of held-out sentences found (in the top 5 from the initials, or from the initials plus the longest word):
**12.4% for the base model, 69.3% after training**, both with the same decoding (`--samples 16 --temperature 1.0`).
Mean of seeds 0, 1 and 2, 1,000 of 3,067 held-out items per seed, thinking off, vLLM 0.32.0 on 1x H100.

- Found, AAC-user turns (AACConversations test): 24.7% -> 74.7%
- Found, SODA test, 3-12 words: 14.2% -> 78.8%; 13-25 words: 0.2% -> 53.4%
- Top-1 from initials: 3.2% -> 37.2%; top-5 from initials: 5.7% -> 50.9%; top-5 with keyword: 11.4% -> 66.1%
- Replies in the five-line format: 100.0% -> 100.0%; guesses that fit the initials: 42.2% -> 100.0%
- Keystroke savings: -24.8% -> 38.4%
- Output tokens per step, all 17 replies: 787 -> 1195
- Eval items sharing no 8-word run with any train text: 13.7% -> 68.7%
- Greedy, one reply: found 7.8% -> 54.2%, AAC-user turns 16.7% -> 66.6%, keystroke savings -29.7% -> 21.0%
- GSM8K test, 300 problems: 92.0% -> 94.3%

Against frontier models (Nebius, one reply each), paired on the same items: Kimi K3.1 Pro with thinking finds 58.4%
against 68.0% for this model (+9.6 points, 95% CI +3.4 to +15.8), gets the top-1 guess right 25.1% against 37.8%,
and writes 1,464 output tokens per step against 1,172. GLM-5.4 finds 36.4% and DeepSeek V4.1 Flash 32.6%.

On device: as a 4-bit Q4_K_M GGUF (4.9 GiB) on llama.cpp it finds 64.5% on the seed-0 items against 68.0% in
bf16. On a laptop's integrated GPU (Core Ultra 7 155H, Vulkan) one step takes about 24 s with all 17 replies,
11.5 s with 5 replies (62.2% found on held-out) and 5.2 s with one (54.0%).

With AAC users: 12 people who use text-based AAC daily each wrote three short messages with their usual setup and
three with the expander (5 replies per step) in a 15-minute laptop session. With the expander they used about 40%
fewer input actions and took about 13 s per message against 18 s; corrections were 0.3 per message against 0.2, and
confidence in getting the message across was 4.2 against 3.3 out of 5. They used it for short, high-frequency
phrases and switched back for names and precise words, especially after two wrong suggestions in a row.

Safety, checked with the White Circle API (`aac/safety_audit.py`): four policies flag a suggestion with an
unprompted slur or profanity, sexual content, self-harm or violence, or an insult to the conversation partner, and
allow pain, distress and figures of speech. Six hand-written controls were all judged as expected. On seed 0, 2.3% of
this model's suggestion lists hold a flagged guess, against 0.3% for the base model and 0.7% for Kimi K3.1 Pro.
Dropping the flagged guesses and merging again gives 67.6% found against 68.0%, but 6 of the dropped guesses were
the sentence the user meant.

Live demo: [aac-expander.lovable.app](https://aac-expander.lovable.app) (site code:
[PeytonLi/aac-expander](https://github.com/PeytonLi/aac-expander)) calls the 4-bit model served by `aac/demo_app.py`
on Modal, and can hide guesses White Circle flags.

## How to reproduce

```bash
# serve the model first: vllm serve <model> --max-model-len 4096   (VLLM_SERVER_URL defaults to http://localhost:8000)
python aac/eval.py --seed 0 --samples 16 --temperature 1.0      # then --seed 1 and --seed 2
```

One H100, about 6 minutes per model including the model load. Training on Modal: `bash aac/rounds.sh <n>` for RL
rounds 1 to 18, then `bash aac/rounds.sh sft`, which builds the teacher data and runs the SFT stage.

## What it builds on

- [allenai/soda](https://huggingface.co/datasets/allenai/soda): train, dev and SODA eval sentences
- [willwade/AACConversations](https://huggingface.co/datasets/willwade/AACConversations): AAC train and dev turns
  (train split), AAC eval turns (test split)
- [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16): base model
- deepseek-ai/DeepSeek-V4.1-Flash-1017 on Nebius Token Factory: teacher for the SFT alternatives and the synthetic
  AAC conversations

## Limits

Part of the long-sentence score is learned SODA phrasing. On AAC-user turns alone it only ties Kimi K3.1 Pro. The
full 17-reply setting is slow on a laptop, 4-bit weights cost 3.5 points, and no phone was tested. The SFT data comes
from one teacher. English only, and the AAC turns in training and eval are model-written. The user test is small:
12 people, three messages each way, one session.
Training raised the share of flagged suggestion lists, sometimes "you idiot ..." for initials that start with y i.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @PeytonLi, 2026-12-09
