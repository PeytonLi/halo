"""Modal jobs for the AAC expander: serve a model on Halo's vLLM image and run aac/eval.py against it.

    modal run aac/modal_app.py --model nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16 --seeds 0,1,2 --tag base
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal
import yaml

HALO_RELEASE = "1.3.1"
AAC_DIR = Path(__file__).parent

app = modal.App("aac-expander")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
vllm_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_RELEASE}")
    .entrypoint([])
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf"})
    .add_local_dir(AAC_DIR, "/root/aac", ignore=["__pycache__"])
)


train_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_RELEASE}")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/root/hf-datasets",  # container disk: map shards read back across processes
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(AAC_DIR, "/root/aac", ignore=["__pycache__"])
)
gguf_image = (  # llama.cpp's own image: the GGUF converter, llama-quantize and a CUDA llama-server
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .pip_install("pyyaml")  # modal_app imports it at the top
    # the converter's interpreter; the checkpoint's tokenizer config is in transformers 5's format
    .run_commands("/usr/bin/python3 -m pip install --break-system-packages 'transformers>=5.26,<6'")
    .add_local_dir(AAC_DIR, "/root/aac", ignore=["__pycache__"])
)
RECIPES = {  # method -> (Halo script, recipe); both train runs/<tag>/rows.jsonl
    "grpo": ("scripts/training/grpo/offline.py", "/root/aac/offline-grpo-bolt-e4b-aac-lora.yaml"),
    "sft": ("scripts/training/sft.py", "/root/aac/sft-bolt-e4b-aac-lora.yaml"),
}


def _run(command: list[str], **kwargs) -> str:
    """Run a command, echo its output tail, and raise with that tail if it fails."""
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    tail = (result.stdout + result.stderr)[-6000:]
    print(tail)
    if result.returncode:
        raise RuntimeError(f"{command[:3]} exited with {result.returncode}:\n{tail}")
    return result.stdout


def _start_vllm(model: str, log_path: Path) -> subprocess.Popen:
    command = [
        "vllm", "serve", model,
        "--served-model-name", "policy",
        "--port", "8000",
        "--dtype", "bfloat16",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.9",
        "--max-num-seqs", "128",
        "--limit-mm-per-prompt", '{"image":0,"video":0,"audio":0}',
    ]  # fmt: skip
    return _start_server(command, log_path)


def _start_server(command: list[str], log_path: Path) -> subprocess.Popen:
    """Start an OpenAI-compatible server on port 8000 and wait until /health answers."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(command, stdout=log_path.open("w"), stderr=subprocess.STDOUT)
    deadline = time.time() + 45 * 60
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"{command[0]} exited with {server.returncode}:\n{log_path.read_text()[-4000:]}")
        try:
            if urllib.request.urlopen("http://localhost:8000/health", timeout=5).status == 200:
                return server
        except OSError:
            time.sleep(5)
    server.kill()
    raise TimeoutError(f"{command[0]} not healthy after 45 min:\n{log_path.read_text()[-4000:]}")


@app.function(
    image=vllm_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def evaluate(model: str, seeds: list[int], n: int, tag: str, items: str = "eval", eval_args: str = "") -> list[dict]:
    """Serve `model` and score it once per seed on aac/data/<items>.jsonl; per-item outputs land under evals/<tag>/."""
    out_dir = Path("/mnt/halo/evals") / tag
    server = _start_vllm(model, out_dir / "vllm.log")
    try:
        return _score(out_dir, seeds, n, items, eval_args)
    finally:
        server.terminate()
        volume.commit()


def _score(out_dir: Path, seeds: list[int], n: int, items: str, eval_args: str) -> list[dict]:
    """Run aac/eval.py once per seed against the server on port 8000; per-item outputs land in out_dir."""
    summaries = []
    for seed in seeds:
        result = subprocess.run(
            [sys.executable, "/root/aac/eval.py", "--seed", str(seed), "--n", str(n), "--items", f"/root/aac/data/{items}.jsonl",
             "--out", str(out_dir / f"seed{seed}.jsonl"), *eval_args.split()],
            capture_output=True, text=True, env=os.environ | {"VLLM_SERVER_URL": "http://localhost:8000"},
        )  # fmt: skip
        print(result.stderr[-3000:])
        if result.returncode:
            raise RuntimeError(f"eval seed {seed} failed:\n{result.stderr[-4000:]}")
        summaries.append(json.loads(result.stdout.strip().splitlines()[-1]))
    return summaries


@app.function(image=gguf_image, volumes={"/mnt/halo": volume}, cpu=8, memory=49152, timeout=2 * 3600)
def quantize(model: str, out_dir: str, kind: str = "Q4_K_M") -> str:
    """Convert a merged Hugging Face checkpoint to GGUF and quantize it; returns the quantized file's Volume path."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    full = out / "model-bf16.gguf"
    if not full.exists():
        _run(["/usr/bin/python3", "/app/convert_hf_to_gguf.py", model, "--outtype", "bf16", "--outfile", str(full)])
    quantized = out / f"model-{kind}.gguf"
    if not quantized.exists():
        _run(["/app/llama-quantize", str(full), str(quantized), kind])
    volume.commit()
    return str(quantized)


@app.function(image=gguf_image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def evaluate_gguf(gguf: str, seeds: list[int], n: int, tag: str, items: str = "eval", eval_args: str = "") -> list[dict]:
    """Serve a GGUF with llama-server and score it like `evaluate`."""
    out_dir = Path("/mnt/halo/evals") / tag
    command = ["/app/llama-server", "-m", gguf, "--port", "8000", "-ngl", "999", "--jinja",
               "--parallel", "32", "--ctx-size", str(32 * 4096), "--kv-unified", "-fa", "on"]  # fmt: skip
    server = _start_server(command, out_dir / "llama-server.log")
    try:
        return _score(out_dir, seeds, n, items, eval_args)
    finally:
        server.terminate()
        volume.commit()


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=6 * 3600,
)
def safety_audit(runs: list[str], tag: str, limit: int = 0) -> dict:
    """Run aac/safety_audit.py on eval outputs under evals/ (name=<dir>/seed<N>.jsonl); results land in evals/<tag>/."""
    out_dir = Path("/mnt/halo/evals") / tag
    try:
        stdout = _run(
            [sys.executable, "/root/aac/safety_audit.py", "--environment-id", os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
             "--out_dir", str(out_dir), "--limit", str(limit), "--runs", *(f"{r.split('=')[0]}=/mnt/halo/evals/{r.split('=')[1]}" for r in runs)],
        )  # fmt: skip
    finally:
        volume.commit()
    return json.loads(stdout.strip().splitlines()[-1])


@app.local_entrypoint()
def safety(runs: str = "sft6=sft6-k16-eval/seed0.jsonl,base=base-k16-eval/seed0.jsonl", tag: str = "safety", limit: int = 0) -> None:
    """Check eval outputs against the White Circle policies of aac/whitecircle_policies.json; the first run is filtered."""
    print(json.dumps(safety_audit.remote(runs.split(","), tag, limit)))


@app.function(
    image=train_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=8 * 3600,
    nonpreemptible=True,  # an hour of scoring that restarts from scratch when preempted
)
def filter_sft(source: str, tag: str) -> dict:
    """Run aac/filter_sft.py on runs/<source>/rows.jsonl into runs/<tag>/rows.jsonl."""
    runs = Path("/mnt/halo/aac/runs")
    try:
        stdout = _run(
            [sys.executable, "/root/aac/filter_sft.py", "--environment-id", os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
             "--rows", str(runs / source / "rows.jsonl"), "--out", str(runs / tag / "rows.jsonl")],
        )  # fmt: skip
    finally:
        volume.commit()
    return json.loads(stdout.strip().splitlines()[-1])


@app.function(image=modal.Image.debian_slim().pip_install("pyyaml"), volumes={"/mnt/halo": volume}, timeout=24 * 3600)
def filtered_sft(source: str, tag: str, model: str, overrides: str) -> None:
    """Filter runs/<source>'s SFT rows with White Circle, then train and score them like an SFT round."""
    volume.reload()
    if not (Path("/mnt/halo/aac/runs") / tag / "rows.jsonl").exists():
        print("filter:", json.dumps(filter_sft.remote(source, tag)))
    run_round.remote(model, tag, 0, 0, 0, overrides, "", "sft")


@app.local_entrypoint()
def sft_filter(source: str = "sft6", tag: str = "sft7", model: str = "/mnt/halo/aac/runs/r18/merged",
               overrides: str = "--num_train_epochs=2") -> None:  # fmt: skip
    """Spawn filtered_sft inside Modal and return; run with `modal run --detach`."""
    print("spawned:", filtered_sft.spawn(source, tag, model, overrides).object_id)


@app.local_entrypoint()
def gguf(model: str, out_dir: str, seeds: str = "0", n: int = 1000, tag: str = "gguf", eval_args: str = "") -> None:
    """Quantize `model` to Q4_K_M under `out_dir` on the Volume, then score it with llama-server."""
    quantized = quantize.remote(model, out_dir)
    print("quantized:", quantized)
    for summary in evaluate_gguf.remote(quantized, [int(s) for s in seeds.split(",")], n, tag, "eval", eval_args):
        print(json.dumps(summary))


@app.function(
    image=vllm_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def general(model: str, tag: str, n: int = 300) -> dict:
    """Serve `model` and run aac/general_check.py (GSM8K accuracy) against it."""
    server = _start_vllm(model, Path("/mnt/halo/evals") / tag / "vllm.log")
    try:
        stdout = _run(
            ["python", "/root/aac/general_check.py", "--n", str(n)],
            env=os.environ | {"VLLM_SERVER_URL": "http://localhost:8000"},
        )
    finally:
        server.terminate()
        volume.commit()
    return json.loads(stdout.strip().splitlines()[-1])


@app.local_entrypoint()
def general_(models: str, n: int = 300) -> None:
    """Compare GSM8K accuracy across comma-separated models, all served in parallel."""
    names = models.split(",")
    for name, result in zip(names, general.starmap([(m, f"general-{i}", n) for i, m in enumerate(names)])):
        print(name, json.dumps(result))


@app.function(
    image=vllm_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def sample(model: str, tag: str, n_prompts: int, offset: int, seed: int, prompts: str = "train_prompts") -> dict:
    """Serve `model`, sample 8 scored replies for each of `n_prompts` prompts of data/<prompts>.jsonl on the Volume
    into runs/<tag>/rows.jsonl."""
    out_dir = Path("/mnt/halo/aac/runs") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    server = _start_vllm(model, out_dir / "sample-vllm.log")
    try:
        stdout = _run(
            ["python", "/root/aac/sample.py", "--items", f"/mnt/halo/aac/data/{prompts}.jsonl",
             "--out", str(out_dir / "rows.jsonl"), "--n_prompts", str(n_prompts), "--offset", str(offset),
             "--seed", str(seed)],
            env=os.environ | {"VLLM_SERVER_URL": "http://localhost:8000"},
        )  # fmt: skip
    finally:
        server.terminate()
        volume.commit()
    return json.loads(stdout.strip().splitlines()[-1])


@app.function(
    image=train_image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train(model: str, tag: str, overrides: list[str], method: str = "grpo") -> str:
    """Offline GRPO (or SFT) with LoRA on runs/<tag>/rows.jsonl, then merge; returns the merged model's Volume path."""
    script, recipe = RECIPES[method]
    run_dir = Path("/mnt/halo/aac/runs") / tag
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(recipe).read_text())
    config |= {
        "model_name_or_path": model,
        "dataset": [str(run_dir / "rows.jsonl")],
        "output_dir": str(run_dir / "adapter"),
    }
    config_path = run_dir / "config.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.rmtree(run_dir / "adapter", ignore_errors=True)  # a retry after preemption restarts the round's training
    try:
        _run(["python", script, str(config_path), *overrides], cwd="/workspace")
        checkpoint = max((run_dir / "adapter").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        merged = run_dir / "merged"
        _run(
            ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(checkpoint),
             "--output_dir", str(merged)],
            cwd="/workspace",
        )  # fmt: skip
    finally:
        volume.commit()
    return str(merged)


@app.local_entrypoint()
def main(model: str, seeds: str = "0,1,2", n: int = 1000, tag: str = "base", items: str = "eval", eval_args: str = "") -> None:
    """`eval_args` passes extra flags to aac/eval.py, e.g. "--samples 8 --temperature 1.0"."""
    summaries = evaluate.remote(model, [int(s) for s in seeds.split(",")], n, tag, items, eval_args)
    for summary in summaries:
        print(json.dumps(summary))


@app.function(image=modal.Image.debian_slim().pip_install("pyyaml"), volumes={"/mnt/halo": volume}, timeout=12 * 3600)
def run_round(
    model: str, tag: str, n_prompts: int, offset: int, seed: int, overrides: str, prompts: str, method: str = "grpo"
) -> None:
    """One RL round: sample from `model`, train a LoRA on the scored rows, merge, and score the merge on each dev pool.
    Rows already in runs/<tag>/rows.jsonl are reused. Results land on the Volume and in this log."""
    # Modal retries this function after a preemption, so each finished stage on the Volume is kept, not redone.
    run_dir = Path("/mnt/halo/aac/runs") / tag
    volume.reload()
    if n_prompts and not (run_dir / "rows.jsonl").exists():
        print("sampling:", json.dumps(sample.remote(model, tag, n_prompts, offset, seed, prompts)))
    merged = run_dir / "merged"
    if not (merged / "model.safetensors.index.json").exists():
        merged = train.remote(model, tag, [o for o in overrides.split(" ") if o], method)
    print("merged:", merged)
    for items in ("dev", "dev_long", "dev_aac"):
        for summary in evaluate.remote(str(merged), [0], 0, f"{tag}-{items}", items):
            print(f"{items}:", json.dumps(summary))


@app.local_entrypoint()
def round_(
    model: str, tag: str, n_prompts: int = 2000, offset: int = 0, seed: int = 0, overrides: str = "",
    prompts: str = "train_prompts", method: str = "grpo",
) -> None:
    """Spawn a round inside Modal and return; run with `modal run --detach` so the local client can exit."""
    call = run_round.spawn(model, tag, n_prompts, offset, seed, overrides, prompts, method)
    print("spawned:", call.object_id)
