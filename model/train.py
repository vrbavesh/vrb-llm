"""Train the confirmed model on the prepared token corpus.

The corpus is a flat uint16 array, so resuming is exact: the loop derives its
position from the optimizer step instead of maintaining dataloader state.
Checkpoints carry weights, Adam moments, and the step count, so a run can be
stopped at any point and continued later without a warm restart.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -u -m model.train --run-dir model/runs/main

Multi-epoch runs on a small corpus (e.g. Colab + TinyStories):
    python -m model.train --run-dir model/runs/ts500m --data-dir model/data \
        --epochs 2 --precision fp16 --val-every 200 --sample-every 200 \
        --checkpoint-every 0
"""

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

from model.config import ARCH, TRAIN
from model.gpt import GPT


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def lr_at(step, total, peak, warmup, min_ratio):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))


def half_epoch_steps(steps_per_epoch):
    """Checkpoint twice per epoch: at the halfway mark and at the epoch boundary."""
    return max(1, steps_per_epoch // 2)


def batch_at(data, offset, micro, seq, device, wrap_len=None):
    """Read a contiguous block of (micro, seq) input/target pairs.

    When wrap_len is given, offsets wrap modulo the corpus so a small dataset
    can be traversed for multiple epochs while keeping exact step-based resume.
    """
    span = micro * seq + 1
    n = len(data)
    if wrap_len is None:
        chunk = np.array(data[offset : offset + span], dtype=np.int64)
    else:
        # Always index modulo the corpus so the tail of one epoch flows cleanly
        # into the start of the next without ever reading past the end.
        start = offset % wrap_len
        indices = np.arange(start, start + span) % n
        chunk = np.asarray(data[indices], dtype=np.int64)
    x = torch.from_numpy(chunk[:-1]).reshape(micro, seq).to(device, non_blocking=True)
    y = torch.from_numpy(chunk[1:]).reshape(micro, seq).to(device, non_blocking=True)
    return x, y


@torch.no_grad()
def evaluate(model, data, device, micro, seq, token_budget, amp_dtype=torch.bfloat16):
    model.eval()
    total, seen = 0.0, 0
    span = micro * seq
    token_budget = min(token_budget, len(data))
    for offset in range(0, token_budget - span - 1, span):
        x, y = batch_at(data, offset, micro, seq, device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=device == "cuda"):
            _, loss = model(x, y)
        total += loss.item() * y.numel()
        seen += y.numel()
    model.train()
    return total / max(seen, 1)


@torch.no_grad()
def sample(model, tokenizer, device, max_new_tokens=200, amp_dtype=torch.bfloat16):
    model.eval()
    idx = torch.tensor([tokenizer.encode("<bos>").ids], dtype=torch.long, device=device)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=device == "cuda"):
        out = model.generate(idx, max_new_tokens, temperature=0.8, top_k=50)
    model.train()
    return tokenizer.decode(out[0].tolist())


def save_checkpoint(path, model, optimizer, step, val_loss, tokens_per_step,
                    best_val=float("inf"), scaler=None, extra=None):
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "val_loss": val_loss,
        "best_val": best_val,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": step * tokens_per_step,
        "arch": asdict(ARCH),
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    if extra:
        payload.update(extra)
    tmp = path.with_name(path.name + ".tmp")
    # A checkpoint can be ~1 GB. Writing it can fail transiently when something
    # else saturates the disk, which should not kill a multi-day run: retry instead.
    last_error = None
    for attempt in range(3):
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
            return
        except Exception as error:
            last_error = error
            tmp.unlink(missing_ok=True)
            print(f"  checkpoint write failed (attempt {attempt + 1}/3): {error}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"checkpoint save failed for {path}: {last_error}")


def link_or_copy(src: Path, dst: Path):
    """Make dst point at src without duplicating multi-GB checkpoint payloads."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def backup_checkpoint(src: Path, backup_dir: Path):
    """Copy the latest checkpoint to Drive so a Colab VM wipe cannot lose it.

    Overwrites a single resume.pt to keep Drive usage bounded (~6 GB), with
    retries because Drive mounts can fail transiently.
    """
    backup_dir.mkdir(parents=True, exist_ok=True)
    dst = backup_dir / "resume.pt"
    tmp = backup_dir / "resume.pt.tmp"
    last_error = None
    for attempt in range(3):
        try:
            tmp.unlink(missing_ok=True)
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            return
        except Exception as error:
            last_error = error
            tmp.unlink(missing_ok=True)
            print(f"  backup copy failed (attempt {attempt + 1}/3): {error}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"checkpoint backup failed for {dst}: {last_error}")


def prune_history(run_dir, keep=3):
    history = sorted(run_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for path in history[:-keep]:
        path.unlink(missing_ok=True)


def log(path, record):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1,
                        help="passes over train.bin; >1 enables wrap and half-epoch checkpoints")
    parser.add_argument("--wrap", action="store_true",
                        help="wrap token offsets modulo corpus length (auto for --epochs > 1)")
    parser.add_argument("--half-epoch-ckpt", action="store_true",
                        help="save a checkpoint every half epoch (auto for --epochs > 1)")
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16",
                        help="bf16 for Ada/Ampere+, fp16 for T4 and other Turing GPUs")
    parser.add_argument("--micro-batch", type=int, default=TRAIN.micro_batch)
    parser.add_argument("--grad-accum", type=int, default=TRAIN.grad_accum)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--sample-every", type=int, default=500)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--backup-dir", type=Path, default=None,
                        help="copy each half-epoch checkpoint here as resume.pt (e.g. Google Drive)")
    args = parser.parse_args()

    run_dir = args.run_dir if args.run_dir.is_absolute() else HERE.parent / args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    # A crash mid-write leaves a partial .tmp behind; it is never resumable.
    for stale in run_dir.glob("*.tmp"):
        stale.unlink(missing_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.txt"
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"

    if not (args.data_dir / "train.bin").exists():
        raise SystemExit(f"missing corpus: {args.data_dir / 'train.bin'}; run `python -m model.data` first")

    wrap = args.wrap or args.epochs > 1
    half_ckpt = args.half_epoch_ckpt or args.epochs > 1
    micro, seq, accum = args.micro_batch, TRAIN.seq_len, args.grad_accum
    tokens_per_step = micro * seq * accum
    amp_dtype = torch.float16 if args.precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=(args.precision == "fp16"))

    torch.manual_seed(TRAIN.seed)
    device = "cuda"
    model = GPT(ARCH).cuda()
    decay, no_decay = [], []
    for param in model.parameters():
        (decay if param.dim() >= 2 else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": TRAIN.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=TRAIN.lr, betas=(TRAIN.beta1, TRAIN.beta2),
    )

    train_data = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    steps_per_epoch = max(1, len(train_data) // tokens_per_step)
    half = half_epoch_steps(steps_per_epoch)
    if args.max_steps is not None:
        max_steps = args.max_steps
    elif wrap:
        max_steps = steps_per_epoch * args.epochs
    else:
        max_steps = TRAIN.total_steps
    if not wrap:
        needed = max_steps * tokens_per_step + 1
        if len(train_data) < needed:
            raise SystemExit(f"corpus has {len(train_data):,} tokens but {needed:,} are needed")

    extra = {
        "precision": args.precision,
        "epochs": args.epochs,
        "wrap": wrap,
        "steps_per_epoch": steps_per_epoch,
        "half_epoch_steps": half,
        "micro_batch": micro,
        "grad_accum": accum,
    }
    step, val_loss, best_val = 0, float("inf"), float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        if checkpoint["tokens_per_step"] != tokens_per_step:
            raise SystemExit("checkpoint batch geometry does not match the current schedule")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler.is_enabled() and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        step = checkpoint["step"]
        val_loss = checkpoint.get("val_loss", float("inf"))
        best_val = checkpoint.get("best_val", float("inf"))
        print(f"resumed from {args.resume} at step {step}", flush=True)
    else:
        (run_dir / "config.json").write_text(
            json.dumps({"arch": asdict(ARCH), "train": asdict(TRAIN), "run": extra}, indent=2))

    tokenizer = None
    if args.sample_every > 0:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(HERE.parent / "tokenizer" / "artifacts" / "tokenizer.json"))

    span = micro * seq
    # wrap_len is a whole number of steps, so epoch N+1 starts at token 0 exactly.
    wrap_len = steps_per_epoch * tokens_per_step if wrap else None
    print(f"training {model.num_params():,} params, steps {step} -> {max_steps}, "
          f"{tokens_per_step:,} tokens/step, precision {args.precision}, "
          f"wrap {wrap}, steps_per_epoch {steps_per_epoch}, half_epoch {half}", flush=True)

    model.train()
    started = time.perf_counter()
    session_start_step = step

    def ckpt(path):
        save_checkpoint(path, model, optimizer, step, val_loss, tokens_per_step,
                        best_val, scaler if scaler.is_enabled() else None, extra)

    try:
        while step < max_steps:
            lr = lr_at(step, max_steps, TRAIN.lr, TRAIN.warmup_steps, TRAIN.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            base = step * tokens_per_step
            loss_sum = 0.0
            for micro_step in range(accum):
                x, y = batch_at(train_data, base + micro_step * span, micro, seq,
                                device, wrap_len=wrap_len)
                with torch.autocast("cuda", dtype=amp_dtype):
                    _, loss = model(x, y)
                scaler.scale(loss / accum).backward()
                loss_sum += loss.item() / accum

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            step += 1

            elapsed = time.perf_counter() - started
            session_tokens = (step - session_start_step) * tokens_per_step
            record = {
                "step": step,
                "tokens": step * tokens_per_step,
                "loss": round(loss_sum, 5),
                "lr": round(lr, 7),
                "tok_per_s": round(session_tokens / elapsed),
                "peak_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                "elapsed_s": round(elapsed),
            }
            print(stdout_record(record), flush=True)
            log(metrics_path, record)

            if step % args.val_every == 0 or (half_ckpt and step % half == 0):
                val_loss = evaluate(model, val_data, device, micro, seq,
                                    args.val_tokens, amp_dtype)
                print(f"  step {step}: val_loss {val_loss:.4f}", flush=True)
                log(metrics_path, {"step": step, "val_loss": round(val_loss, 5)})
                if val_loss < best_val:
                    best_val = val_loss
                    ckpt(best_path)

            if half_ckpt and step % half == 0:
                # Two checkpoints per epoch: halfway and epoch boundary.
                # For 2 epochs this produces exactly 4 numbered checkpoints.
                numbered = run_dir / f"half_{step // half:02d}.pt"
                ckpt(numbered)
                link_or_copy(numbered, last_path)
                if args.backup_dir is not None:
                    backup_checkpoint(numbered, args.backup_dir)
                    print(f"  step {step}: backed up to {args.backup_dir / 'resume.pt'}", flush=True)
                print(f"  step {step}: half-epoch checkpoint {step // half:02d} saved", flush=True)
            elif args.checkpoint_every > 0 and step % args.checkpoint_every == 0:
                ckpt(last_path)
                if step % 1000 == 0:
                    ckpt(run_dir / f"step_{step}.pt")
                    prune_history(run_dir)

            if args.sample_every and step % args.sample_every == 0:
                text = sample(model, tokenizer, device, amp_dtype=amp_dtype)
                with open(samples_path, "a", encoding="utf-8") as handle:
                    handle.write(f"===== step {step} =====\n{text}\n\n")
                print(f"  step {step}: sample written", flush=True)

    except KeyboardInterrupt:
        print("interrupted; saving checkpoint", flush=True)
        ckpt(last_path)
        return 0
    except Exception:
        traceback.print_exc()
        try:
            ckpt(last_path)
            print(f"error at step {step}; checkpoint saved to {last_path}", flush=True)
        except Exception:
            print("checkpoint save also failed", flush=True)
        return 1

    ckpt(last_path)
    if args.backup_dir is not None:
        backup_checkpoint(last_path, args.backup_dir)
    final = evaluate(model, val_data, device, micro, seq, args.val_tokens, amp_dtype)
    print(f"done: step {step}, final val_loss {final:.4f}", flush=True)
    log(metrics_path, {"step": step, "final_val_loss": round(final, 5)})
    if tokenizer is not None:
        with open(samples_path, "a", encoding="utf-8") as handle:
            handle.write(f"===== final step {step} =====\n"
                         f"{sample(model, tokenizer, device, 300, amp_dtype)}\n\n")
    return 0


def stdout_record(record):
    return (f"step {record['step']:>5}  loss {record['loss']:.4f}  lr {record['lr']:.2e}  "
            f"{record['tok_per_s']:>6} tok/s  {record['peak_mib']} MiB  {record['elapsed_s']}s")


if __name__ == "__main__":
    sys.exit(main())
