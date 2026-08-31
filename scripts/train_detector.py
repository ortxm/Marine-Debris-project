"""
RF-DETR Medium fine-tune on data/rfdetr (single foreground class).
rfdetr env, GPU. Resumable. Not runnable in <60s except via
--smoke-max-steps (see below) -- this is a long-running script meant for
a detached tmux session, never run directly by the agent.

DECIDED, do not change here: resolution=1024 (passed alone, NEVER
positional_encoding_size -- it auto-syncs from resolution when PE is
formula-derived, see rfdetr.detr._prepare_run_config), COCO-pretrained
RFDETRMedium, single foreground class (auto-detected from
data/rfdetr/train/_annotations.coco.json by .train() itself).
checkpoint_interval is HARDCODED to 1 (keep every epoch, we select the
checkpoint ourselves off val/mAP_50 in scripts/eval_detector.py, not the
library's mAP_50_95-based BestModelCallback). lr/lr_encoder/weight_decay
left at TrainConfig defaults (1e-4 / 1.5e-4 / 1e-4).

Why this file is more than a bare `model.train(**kwargs)` call:
TrainConfig has `extra="forbid"` and exposes no public hook for (a) a
custom per-N-iteration progress log or (b) capping a run at N steps
(needed for the smoke test) -- both are PTL Trainer-level concerns, not
TrainConfig fields. `.train()` builds the Trainer internally via
`rfdetr.training.build_trainer` and never exposes it. This script
monkeypatches that one factory function (module-level attribute on
`rfdetr.training`, picked up because `.train()`'s
`from rfdetr.training import build_trainer` is a live per-call lookup,
not a bound-at-import-time reference) to append our own
IterationLogger callback and, in smoke mode, pass
limit_train_batches / limit_val_batches=0 through to the real
build_trainer (limit_train_batches caps micro-batch iterations
directly; PTL's max_steps counts post-accumulation optimizer steps
instead, which would run grad_accum_steps-times more iterations than
requested). Every other
callback (EMA, checkpointing, best-model tracking) is untouched --
this only APPENDS to the callback list build_trainer already builds,
never replaces it.

Checkpoints: with checkpoint_interval=1, RF-DETR's own "last.ckpt"
convenience checkpoint is skipped (rfdetr.training.trainer, "avoid
duplicate ModelCheckpoint state_key") -- only the per-epoch archive
`checkpoint_{epoch}.ckpt` (save_top_k=-1, i.e. ALL epochs kept) is
written. Resuming therefore auto-detects the latest such file by mtime
under --output-dir; pass --resume-from to override.
"""
import argparse
import json
import time
from pathlib import Path

REPO = Path("/root/project")
DATASET_DIR = REPO / "data/rfdetr"
DEFAULT_OUTPUT_DIR = REPO / "runs/rfdetr_medium_1024"

RESOLUTION = 1024
CHECKPOINT_INTERVAL = 1
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRAD_ACCUM = 4
FALLBACK_BATCH_SIZE = 2
FALLBACK_GRAD_ACCUM = 8


def find_latest_checkpoint(output_dir):
    ckpts = sorted(Path(output_dir).glob("checkpoint_*.ckpt"), key=lambda p: p.stat().st_mtime)
    return str(ckpts[-1]) if ckpts else None


def install_iteration_logger(log_path, log_every, smoke_max_steps):
    """Monkeypatches rfdetr.training.build_trainer (see module docstring). Returns the
    IterationLogger instance so the caller can read final stats after trainer.fit()."""
    import pytorch_lightning as pl
    import rfdetr.training as rfdetr_training

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    class IterationLogger(pl.Callback):
        def __init__(self):
            self.iter_count = 0
            self.t_run_start = None
            self.t_last_log = None
            self.iter_at_last_log = 0
            self.last_line_written = None

        def on_train_start(self, trainer, pl_module):
            self.t_run_start = time.time()
            self.t_last_log = self.t_run_start
            with open(log_path, "a") as f:
                f.write(
                    f"# train_detector.py run start: epoch={trainer.current_epoch} "
                    f"global_step={trainer.global_step} smoke_max_steps={smoke_max_steps}\n"
                )

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            self.iter_count += 1
            if self.iter_count % log_every != 0:
                return
            now = time.time()
            _, targets = batch
            batch_size = len(targets)
            window_iters = self.iter_count - self.iter_at_last_log
            window_elapsed = max(now - self.t_last_log, 1e-9)
            imgs_per_s = (window_iters * batch_size) / window_elapsed
            iters_per_s = window_iters / window_elapsed
            run_elapsed = now - self.t_run_start
            metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("train/")}
            loss_str = " ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
            line = (
                f"iter={self.iter_count} global_step={trainer.global_step} epoch={trainer.current_epoch} "
                f"run_elapsed_s={run_elapsed:.1f} imgs_per_s={imgs_per_s:.2f} iters_per_s={iters_per_s:.3f} "
                f"{loss_str}\n"
            )
            with open(log_path, "a") as f:
                f.write(line)
            self.last_line_written = line
            self.t_last_log = now
            self.iter_at_last_log = self.iter_count

    logger_cb = IterationLogger()
    real_build_trainer = rfdetr_training.build_trainer

    def patched_build_trainer(*args, **kwargs):
        if smoke_max_steps is not None:
            # limit_train_batches caps MICRO-BATCH iterations directly (what IterationLogger
            # counts too) -- PTL's max_steps counts post-accumulation optimizer steps instead,
            # which with grad_accum_steps=4 would run 4x more iterations than requested here.
            kwargs.setdefault("limit_train_batches", smoke_max_steps)
            kwargs.setdefault("limit_val_batches", 0)  # smoke test times training only, skip COCO eval
        trainer = real_build_trainer(*args, **kwargs)
        trainer.callbacks.append(logger_cb)
        return trainer

    rfdetr_training.build_trainer = patched_build_trainer
    return logger_cb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--resume-from", type=str, default=None, help="override auto-detected latest checkpoint")
    ap.add_argument("--no-resume", action="store_true", help="ignore any existing checkpoint, start fresh")
    ap.add_argument("--fallback-small-batch", action="store_true",
                     help=f"batch_size={FALLBACK_BATCH_SIZE}, grad_accum_steps={FALLBACK_GRAD_ACCUM} "
                          f"(preserves effective batch {FALLBACK_BATCH_SIZE * FALLBACK_GRAD_ACCUM}) "
                          f"-- use only if batch_size={DEFAULT_BATCH_SIZE} OOMs at resolution={RESOLUTION}. "
                          "Never lowers resolution.")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--log", type=str, required=True)
    ap.add_argument("--smoke-max-steps", type=int, default=None,
                     help="cap the run at N micro-batch iterations (limit_train_batches, not "
                          "post-accumulation optimizer steps) and skip validation -- smoke-test mode")
    args = ap.parse_args()

    from rfdetr import RFDETRMedium

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.fallback_small_batch:
        batch_size, grad_accum_steps = FALLBACK_BATCH_SIZE, FALLBACK_GRAD_ACCUM
    else:
        batch_size, grad_accum_steps = DEFAULT_BATCH_SIZE, DEFAULT_GRAD_ACCUM

    resume_path = None
    if not args.no_resume:
        resume_path = args.resume_from or find_latest_checkpoint(output_dir)

    logger_cb = install_iteration_logger(args.log, args.log_every, args.smoke_max_steps)

    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = RFDETRMedium(resolution=RESOLUTION)

    t0 = time.time()
    with open(args.log, "a") as f:
        f.write(json.dumps(dict(
            event="launch", epochs=args.epochs, batch_size=batch_size, grad_accum_steps=grad_accum_steps,
            resolution=RESOLUTION, checkpoint_interval=CHECKPOINT_INTERVAL, resume=resume_path,
            smoke_max_steps=args.smoke_max_steps, output_dir=str(output_dir),
        )) + "\n")

    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(output_dir),
        epochs=args.epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        resume=resume_path,
        train_log_on_step=True,  # required so trainer.callback_metrics has fresh per-step loss values for the logger
    )

    elapsed = time.time() - t0
    summary = dict(event="done", elapsed_s=elapsed)
    if torch.cuda.is_available():
        summary["peak_vram_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9
        summary["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
    summary["total_iters_this_run"] = logger_cb.iter_count
    summary["avg_iters_per_s_this_run"] = logger_cb.iter_count / elapsed if elapsed > 0 else float("nan")
    with open(args.log, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
