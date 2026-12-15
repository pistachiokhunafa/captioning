"""Training entry point (PROJECT_SPEC.md §5, TECHNIQUES.md).

    python -m src.train --config configs/<id>.json --data <dir> --out <dir> [--max_steps N] [--smoke]

<data> holds flickr8k/, karpathy/, feature caches (features/, features_resnet50/, features_clip/) and glove/.
--smoke only reports the environment. Re-running with the same --out resumes from last.pt.
Modes (config): normal training; "lr_finder": true (LR range test); "scst": true (self-critical fine-tuning).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent

# Defaults for Baseline / Model A (PROJECT_SPEC §5 + Appendix A). A run config only lists what differs.
DEFAULTS = {
    "model": "sat", "encoder": "frozen", "seed": 0,
    "epochs": 30, "batch_size": 64, "lr": 4e-4, "encoder_lr": 1e-4,
    "dropout": 0.5, "lambda_att": 1.0, "att_reg_reduce": "mean", "use_beta": True, "deep_output": False,
    "grad_clip": 5.0, "patience": 8, "lr_patience": 3, "lr_decay": 0.8, "hflip": False,
    "precision": "bf16", "image_size": 256, "workers": 8, "features_in_memory": True,
    "init_from": None, "val_batch_size": 256, "beam_size": 3, "length_penalty": 0.7, "n_samples": 20, "n_attention": 5,
    # TECHNIQUES.md flags (defaults = behaviour of the S2 runs)
    "optimizer": "adam", "weight_decay": 0.0, "label_smoothing": 0.0,          # #4, #8
    "schedule": "plateau", "warmup_steps": 1000, "init": "default",              # #5, #3
    "train_fraction": 1.0, "features": "features", "encoder_arch": "resnet101",  # #19, #25
    "augment": False, "unfreeze_schedule": None,                                 # #27, #24
    "rnn_cell": "lstm", "embedding": "learned", "glove_path": "glove/glove300_vocab.npy",  # #34, #31
    "scheduled_sampling": 0.0, "ss_ramp_epochs": 10,                             # #40
    "d_model": 512, "n_layers": 3, "n_heads": 8, "ffn": 2048,                    # Model B (§4.4)
    "pos_enc": "learned", "ln_position": "pre", "tie_weights": True,             # #37, #9, #38
    "aux_tags_weight": 0.0,                                                      # #21
    "distill_from": None, "distill_alpha": 0.5, "distill_temperature": 2.0,      # #45
    "scst": False, "scst_batch_images": 50, "select_metric": "bleu4",            # #41
    # SCST baseline: "greedy" = Rennie et al. 2017 (1 sample vs greedy caption); "mean" = k samples per image,
    # each compared with the mean reward of the other k-1 (Luo 2020, "a better variant of SCST").
    "scst_samples": 1, "scst_baseline": "greedy", "scst_eval_init": True,
    "lr_finder": False, "lr_finder_steps": 300, "lr_finder_min": 1e-7, "lr_finder_max": 1.0,  # #6
    "debug_steps_per_epoch": None,   # tests/rehearsals only: cap optimisation steps per epoch
}
# Model B defaults (PROJECT_SPEC §5 table): applied before the run config.
MODEL_DEFAULTS = {
    "transformer": {"optimizer": "adamw", "lr": 3e-4, "weight_decay": 0.01, "batch_size": 128, "dropout": 0.1,
                    "label_smoothing": 0.1, "grad_clip": 1.0, "schedule": "warmup_cosine", "init": "custom",
                    "lambda_att": 0.0},
}


def resolve_config(config: dict) -> dict:
    """DEFAULTS < model defaults < run config. Unknown keys are an error (typos must not pass silently)."""
    unknown = set(config) - set(DEFAULTS) - {"est_gpu_min", "notes"}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    if config.get("scst_baseline", "greedy") == "mean" and config.get("scst_samples", 1) < 2:
        raise ValueError("scst_baseline 'mean' needs scst_samples >= 2")
    return {**DEFAULTS, **MODEL_DEFAULTS.get(config.get("model", "sat"), {}), **config}


def git_commit() -> str:
    """Full hash of the commit this code is running from, or 'unknown'."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def gpu_name() -> str:
    """Name of the accelerator PyTorch will use."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "Apple MPS"
    return "none (CPU)"


def describe_data(data: Path | None) -> str:
    """One line per entry of the data folder, to check what is there."""
    if data is None:
        return "  (no --data given)"
    if not data.exists():
        return f"  {data} does NOT exist"
    lines = []
    for entry in sorted(data.iterdir()):
        if entry.is_dir():
            lines.append(f"  {entry.name}/  ({sum(1 for _ in entry.iterdir())} entries)")
        else:
            lines.append(f"  {entry.name}  ({entry.stat().st_size / 1e6:.1f} MB)")
    return "\n".join(lines) or "  (empty)"


def write_json(path: Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def smoke(args: argparse.Namespace, config: dict, run_id: str) -> None:
    """Report the environment and write minimal run outputs."""
    start = time.time()
    commit, gpu = git_commit(), gpu_name()
    print(f"run:    {run_id}")
    print(f"commit: {commit}")
    print(f"gpu:    {gpu}")
    print(f"torch:  {torch.__version__}")
    print(f"data:   {args.data}")
    print(describe_data(args.data))
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "config.json", config)
        write_json(args.out / "metrics.json", {
            "run_id": run_id, "smoke": True, "commit": commit, "gpu": gpu, "torch": torch.__version__,
            "seed": config.get("seed"), "seconds": round(time.time() - start, 1)})
        print(f"wrote config.json and metrics.json to {args.out}")


# --------------------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------------------

def build_model(cfg: dict, vocab_size: int, feat_dim: int = 2048, pretrained_emb=None) -> torch.nn.Module:
    from src.models.baseline import BaselineLSTM
    from src.models.sat import ShowAttendTell
    from src.models.transformer import TransformerCaptioner
    from src.utils import init_weights
    if cfg["model"] == "sat":
        model = ShowAttendTell(vocab_size, feat_dim=feat_dim, dropout=cfg["dropout"], use_beta=cfg["use_beta"],
                               deep_output=cfg["deep_output"], rnn_cell=cfg["rnn_cell"],
                               pretrained_emb=pretrained_emb, emb_trainable=cfg["embedding"] != "glove_frozen")
    elif cfg["model"] == "baseline":
        model = BaselineLSTM(vocab_size, feat_dim=feat_dim, dropout=cfg["dropout"])
    elif cfg["model"] == "transformer":
        model = TransformerCaptioner(vocab_size, feat_dim=feat_dim, d_model=cfg["d_model"], n_layers=cfg["n_layers"],
                                     n_heads=cfg["n_heads"], ffn=cfg["ffn"], dropout=cfg["dropout"],
                                     pos_enc=cfg["pos_enc"], ln_position=cfg["ln_position"],
                                     tie_weights=cfg["tie_weights"], aux_tags=cfg["aux_tags_weight"] > 0)
    else:
        raise ValueError(f"unknown model {cfg['model']!r} (sat, baseline, transformer)")
    if pretrained_emb is not None:   # keep the GloVe vectors when a custom init runs
        saved = model.embed[0].weight.detach().clone()
        init_weights(model, cfg["init"])
        with torch.no_grad():
            model.embed[0].weight.copy_(saved)
    else:
        init_weights(model, cfg["init"])
    return model


def resolve_checkpoint(ref: str, out: Path) -> Path:
    """A run id (or path) -> its best.pt: a file path, a sibling run on the node, or an uploaded dependency."""
    candidates = [Path(ref), out.parent / ref / "best.pt", out.parent.parent / "deps" / ref / "best.pt"]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(f"checkpoint for {ref!r} not found; tried {[str(c) for c in candidates]}")


def subset_train(splits: dict, fraction: float, seed: int = 0) -> dict:
    """Keep a fixed random fraction of the training IMAGES (learning curve, TECHNIQUES #19)."""
    if fraction >= 1.0:
        return splits
    names = sorted(splits["train"])
    keep = set(random.Random(seed).sample(names, max(1, round(fraction * len(names)))))
    return {**splits, "train": {n: c for n, c in splits["train"].items() if n in keep}}


class Inputs:
    """Where image features come from: a feature cache (frozen) or images + ResNet (finetune / scratch)."""

    def __init__(self, cfg: dict, data: Path, splits, vocab, device: torch.device):
        from src.data import CaptionDataset, FeatureCaptionDataset, FeatureStore
        self.cfg, self.data, self.device = cfg, Path(data), device
        mode = cfg["encoder"]
        self.trainable = mode in ("finetune", "scratch")
        if self.trainable:
            from src.models.encoder import Encoder
            self.encoder = Encoder(pretrained=mode == "finetune", finetune_layer4=mode == "finetune",
                                   arch=cfg["encoder_arch"], train_all=mode == "scratch").to(device)
            self.feat_dim = self.encoder.out_dim
            self.train_ds = CaptionDataset(data, "train", vocab, splits, image_size=cfg["image_size"],
                                           hflip=cfg["hflip"], augment=cfg["augment"])
        elif mode == "frozen":
            self.encoder = None
            self.store = FeatureStore(self.data / cfg["features"], in_memory=cfg["features_in_memory"])
            self.feat_dim = int(self.store.array.shape[-1])
            self.train_ds = FeatureCaptionDataset(self.store, splits, "train", vocab)
        else:
            raise ValueError(f"unknown encoder {mode!r} (frozen, finetune, scratch)")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """A training batch (images or cached features) -> (B,196,D) on the device."""
        x = x.to(self.device, non_blocking=True)
        return self.encoder(x) if self.trainable else x.float()

    @torch.no_grad()
    def eval_features(self, names: list[str]) -> torch.Tensor:
        if not self.trainable:
            return torch.stack([self.store.get(n) for n in names]).to(self.device).float()
        from src.features import ImageList
        ds = ImageList(self.data / "flickr8k" / "Images", names, self.cfg["image_size"])
        images = torch.stack([ds[i][0] for i in range(len(ds))])
        return self.encoder(images.to(self.device))

    def train_mode(self) -> None:
        if self.encoder is None:
            return
        if self.cfg["encoder"] == "scratch":
            self.encoder.train()          # random init: BatchNorm statistics must be learned
        else:
            self.encoder.eval()           # pretrained: BatchNorm statistics stay frozen; weights still get gradients

    def eval_mode(self) -> None:
        if self.encoder is not None:
            self.encoder.eval()


@torch.no_grad()
def generate(model, inputs: Inputs, names: list[str], vocab, batch_size: int, device):
    """Greedy captions for names -> ({name: [caption string]}, {name: (words, alphas)})."""
    from src.decode import greedy
    from src.utils import autocast
    model.eval()
    inputs.eval_mode()
    hyps, attn = {}, {}
    for i in range(0, len(names), batch_size):
        chunk = names[i:i + batch_size]
        with autocast(device, inputs.cfg["precision"]):
            feats = inputs.eval_features(chunk)
            words, alphas = greedy(model, feats)
        for name, ids, al in zip(chunk, words, alphas):
            tokens = [vocab.itos[t] for t in ids]
            hyps[name] = [" ".join(tokens)]
            attn[name] = (tokens, al)
    return hyps, attn


@torch.no_grad()
def generate_beam(model, inputs: Inputs, names: list[str], vocab, cfg: dict, device):
    """Beam-search captions (k = cfg["beam_size"]) for names -> same format as generate()."""
    from src.decode import beam_search
    from src.utils import autocast
    model.eval()
    inputs.eval_mode()
    hyps, attn = {}, {}
    for i in range(0, len(names), cfg["val_batch_size"]):
        chunk = names[i:i + cfg["val_batch_size"]]
        with autocast(device, cfg["precision"]):
            feats = inputs.eval_features(chunk)
            for j, name in enumerate(chunk):
                ids, alphas = beam_search(model, feats[j], k=cfg["beam_size"], length_penalty=cfg["length_penalty"])
                tokens = [vocab.itos[t] for t in ids]
                hyps[name] = [" ".join(tokens)]
                attn[name] = (tokens, alphas)
    return hyps, attn


def tag_targets(caps: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Multi-hot (B,V) of the real words in each caption (ids >= 4), for the aux tag head (#21)."""
    t = torch.zeros(caps.size(0), vocab_size, device=caps.device)
    t.scatter_(1, caps, 1.0)
    t[:, :4] = 0.0
    return t


def distill_loss(student_logits, teacher_logits, targets, temperature: float) -> torch.Tensor:
    """T^2 * KL(teacher || student) over non-<pad> target positions (#45)."""
    from src.data import PAD
    mask = targets != PAD
    s = F.log_softmax(student_logits[mask].float() / temperature, dim=-1)
    t = F.log_softmax(teacher_logits[mask].float() / temperature, dim=-1)
    return F.kl_div(s, t, log_target=True, reduction="batchmean") * temperature ** 2


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------

def train(cfg: dict, run_id: str, data: Path, out: Path, max_steps: int | None = None) -> dict:
    import numpy as np

    from src.data import build_vocab, collate, load_flickr8k, references
    from src.evaluate import bleu4, compute_metrics
    from src.models.sat import attention_regulariser, caption_loss
    from src.utils import (CsvLog, Timer, autocast, build_optimizer, load_checkpoint, pick_device, save_checkpoint,
                           seed_everything, warmup_cosine)

    timer = Timer()
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    device = pick_device()
    commit, gpu = git_commit(), gpu_name()
    print(f"run {run_id} | commit {commit[:7]} | gpu {gpu} | seed {cfg['seed']} | model {cfg['model']} "
          f"| encoder {cfg['encoder']}", flush=True)

    all_splits = load_flickr8k(data)
    vocab = build_vocab(all_splits)                      # always from the full training set (comparable rows)
    vocab.save(out / "vocab.json")
    write_json(out / "config.json", cfg)
    splits = subset_train(all_splits, cfg["train_fraction"])
    inputs = Inputs(cfg, data, splits, vocab, device)
    pretrained_emb = None
    if cfg["embedding"] in ("glove_frozen", "glove_ft"):
        if cfg["model"] != "sat":
            raise ValueError("GloVe embeddings are implemented for model 'sat' only (ablation A5)")
        pretrained_emb = torch.from_numpy(np.load(Path(data) / cfg["glove_path"]))
    elif cfg["embedding"] != "learned":
        raise ValueError("embedding must be learned, glove_frozen or glove_ft")
    model = build_model(cfg, len(vocab), inputs.feat_dim, pretrained_emb).to(device)
    print(f"vocab {len(vocab)} | train images {len(splits['train'])} | train captions {len(inputs.train_ds)} "
          f"| truncated {inputs.train_ds.truncated} | params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M",
          flush=True)

    if cfg["lr_finder"]:
        return lr_find(cfg, run_id, model, inputs, out, device, commit, gpu, timer)

    teacher = None
    if cfg["distill_from"]:
        tck = load_checkpoint(resolve_checkpoint(cfg["distill_from"], out), device)
        teacher = build_model(resolve_config({k: v for k, v in tck["config"].items() if k in DEFAULTS}),
                              len(vocab), inputs.feat_dim).to(device).eval()
        teacher.load_state_dict(tck["model"])
        for p in teacher.parameters():
            p.requires_grad = False
        print(f"distilling from {cfg['distill_from']} (alpha {cfg['distill_alpha']}, T {cfg['distill_temperature']})",
              flush=True)

    if cfg["scst"] and inputs.encoder is not None:          # SCST trains the decoder only
        for p in inputs.encoder.parameters():
            p.requires_grad = False
    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr"]}]
    if inputs.encoder is not None and any(p.requires_grad for p in inputs.encoder.parameters()):
        groups.append({"params": [p for p in inputs.encoder.parameters() if p.requires_grad], "lr": cfg["encoder_lr"]})
    opt = build_optimizer(groups, cfg["optimizer"], cfg["weight_decay"])

    loader = DataLoader(inputs.train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                        num_workers=cfg["workers"], pin_memory=device.type == "cuda",
                        persistent_workers=cfg["workers"] > 0)
    steps_per_epoch = len(loader) if not cfg["scst"] else math.ceil(len(splits["train"]) / cfg["scst_batch_images"])
    total_steps = steps_per_epoch * cfg["epochs"]
    scheduler = None
    if cfg["schedule"] == "warmup_cosine":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: warmup_cosine(s, cfg["warmup_steps"], total_steps))
    elif cfg["schedule"] not in ("plateau", "constant"):
        raise ValueError("schedule must be plateau, warmup_cosine or constant")

    unfreeze = {int(k): v for k, v in (cfg["unfreeze_schedule"] or {}).items()}

    def apply_unfreeze(epoch: int) -> None:
        """Gradual unfreezing (#24): at the start of `epoch`, unfreeze the scheduled block with encoder_lr."""
        if epoch in unfreeze and inputs.encoder is not None:
            new = inputs.encoder.set_trainable([unfreeze[epoch]])
            if new:
                opt.add_param_group({"params": new, "lr": cfg["encoder_lr"]})
                print(f"epoch {epoch}: unfroze {unfreeze[epoch]} ({sum(p.numel() for p in new) / 1e6:.1f}M params)",
                      flush=True)

    start_epoch, best, best_epoch, stall, step = 1, -1.0, 0, 0, 0
    train_done = False
    if (out / "last.pt").exists():                      # resume after a lost node / restart
        ck = load_checkpoint(out / "last.pt", device)
        model.load_state_dict(ck["model"])
        for e in sorted(unfreeze):                       # rebuild the param groups the optimizer state expects
            if e <= ck["epoch"]:
                apply_unfreeze(e)
        opt.load_state_dict(ck["optimizer"])
        if scheduler is not None and ck.get("scheduler"):
            scheduler.load_state_dict(ck["scheduler"])
        if inputs.encoder is not None and ck.get("encoder"):
            inputs.encoder.load_state_dict(ck["encoder"])
        start_epoch, best, best_epoch, stall, step = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["stall"], ck["step"]
        print(f"resumed from last.pt: epoch {ck['epoch']}, best val {cfg['select_metric']} {best:.4f}", flush=True)
        if stall >= cfg["patience"] or ck["epoch"] >= cfg["epochs"]:
            train_done = True
            print("training had already finished (early stop / max epochs): final evaluation only", flush=True)
    elif cfg["init_from"]:
        path = resolve_checkpoint(cfg["init_from"], out)
        ck = load_checkpoint(path, device)
        model.load_state_dict(ck["model"])
        if inputs.encoder is not None and ck.get("encoder"):
            inputs.encoder.load_state_dict(ck["encoder"])
        print(f"initialised from {path}" + (" (decoder + encoder)" if ck.get("encoder") else " (decoder)"), flush=True)

    val_names = sorted(splits["val"])
    val_refs = references(splits, "val")
    cider_scorer = None
    if cfg["scst"]:
        from src.cider import CiderD
        train_refs = references(splits, "train")
        cider_scorer = CiderD(train_refs)                # document frequencies from the training captions
    log = CsvLog(out / "train_log.csv", ["epoch", "step", "train_loss", "train_ce", "att_reg", "aux", "kd",
                                         "reward_sample", "reward_greedy", "grad_norm", "samples_per_s",
                                         "val_bleu4", "val_cider", "lr", "seconds"])

    def checkpoint(epoch: int) -> dict:
        return dict(model=model.state_dict(), optimizer=opt.state_dict(),
                    scheduler=scheduler.state_dict() if scheduler is not None else None,
                    encoder=inputs.encoder.state_dict() if inputs.encoder is not None else None,
                    epoch=epoch, best=best, best_epoch=best_epoch, stall=stall, step=step,
                    vocab=vocab.itos, config=cfg, run_id=run_id, commit=commit)

    def progress(status: str, epoch: int, extra: dict | None = None) -> dict:
        m = {"run_id": run_id, "smoke": False, "kind": "scst" if cfg["scst"] else "train", "status": status,
             "commit": commit, "gpu": gpu, "seed": cfg["seed"], "model": cfg["model"], "encoder": cfg["encoder"],
             "epochs_run": epoch, "best_epoch": best_epoch, "select_metric": cfg["select_metric"],
             f"val_{cfg['select_metric']}_greedy": round(best, 4), "seconds": timer.seconds(), **(extra or {})}
        write_json(out / "metrics.json", m)
        return m

    def validate():
        hyps, _ = generate(model, inputs, val_names, vocab, cfg["val_batch_size"], device)
        refs = {k: val_refs[k] for k in hyps}
        b4 = bleu4(refs, hyps)
        cid = compute_metrics(refs, hyps, meteor=False)["cider"] if cfg["select_metric"] == "cider" else None
        return b4, cid

    epoch = start_epoch - 1
    if cfg["scst"] and cfg["scst_eval_init"] and start_epoch == 1 and not train_done:
        # Score the starting model first, so SCST is measured against it and can never select a worse model.
        val_b4, val_cider = validate()
        best, best_epoch = (val_cider if cfg["select_metric"] == "cider" else val_b4), 0
        save_checkpoint(out / "best.pt", **checkpoint(0))
        log.write({"epoch": 0, "step": 0, "val_bleu4": round(val_b4, 4),
                   "val_cider": "" if val_cider is None else round(val_cider, 4),
                   "lr": opt.param_groups[0]["lr"], "seconds": timer.seconds()})
        print(f"epoch 0 (before SCST) | val BLEU-4 {val_b4:.4f}" + (f" CIDEr {val_cider:.4f}" if val_cider is not None else ""),
              flush=True)
    for epoch in (range(0) if train_done else range(start_epoch, cfg["epochs"] + 1)):
        apply_unfreeze(epoch)
        epoch_start = time.time()
        if cfg["scst"]:
            sums, n, samples = scst_epoch(cfg, model, inputs, splits, vocab, cider_scorer, opt, scheduler, device,
                                          epoch, max_steps, step)
            step += n
        else:
            model.train()
            inputs.train_mode()
            ss_prob = 0.0
            if cfg["scheduled_sampling"] > 0:
                ss_prob = cfg["scheduled_sampling"] * min(1.0, (epoch - 1) / max(1, cfg["ss_ramp_epochs"]))
            sums = {k: 0.0 for k in ("loss", "ce", "att_reg", "aux", "kd", "grad_norm")}
            n, samples = 0, 0
            for x, caps, _, _ in loader:
                caps = caps.to(device, non_blocking=True)
                targets = caps[:, 1:]
                with autocast(device, cfg["precision"]):
                    feats = inputs.encode(x)
                    if cfg["model"] == "sat":
                        logits, alphas = model(feats, caps, ss_prob=ss_prob)
                    else:
                        logits, alphas = model(feats, caps)
                    teacher_logits = None
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_logits = teacher(feats, caps)[0]
                ce = caption_loss(logits, targets, cfg["label_smoothing"])
                loss = ce
                parts = {"ce": ce.item(), "att_reg": 0.0, "aux": 0.0, "kd": 0.0}
                if getattr(model, "uses_att_reg", False) and cfg["lambda_att"]:
                    reg = attention_regulariser(alphas.float(), targets, cfg["att_reg_reduce"])
                    loss = loss + cfg["lambda_att"] * reg
                    parts["att_reg"] = reg.item()
                if cfg["aux_tags_weight"] > 0:
                    aux = F.binary_cross_entropy_with_logits(model.aux_logits(model._last_memory).float(),
                                                             tag_targets(caps, len(vocab)))
                    loss = loss + cfg["aux_tags_weight"] * aux
                    parts["aux"] = aux.item()
                if teacher_logits is not None:
                    kd = distill_loss(logits, teacher_logits, targets, cfg["distill_temperature"])
                    loss = (1 - cfg["distill_alpha"]) * loss + cfg["distill_alpha"] * kd
                    parts["kd"] = kd.item()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg["grad_clip"])
                opt.step()
                if scheduler is not None:
                    scheduler.step()
                step += 1
                n += 1
                samples += caps.size(0)
                sums["loss"] += loss.item()
                sums["grad_norm"] += float(gn)
                for k in ("ce", "att_reg", "aux", "kd"):
                    sums[k] += parts[k]
                if (max_steps and step >= max_steps) or (cfg["debug_steps_per_epoch"] and n >= cfg["debug_steps_per_epoch"]):
                    break

        val_b4, val_cider = validate()
        current = val_cider if cfg["select_metric"] == "cider" else val_b4
        if current > best:
            best, best_epoch, stall = current, epoch, 0
            save_checkpoint(out / "best.pt", **checkpoint(epoch))
        else:
            stall += 1
            if cfg["schedule"] == "plateau" and stall % cfg["lr_patience"] == 0:
                for g in opt.param_groups:
                    g["lr"] *= cfg["lr_decay"]
        save_checkpoint(out / "last.pt", **checkpoint(epoch))
        avg = lambda k: round(sums.get(k, 0.0) / max(n, 1), 4)
        log.write({"epoch": epoch, "step": step, "train_loss": avg("loss"), "train_ce": avg("ce"),
                   "att_reg": avg("att_reg"), "aux": avg("aux"), "kd": avg("kd"),
                   "reward_sample": avg("reward_sample"), "reward_greedy": avg("reward_greedy"),
                   "grad_norm": avg("grad_norm"), "samples_per_s": round(samples / max(time.time() - epoch_start, 1e-6), 1),
                   "val_bleu4": round(val_b4, 4), "val_cider": "" if val_cider is None else round(val_cider, 4),
                   "lr": opt.param_groups[0]["lr"], "seconds": timer.seconds()})
        progress("training", epoch)
        print(f"epoch {epoch} | loss {avg('loss'):.3f} | val BLEU-4 {val_b4:.4f}"
              + (f" CIDEr {val_cider:.4f}" if val_cider is not None else "")
              + f" (best {cfg['select_metric']} {best:.4f} @ {best_epoch}) | {timer.seconds():.0f}s", flush=True)
        if stall >= cfg["patience"]:
            print(f"early stop: no improvement for {stall} epochs", flush=True)
            break
        if max_steps and step >= max_steps:
            break

    # Final evaluation with the best checkpoint.
    best_ck = load_checkpoint(out / "best.pt", device)
    model.load_state_dict(best_ck["model"])
    if inputs.encoder is not None and best_ck.get("encoder"):
        inputs.encoder.load_state_dict(best_ck["encoder"])
    results, attn_all = {}, {}
    ms_per_image = None
    for split in ("val", "test"):
        names = sorted(splits[split])
        t0 = time.time()
        hyps, attn = generate_beam(model, inputs, names, vocab, cfg, device)
        if split == "test":
            ms_per_image = round((time.time() - t0) * 1000 / max(len(names), 1), 1)
        results[split] = compute_metrics(references(splits, split), hyps)
        attn_all[split] = (hyps, attn)
    write_samples(out / "samples.md", attn_all["test"][0], references(splits, "test"), cfg["n_samples"])
    test = results["test"]
    test["ms_per_image_beam"] = ms_per_image
    if cfg["model"] in ("sat", "transformer"):
        from src.models.sat import attention_entropy
        save_attention_examples(out / "attention", data, attn_all["test"][1], cfg["n_attention"])
        test["attention_entropy"] = attention_entropy([a for _, a in attn_all["test"][1].values()])
    metrics = progress("finished", epoch, {**{k: test[k] for k in ("bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider")},
                                          "decode": f"beam{cfg['beam_size']}", "test": test, "val": results["val"]})
    print(f"test: CIDEr {test['cider']:.3f}, BLEU-4 {test['bleu4']:.3f} (beam {cfg['beam_size']}) | {timer.seconds():.0f}s", flush=True)
    return metrics


def scst_epoch(cfg, model, inputs, splits, vocab, cider_scorer, opt, scheduler, device, epoch, max_steps, step0):
    """One epoch of self-critical sequence training (#41): reward = CIDEr-D(sampled) - CIDEr-D(greedy).

    Captions are sampled without gradients; their log-probabilities are then recomputed in one teacher-forced
    pass (dropout off) so the gradient is exact. The encoder is not trained.
    """
    from src.data import END, PAD, START, clean_caption
    from src.decode import greedy, sample
    import numpy as np
    from src.utils import autocast
    names = sorted(splits["train"])
    random.Random(cfg["seed"] * 1000 + epoch).shuffle(names)
    refs = {n: [" ".join(clean_caption(c)) for c in caps] for n, caps in splits["train"].items()}
    sums = {k: 0.0 for k in ("loss", "ce", "att_reg", "aux", "kd", "grad_norm", "reward_sample", "reward_greedy")}
    n, samples = 0, 0
    for i in range(0, len(names), cfg["scst_batch_images"]):
        chunk = names[i:i + cfg["scst_batch_images"]]
        k = cfg["scst_samples"]
        model.eval()
        with autocast(device, cfg["precision"]):
            feats = inputs.eval_features(chunk)
            if k > 1:
                feats = feats.repeat_interleave(k, dim=0)        # rows: image0 x k, image1 x k, ...
            with torch.no_grad():
                sampled = sample(model, feats)
                base = greedy(model, feats[::k])[0] if cfg["scst_baseline"] == "greedy" else None
        to_str = lambda seqs: [" ".join(vocab.itos[t] for t in s) for s in seqs]
        img_refs = [refs[c] for c in chunk for _ in range(k)]
        r_s = cider_scorer.batch(to_str(sampled), img_refs)
        if cfg["scst_baseline"] == "greedy":
            r_g = np.repeat(cider_scorer.batch(to_str(base), [refs[c] for c in chunk]), k)
        else:
            group = r_s.reshape(len(chunk), k)
            r_g = ((group.sum(1, keepdims=True) - group) / (k - 1)).reshape(-1)   # mean of the other samples
        adv = torch.tensor(r_s - r_g, device=device, dtype=torch.float32)
        length = max(len(s) for s in sampled) + 2
        seq = torch.full((len(sampled), length), PAD, dtype=torch.long, device=device)
        for j, s in enumerate(sampled):
            seq[j, : len(s) + 2] = torch.tensor([START] + s + [END], device=device)
        with autocast(device, cfg["precision"]):
            logits, _ = model(feats, seq)
        targets = seq[:, 1:]
        logp = torch.log_softmax(logits.float(), dim=-1).gather(2, targets.unsqueeze(-1)).squeeze(-1)
        logp = (logp * (targets != PAD)).sum(dim=1)
        loss = -(adv * logp).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg["grad_clip"])
        opt.step()
        if scheduler is not None:
            scheduler.step()
        n += 1
        samples += len(chunk)
        sums["loss"] += loss.item()
        sums["grad_norm"] += float(gn)
        sums["reward_sample"] += float(r_s.mean())
        sums["reward_greedy"] += float(r_g.mean())
        if (max_steps and step0 + n >= max_steps) or (cfg["debug_steps_per_epoch"] and n >= cfg["debug_steps_per_epoch"]):
            break
    return sums, n, samples


def lr_find(cfg, run_id, model, inputs, out, device, commit, gpu, timer) -> dict:
    """LR range test (#6): LR grows exponentially from lr_finder_min to lr_finder_max over lr_finder_steps;
    stops when the smoothed loss exceeds 4x its minimum. Suggested LR = LR at the minimum smoothed loss / 10."""
    from src.data import collate
    from src.models.sat import attention_regulariser, caption_loss
    from src.utils import CsvLog, autocast, build_optimizer
    loader = DataLoader(inputs.train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                        num_workers=cfg["workers"])
    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg["lr_finder_min"]}]
    opt = build_optimizer(groups, cfg["optimizer"], cfg["weight_decay"])
    n_steps = cfg["lr_finder_steps"]
    ratio = (cfg["lr_finder_max"] / cfg["lr_finder_min"]) ** (1 / max(1, n_steps - 1))
    log = CsvLog(out / "lr_finder.csv", ["step", "lr", "loss", "smoothed"])
    model.train()
    inputs.train_mode()
    rows, smoothed, best, lr = [], None, float("inf"), cfg["lr_finder_min"]
    it = iter(loader)
    for s in range(n_steps):
        try:
            x, caps, _, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x, caps, _, _ = next(it)
        for g in opt.param_groups:
            g["lr"] = lr
        caps = caps.to(device)
        with autocast(device, cfg["precision"]):
            logits, alphas = model(inputs.encode(x), caps)
        loss = caption_loss(logits, caps[:, 1:], cfg["label_smoothing"])
        if getattr(model, "uses_att_reg", False) and cfg["lambda_att"]:
            loss = loss + cfg["lambda_att"] * attention_regulariser(alphas.float(), caps[:, 1:], cfg["att_reg_reduce"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(groups[0]["params"], cfg["grad_clip"])
        opt.step()
        value = loss.item()
        smoothed = value if smoothed is None else 0.9 * smoothed + 0.1 * value
        corrected = smoothed / (1 - 0.9 ** (s + 1))
        rows.append((lr, corrected))
        log.write({"step": s, "lr": lr, "loss": round(value, 4), "smoothed": round(corrected, 4)})
        best = min(best, corrected)
        if s > 10 and (not math.isfinite(corrected) or corrected > 4 * best):
            break
        lr *= ratio
    best_lr = min(rows, key=lambda r: r[1])[0]
    suggested = best_lr / 10
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot([r[0] for r in rows], [r[1] for r in rows])
        ax.axvline(suggested, ls="--", color="gray")
        ax.set_xscale("log")
        ax.set_xlabel("learning rate")
        ax.set_ylabel("smoothed training loss")
        ax.set_title(f"{cfg['model']}: suggested lr {suggested:.1e}")
        fig.tight_layout()
        fig.savefig(out / "lr_finder.png", dpi=110)
        plt.close(fig)
    except Exception as e:  # the CSV is the result; the figure is a convenience
        print(f"lr_finder plot failed: {e}", flush=True)
    metrics = {"run_id": run_id, "smoke": False, "kind": "lr_finder", "status": "finished", "commit": commit,
               "gpu": gpu, "seed": cfg["seed"], "model": cfg["model"], "encoder": cfg["encoder"],
               "steps": len(rows), "lr_at_min_loss": best_lr, "suggested_lr": suggested, "seconds": timer.seconds()}
    write_json(out / "metrics.json", metrics)
    print(f"lr finder: min smoothed loss at lr {best_lr:.2e}; suggested lr {suggested:.2e}", flush=True)
    return metrics


def write_samples(path: Path, hyps: dict, refs: dict, n: int) -> None:
    lines = ["| image | generated | reference 1 | reference 2 |", "|---|---|---|---|"]
    for name in sorted(hyps)[:n]:
        lines.append(f"| {name} | {hyps[name][0]} | {refs[name][0]} | {refs[name][1]} |")
    Path(path).write_text("\n".join(lines) + "\n")


def save_attention_examples(folder: Path, data: Path, attn: dict, n: int) -> None:
    from src.visualize import save_attention_figure
    for name in sorted(attn)[:n]:
        words, alphas = attn[name]
        if alphas is not None and words:
            save_attention_figure(Path(data) / "flickr8k" / "Images" / name, words, alphas,
                                  Path(folder) / f"{Path(name).stem}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="only report the environment")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    run_id = args.config.stem  # configs/<id>.json
    if args.smoke or config.get("smoke"):
        time.sleep(float(config.get("smoke_seconds", 0)))   # lets tests simulate a longer run
        smoke(args, config, run_id)
        return
    if args.data is None or args.out is None:
        sys.exit("--data and --out are required for training")
    try:
        cfg = resolve_config(config)
    except ValueError as e:
        sys.exit(str(e))
    train(cfg, run_id, args.data, args.out, args.max_steps)


if __name__ == "__main__":
    main()
