"""Generate every run config for the combined session (seeds, CORE ablations, EXTRA runs) from one table.

    python scripts/make_session_configs.py --date 2026-12-14            writes configs/<date>_<name>_s<seed>.json
    python scripts/make_session_configs.py --date 2026-12-14 --list     prints the run list with tiers and estimates

est_gpu_min: L4 minutes. Measured in S2 for SAT/baseline (frozen SAT ~12, baseline ~5, sat-ft ~13);
Transformer, scratch, SCST and CLIP numbers are estimates until measured.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TF = {"model": "transformer", "encoder": "frozen"}
SAT = {"model": "sat", "encoder": "frozen"}


def runs(date: str) -> list[dict]:
    """Each entry: name, seed, tier, purpose, est (L4 min), config overrides. Deps use full run ids."""
    rid = lambda name, seed=0: f"{date}_{name}_s{seed}"
    S2 = "2026-12-14"   # sat-frozen_s0 etc. were trained in S2 (checkpoints on the T7; uploaded as dependencies)
    r = []
    add = lambda name, seed, tier, purpose, est, cfg: r.append(
        dict(name=name, seed=seed, tier=tier, purpose=purpose, est=est, cfg={**cfg, "seed": seed}))
    ft_tf = {"model": "transformer", "encoder": "finetune", "epochs": 5, "encoder_lr": 1e-4, "batch_size": 64,
             "warmup_steps": 200}
    ft_sat = {"model": "sat", "encoder": "finetune", "epochs": 5, "encoder_lr": 1e-4}
    # --- headline runs (CORE): 3 seeds each; s0 of baseline/sat already done in S2
    for s in (0, 1, 2):
        add("tf3-frozen", s, "CORE", "headline Model B", 20, TF)
        add("tf3-ft", s, "CORE", "headline Model B, layer4 fine-tuned", 22,
            {**ft_tf, "init_from": rid("tf3-frozen", s)})
    for s in (1, 2):
        add("baseline-frozen", s, "CORE", "headline seed", 6, {"model": "baseline", "encoder": "frozen"})
        add("sat-frozen", s, "CORE", "headline seed", 12, SAT)
        add("sat-ft", s, "CORE", "headline seed", 13, {**ft_sat, "init_from": rid("sat-frozen", s)})
    # --- CORE ablations (TECHNIQUES §6), seed 0
    add("sat-nolambda", 0, "CORE", "A1 no attention regulariser", 12, {**SAT, "lambda_att": 0.0})
    add("sat-nobeta", 0, "CORE", "A2 no gate beta", 12, {**SAT, "use_beta": False})
    add("sat-scratch", 0, "CORE", "A3 random-init encoder, no transfer", 60,
        {"model": "sat", "encoder": "scratch", "epochs": 10, "encoder_lr": 4e-4})
    add("sat-rmsprop", 0, "CORE", "A4 RMSprop (lr as Adam)", 14, {**SAT, "optimizer": "rmsprop"})
    add("sat-sgd", 0, "CORE", "A4 SGD + momentum 0.9 (lr 0.05)", 14, {**SAT, "optimizer": "sgd", "lr": 0.05})
    add("sat-glove-frozen", 0, "CORE", "A5 GloVe-300 frozen + Linear", 14, {**SAT, "embedding": "glove_frozen"})
    add("sat-glove-ft", 0, "CORE", "A5 GloVe-300 fine-tuned + Linear", 14, {**SAT, "embedding": "glove_ft"})
    add("tf3-sinpos", 0, "CORE", "A6 sinusoidal positions", 20, {**TF, "pos_enc": "sinusoidal"})
    add("tf3-notie", 0, "CORE", "A6b no weight tying", 20, {**TF, "tie_weights": False})
    add("tf3-postln-nowarmup", 0, "CORE", "A7 post-LN, no warmup", 20, {**TF, "ln_position": "post", "warmup_steps": 0})
    add("tf3-nols", 0, "CORE", "A8 label smoothing 0", 20, {**TF, "label_smoothing": 0.0})
    add("tf3-definit", 0, "CORE", "A9 default PyTorch init", 20, {**TF, "init": "default"})
    add("tf3-frac25", 0, "CORE", "A10 25% of training images", 10, {**TF, "train_fraction": 0.25})
    add("tf3-frac50", 0, "CORE", "A10 50% of training images", 14, {**TF, "train_fraction": 0.5})
    add("tf3-r50", 0, "CORE", "A12 ResNet-50 features", 20, {**TF, "features": "features_resnet50"})
    add("sat-ft-aug", 0, "CORE", "#27 augmentation in a fine-tune row", 14,
        {**ft_sat, "augment": True, "init_from": f"{S2}_sat-frozen_s0"})
    add("sat-lrfind", 0, "CORE", "#6 LR range test, Model A", 4, {**SAT, "lr_finder": True})
    add("tf3-lrfind", 0, "CORE", "#6 LR range test, Model B", 4, {**TF, "lr_finder": True})
    # --- EXTRA-1
    add("tf3-ft-scst", 0, "EXTRA-1", "#41 SCST (CIDEr-D reward, greedy baseline)", 30,
        {"model": "transformer", "encoder": "finetune", "init_from": rid("tf3-ft", 0), "scst": True, "lr": 2e-5,
         "schedule": "constant", "epochs": 15, "patience": 4, "select_metric": "cider", "batch_size": 64})
    # (8 hparam-search trials come from scripts/hparam_search.py)
    # --- EXTRA-2
    add("tf3-clip", 0, "EXTRA-2", "A12 CLIP ViT-B/16 patch features", 20, {**TF, "features": "features_clip"})
    add("sat-ft-unfreeze", 0, "EXTRA-2", "A11 gradual unfreezing layer4 -> +layer3 at epoch 3", 20,
        {**ft_sat, "unfreeze_schedule": {"3": "layer3"}, "init_from": f"{S2}_sat-frozen_s0"})
    add("sat-gru", 0, "EXTRA-2", "A14 GRU decoder", 12, {**SAT, "rnn_cell": "gru"})
    add("tf2-small-distill", 0, "EXTRA-2", "#45 distilled 2-layer d=256 student of tf3-frozen_s0", 15,
        {**TF, "d_model": 256, "n_layers": 2, "n_heads": 4, "ffn": 1024, "distill_from": rid("tf3-frozen", 0)})
    # --- EXTRA-3
    add("tf3-aux", 0, "EXTRA-3", "A13 multi-task aux tag head (weight 0.5)", 20, {**TF, "aux_tags_weight": 0.5})
    add("sat-ss", 0, "EXTRA-3", "A15 scheduled sampling (max 0.25)", 14, {**SAT, "scheduled_sampling": 0.25})
    for e in r:
        e["run_id"] = rid(e["name"], e["seed"])
    return r


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", required=True)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    entries = runs(args.date)
    if args.list:
        for e in entries:
            print(f"{e['tier']:8s} {e['est']:4d} min  {e['run_id']:40s} {e['purpose']}")
        return
    for e in entries:
        cfg = {**e["cfg"], "est_gpu_min": e["est"], "notes": f"{e['tier']}: {e['purpose']}"}
        path = ROOT / "configs" / f"{e['run_id']}.json"
        path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"wrote {len(entries)} configs")


if __name__ == "__main__":
    main()
