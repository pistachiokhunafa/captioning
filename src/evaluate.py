"""Caption metrics with pycocoevalcap (PROJECT_SPEC.md §6).

Input: refs {image_id: [5 reference strings]}, hyps {image_id: [1 generated string]}, already cleaned
(lowercase, no punctuation; src.data.clean_caption), so pycocoevalcap's Java tokenizer is not needed.
METEOR needs Java: if it is missing or fails, it is skipped and recorded as None.
"""
from __future__ import annotations

import shutil
import subprocess


def java_works() -> bool:
    """True if a real Java runtime answers (macOS has a /usr/bin/java stub without one; METEOR would hang)."""
    if not shutil.which("java"):
        return False
    try:
        return subprocess.run(["java", "-version"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def bleu4(refs: dict, hyps: dict) -> float:
    """BLEU-4 only (fast; used for per-epoch validation)."""
    from pycocoevalcap.bleu.bleu import Bleu
    score, _ = Bleu(4).compute_score(refs, hyps, verbose=0)
    return float(score[3])


def compute_metrics(refs: dict, hyps: dict, meteor: bool = True) -> dict:
    """BLEU-1..4, ROUGE-L, CIDEr and (if Java works) METEOR."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    if set(refs) != set(hyps):
        raise ValueError("refs and hyps must have the same image ids")
    if any(len(h) != 1 for h in hyps.values()):
        raise ValueError("each image needs exactly one generated caption")
    bleu, _ = Bleu(4).compute_score(refs, hyps, verbose=0)
    out = {f"bleu{i + 1}": round(float(b), 4) for i, b in enumerate(bleu)}
    out["rouge_l"] = round(float(Rouge().compute_score(refs, hyps)[0]), 4)
    out["cider"] = round(float(Cider().compute_score(refs, hyps)[0]), 4)
    out["meteor"] = None
    if meteor and java_works():
        try:
            from pycocoevalcap.meteor.meteor import Meteor
            out["meteor"] = round(float(Meteor().compute_score(refs, hyps)[0]), 4)
        except Exception as e:  # Java present but METEOR failed: skip, as the spec allows
            out["meteor_error"] = str(e)[:200]
    return out
