# Note on this run

- Trained at commit 5113a2e (epochs 1-13; early stop at epoch 13, best val BLEU-4 0.2002 at epoch 5).
- The first final evaluation crashed while drawing attention heatmaps (matplotlib was missing on the node).
- The final evaluation was re-run from the saved checkpoints at commit a60f5f0 (no retraining).
- `git diff 5113a2e a60f5f0 -- src/` changes only src/train.py: a resumed run whose training had already
  finished skips straight to the final evaluation. Model, training, decoding and metric code are identical,
  so the reported test metrics are those of the model trained at 5113a2e.
- metrics.json "commit" is the evaluation commit (a60f5f0).
