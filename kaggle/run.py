"""Runs on Kaggle. scripts/launch_kaggle.sh fills in __COMMIT__, __CONFIG__, __DATA__ and __REPO__.

Clones the private GitHub repo at the launched commit, installs requirements and runs src.train.
Needs the Kaggle secret GH_TOKEN (fine-grained GitHub token, Contents: read-only, repo captioning)
attached to this notebook. The token is never printed.
"""
import subprocess
import sys

COMMIT = "__COMMIT__"
CONFIG = "__CONFIG__"
DATA = "__DATA__"
REPO = "__REPO__"

SRC = "/tmp/captioning"  # outside /kaggle/working, so the code is not downloaded as output
OUT = "/kaggle/working/output"
SECRET_LABELS = ["GH_TOKEN", "GH_token"]  # spec name first, then the label used on Kaggle


def step(name: str, cmd: list[str], **kw) -> None:
    """Run one step; on failure exit with the step name only (commands may contain the token)."""
    print(f"== {name}", flush=True)
    if subprocess.run(cmd, **kw).returncode != 0:
        sys.exit(f"step failed: {name}")


def main() -> None:
    if COMMIT.startswith("__"):
        sys.exit("run.py must be launched with scripts/launch_kaggle.sh")

    from kaggle_secrets import UserSecretsClient
    token = None
    for label in SECRET_LABELS:  # secret labels are case-sensitive
        try:
            token = UserSecretsClient().get_secret(label)
            print(f"== using secret {label}", flush=True)
            break
        except Exception:
            continue
    if not token:
        sys.exit(f"No Kaggle secret {' or '.join(SECRET_LABELS)} attached to this notebook (Add-ons > Secrets).")

    step("clone", ["git", "clone", "-q", f"https://x-access-token:{token}@github.com/{REPO}.git", SRC],
         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    step(f"checkout {COMMIT[:7]}", ["git", "-C", SRC, "checkout", "-q", COMMIT])
    step("pip install", [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=SRC)
    step("train", [sys.executable, "-m", "src.train", "--config", CONFIG, "--data", DATA, "--out", OUT], cwd=SRC)


if __name__ == "__main__":
    main()
