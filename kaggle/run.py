"""Runs on Kaggle. scripts/launch.sh fills in COMMIT, CONFIG and RUN_ID before pushing.

Clones the private GitHub repo at the exact commit that was launched, then runs src/train.py.
Needs a Kaggle secret named GITHUB_TOKEN (a fine-grained, read-only token for this repo),
attached to the notebook named in kaggle/kernel-metadata.json.
"""
import os
import shutil
import subprocess
import sys

COMMIT = "__COMMIT__"
CONFIG = "__CONFIG__"
RUN_ID = "__RUN_ID__"

REPO = "pistachiokhunafa/captioning"
SRC = "/tmp/captioning"  # outside /kaggle/working, so the code is not downloaded as output
OUT = f"/kaggle/working/{RUN_ID}"


def sh(cmd, **kw):
    """Run a command; on failure, exit without echoing the command (it may contain the token)."""
    result = subprocess.run(cmd, **kw)
    if result.returncode != 0:
        sys.exit(f"command failed: {cmd[0]} {cmd[1] if len(cmd) > 1 else ''} (exit {result.returncode})")


def main():
    if COMMIT.startswith("__"):
        sys.exit("run.py must be launched with scripts/launch.sh")

    from kaggle_secrets import UserSecretsClient
    token = UserSecretsClient().get_secret("GITHUB_TOKEN")

    sh(["git", "clone", "-q", f"https://x-access-token:{token}@github.com/{REPO}.git", SRC],
       stderr=subprocess.DEVNULL)
    sh(["git", "-C", SRC, "checkout", "-q", COMMIT])

    os.makedirs(OUT, exist_ok=True)
    shutil.copy(os.path.join(SRC, CONFIG), os.path.join(OUT, "config.json"))

    # Stream train.py's output to the Kaggle log and to OUT/stdout.txt.
    cmd = [sys.executable, "src/train.py", "--config", CONFIG, "--run-id", RUN_ID, "--out", OUT]
    with open(os.path.join(OUT, "stdout.txt"), "w") as log:
        proc = subprocess.Popen(cmd, cwd=SRC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        proc.wait()
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
