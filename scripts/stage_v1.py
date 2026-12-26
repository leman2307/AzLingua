"""Stage only public V1 files. This command never commits or pushes."""
from pathlib import Path
import subprocess


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def main():
    if git("branch", "--show-current") != "main" or git("rev-parse", "--show-prefix"):
        raise SystemExit("Run from the repository root on main.")
    if git("diff", "--cached", "--name-only"):
        raise SystemExit("Review existing staged changes before staging V1.")
    files = [
        "README.md", "docs/news_model_card.md", "docs/release_v1.md",
        "docs/news_reproduction.md", "configs/az_news_sentiment.json",
        "scripts/stage_v1.py", "reports/metrics/news_model_comparison.csv",
    ]
    modules = {
        "data": "news news_audit news_eda news_split news_leakage",
        "training": "news_experiment news_release",
        "evaluation": "news_comparison news_final v1",
        "inference": "news",
    }
    for folder, names in modules.items():
        for name in names.split():
            files.append(f"src/azlingua/{folder}/{name}.py")
            if folder != "inference":
                files.append(f"tests/unit/test_{name}.py")
    for name in ("quality_audit", "manual_review", "eda", "splits", "leakage",
                 "experiment", "model_comparison", "final_selection",
                 "heldout_started", "heldout_evaluation"):
        files.append(f"reports/metrics/news_{name}.json")
    for name in ("eda", "validation_confusion", "heldout_confusion"):
        files.append(f"reports/figures/news_{name}.png")
    missing = [name for name in files if not Path(name).is_file() or Path(name).is_symlink()]
    if missing:
        raise SystemExit(f"Missing or unsafe release paths: {missing}")
    git("add", "--", *files)
    subprocess.run(["git", "diff", "--cached", "--check"], check=True)
    print(git("diff", "--cached", "--stat"))


if __name__ == "__main__":
    main()
