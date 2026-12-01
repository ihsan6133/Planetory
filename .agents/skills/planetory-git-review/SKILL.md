---
name: planetory-git-review
description: >-
  Pre-commit code review, verification, and git workflow for Planetory.
  Use before committing and pushing changes to GitHub.
---

# Planetory Pre-Commit Review & Git Workflow

## Pre-Commit Checklist

1. **Static Analysis**: Run `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings`.
2. **Test Verification**: Run `cargo test --workspace` and confirm every unit and integration test passes with zero skipped or relaxed assertions.
3. **Self-Review Diff**:
   - Check `git status` and `git diff` for leftover debug prints, dead code, duplicated logic, or missing docstrings on public items.
   - Verify `.gitignore` excludes `target/`, save test artifacts, and OS junk files.
   - Verify no credentials, binaries, or extraneous temp files are staged.
4. **Commit & Push**:
   - Stage intended files cleanly (`git add ...`).
   - Write a clear, descriptive commit message summarizing tested behavior.
   - Push to `origin main` (`https://github.com/ihsan6133/Planetory.git`).
