# Repository Contribution Rules

This repository intentionally tracks only the following files:

- `AGENTS.md` (shared contribution rules)
- `config.py`
- `demo_app.py`
- `vision_plugins/vision_manager.py`

Do not add, stage, commit, or push any other file. Other project files may
exist locally or be supplied separately; their presence is not permission to
include them in this repository.

Before committing:

1. Stage only explicitly named allowed files. Never use `git add .`, `git add
   -A`, or `git commit -a`.
2. Run `git diff --cached --name-only` and verify every staged path is in the
   allowlist above. Unstage anything else before committing.
3. Before pushing, inspect `git log --oneline origin/main..HEAD` and
   `git diff --name-only origin/main...HEAD`. Do not push if the commits include
   changes to any other path.

If a requested change depends on another file, do not add that dependency
without explicit user approval. Explain the dependency and ask how to proceed.

These instructions guide contributors and AI tools; they are not a technical
security boundary. Enforce the same allowlist with repository rules or a
server-side check if strict enforcement is required.
