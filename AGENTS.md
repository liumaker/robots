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

## Adding or Registering a Vision Plugin

The steps below describe the integration points; they do not expand the file
allowlist above. A plugin implementation, helper module, model weight, or other
asset under `vision_plugins/` is outside the current allowlist and may also be
ignored by `.gitignore`. Do not unignore, stage, or commit those paths unless
the user explicitly approves expanding the repository's tracked-file scope.
If approval is not given, do not add manager/config references to a plugin
module that cannot be included in the repository.

For an approved plugin addition:

1. Inspect a nearby plugin and its base class first. Prefer the existing
   `BaseVisionPlugin` contract or a shared plugin base already used for the
   same inference pattern. When `VisionManager` supplies `frame_source`, use
   that shared frame source instead of opening another RTSP connection.
2. Implement inference and lifecycle behavior in the plugin module. Return
   `(result_text, annotated_frame, anomaly_list)` from `infer()`, and release
   model, camera, worker-thread, and other resources in `close()` as needed.
   Validate required model classes and configuration during initialization.
3. Add a default-off `ENABLE_<PLUGIN>` flag and any plugin-specific model path
   or inference parameters to `config.py`. Keep defaults consistent with the
   model and document paths/thresholds next to their settings.
4. In `vision_plugins/vision_manager.py`, read the new settings using the
   existing `_get_cfg` pattern and add one `plugin_registry` entry. Keep its
   `key`, module path, class name, enabled flag, and constructor kwargs
   consistent. Use the manager's capture-worker mode only when the plugin
   does not manage its own capture loop.
5. In `demo_app.py`, map the platform detection-item value to the same plugin
   key in `type_to_plugin`, and map that key to its `ENABLE_<PLUGIN>` name in
   `_ENABLE_KEYS`. Both mappings must agree with the manager registry key so
   task-triggered loading and enable/disable updates reach the same plugin.
   Add the plugin cache directory to startup cache cleanup only if that list
   is still used and the plugin's cached bytecode needs clearing.
6. Verify the module imports, the configured weights exist, the model exposes
   the expected classes, and a representative frame returns the interface's
   expected result tuple. Check task mapping and enable/disable behavior, then
   run `git diff --check` and inspect the changed paths.
7. Before staging, include only explicitly approved paths. Run
   `git diff --cached --name-only` and verify every staged path against the
   allowlist. A local ignored plugin directory is not a shipped plugin; do not
   leave tracked config or manager code that references an unavailable module.

These instructions guide contributors and AI tools; they are not a technical
security boundary. Enforce the same allowlist with repository rules or a
server-side check if strict enforcement is required.
