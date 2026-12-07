# Father-of-Main Release Rules

All releases and rollbacks on `main` are governed by the Father-of-Main release system and enforced by `.githooks/pre-push`.

## Mandatory Rules

1. **Never run raw `git push origin main` or `--force`.**
   Direct pushes, branch deletions, and force-pushes to `main` are blocked by `.githooks/pre-push`.
2. **Always release via `.\scripts\release.cmd -Message "<summary>"`.**
   This runs the pre-release audit, updates version metadata, creates the annotated `vYYYY.MM.DD.N` tag, and pushes `main` and the tag atomically.
3. **Never manually edit `version.json` or `sw.js` version strings before a release.**
   These files are managed automatically by the release and rollback scripts.
4. **Never auto-commit or release without explicit user approval.**
   Always confirm with the user before creating a release commit, tag, or push.
5. **Always use `.\scripts\rollback.cmd` for forward rollbacks.**
   Rollbacks must be forward-only commits with a new `vYYYY.MM.DD.N` tag; never rewrite `main` history.
