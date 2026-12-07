# Father-of-Main Release & Rollback Guide

The **Father-of-Main** system enforces numbered, audited, and reversible production releases on `main`. Every production deployment goes through a release or forward-rollback script that keeps `version.json`, `sw.js`, `CHANGELOG.md`, and annotated Git tags (`vYYYY.MM.DD.N`) in sync.

---

## 1. Architecture & Tracked Files

| Component | Path | Purpose |
| --- | --- | --- |
| Version manifest | [`version.json`](../version.json) | Tracks `tag`, `branch`, `commit`, `releasedAt`, and `summary` |
| Service Worker | [`sw.js`](../sw.js) | Keeps `VERSION` and `CACHE_VERSION` (`CACHE_NAME`) synced to the release tag |
| Changelog | [`CHANGELOG.md`](../CHANGELOG.md) | Prepends a dated `## [vYYYY.MM.DD.N] - YYYY-MM-DD` section per release |
| Release script | [`scripts/release.cmd`](../scripts/release.cmd) | Runs audit gate, bumps version files, commits, tags, and pushes `main` + tag |
| Rollback script | [`scripts/rollback.cmd`](../scripts/rollback.cmd) | Safe forward-only rollback to a previous tag with a new `vYYYY.MM.DD.N` tag |
| History & live check | [`scripts/history.cmd`](../scripts/history.cmd) | Lists tags, compares releases, and checks live `version.json` |
| Hook installer | [`scripts/setup-hooks.cmd`](../scripts/setup-hooks.cmd) | Sets `git config core.hooksPath .githooks` |
| Pre-push hook | [`.githooks/pre-push`](../.githooks/pre-push) | Blocks raw untagged pushes, deletions, and force-pushes to `main` |
| AI / team rulebook | [`.agents/rules/father-of-main-release.md`](../.agents/rules/father-of-main-release.md) | Mandatory rules for AI agents and contributors |

---

## 2. First-Time Setup (Per Clone)

After cloning the repository on a new machine, configure Git to use the repository's `.githooks` directory:

```cmd
.\scripts\setup-hooks.cmd
```

This runs:
```cmd
git config core.hooksPath .githooks
```

---

## 3. Publishing a Release

### Standard Release

Ensure you are on `main` and synced with `origin/main`, then run:

```cmd
.\scripts\release.cmd -Message "Describe what changed"
```

### Flags

| Flag | Description |
| --- | --- |
| `-Message "<summary>"` | Release summary (prompted interactively if omitted, except in `-DryRun`). |
| `-DryRun` | Simulates the release: checks `main` sync, runs audit, prints the next `vYYYY.MM.DD.N` tag and `git status`, without modifying files or Git state. |
| `-SkipAudit` | Skips `python verify_links_and_assets.py --local-only`. Use only when explicitly needed. |
| `-Yes` | Skips the interactive confirmation prompt. |

### What `release.cmd` Does Step-by-Step

1. **Branch & sync check**: Verifies the current branch is `main`, runs `git fetch origin`, and aborts if `main` is behind or diverged from `origin/main`.
2. **Pre-release audit gate**: Runs `python verify_links_and_assets.py --local-only` and aborts if any tier fails (unless `-SkipAudit` is passed).
3. **Tag calculation**: Finds existing tags for today (`vYYYY.MM.DD.*`) and computes the next sequential tag (`vYYYY.MM.DD.1`, `vYYYY.MM.DD.2`, ...).
4. **Confirmation**: Displays the planned tag, summary, and `git status --short`, asking for confirmation unless `-Yes` is passed.
5. **Version & changelog sync**:
   - Updates `version.json` (`tag`, `branch`, `commit`, `releasedAt`, `summary`).
   - Updates `VERSION` and `CACHE_VERSION` in `sw.js` (if present).
   - Prepends `## [vYYYY.MM.DD.N] - YYYY-MM-DD` to `CHANGELOG.md`.
6. **Commit, tag & atomic push**:
   - Stages all changes (`git add -A`) and commits `[vYYYY.MM.DD.N] <summary>`.
   - Creates an annotated tag `vYYYY.MM.DD.N`.
   - Pushes `main` and `refs/tags/vYYYY.MM.DD.N` together in one `git push` so `.githooks/pre-push` validates both atomically.

---

## 4. Inspecting Release History & Live Deployment

### List Recent Releases

```cmd
.\scripts\history.cmd
```

### Inspect a Specific Tag

```cmd
.\scripts\history.cmd -Tag v2026.12.07.1
```

### Compare Two Releases

```cmd
.\scripts\history.cmd -Tag v2026.12.07.2 -CompareWith v2026.12.07.1
```

### Check Live Deployed `version.json`

Fetches `https://zevbuild.pages.dev/version.json` and compares it against the latest local tag:

```cmd
.\scripts\history.cmd -CheckLive
```

### All `history.cmd` Flags

| Flag | Default | Description |
| --- | --- | --- |
| `-Tag <tag>` | — | Inspect annotation, commit, and `version.json` for a specific tag. |
| `-CompareWith <tag>` | — | Show commits (`git log`) and file diff stats (`git diff --stat`) between `-CompareWith` and `-Tag`. |
| `-CheckLive` | `false` | Fetch and display live deployed `version.json`. |
| `-LiveUrl <url>` | `https://zevbuild.pages.dev/version.json` | Override the URL used by `-CheckLive`. |
| `-Limit <int>` | `20` | Maximum number of recent tags to list. |

---

## 5. Safe Forward-Only Rollback

Father-of-Main **never** uses `git reset --hard` or `git push --force`. Instead, `rollback.cmd` creates a **new forward commit and new `vYYYY.MM.DD.N` tag** whose site files match the chosen target tag.

> [!NOTE]
> Your working tree must be clean (no uncommitted changes) before running `rollback.cmd` (unless `-DryRun` is used).

### Interactive Rollback (Tag Picker)

```cmd
.\scripts\rollback.cmd
```

### Direct Rollback to a Known Tag

```cmd
.\scripts\rollback.cmd -ToTag v2026.12.07.1 -Message "Revert broken header layout"
```

### Flags

| Flag | Description |
| --- | --- |
| `-ToTag <tag>` | Target release tag to restore site files from. If omitted, an interactive picker lists recent tags. |
| `-Message "<reason>"` | Reason for the rollback (recorded in `version.json`, `CHANGELOG.md`, commit, and tag). |
| `-DryRun` | Shows what would be restored, preserved, committed, and pushed without modifying files or Git state. |
| `-Yes` | Skips confirmation prompts. |

### What Is Restored vs. Preserved

- **Restored** from `-ToTag`: All tracked site files (files added after `-ToTag` are removed; modified/deleted files are restored to their state at `-ToTag`).
- **Preserved** from current `main`: `scripts/`, `.githooks/`, and `CHANGELOG.md` are never rolled back so release tooling and full changelog history remain intact.
- **Updated**: `version.json`, `sw.js`, and `CHANGELOG.md` are updated with the new forward tag (`vYYYY.MM.DD.N`) and `"Rollback to <ToTag>: <reason>"`, then committed, tagged, and pushed atomically.

---

## 6. Pre-Push Protection (`.githooks/pre-push`)

`.githooks/pre-push` runs automatically on every `git push` when `core.hooksPath` is configured:

- **Non-`main` branches**: Allowed normally (feature/experimental branches can be pushed freely).
- **`main` branch**:
  - **Blocked**: Deleting `main`.
  - **Blocked**: Force-pushing or non-fast-forward updates to `main`.
  - **Blocked**: Any push to `main` without a valid annotated tag matching `^v[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]+$` pointing to the pushed commit.

If a push is blocked, use `.\scripts\release.cmd` or `.\scripts\rollback.cmd` instead of raw `git push`.

---

## 7. Mandatory Rules (Humans & AI Agents)

1. **Never run raw `git push origin main` or `--force`.**
2. **Always release via `.\scripts\release.cmd -Message "<summary>"`.**
3. **Never manually edit `version.json` or `sw.js` version strings before a release.**
4. **Never auto-commit or release without explicit user approval.**
5. **Always use `.\scripts\rollback.cmd` for forward rollbacks.**
