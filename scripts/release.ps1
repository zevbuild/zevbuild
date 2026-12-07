param(
    [string]$Message,
    [switch]$DryRun,
    [switch]$SkipAudit,
    [switch]$Yes
)

$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'lib\release-common.ps1')

try {
    $repoRoot = Get-RepoRoot
    Push-Location $repoRoot
    try {
        Write-Host "=== Zevbuild Studio Release ===" -ForegroundColor Cyan
        $syncState = Assert-MainSynced -AllowOfflineFetch:$DryRun
        Write-Host ("Branch: {0} (ahead: {1}, behind: {2})" -f $syncState.Branch, $syncState.Ahead, $syncState.Behind)

        if (-not $SkipAudit) {
            Write-Host "Running pre-release audit..." -ForegroundColor Cyan
            Invoke-PreReleaseAudit -RepoRoot $repoRoot
            Write-Host "Pre-release audit passed." -ForegroundColor Green
        } else {
            Write-Host "Skipping pre-release audit (-SkipAudit)." -ForegroundColor Yellow
        }

        $tag = Get-NextReleaseTag -RepoRoot $repoRoot

        $summary = $Message
        if ([string]::IsNullOrWhiteSpace($summary)) {
            if ($DryRun -or $Yes) {
                $summary = "Release $tag"
            } else {
                $summary = Read-Host "Enter release summary for $tag"
                if ([string]::IsNullOrWhiteSpace($summary)) {
                    $summary = "Release $tag"
                }
            }
        }
        $summary = $summary.Trim()

        Write-Host ""
        Write-Host "Planned Release:" -ForegroundColor Cyan
        Write-Host "  Tag     : $tag"
        Write-Host "  Branch  : main"
        Write-Host "  Summary : $summary"
        Write-Host ""
        Write-Host "Working tree status (git status --short):" -ForegroundColor Cyan
        $statusLines = & git status --short
        if ($statusLines) {
            $statusLines | ForEach-Object { Write-Host "  $_" }
        } else {
            Write-Host "  (clean)"
        }
        Write-Host ""

        if ($DryRun) {
            Write-Host "[DRY RUN] Planned actions:" -ForegroundColor Yellow
            Write-Host "  1. Update version.json (tag=$tag, branch=main, summary='$summary')"
            if (Test-Path (Join-Path $repoRoot 'sw.js')) {
                Write-Host "  2. Update sw.js (VERSION='$tag', CACHE_VERSION='zevbuild-$tag')"
            } else {
                Write-Host "  2. Skip sw.js (not present)"
            }
            Write-Host "  3. Prepend '## [$tag] - $((Get-Date).ToString('yyyy-MM-dd'))' to CHANGELOG.md"
            Write-Host "  4. Run: git add -A"
            Write-Host "  5. Run: git commit -m `"[$tag] $summary`""
            Write-Host "  6. Run: git tag -a $tag -m `"$summary`""
            Write-Host "  7. Run: git push origin main `"refs/tags/$tag`""
            Write-Host ""
            Write-Host "[DRY RUN] No files or git state were modified." -ForegroundColor Green
            exit 0
        }

        if (-not $Yes) {
            $confirm = Read-Host "Proceed with release $tag? (y/N)"
            if ($confirm -notin @('y', 'Y', 'yes', 'YES')) {
                Write-Host "Release cancelled." -ForegroundColor Yellow
                exit 0
            }
        }

        Update-VersionFiles -Tag $tag -Summary $summary -RepoRoot $repoRoot

        & git add -A
        if ($LASTEXITCODE -ne 0) { throw "git add -A failed." }

        & git commit -m "[$tag] $summary"
        if ($LASTEXITCODE -ne 0) { throw "git commit failed." }

        & git tag -a $tag -m "$summary"
        if ($LASTEXITCODE -ne 0) { throw "git tag failed." }

        & git push origin main "refs/tags/$tag"
        if ($LASTEXITCODE -ne 0) { throw "git push origin main refs/tags/$tag failed." }

        Write-Host ""
        Write-Host "Release $tag published successfully!" -ForegroundColor Green
        exit 0
    } finally {
        Pop-Location
    }
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
