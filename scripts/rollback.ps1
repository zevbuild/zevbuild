param(
    [string]$ToTag,
    [string]$Message,
    [switch]$DryRun,
    [switch]$Yes
)

$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'lib\release-common.ps1')

$PRESERVED_PATTERN = '^(scripts/|\.githooks/|CHANGELOG\.md$)'

try {
    $repoRoot = Get-RepoRoot
    Push-Location $repoRoot
    try {
        Write-Host "=== Zevbuild Studio Forward Rollback ===" -ForegroundColor Cyan
        $syncState = Assert-MainSynced -AllowOfflineFetch:$DryRun
        Write-Host ("Branch: {0} (ahead: {1}, behind: {2})" -f $syncState.Branch, $syncState.Ahead, $syncState.Behind)

        if (-not $DryRun) {
            $dirty = & git status --porcelain
            if ($dirty) {
                throw "Working tree has uncommitted changes. Commit or stash them before running rollback."
            }
        }

        if ([string]::IsNullOrWhiteSpace($ToTag)) {
            $allTags = & git tag -l "v*.*.*.*" --sort=-creatordate 2>$null
            $releaseTags = @($allTags | Where-Object { $_ -match '^v\d{4}\.\d{2}\.\d{2}\.\d+$' } | Select-Object -First 20)
            if ($releaseTags.Count -eq 0) {
                throw "No release tags matching vYYYY.MM.DD.N found."
            }

            Write-Host ""
            Write-Host "Recent release tags:" -ForegroundColor Cyan
            for ($i = 0; $i -lt $releaseTags.Count; $i++) {
                $t = $releaseTags[$i]
                $info = (& git log -1 --format="%h %ad %s" --date=short $t 2>$null)
                Write-Host ("  [{0}] {1} ({2})" -f ($i + 1), $t, $info)
            }
            Write-Host ""

            if ($DryRun) {
                throw "Please specify -ToTag <tag> when running rollback in -DryRun mode."
            }

            $selection = Read-Host "Enter number or tag name to roll back to"
            if ([string]::IsNullOrWhiteSpace($selection)) {
                Write-Host "Rollback cancelled." -ForegroundColor Yellow
                exit 0
            }
            $selection = $selection.Trim()
            $parsedIdx = 0
            if ([int]::TryParse($selection, [ref]$parsedIdx) -and $parsedIdx -ge 1 -and $parsedIdx -le $releaseTags.Count) {
                $ToTag = $releaseTags[$parsedIdx - 1]
            } else {
                $ToTag = $selection
            }
        }

        $ToTag = $ToTag.Trim()
        & git rev-parse --verify "refs/tags/$ToTag" 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            throw "Target tag '$ToTag' does not exist."
        }

        $newTag = Get-NextReleaseTag -RepoRoot $repoRoot
        $reason = if ([string]::IsNullOrWhiteSpace($Message)) { 'Manual rollback' } else { $Message.Trim() }
        $summary = "Rollback to ${ToTag}: $reason"

        $headFiles = @(& git ls-files)
        if ($LASTEXITCODE -ne 0) { throw "Failed to list tracked files in HEAD." }

        $targetFiles = @(& git ls-tree -r --name-only $ToTag)
        if ($LASTEXITCODE -ne 0) { throw "Failed to list tracked files in tag '$ToTag'." }

        $targetSet = New-Object 'System.Collections.Generic.HashSet[string]'
        foreach ($tf in $targetFiles) {
            if (-not [string]::IsNullOrWhiteSpace($tf)) {
                [void]$targetSet.Add($tf)
            }
        }

        $filesToRemove = @($headFiles | Where-Object {
            (-not [string]::IsNullOrWhiteSpace($_)) -and
            (-not $targetSet.Contains($_)) -and
            ($_ -notmatch $PRESERVED_PATTERN)
        })
        $filesToRestore = @($targetFiles | Where-Object {
            (-not [string]::IsNullOrWhiteSpace($_)) -and
            ($_ -notmatch $PRESERVED_PATTERN)
        })

        Write-Host ""
        Write-Host "Planned Forward Rollback:" -ForegroundColor Cyan
        Write-Host "  Target Tag  : $ToTag"
        Write-Host "  New Tag     : $newTag"
        Write-Host "  Summary     : $summary"
        Write-Host "  Preserved   : scripts/, .githooks/, CHANGELOG.md"
        Write-Host "  To Restore  : $($filesToRestore.Count) file(s)"
        Write-Host "  To Remove   : $($filesToRemove.Count) file(s)"
        Write-Host ""

        if ($DryRun) {
            Write-Host "[DRY RUN] Planned actions:" -ForegroundColor Yellow
            if ($filesToRemove.Count -gt 0) {
                Write-Host "  Remove files added after ${ToTag}:"
                $filesToRemove | ForEach-Object { Write-Host "    - $_" }
            }
            Write-Host "  Restore $($filesToRestore.Count) tracked file(s) from $ToTag (preserving scripts/, .githooks/, CHANGELOG.md)"
            Write-Host "  Update version.json, sw.js (if present), and prepend rollback entry to CHANGELOG.md for $newTag"
            Write-Host "  Run: git add -A"
            Write-Host "  Run: git commit -m `"[$newTag] $summary`""
            Write-Host "  Run: git tag -a $newTag -m `"$summary`""
            Write-Host "  Run: git push origin main `"refs/tags/$newTag`""
            Write-Host ""
            Write-Host "[DRY RUN] No files or git state were modified." -ForegroundColor Green
            exit 0
        }

        if (-not $Yes) {
            $confirm = Read-Host "Proceed with forward rollback to $ToTag as $newTag? (y/N)"
            if ($confirm -notin @('y', 'Y', 'yes', 'YES')) {
                Write-Host "Rollback cancelled." -ForegroundColor Yellow
                exit 0
            }
        }

        foreach ($f in $filesToRemove) {
            & git rm -q -- $f
            if ($LASTEXITCODE -ne 0) { throw "Failed to remove '$f' during rollback." }
        }

        foreach ($f in $filesToRestore) {
            & git checkout $ToTag -- $f
            if ($LASTEXITCODE -ne 0) { throw "Failed to restore '$f' from '$ToTag'." }
        }

        Update-VersionFiles -Tag $newTag -Summary $summary -RepoRoot $repoRoot

        & git add -A
        if ($LASTEXITCODE -ne 0) { throw "git add -A failed." }

        & git commit -m "[$newTag] $summary"
        if ($LASTEXITCODE -ne 0) { throw "git commit failed." }

        & git tag -a $newTag -m "$summary"
        if ($LASTEXITCODE -ne 0) { throw "git tag failed." }

        & git push origin main "refs/tags/$newTag"
        if ($LASTEXITCODE -ne 0) { throw "git push origin main refs/tags/$newTag failed." }

        Write-Host ""
        Write-Host "Forward rollback to $ToTag published as $newTag!" -ForegroundColor Green
        exit 0
    } finally {
        Pop-Location
    }
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
