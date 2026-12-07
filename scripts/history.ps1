param(
    [string]$Tag,
    [string]$CompareWith,
    [switch]$CheckLive,
    [string]$LiveUrl = 'https://zevbuild.pages.dev/version.json',
    [int]$Limit = 20
)

$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'lib\release-common.ps1')

try {
    $repoRoot = Get-RepoRoot
    Push-Location $repoRoot
    try {
        if (-not [string]::IsNullOrWhiteSpace($Tag)) {
            $Tag = $Tag.Trim()
            & git rev-parse --verify "refs/tags/$Tag" 2>$null | Out-Null
            if ($LASTEXITCODE -ne 0) {
                throw "Tag '$Tag' does not exist."
            }

            if (-not [string]::IsNullOrWhiteSpace($CompareWith)) {
                $CompareWith = $CompareWith.Trim()
                & git rev-parse --verify "refs/tags/$CompareWith" 2>$null | Out-Null
                if ($LASTEXITCODE -ne 0) {
                    throw "Compare tag '$CompareWith' does not exist."
                }

                Write-Host "=== Comparing $CompareWith .. $Tag ===" -ForegroundColor Cyan
                Write-Host ""
                Write-Host "Commits ($CompareWith..$Tag):" -ForegroundColor Cyan
                $commits = & git log --oneline "$CompareWith..$Tag"
                if ($commits) {
                    $commits | ForEach-Object { Write-Host "  $_" }
                } else {
                    Write-Host "  (no commits in $CompareWith..$Tag)"
                }
                Write-Host ""
                Write-Host "Diff stat ($CompareWith -> $Tag):" -ForegroundColor Cyan
                $diffStat = & git diff --stat $CompareWith $Tag
                if ($diffStat) {
                    $diffStat | ForEach-Object { Write-Host "  $_" }
                } else {
                    Write-Host "  (no file differences)"
                }
            } else {
                Write-Host "=== Release Details: $Tag ===" -ForegroundColor Cyan
                & git show --stat --no-patch $Tag
                Write-Host ""
                $verContent = & git show "${Tag}:version.json" 2>$null
                if ($LASTEXITCODE -eq 0 -and $verContent) {
                    Write-Host "version.json at ${Tag}:" -ForegroundColor Cyan
                    $verContent | ForEach-Object { Write-Host "  $_" }
                }
            }
        } else {
            Write-Host "=== Release History (latest $Limit) ===" -ForegroundColor Cyan
            $allTags = & git tag -l "v*.*.*.*" --sort=-creatordate 2>$null
            $releaseTags = @($allTags | Where-Object { $_ -match '^v\d{4}\.\d{2}\.\d{2}\.\d+$' } | Select-Object -First $Limit)

            if ($releaseTags.Count -eq 0) {
                Write-Host "No release tags matching vYYYY.MM.DD.N found." -ForegroundColor Yellow
            } else {
                for ($i = 0; $i -lt $releaseTags.Count; $i++) {
                    $t = $releaseTags[$i]
                    $meta = (& git log -1 --format="%h | %ad | %s" --date=short $t 2>$null)
                    Write-Host ("  [{0}] {1,-16} {2}" -f ($i + 1), $t, $meta)
                }
            }
        }

        if ($CheckLive) {
            Write-Host ""
            Write-Host "=== Live Site Check ($LiveUrl) ===" -ForegroundColor Cyan
            try {
                [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
                $resp = Invoke-WebRequest -Uri $LiveUrl -UseBasicParsing -TimeoutSec 10
                Write-Host "  Status: HTTP $($resp.StatusCode)" -ForegroundColor Green
                $liveData = $resp.Content | ConvertFrom-Json
                Write-Host "  Tag       : $($liveData.tag)"
                Write-Host "  Branch    : $($liveData.branch)"
                Write-Host "  Commit    : $($liveData.commit)"
                Write-Host "  ReleasedAt: $($liveData.releasedAt)"
                Write-Host "  Summary   : $($liveData.summary)"
            } catch {
                $statusCode = $null
                if ($_.Exception.Response -and $_.Exception.Response.StatusCode) {
                    $statusCode = [int]$_.Exception.Response.StatusCode
                }
                if ($statusCode) {
                    Write-Host "  Live check returned HTTP $statusCode from $LiveUrl" -ForegroundColor Yellow
                } else {
                    Write-Host "  Live check failed: $($_.Exception.Message)" -ForegroundColor Yellow
                }
            }
        }

        exit 0
    } finally {
        Pop-Location
    }
} catch {
    Write-Host "[ERROR] $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
