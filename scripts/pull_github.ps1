# pull_github.ps1 - pull text file changes made on GitHub web back to local
# Only pulls if GitHub commit is strictly newer than local HEAD.
# This prevents GitHub (which may lag behind local) from reverting local work.

$repo   = "C:\Users\rober\OneDrive\Documents\Codex_Portatil\vertical_gravity_hmg"
$remote = "github"

Set-Location $repo

$dirty = git status --porcelain 2>$null | Where-Object { $_ -notmatch "^\?\?" }
if ($dirty) { Write-Host "ERROR: uncommitted local changes - commit or stash first"; exit 1 }

Write-Host "Fetching GitHub main..."
git fetch $remote main 2>&1 | Out-Null

$ghFiles = git ls-tree -r --name-only "$remote/main" 2>$null
if (-not $ghFiles) { Write-Host "GitHub main is empty or unreachable"; exit 1 }

# Compare commit timestamps: only pull if GitHub is strictly newer than local
$localTime = [datetime](git log -1 --format="%ci" HEAD 2>$null).Trim()
$ghTime    = [datetime](git log -1 --format="%ci" "$remote/main" 2>$null).Trim()

if ($localTime -ge $ghTime) {
    Write-Host "Local ($($localTime.ToString('yyyy-MM-dd HH:mm'))) is newer than GitHub ($($ghTime.ToString('yyyy-MM-dd HH:mm'))) - skipping pull"
    exit 0
}

Write-Host "GitHub is newer ($($ghTime.ToString('yyyy-MM-dd HH:mm'))) than local ($($localTime.ToString('yyyy-MM-dd HH:mm'))) - checking files..."

# Text file extensions to sync from GitHub to local
$textExts = @(".tex",".bib",".sty",".cls",".bst",".py",".md",".sh",".yml",".yaml",".txt",".ps1")

$changed = @()
foreach ($f in $ghFiles) {
    $ext = [System.IO.Path]::GetExtension($f).ToLower()
    if ($textExts -contains $ext) {
        $diff = git diff HEAD "$remote/main" -- $f 2>$null
        if ($diff) { $changed += $f }
    }
}

if ($changed.Count -eq 0) {
    Write-Host "No text file changes on GitHub - nothing to pull"
    exit 0
}

Write-Host "Pulling $($changed.Count) changed file(s) from GitHub:"
foreach ($f in $changed) {
    git checkout "$remote/main" -- $f 2>&1 | Out-Null
    Write-Host "  $f"
}

git commit -m "Pull text changes from GitHub ($($changed.Count) files)" 2>&1 | Out-Null
Write-Host "Done. Changes committed to local main."
