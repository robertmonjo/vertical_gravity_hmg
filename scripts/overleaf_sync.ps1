# overleaf_sync.ps1 — auto-commit .tex/.bib changes and push to Overleaf
# Run by Windows Task Scheduler every 5 min

$repo = "C:\Users\rober\OneDrive\Documents\Codex_Portatil\vertical_gravity_hmg"
$log  = "$repo\scripts\overleaf_sync.log"

function Log($msg) {
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    Add-Content $log "$ts  $msg"
}

Set-Location $repo

# Auto-commit any modified .tex or .bib files (untracked files are ignored)
$texDirty = git status --porcelain 2>$null | Where-Object { $_ -match "\.(tex|bib)$" -and $_ -notmatch "^\?\?" }
if ($texDirty) {
    git add *.tex *.bib 2>$null
    $ts = (Get-Date).ToString("yyyy-MM-dd HH:mm")
    git commit -m "auto-sync $ts" 2>$null
    Log "AUTO-COMMIT .tex/.bib changes"
}

# Abort if other tracked files are still dirty (scripts, data, etc.)
$dirty = git status --porcelain 2>$null | Where-Object { $_ -notmatch "^\?\?" }
if ($dirty) { Log "SKIP dirty working directory (non-tex files)"; exit 0 }

# Pull any text changes from GitHub first (before pushing)
$ghPull = & "$repo\scripts\pull_github.ps1" 2>&1
if ($ghPull -match "Pull text changes") { Log "GitHub pull: $ghPull" }

# Fetch Overleaf remote silently
git fetch origin master:refs/remotes/origin/master 2>$null

# Count commits ahead / behind
$ahead  = [int](git rev-list origin/master..HEAD --count 2>$null).Trim()
$behind = [int](git rev-list HEAD..origin/master --count 2>$null).Trim()

if ($behind -gt 0) {
    Log "PULL $behind commit(s) from Overleaf"
    git rebase origin/master 2>&1 | Out-Null
}

if ($ahead -gt 0) {
    Log "PUSH $ahead commit(s) to Overleaf"
    $out = git push origin main:master 2>&1
    if ($LASTEXITCODE -eq 0) {
        Log "PUSH OK"
        # Also sync to GitHub (triggers Actions PDF compilation)
        $ghOut = & "$repo\scripts\sync_github.ps1" 2>&1
        Log "GitHub: $ghOut"
    } else { Log "PUSH FAILED: $out" }
} else {
    Log "UP-TO-DATE"
}
