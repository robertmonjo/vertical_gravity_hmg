# sync_github.ps1 — push clean snapshot to GitHub (no large files)
# Run manually after a session: .\scripts\sync_github.ps1

$repo   = "C:\Users\rober\OneDrive\Documents\Codex_Portatil\vertical_gravity_hmg"
$remote = "github"

Set-Location $repo

# Must be clean (no uncommitted changes to tracked files; untracked files are fine)
$dirty = git status --porcelain 2>$null | Where-Object { $_ -notmatch "^\?\?" }
if ($dirty) { Write-Host "ERROR: uncommitted changes to tracked files - commit first"; exit 1 }

$current = git rev-parse --abbrev-ref HEAD
$msg     = git log -1 --pretty="%s"

Write-Host "Creating clean GitHub snapshot from '$current'..."

git checkout --orphan _gh_snap 2>&1 | Out-Null
git reset HEAD -- .  2>&1 | Out-Null
git add -A           2>&1 | Out-Null
git commit -m "GitHub sync: $msg" 2>&1 | Out-Null

$out = git push $remote "_gh_snap:main" --force 2>&1
if ($LASTEXITCODE -eq 0) { Write-Host "GitHub push OK -> github.com/robertmonjo/vertical_gravity_hmg" }
else { Write-Host "GitHub push FAILED: $out" }

git checkout -f $current 2>&1 | Out-Null
git branch -D _gh_snap   2>&1 | Out-Null
