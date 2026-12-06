$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$threadId = "offline-demo-" + [guid]::NewGuid().ToString("N")

Push-Location $repoRoot
try {
    uv run cta triage `
        home-assistant/core `
        47639557296 `
        --thread-id $threadId `
        --database ".cta/demo.sqlite" `
        --reports-dir "reports" `
        --decision approve
}
finally {
    Pop-Location
}
