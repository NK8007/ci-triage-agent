$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot

Push-Location $repoRoot
try {
    uv run python examples/rag_demo.py
}
finally {
    Pop-Location
}
