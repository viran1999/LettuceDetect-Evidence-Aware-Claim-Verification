$ErrorActionPreference = "Stop"

# ==========================================
# LETTUCEDETECT ENHANCED - STARTUP SCRIPT
# ==========================================

Set-Location $PSScriptRoot

$Model = "qwen2.5:0.5b-instruct"
$OllamaUrl = "http://127.0.0.1:11434"

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$App = Join-Path $PSScriptRoot "demo\streamlit_demo.py"

Write-Host "`n======================================" -ForegroundColor Cyan
Write-Host "  LETTUCEDETECT ENHANCED STARTUP" -ForegroundColor Cyan
Write-Host "======================================`n" -ForegroundColor Cyan

# STEP 1: Check project files

Write-Host "[1/6] Checking project files..."

if (!(Test-Path $Python)) {
    throw "Python virtual environment not found."
}

if (!(Test-Path $App)) {
    throw "Streamlit application not found."
}

Write-Host "Project files verified." -ForegroundColor Green


# STEP 2: Locate Ollama

Write-Host "`n[2/6] Checking Ollama..."

$OllamaCommand = Get-Command ollama -ErrorAction SilentlyContinue

$OllamaExe = $null

if ($OllamaCommand) {
    $OllamaExe = $OllamaCommand.Source
}
else {
    $Candidates = @(
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "$env:ProgramFiles\Ollama\ollama.exe"
    )

    $OllamaExe = $Candidates |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
}


# STEP 3: Start Ollama server if required

$ServerReady = $false

try {
    $null = Invoke-RestMethod `
        -Uri "$OllamaUrl/api/tags" `
        -TimeoutSec 3

    $ServerReady = $true
}
catch {
    Write-Host "Ollama server is not running."
}

if (!$ServerReady) {

    if (!$OllamaExe) {
        throw "Ollama executable not found. Please install Ollama."
    }

    Write-Host "Starting Ollama server..."

    Start-Process -FilePath $OllamaExe `
        -ArgumentList "serve" `
        -WindowStyle Hidden

    for ($i = 0; $i -lt 40; $i++) {

        Start-Sleep -Seconds 1

        try {
            $null = Invoke-RestMethod `
                -Uri "$OllamaUrl/api/tags" `
                -TimeoutSec 2

            $ServerReady = $true
            break
        }
        catch {}
    }

    if (!$ServerReady) {
        throw "Ollama server failed to start."
    }
}

Write-Host "Ollama server is ready." -ForegroundColor Green


# STEP 4: Check and download Qwen model if required

Write-Host "`n[3/6] Checking Qwen model..."

$Tags = Invoke-RestMethod "$OllamaUrl/api/tags"

$ModelExists = $Tags.models | Where-Object {
    $_.name -eq $Model -or $_.model -eq $Model
}

if (!$ModelExists) {

    if (!$OllamaExe) {
        throw "Ollama command not found. Cannot download the model."
    }

    Write-Host "Downloading $Model. This may take some time..." -ForegroundColor Yellow

    & $OllamaExe pull $Model

    if ($LASTEXITCODE -ne 0) {
        throw "Qwen model download failed."
    }
}
else {
    Write-Host "Qwen model already installed." -ForegroundColor Green
}


# STEP 5: Load Qwen model into memory

Write-Host "`n[4/6] Loading Qwen model..."

$Body = @{
    model = $Model
    prompt = "Reply with OK."
    stream = $false
    keep_alive = -1
} | ConvertTo-Json -Compress

$null = Invoke-RestMethod `
    -Uri "$OllamaUrl/api/generate" `
    -Method Post `
    -ContentType "application/json" `
    -Body $Body `
    -TimeoutSec 300

Write-Host "Qwen model loaded successfully." -ForegroundColor Green


# STEP 6: Configure enhanced application

Write-Host "`n[5/6] Configuring enhanced verifier..."

$env:LETTUCE_VERIFIER = "enhanced"
$env:DECOMPOSITION_MODEL = $Model

Write-Host "Enhanced verifier enabled." -ForegroundColor Green
Write-Host "Decomposition model: $Model" -ForegroundColor Green


# STEP 7: Launch Streamlit

Write-Host "`n[6/6] Launching LettuceDetect..." -ForegroundColor Cyan

Write-Host "`n======================================"
Write-Host "  STARTING STREAMLIT APPLICATION"
Write-Host "======================================`n"

& $Python -m streamlit run $App --server.fileWatcherType none

if ($LASTEXITCODE -ne 0) {
    Write-Host "Streamlit exited with an error." -ForegroundColor Red
}
