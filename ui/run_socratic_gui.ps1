# run_socratic_gui.ps1 — launch the self-contained Socratic Defense GUI.
#
# This is the standalone build (no DeepSeek Harness / Cordis runtime). The GUI
# talks DIRECTLY to Google Gemini via the google-genai SDK. This script only pins
# the shared concept_map.json and runs the Tkinter dashboard in the foreground.
#
# Paths are resolved relative to this script, so the whole folder is portable.
#
# Requires: `pip install google-genai` and a Google Gemini API key. The app
# prompts for it on first run and saves it as your GEMINI_API_KEY environment
# variable (or set GEMINI_API_KEY / GOOGLE_API_KEY_1..N yourself).

$ErrorActionPreference = 'Stop'

# This script lives in <app>/ui/; the app root is its parent.
$uiDir     = $PSScriptRoot
$profileDir = Split-Path $uiDir -Parent
$mapPath    = Join-Path $profileDir 'concept_map.json'
$appScript  = Join-Path $uiDir 'launch_socratic_app.py'

if (-not (Test-Path $appScript)) {
    Write-Error "GUI entry point not found: $appScript"
}

# Shared state — the GUI and the concept_manager CLI resolve the same map here.
$env:SOCRATIC_CONCEPT_MAP = $mapPath
$env:CONCEPT_MAP_PATH     = $mapPath

# Run the Gemini-backed GUI in the foreground (Ctrl+C / close window to quit).
Write-Host "Launching Socratic Defense GUI (backend: Gemini, map: $mapPath) ..."
& python $appScript
