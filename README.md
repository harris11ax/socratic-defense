# Socratic Defense — Standalone GUI (Gemini backend)

A self-contained Tkinter dashboard for the `socratic-defense` workflow. It runs a
Socratic defense against a **direct Google Gemini** backend — **no DeepSeek
Harness / Cordis runtime** is required.

The concept map **and the chat session are exported to a human-readable `.txt`
file co-located with your uploaded document**, so you can track progress and
study the session without opening the app.

## What's here

```
socratic-defense/
├── ui/
│   ├── launch_socratic_app.py   # Tkinter GUI (entry point)
│   ├── run_socratic_gui.ps1     # PowerShell launcher
│   └── run_socratic_gui.cmd     # cmd launcher shim
├── tools/
│   ├── gemini_backend.py        # Direct Google Gemini SDK backend
│   └── concept_manager.py       # concept_map.json owner + CLI
├── gemini_settings.json         # model only (git-ignored — API key is a user env var)
├── gemini_settings.example.json # template with no key
└── README.md
```

## Prerequisites

- Python 3.11+ (Tkinter — ships with windows python.org installs)
- `pip install google-genai`
- A Google Gemini API key — the app prompts for one on first run (or you can
  enter it via **Settings**); it is saved as your `GEMINI_API_KEY` environment
  variable. You can also set `GEMINI_API_KEY` (or `GOOGLE_API_KEY_1..N`) yourself.

## Run

```bash
python ui/launch_socratic_app.py
```

or on Windows just double-click `ui\run_socratic_gui.cmd`.

Two panels:

- **Left — Concept Map Dashboard**: progress bar and a **static, read-only**
  text view of the concept map (clusters, concepts, states, next target).
  Double-click a concept line to open its popup (rubric + manual state
  override).
- **Right — Socratic Defense Workspace**: colored transcript (Agent/You/System/
  Hint), explanation input, **Attach Image / Sketch**, **Request Hint** (3-rung
  hierarchy), **Show Ground Truth**.

## Concept-map text export

When you build a concept map (and again on every state update), the app writes
`<source-stem>.concept-map.txt` into the **same folder as your uploaded
document** (e.g. `lecture.pdf` → `lecture.concept-map.txt`). It contains:

1. The concept map (header, `source`, progress, cluster/concept/state listing,
   next target) — rendered deterministically by `render_map_text()`.
2. **The chat session** appended under a `SESSION CHAT` heading (You / Agent /
   System / Hint lines) — so you can upload the whole `.txt` to another LLM for
   further study.

This is **pure Python** — no LLM/API call. Only the concept-map generation
(`build_concept_map`) and the Socratic chat (`SocraticChatSession`) use the
Gemini API.

The sidebar is always driven by an **explicit build/update**, never by a file
watcher, so it can only ever show the map you actually built — a stray or
regenerated `concept_map.json` will never appear in it.

## Notes

- The API key is **never stored in a project file**. On first run the app
  prompts for your Google Gemini API key and saves it as a persistent
  `GEMINI_API_KEY` user environment variable (Windows `setx`, or your shell
  profile on macOS/Linux); you can also set `GEMINI_API_KEY` (or
  `GOOGLE_API_KEY_1..N`) yourself. `gemini_settings.json` stores only the model
  and is git-ignored.
- The original profile also shipped a DeepSeek Harness plugin
  (`plugins/socratic-state-manager`, Cordis tools) and skill definitions. Those
  are harness-only and intentionally **not** included in this standalone export.
