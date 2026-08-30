#!/usr/bin/env python3
"""launch_socratic_app.py — self-contained GUI for the `socratic-defense` profile.

A two-panel Tkinter dashboard that runs the Socratic defense against a direct
Google Gemini backend (`google-genai` SDK) — no DeepSeek Harness / Cordis runtime.

State binding: the app owns ONE `concept_map.json` (shared with the
concept_manager CLI / socratic-state-manager plugin). A lightweight file watcher
re-reads that file every ~700 ms, so any state advance — made by Gemini's
`update_concept_state` function call or by a manual override — is reflected in
the sidebar (node colors + completion bar) without restarting the app.

  Left panel  — Concept Map Dashboard: completion bar, live color-coded clusters
                (gray=unexplored, yellow=defined, green=integrated), PDF/image/MD
                ingestion ("Build Concept Map" -> Gemini Structured Outputs), and
                per-node popup with the ground-truth rubric + manual override.
  Right panel — Socratic Defense Workspace: colored transcript (Agent / You /
                System / Hint), explanation input bar, "Attach Image / Sketch"
                (sent to Gemini as a multi-modal part), "Request Hint" (3-rung
                hinting hierarchy) and "Show Ground Truth" quick actions.

Backend: the Socratic persona, one-question-per-turn policy, and hinting hierarchy
are injected into the Gemini Chat Session's system instructions; state advances
flow through the `update_concept_state` function-calling tool.

The Gemini API key is NOT stored in a project file. On first run the app prompts
for a Google API key (if none is set in the environment) and saves it as a
persistent GEMINI_API_KEY user environment variable; Settings reuses the same flow.

Paths (all resolved from this file's location, so cwd does not matter):
  concept_manager.py -> ../tools/concept_manager.py
  gemini_backend.py  -> ../tools/gemini_backend.py
  concept_map.json   -> $SOCRATIC_CONCEPT_MAP, else $CONCEPT_MAP_PATH, else
                        ../concept_map.json (the profile directory)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# --------------------------------------------------------------------------- #
# Paths — must agree with the dsh backend (socratic-state-manager plugin)
# --------------------------------------------------------------------------- #
PROFILE_DIR = Path(__file__).resolve().parent.parent
SESSION_LOG = Path(__file__).resolve().parent / "session_log.jsonl"

# Make the sibling `tools/` modules importable (concept_manager + gemini_backend).
_TOOLS_DIR = str(PROFILE_DIR / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import concept_manager  # noqa: E402  (concept_map.json owner)
import gemini_backend  # noqa: E402  (direct Google Gemini SDK backend)


def resolve_map_path() -> Path:
    """The single concept_map.json shared with the dsh backend.

    Priority matches the plugin + CLI: $SOCRATIC_CONCEPT_MAP -> $CONCEPT_MAP_PATH
    -> <profile>/concept_map.json.
    """
    for var in ("SOCRATIC_CONCEPT_MAP", "CONCEPT_MAP_PATH"):
        val = os.environ.get(var)
        if val:
            return Path(val).expanduser().resolve()
    return (PROFILE_DIR / "concept_map.json").resolve()


MAP_PATH = resolve_map_path()

# --------------------------------------------------------------------------- #
# Concept-map state model (pure logic — importable/testable without a display)
# --------------------------------------------------------------------------- #
ALLOWED_STATES = ("unexplored", "defined", "integrated")
FORWARD_EDGES = {("unexplored", "defined"), ("defined", "integrated")}
STATE_COLORS = {
    "unexplored": "#8a8f98",  # gray
    "defined": "#c78a00",     # yellow/amber
    "integrated": "#1a7f37",  # green
}
STATE_DOTS = {
    "unexplored": "\u25cb",   # hollow circle
    "defined": "\u25cf",      # filled circle
    "integrated": "\u25c9",   # bullseye
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_map(path: Path = MAP_PATH) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def map_summary(data: dict) -> dict:
    total = integrated = defined = unexplored = 0
    for cluster in data.get("clusters", []):
        for concept in cluster.get("concepts", []):
            total += 1
            state = concept.get("state", "unexplored")
            if state == "integrated":
                integrated += 1
            elif state == "defined":
                defined += 1
            else:
                unexplored += 1
    pct = round(100.0 * integrated / total) if total else 0
    return {
        "total": total,
        "integrated": integrated,
        "defined": defined,
        "unexplored": unexplored,
        "pct": pct,
    }


def next_target(data: dict) -> Optional[dict]:
    """Mirror concept_manager.get_next_target: first un-integrated concept whose
    prerequisites are all integrated."""
    ordered = [c for cluster in data.get("clusters", []) for c in cluster.get("concepts", [])]
    by_id = {c["id"]: c for c in ordered}
    for concept in ordered:
        if concept.get("state") == "integrated":
            continue
        prereqs = concept.get("prereqs", [])
        if all(by_id.get(p, {}).get("state") == "integrated" for p in prereqs):
            return concept
    return None


def allowed_transitions(current: str) -> list:
    if current not in ALLOWED_STATES:
        return []
    return [nxt for (cur, nxt) in FORWARD_EDGES if cur == current]


def extract_equations(text: str) -> list:
    return re.findall(
        r"\$\$[\s\S]*?\$\$|\$[^$\n]+?\$|\\\[[\s\S]*?\\\]|\\\([^)\n]*?\\\)", text
    )


# --------------------------------------------------------------------------- #
# Concept-map text export (PURE PYTHON — no LLM / API involved).
#
# The map is rendered to a deterministic, human-readable text file that lives
# next to the uploaded source PDF. The app's sidebar shows exactly this text
# (minus the appended chat), and the file only changes when a concept-map
# build/update is made — never on a file watcher, so a stray or regenerated
# map can no longer appear in the sidebar.
# --------------------------------------------------------------------------- #
def render_map_text(data: Optional[dict]) -> str:
    """Render the concept map as stable, readable text (no chat)."""
    if not data:
        return "No concept map — pick a lecture and Build Concept Map."
    summary = map_summary(data)
    target = next_target(data)
    lines = [
        "=" * 56,
        "SOCRATIC DEFENSE — CONCEPT MAP",
        "=" * 56,
    ]
    src = data.get("source", "")
    lines.append(f"Source:   {src}" if src else "Source:   (inline text)")
    lines.append(
        f"Progress: {summary['integrated']}/{summary['total']} "
        f"integrated ({summary['pct']}%)"
    )
    lines.append("")
    for cluster in data.get("clusters", []):
        lines.append(f"[{cluster.get('cluster_id', '?')}] {cluster.get('name', '?')}")
        for concept in cluster.get("concepts", []):
            state = concept.get("state", "unexplored")
            dot = STATE_DOTS.get(state, "?")
            lines.append(f"  {dot} {concept.get('id', '?')} — "
                         f"{concept.get('name', '?')}  [{state}]")
            prereqs = concept.get("prereqs") or []
            if prereqs:
                lines.append(f"      prereqs: {', '.join(prereqs)}")
        lines.append("")
    if target:
        lines.append(f"Next target: {target['id']} — {target['name']}")
    else:
        lines.append("Defense complete — all concepts integrated.")
    return "\n".join(lines)


def map_export_path(source: str) -> Path:
    """The .concept-map.txt file co-located with the uploaded source PDF.

    Falls back to the project directory when the source is missing/inline text
    (no real file), so we never create a file with a placeholder name.
    """
    if source:
        p = Path(source)
        # Only trust a source that looks like a real document path (has a name
        # and a file suffix). "<inline text>" or empty would produce garbage.
        if p.name and p.suffix:
            return p.with_name(p.stem + ".concept-map.txt")
    return MAP_PATH.with_name("concept-map.txt")


# --------------------------------------------------------------------------- #
# Backend (direct Gemini SDK + concept_manager — no subprocess/harness layer)
# --------------------------------------------------------------------------- #
def init_map(source: str) -> tuple:
    """Ingest the lecture document via native Gemini Structured Outputs."""
    try:
        data = gemini_backend.build_concept_map(source, map_path=MAP_PATH)
    except Exception as exc:  # SDK / key / extraction errors surface to the UI
        return False, str(exc)
    n = sum(len(c["concepts"]) for c in data["clusters"])
    return True, f"built {len(data['clusters'])} clusters, {n} concepts via Gemini"


def update_concept(concept_id: str, state: str, reasoning: str) -> tuple:
    """Advance one concept's state (validated + atomically persisted)."""
    try:
        concept_manager.update_concept(concept_id, state, reasoning, map_path=MAP_PATH)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return False, str(exc)
    return True, f"{concept_id} -> {state}"


def log_session(entry: dict) -> None:
    try:
        with open(SESSION_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Concept popup (rubric + manual state override)
# --------------------------------------------------------------------------- #
class ConceptPopup(tk.Toplevel):
    def __init__(self, master: "SocraticApp", concept: dict, cluster_name: str):
        super().__init__(master)
        self.app = master
        self.concept = concept
        self.current = concept.get("state", "unexplored")
        self.title(f"{concept['id']} — {concept['name']}")
        self.geometry("600x560")
        self.transient(master)
        self.grab_set()

        pad = dict(padx=8, pady=4)
        header = f"{concept['id']} — {concept['name']}  [{self.current}]"
        ttk.Label(self, text=header, font=("Segoe UI", 11, "bold")).pack(anchor="w", **pad)
        ttk.Label(self, text=f"Cluster: {cluster_name or '-'}").pack(anchor="w", **pad)
        if concept.get("prereqs"):
            ttk.Label(self, text="Prereqs: " + ", ".join(concept["prereqs"])).pack(
                anchor="w", **pad
            )

        # Ground-truth rubric (from the indexed source).
        rubric_frame = ttk.LabelFrame(self, text="Ground-truth rubric")
        rubric_frame.pack(fill="both", expand=True, **pad)
        rubric_text = tk.Text(rubric_frame, wrap="word", height=6, font=("Segoe UI", 9))
        rubric_text.tag_configure("eq", foreground="#6a0dad")
        rubric_text.insert("1.0", concept.get("rubric", "") or "(no rubric recorded)")
        rubric_text.configure(state="disabled")
        rubric_text.pack(fill="both", expand=True, padx=4, pady=4)
        for eq in extract_equations(concept.get("rubric", "") or ""):
            rubric_text.configure(state="normal")
            rubric_text.insert("end", f"\n\n{eq}", "eq")
            rubric_text.configure(state="disabled")

        if concept.get("last_reasoning"):
            ttk.Label(
                self,
                text=f"Last reasoning: {concept['last_reasoning']}",
                wraplength=560,
                foreground="#6a6f77",
            ).pack(anchor="w", **pad)

        # Manual state override.
        override = ttk.LabelFrame(self, text="Manual state override")
        override.pack(fill="x", **pad)
        self.state_var = tk.StringVar(value=self.current)
        reachable = allowed_transitions(self.current)
        for state in ALLOWED_STATES:
            enabled = (state == self.current) or (state in reachable)
            ttk.Radiobutton(
                override,
                text=f"{STATE_DOTS[state]}  {state}",
                value=state,
                variable=self.state_var,
                state="normal" if enabled else "disabled",
            ).pack(anchor="w", padx=8)
        if not reachable:
            ttk.Label(
                override,
                text="Already integrated — no further transition available.",
                foreground="#8a8f98",
            ).pack(anchor="w", padx=8, pady=(0, 4))

        ttk.Label(override, text="Reasoning (required):").pack(anchor="w", padx=8)
        self.reasoning = tk.Text(override, wrap="word", height=3, font=("Segoe UI", 9))
        self.reasoning.pack(fill="x", padx=8, pady=(0, 6))

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", **pad)
        ttk.Button(buttons, text="Apply", command=self._apply).pack(side="right", padx=4)
        ttk.Button(buttons, text="Close", command=self.destroy).pack(side="right")

    def _apply(self):
        new_state = self.state_var.get()
        if new_state == self.current:
            messagebox.showinfo("No change", "State is already " + self.current + ".")
            return
        reasoning = self.reasoning.get("1.0", "end").strip()
        if not reasoning:
            messagebox.showwarning(
                "Reasoning required",
                "Provide the reasoning that justifies this state transition.",
            )
            return
        ok, msg = update_concept(self.concept["id"], new_state, reasoning)
        if not ok:
            messagebox.showerror("Update failed", msg)
            return
        log_session(
            {
                "ts": _now(),
                "role": "override",
                "concept_id": self.concept["id"],
                "state": new_state,
                "reasoning": reasoning,
            }
        )
        self.app.refresh_map()
        self.destroy()


# --------------------------------------------------------------------------- #
# Settings popup (API key + model)
# --------------------------------------------------------------------------- #
class SettingsPopup(tk.Toplevel):
    """Settings: Gemini API key + model (default gemini-3.5-flash)."""

    MODEL_CHOICES = (
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.1-pro-preview",
        "gemini-flash-latest",
    )

    def __init__(self, master: "SocraticApp"):
        super().__init__(master)
        self.app = master
        self.title("Settings")
        self.geometry("480x240")
        self.transient(master)
        self.grab_set()

        settings = gemini_backend.load_settings()
        current_key = gemini_backend.current_api_key() or ""
        current_model = settings.get("model") or gemini_backend.GEMINI_MODEL

        # --- API key ---
        ttk.Label(self, text="Gemini API key").pack(anchor="w", padx=8, pady=(10, 0))
        key_row = ttk.Frame(self)
        key_row.pack(fill="x", padx=8)
        self.key_var = tk.StringVar(value=current_key)
        self.key_entry = ttk.Entry(key_row, textvariable=self.key_var, show="*")
        self.key_entry.pack(side="left", fill="x", expand=True)
        self.show_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            key_row, text="Show", variable=self.show_var, command=self._toggle_show
        ).pack(side="left", padx=(6, 0))

        # --- model ---
        ttk.Label(self, text="Model").pack(anchor="w", padx=8, pady=(8, 0))
        self.model_var = tk.StringVar(value=current_model)
        self.model_combo = ttk.Combobox(
            self,
            textvariable=self.model_var,
            values=self.MODEL_CHOICES,
        )
        self.model_combo.pack(fill="x", padx=8)

        ttk.Label(
            self,
            text="The key is saved to your GEMINI_API_KEY environment variable "
            "(system-level), never to a project file. Empty model falls back to "
            "gemini-3.5-flash.",
            foreground="#8a8f98",
            font=("Segoe UI", 8),
        ).pack(anchor="w", padx=8, pady=(4, 0))

        # --- buttons ---
        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=8, pady=12)
        ttk.Button(buttons, text="Save", command=self._save).pack(side="right", padx=4)
        ttk.Button(buttons, text="Cancel", command=self.destroy).pack(side="right")

    def _toggle_show(self):
        self.key_entry.configure(show="" if self.show_var.get() else "*")

    def _save(self):
        api_key = self.key_var.get().strip()
        model = self.model_var.get().strip() or gemini_backend.DEFAULT_MODEL
        try:
            if api_key:
                gemini_backend.set_api_key_env(api_key)
        except Exception as exc:
            messagebox.showerror("Could not save API key", str(exc))
            return
        gemini_backend.save_settings({"model": model})
        self.app.apply_settings(api_key, model)
        self.destroy()


class ApiKeyPrompt(tk.Toplevel):
    """First-run dialog: ask the student for their own Google Gemini API key.

    The key is saved to the user's environment (GEMINI_API_KEY, persisted via
    `setx` on Windows / the login-shell profile on POSIX) — never to a project
    file — so it stays out of the repo and survives restarts. This is the
    "prompt" half of the feature; Settings reuses the same save path.
    """

    def __init__(self, master: "SocraticApp"):
        super().__init__(master)
        self.app = master
        self.title("Gemini API key")
        self.geometry("520x250")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()

        pad = dict(padx=12, pady=6)
        ttk.Label(
            self,
            text="Gemini API key required",
            font=("Segoe UI", 12, "bold"),
        ).pack(anchor="w", **pad)
        ttk.Label(
            self,
            text="To run the Socratic defense you need your own Google Gemini API key.\n"
            "Get a free key at https://aistudio.google.com/apikey, then paste it below.\n"
            "It is saved as your GEMINI_API_KEY environment variable (system-level) — "
            "never written to a project file.",
            wraplength=480,
            foreground="#4a4f57",
        ).pack(anchor="w", **pad)

        ttk.Label(self, text="Google API key").pack(anchor="w", padx=12)
        self.key_var = tk.StringVar()
        self.key_entry = ttk.Entry(self, textvariable=self.key_var, show="*")
        self.key_entry.pack(fill="x", padx=12, pady=(2, 8))
        self.key_entry.focus_set()

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=12, pady=(0, 10))
        ttk.Button(buttons, text="Save key", command=self._save).pack(
            side="right", padx=4
        )
        ttk.Button(buttons, text="Skip for now", command=self.destroy).pack(
            side="right"
        )
        self.bind("<Return>", lambda _e: self._save())

    def _save(self):
        api_key = self.key_var.get().strip()
        if not api_key:
            messagebox.showwarning(
                "API key required", "Enter a Google Gemini API key first."
            )
            return
        try:
            gemini_backend.set_api_key_env(api_key)
        except Exception as exc:
            messagebox.showerror("Could not save API key", str(exc))
            return
        self.app.apply_settings(api_key, gemini_backend.current_model())
        self.destroy()


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #
class SocraticApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Socratic Defense — Concept Map & Workspace")
        self.geometry("1200x780")
        self.minsize(900, 560)

        self._map_data: dict = {}
        self._concept_cluster: dict = {}
        self._attachments: list = []
        self._hint_rung: dict = {}
        self._transcript: list = []          # (role, text) — exported, never shown in sidebar
        self._export_path: Optional[Path] = None
        self._chat: Optional[gemini_backend.SocraticChatSession] = None

        self._build_layout()
        self._append("system", "System: welcome to the Socratic Defense workspace.")
        self._append(
            "meta",
            "Backend: Google Gemini (google-genai SDK) — direct chat + native PDF "
            "extraction. Concept map and chat are exported to a text file next to "
            "the source document.",
        )
        self.refresh_map()
        # Prompt for an API key on first run when none is configured yet. The
        # `after` lets the main loop start rendering before the modal appears.
        self.after(300, self._initial_api_key_prompt)

    # ------------------------------ layout ---------------------------------- #
    def _build_layout(self):
        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True)
        left = ttk.Frame(paned)
        right = ttk.Frame(paned)
        paned.add(left, weight=2)
        paned.add(right, weight=3)
        self._build_left(left)
        self._build_right(right)

    def _build_left(self, parent):
        pad = dict(padx=6, pady=4)
        ttk.Label(parent, text="Concept Map Dashboard", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", **pad
        )

        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress = ttk.Progressbar(parent, variable=self.progress_var, maximum=100.0)
        self.progress.pack(fill="x", **pad)
        self.progress_label = ttk.Label(parent, text="Integrated: 0 / 0 (0%)")
        self.progress_label.pack(anchor="w", **pad)

        ingest = ttk.LabelFrame(parent, text="File Ingestion")
        ingest.pack(fill="x", **pad)
        self.source_var = tk.StringVar()
        row = ttk.Frame(ingest)
        row.pack(fill="x", padx=6, pady=4)
        ttk.Entry(row, textvariable=self.source_var, state="readonly").pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(row, text="Pick PDF/MD", command=self._pick_source).pack(
            side="left", padx=4
        )
        ttk.Button(ingest, text="Build Concept Map", command=self._build_map).pack(
            fill="x", padx=6, pady=(0, 6)
        )

        # Static, read-only concept-map text — mirrors the co-located
        # .concept-map.txt (map section only; the chat is appended to the file,
        # never shown here). Refreshed only on a build/update call.
        map_wrap = ttk.Frame(parent)
        map_wrap.pack(fill="both", expand=True, **pad)
        self.map_view = tk.Text(map_wrap, wrap="word", state="disabled", font=("Segoe UI", 10))
        mscroll = ttk.Scrollbar(map_wrap, command=self.map_view.yview)
        self.map_view.configure(yscrollcommand=mscroll.set)
        mscroll.pack(side="right", fill="y")
        self.map_view.pack(side="left", fill="both", expand=True)
        self.map_view.tag_configure("cluster", font=("Segoe UI", 9, "bold"))
        for state, color in STATE_COLORS.items():
            self.map_view.tag_configure(state, foreground=color)
        self.map_view.bind("<Double-1>", self._on_map_click)

        self.next_label = ttk.Label(parent, text="Next target: —")
        self.next_label.pack(anchor="w", **pad)
        self.status_label = ttk.Label(
            parent, text=f"map: {MAP_PATH}", foreground="#8a8f98", font=("Segoe UI", 8)
        )
        self.status_label.pack(anchor="w", **pad)

    def _build_right(self, parent):
        pad = dict(padx=6, pady=4)
        ttk.Label(parent, text="Socratic Defense Workspace", font=("Segoe UI", 11, "bold")).pack(
            anchor="w", **pad
        )

        wrap = ttk.Frame(parent)
        wrap.pack(fill="both", expand=True, **pad)
        self.chat = tk.Text(wrap, wrap="word", state="disabled", font=("Segoe UI", 10))
        scroll = ttk.Scrollbar(wrap, command=self.chat.yview)
        self.chat.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.chat.pack(side="left", fill="both", expand=True)
        self.chat.tag_configure("agent", foreground="#1f4e9c", font=("Segoe UI", 10, "bold"))
        self.chat.tag_configure("user", foreground="#1a5c2e")
        self.chat.tag_configure("system", foreground="#6a6f77", font=("Segoe UI", 9, "italic"))
        self.chat.tag_configure("hint", foreground="#c76b00")
        self.chat.tag_configure("meta", foreground="#8a8f98", font=("Segoe UI", 8))

        bar = ttk.Frame(parent)
        bar.pack(fill="x", **pad)
        self.input = tk.Text(bar, height=4, wrap="word", font=("Segoe UI", 10))
        self.input.pack(side="left", fill="both", expand=True)
        # Enter sends the prompt; Ctrl+Enter inserts a newline (so multiline
        # prompts are still possible). Returning "break" stops the Text widget
        # from also inserting its own newline on Return.
        self.input.bind("<Return>", self._on_return_send)
        self.input.bind("<Control-Return>", self._insert_newline)
        self.input.bind("<Control-Key-ISO_Enter>", self._insert_newline)
        btns = ttk.Frame(bar)
        btns.pack(side="left", fill="y", padx=(6, 0))
        ttk.Button(btns, text="Send", command=self._send).pack(fill="x", pady=2)
        ttk.Button(btns, text="Attach Image / Sketch", command=self._attach).pack(
            fill="x", pady=2
        )
        ttk.Button(btns, text="Request Hint", command=self._request_hint).pack(
            fill="x", pady=2
        )
        ttk.Button(btns, text="Show Ground Truth", command=self._show_ground_truth).pack(
            fill="x", pady=2
        )
        ttk.Button(btns, text="Settings", command=self._open_settings).pack(
            fill="x", pady=2
        )

    # --------------------------- map display --------------------------------- #
    def refresh_map(self):
        """Re-read concept_map.json and render the sidebar text view + export.

        Called ONLY on an explicit concept-map build/update — never by a file
        watcher — so the visible map always matches the co-located text file and
        a stray/regenerated map cannot appear in the sidebar.
        """
        data = load_map(MAP_PATH)
        self._map_data = data or {}
        self._concept_cluster = {}
        if data is None:
            self.progress_var.set(0.0)
            self.progress_label.config(
                text="No concept map — pick a lecture and Build Concept Map"
            )
            self.next_label.config(text="Next target: —")
            self._render_map(None)
        else:
            summary = map_summary(data)
            self.progress_var.set(summary["pct"])
            self.progress_label.config(
                text=f"Integrated: {summary['integrated']} / {summary['total']} ({summary['pct']}%)"
            )
            self._render_map(data)
            target = next_target(data)
            self.next_label.config(
                text=f"Next target: {target['id']} — {target['name']}"
                if target
                else "Defense complete — all concepts integrated"
            )
        self._write_export(data)

    def _render_map(self, data: Optional[dict]):
        """Put the deterministic map text into the static sidebar view."""
        self.map_view.configure(state="normal")
        self.map_view.delete("1.0", "end")
        if data:
            for cluster in data.get("clusters", []):
                cid = cluster.get("cluster_id", "?")
                self.map_view.insert(
                    "end",
                    f"[{cid}] {cluster.get('name', '?')}\n",
                    "cluster",
                )
                for concept in cluster.get("concepts", []):
                    state = concept.get("state", "unexplored")
                    self._concept_cluster[concept["id"]] = cluster.get("name", "")
                    self.map_view.insert(
                        "end",
                        f"  {STATE_DOTS[state]} {concept['id']} — "
                        f"{concept['name']}  [{state}]\n",
                        (state,),
                    )
        else:
            self.map_view.insert(
                "end", "No concept map — pick a lecture and Build Concept Map.\n"
            )
        self.map_view.configure(state="disabled")

    def _write_export(self, data: Optional[dict]):
        """Write the concept map (+ appended chat) to a text file next to the
        source PDF. Pure Python — no LLM / API call. The chat is saved to the
        file but not shown in the sidebar (see _chat_section)."""
        if not data:
            return
        source = data.get("source", "") or ""
        path = map_export_path(source)
        export = render_map_text(data)
        chat = self._chat_section()
        if chat:
            export = export + "\n\n" + chat
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(export + "\n", encoding="utf-8")
            self._export_path = path
            self.status_label.config(
                text=f"map: {MAP_PATH}\nexport: {path}", foreground="#8a8f98"
            )
        except OSError as exc:
            self.status_label.config(text=f"export write failed: {exc}")

    def _chat_section(self) -> str:
        """The chat transcript, appended at the bottom of the export file."""
        if not self._transcript:
            return ""
        lines = [
            "=" * 56,
            "SESSION CHAT",
            "=" * 56,
        ]
        for role, text in self._transcript:
            lines.append(f"{role}: {text}")
        return "\n".join(lines)

    def _find_concept(self, concept_id: str) -> Optional[dict]:
        for cluster in self._map_data.get("clusters", []):
            for concept in cluster.get("concepts", []):
                if concept["id"] == concept_id:
                    return concept
        return None

    def _on_map_click(self, _event):
        """Double-click a concept line in the sidebar to open its popup."""
        # Determine which concept line the user clicked by scanning visible text.
        # Use the text before the first '[' in the line as the concept id.
        index = self.map_view.index("@%d,%d" % (_event.x, _event.y))
        line = self.map_view.get(f"{index.split('.')[0]}.0", f"{index.split('.')[0]}.end")
        for cid in self._concept_cluster:
            if cid in line:
                concept = self._find_concept(cid)
                if concept:
                    ConceptPopup(self, concept, self._concept_cluster.get(cid, ""))
                break

    # --------------------------- left-panel actions -------------------------- #
    def _pick_source(self):
        path = filedialog.askopenfilename(
            title="Select a lecture PDF / Markdown",
            filetypes=[
                ("Documents", "*.pdf *.md *.txt *.markdown"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self.source_var.set(path)

    def _build_map(self):
        source = self.source_var.get()
        if not source:
            messagebox.showwarning("No source", "Pick a lecture PDF/MD first.")
            return
        ok, msg = init_map(source)
        if not ok:
            messagebox.showerror("Build failed", msg)
            return
        log_session({"ts": _now(), "role": "build_map", "source": source})
        self._hint_rung.clear()
        self.refresh_map()
        self._append(
            "system", f"System: concept map built from {Path(source).name} via Gemini."
        )
        # The export file lives next to the source; surface its path.
        export = self._export_path
        extra = f"\nExported to: {export}" if export else ""
        messagebox.showinfo("Concept map built", msg + extra)

    # --------------------------- right-panel actions ------------------------- #
    _ROLE_LABEL = {"user": "You", "agent": "Agent", "system": "System", "hint": "Hint"}

    def _append(self, tag: str, text: str):
        self.chat.configure(state="normal")
        self.chat.insert("end", text + "\n", tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")
        # Record chat for the export file (bottom of the .concept-map.txt).
        # The sidebar map view is intentionally NOT re-rendered here — it only
        # changes on a build/update (refresh_map), so it stays stable.
        if tag in self._ROLE_LABEL:
            label = self._ROLE_LABEL[tag]
            clean = text
            if clean.startswith(f"{label}: "):
                clean = clean[len(f"{label}: ") :]
                self._transcript.append((label, clean))
            else:
                self._transcript.append((label, text))
            if self._map_data.get("clusters"):
                self._write_export(self._map_data)

    def _get_chat(self):
        """Lazily create (and cache) the Gemini chat session so the app still
        opens — with a clear message — when the SDK or API key is unavailable."""
        if self._chat is None:
            try:
                self._chat = gemini_backend.create_socratic_session(map_path=MAP_PATH)
                self._append("system", "System: connected to Gemini chat session.")
            except Exception as exc:  # SDK missing / no key / network
                self._append("system", f"System: could not start Gemini session — {exc}")
                return None
        return self._chat

    def _open_settings(self):
        SettingsPopup(self)

    def apply_settings(self, api_key: str, model: str):
        """Called after the first-run prompt or Settings saves: rebuild the chat
        session so the new API key / model take effect on the next turn. The key
        is stored in the user's environment, never in a project file."""
        self._chat = None
        key_hint = "saved to GEMINI_API_KEY" if api_key else "(from environment)"
        self._append(
            "system", f"System: settings saved — model={model}, api_key={key_hint}."
        )

    def _initial_api_key_prompt(self):
        """Ask for a Google Gemini API key on first run when none is set yet."""
        if not gemini_backend.current_api_key():
            ApiKeyPrompt(self)

    def _on_return_send(self, _event=None):
        """Enter sends the prompt; return "break" to suppress the default newline."""
        self._send()
        return "break"

    def _insert_newline(self, _event=None):
        """Ctrl+Enter inserts a newline in the input box."""
        self.input.insert("insert", "\n")
        return "break"

    def _send(self):
        text = self.input.get("1.0", "end").strip()
        attachments = list(self._attachments)
        if not text and not attachments:
            return
        self._append("user", f"You: {text or '(image only)'}")
        self.input.delete("1.0", "end")
        self._attachments.clear()
        log_session(
            {"ts": _now(), "role": "user", "text": text, "attachments": attachments}
        )

        chat = self._get_chat()
        if chat is None:
            return
        try:
            reply = chat.send(text=text or None, images=attachments or None)
        except Exception as exc:
            self._append("system", f"System: Gemini error — {exc}")
            return
        if reply:
            self._append("agent", f"Agent: {reply}")
        # A Gemini function-call (update_concept_state) may have advanced the map;
        # refresh the sidebar and re-export (with the latest chat). No file
        # watcher is involved — this is the single explicit update point.
        self.refresh_map()

    def _attach(self):
        path = filedialog.askopenfilename(
            title="Attach image / sketch",
            filetypes=[
                ("Images", "*.png *.jpg *.jpeg *.gif *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self._attachments.append(path)
        self._append(
            "system",
            f"System: attached {Path(path).name} — will be sent to Gemini with your next message.",
        )
        log_session({"ts": _now(), "role": "attach", "path": path})

    def _current_target(self) -> Optional[dict]:
        data = load_map(MAP_PATH)
        if not data:
            return None
        return next_target(data)

    def _request_hint(self):
        target = self._current_target()
        if target is None:
            self._append("system", "System: no active target — build a map or finish the defense.")
            return
        rung = min(self._hint_rung.get(target["id"], 0) + 1, 3)
        self._hint_rung[target["id"]] = rung
        msgs = {
            1: f"Hint (rung 1/3): pure Socratic question targeting the causal mechanism of '{target['name']}'.",
            2: f"Hint (rung 2/3): structural analogy or simpler sub-question isolating the missing piece of '{target['name']}'.",
            3: f"Hint (rung 3/3): direct micro-lesson for '{target['name']}' — explain it back in your own words.",
        }
        self._append("hint", f"System: {msgs[rung]}")
        if rung == 3 and target.get("rubric"):
            self._append("system", f"Ground truth: {target['rubric']}")
        log_session({"ts": _now(), "role": "hint", "concept_id": target["id"], "rung": rung})

    def _show_ground_truth(self):
        target = self._current_target()
        if target is None:
            self._append("system", "System: no active target to show ground truth for.")
            return
        rubric = target.get("rubric", "") or "(no rubric recorded)"
        self._append("system", f"Ground truth [{target['id']} — {target['name']}]: {rubric}")
        log_session({"ts": _now(), "role": "ground_truth", "concept_id": target["id"]})


def main():
    app = SocraticApp()
    app.mainloop()


if __name__ == "__main__":
    main()
