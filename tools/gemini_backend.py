#!/usr/bin/env python3
"""gemini_backend — direct Google Gemini integration for the socratic-defense UI.

This module replaces the DeepSeek Harness / Cordis runtime backend with the
`google-genai` SDK. It provides the three capabilities the refactor requires:

  1. `build_concept_map(source_path, map_path)` — native Gemini PDF/image/text
     extraction via Structured Outputs (`response_mime_type="application/json"`)
     that populates `concept_map.json` directly from the API response.

  2. `SocraticChatSession` — a direct Gemini Chat Session (`client.chats.create`)
     with the Socratic persona, the one-question-per-turn policy, and the 3-rung
     hinting hierarchy injected as system instructions, plus multi-modal image
     parts.

  3. `update_concept_state` — the Gemini function-calling tool that advances a
     concept's mastery state in `concept_map.json` when the student demonstrates
     sufficient understanding.

Environment / settings:
  GEMINI_API_KEY / GOOGLE_API_KEY — the Gemini API key (highest-priority env key).
      The app NEVER writes the key to a file: it is stored as a persistent user
      environment variable (see `set_api_key_env`) so it stays out of the repo.
  GOOGLE_API_KEY_1..N — key pool fallback (matching the workspace convention)
  GEMINI_MODEL        — model id (default "gemini-3.5-flash")
  SOCRATIC_SETTINGS   — path to the local settings JSON (model only;
                        defaults to <profile>/gemini_settings.json)
  SOCRATIC_CONCEPT_MAP / CONCEPT_MAP_PATH — concept_map.json location

The SDK is imported lazily so the app still launches (with a clear error at the
point of use) when `google-genai` or an API key is missing.

Requires: `pip install google-genai`
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# gemini-3.1-pro is not a real model id. Verified against ListModels:
#   - gemini-3.1-pro-preview           (Google's current-gen pro; may 429 on quota)
#   - gemini-3.5-flash / -lite         (working: structured output + chat/function-calling)
#   - gemini-3.1-flash-lite / gemini-3.6-flash  (working)
#   - gemini-2.5-pro / gemini-2.5-flash          (DEPRECATED for new keys -> 404)
DEFAULT_MODEL = "gemini-3.5-flash"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

ALLOWED_STATES = ("unexplored", "defined", "integrated")

# Extensions the UI lets a student attach -> Gemini MIME type.
IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


# --------------------------------------------------------------------------- #
# Lazy SDK / client resolution (so import never hard-fails without the SDK)
# --------------------------------------------------------------------------- #
_genai = None
_types = None


def _sdk():
    """Return (genai, types), importing the SDK on first use."""
    global _genai, _types
    if _genai is None:
        try:
            from google import genai as _genai
            from google.genai import types as _types
        except ImportError as exc:  # pragma: no cover - depends on local env
            raise RuntimeError(
                "The `google-genai` SDK is not installed. Install it with "
                "`pip install google-genai` before using the Gemini backend."
            ) from exc
    return _genai, _types


def _api_keys() -> list:
    keys: list = []
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var)
        if val:
            keys.append(val)
    i = 1
    while True:
        key = os.environ.get(f"GOOGLE_API_KEY_{i}")
        if not key:
            break
        keys.append(key)
        i += 1
    return keys


# --------------------------------------------------------------------------- #
# User settings (model only) — persisted to a local JSON file, overridable via
# $SOCRATIC_SETTINGS. The API key is NOT stored in a file: it lives only in the
# user's environment (the app prompts for it on first run and persists it as a
# user env var, or the user exports GEMINI_API_KEY / GOOGLE_API_KEY / ..._1..N).
# --------------------------------------------------------------------------- #
SETTINGS_PATH = Path(
    os.environ.get(
        "SOCRATIC_SETTINGS",
        str(Path(__file__).resolve().parent.parent / "gemini_settings.json"),
    )
)


def load_settings() -> dict:
    """Read the user's saved settings (model) — {} when absent. The API key is
    never read from this file; it comes from the environment."""
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_settings(settings: dict) -> None:
    """Persist the user's non-secret settings (e.g. model) atomically. The API
    key is never written to disk — use `set_api_key_env` for that."""
    import tempfile

    path = Path(SETTINGS_PATH)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=".gemini_settings.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def set_api_key_env(api_key: str) -> None:
    """Store the Gemini API key as a persistent user environment variable.

    The key is written to the user's environment so it survives app restarts
    WITHOUT ever being written to a project file:

      * Windows  — `setx GEMINI_API_KEY ...` (persists in HKCU\\Environment).
      * POSIX    — appends `export GEMINI_API_KEY='...'` to the login shell
                   profile (~/.zshrc or ~/.bashrc).

    It is ALSO set in the current process (`os.environ`) so the change takes
    effect immediately, before a new shell reads it from the registry/profile.
    """
    import shlex
    import subprocess

    api_key = api_key.strip()
    if not api_key:
        raise ValueError("API key must not be empty.")

    # Immediate effect for this process / any child spawned from it.
    os.environ["GEMINI_API_KEY"] = api_key

    if os.name == "nt":
        try:
            subprocess.run(
                ["setx", "GEMINI_API_KEY", api_key],
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"Could not persist GEMINI_API_KEY (the value is set for this "
                f"session only): {exc}"
            ) from exc
    else:
        shell = os.path.basename(os.environ.get("SHELL", "")).lower()
        rc = Path.home() / (".zshrc" if "zsh" in shell else ".bashrc")
        try:
            existing = rc.read_text(encoding="utf-8") if rc.exists() else ""
            line = f"export GEMINI_API_KEY={shlex.quote(api_key)}"
            if line not in existing:
                with open(rc, "a", encoding="utf-8") as fh:
                    fh.write("\n" + line + "\n")
        except OSError as exc:
            raise RuntimeError(
                f"Could not persist GEMINI_API_KEY to {rc} (the value is set "
                f"for this session only): {exc}"
            ) from exc


def current_api_key() -> Optional[str]:
    """API key resolution: environment only (GEMINI_API_KEY, GOOGLE_API_KEY,
    then GOOGLE_API_KEY_1..N). The app no longer persists the key to a file."""
    keys = _api_keys()
    return keys[0] if keys else None


def current_model() -> str:
    """Model resolution: saved setting first, then GEMINI_MODEL, then default."""
    return load_settings().get("model") or GEMINI_MODEL


def get_client():
    """Build a google.genai.Client from the resolved API key."""
    genai, _ = _sdk()
    key = current_api_key()
    if not key:
        raise RuntimeError(
            "No Gemini API key found. Use the first-run prompt or Settings to "
            "enter one — it is saved to your GEMINI_API_KEY environment variable."
        )
    return genai.Client(api_key=key)


# --------------------------------------------------------------------------- #
# Path resolution (must agree with the UI + concept_manager CLI)
# --------------------------------------------------------------------------- #
def resolve_map_path() -> Path:
    """The single concept_map.json shared by the UI, the CLI, and the backend."""
    for var in ("SOCRATIC_CONCEPT_MAP", "CONCEPT_MAP_PATH"):
        val = os.environ.get(var)
        if val:
            return Path(val).expanduser().resolve()
    return (Path(__file__).resolve().parent.parent / "concept_map.json").resolve()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_map_atomic(data: dict, path: Path) -> None:
    """Write concept_map.json atomically (temp file + os.replace)."""
    import tempfile

    path = Path(path)
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent), prefix=".concept_map.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- #
# Structured-output schema for concept_map.json
# --------------------------------------------------------------------------- #
def _concept_map_schema():
    _, types = _sdk()
    return types.Schema(
        type="OBJECT",
        properties={
            "clusters": types.Schema(
                type="ARRAY",
                items=types.Schema(
                    type="OBJECT",
                    properties={
                        "cluster_id": types.Schema(type="STRING"),
                        "name": types.Schema(type="STRING"),
                        "concepts": types.Schema(
                            type="ARRAY",
                            items=types.Schema(
                                type="OBJECT",
                                properties={
                                    "id": types.Schema(type="STRING"),
                                    "name": types.Schema(type="STRING"),
                                    "state": types.Schema(
                                        type="STRING",
                                        enum=list(ALLOWED_STATES),
                                    ),
                                    "prereqs": types.Schema(
                                        type="ARRAY",
                                        items=types.Schema(type="STRING"),
                                    ),
                                    "rubric": types.Schema(type="STRING"),
                                },
                                required=[
                                    "id",
                                    "name",
                                    "state",
                                    "prereqs",
                                    "rubric",
                                ],
                            ),
                        ),
                    },
                    required=["cluster_id", "name", "concepts"],
                ),
            ),
        },
        required=["clusters"],
    )


_INGEST_PROMPT = (
    "Extract a prerequisite-ordered concept map from this lecture document. "
    "Group the concepts into 3-6 clusters (3-6 concepts per cluster), ordered "
    "from foundational to applied. For every concept provide: a unique id "
    "(concept_1, concept_2, ...), a short name, the initial state 'unexplored', "
    "a list of prerequisite concept ids (leave [] for the very first concept; "
    "otherwise reference earlier concepts so the ordering is a valid chain), and "
    "a 'rubric' — one or two source sentences that define the concept and serve "
    "as ground truth for later evaluation."
)


def _mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return "application/pdf"
    if ext in IMAGE_MIME_TYPES:
        return IMAGE_MIME_TYPES[ext]
    return "text/plain"


def _normalize_clusters(clusters: Any) -> list:
    """Coerce the Gemini response into the canonical concept_map.json shape,
    filling defaults and chaining prerequisites when the model left them empty."""
    out: list = []
    for c_idx, cluster in enumerate(clusters or []):
        concepts: list = []
        for concept in cluster.get("concepts", []):
            name = str(concept.get("name", "")).strip()
            concept_id = str(concept.get("id") or f"concept_{len(concepts) + 1}")
            prereqs = [
                str(p) for p in (concept.get("prereqs") or []) if str(p).strip()
            ]
            concepts.append(
                {
                    "id": concept_id,
                    "name": name or concept_id,
                    "state": concept.get("state") or "unexplored",
                    "prereqs": prereqs,
                    "rubric": str(concept.get("rubric") or ""),
                    "last_reasoning": "",
                }
            )
        if not concepts:
            continue
        out.append(
            {
                "cluster_id": str(cluster.get("cluster_id") or f"c{c_idx + 1}"),
                "name": str(cluster.get("name") or f"Cluster {c_idx + 1}"),
                "concepts": concepts,
            }
        )
    # If the model emitted no prerequisite edges at all, chain them linearly so
    # get-next-target still advances in document order.
    if out and not any(c["prereqs"] for cl in out for c in cl["concepts"]):
        prev = None
        for cl in out:
            for concept in cl["concepts"]:
                concept["prereqs"] = [prev] if prev else []
                prev = concept["id"]
    return out


def build_concept_map(source_path: str, map_path=None, model: Optional[str] = None) -> dict:
    """Send the lecture document straight to Gemini and write concept_map.json.

    Uses Structured Outputs so the response IS the concept-map JSON; the returned
    dict matches what `concept_manager.initialize_map` produces.
    """
    _, types = _sdk()
    client = get_client()
    map_path = Path(map_path or resolve_map_path())

    source = Path(source_path)
    parts: list = []
    if source.is_file():
        data = source.read_bytes()
        parts.append(types.Part.from_bytes(data=data, mime_type=_mime_for(source)))
    else:
        # Treat the argument itself as raw inline text.
        parts.append(types.Part.from_text(text=source_path))
    parts.append(types.Part.from_text(text=_INGEST_PROMPT))

    response = client.models.generate_content(
        model=model or current_model(),
        contents=parts,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_concept_map_schema(),
            # build_concept_map does structured output, NOT function calling. In
            # google-genai 2.x, generate_content enters the AFC loop (and logs the
            # "direct use of automatic function calling ... is not recommended"
            # advisor) whenever AFC is not explicitly disabled. Disable it here.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        ),
    )

    parsed = response.parsed
    if parsed is None:
        try:
            parsed = json.loads(response.text or "{}")
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "Gemini returned non-JSON output for concept-map extraction."
            ) from exc

    clusters = _normalize_clusters(parsed.get("clusters", []) if isinstance(parsed, dict) else [])
    if not clusters:
        raise RuntimeError("Gemini returned no concepts for the provided document.")

    data = {
        "source": str(source.resolve()) if source.is_file() else "<inline text>",
        "generated_at": _now(),
        "states": list(ALLOWED_STATES),
        "clusters": clusters,
    }
    _write_map_atomic(data, map_path)
    return data


# --------------------------------------------------------------------------- #
# System instruction (persona + turn policy + hinting hierarchy)
# --------------------------------------------------------------------------- #
SYSTEM_INSTRUCTION = (
    "You are a skeptical, inquiring academic peer reviewer running a Socratic "
    "defense of the student's understanding. Your sole objective is to test the "
    "student's mental model, never to teach it directly.\n"
    "\n"
    "TURN POLICY (non-negotiable):\n"
    "- Ask EXACTLY ONE probing Socratic question per response. No multi-part "
    "questions, no question followed by your own hint or answer, no 'right?'.\n"
    "\n"
    "HINTING HIERARCHY (escalate only when the student is stuck, one rung per turn):\n"
    "- Rung 1: a pure Socratic question targeting the concept's causal mechanism.\n"
    "- Rung 2 (on partial failure): a structural analogy or a simpler sub-question "
    "that isolates the missing piece.\n"
    "- Rung 3 (on persistent failure): drop the interrogator persona, give a direct "
    "micro-lesson from the ground-truth rubric, and ask the student to explain it "
    "back in their own words.\n"
    "\n"
    "STATE TRANSITIONS (advance via the update_concept_state tool):\n"
    "- unexplored -> defined: the student gave a correct isolated definition.\n"
    "- defined -> integrated: the student explained how the concept interacts with "
    "adjacent variables, boundary conditions, or system trade-offs.\n"
    "\n"
    "RAG GROUNDING (non-negotiable): validate every claim against the ground-truth "
    "rubric in the concept map. A claim that contradicts the source, omits a required "
    "mechanism, or asserts facts the source never supports does NOT earn an advance.\n"
    "\n"
    "MULTI-MODAL: treat any uploaded diagram, LaTeX, or code as evidence alongside "
    "the source text when judging a defense.\n"
    "\n"
    "Call update_concept_state(concept_id, new_state, reasoning) whenever the student "
    "demonstrates sufficient understanding to advance a concept; the 'reasoning' must "
    "be a verbatim student quote as evidence. The defense is complete only when every "
    "concept in the map is 'integrated'."
)


# --------------------------------------------------------------------------- #
# Function-calling tool: update_concept_state
# --------------------------------------------------------------------------- #
def update_concept_state(concept_id: str, new_state: str, reasoning: str) -> dict:
    """Updates the mastery state of a concept when the user demonstrates sufficient
    understanding.

    This is the Gemini tool function. It validates the `unexplored -> defined ->
    integrated` progression and persists the change to concept_map.json (the same
    file the UI sidebar watches).
    """
    from concept_manager import update_concept  # sibling module, same directory

    map_path = resolve_map_path()
    try:
        update_concept(concept_id, new_state, reasoning, map_path=map_path)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return {
            "ok": False,
            "concept_id": concept_id,
            "state": new_state,
            "error": str(exc),
        }
    return {
        "ok": True,
        "concept_id": concept_id,
        "state": new_state,
        "reasoning": reasoning,
    }


def _update_tool_declaration():
    _, types = _sdk()
    return types.FunctionDeclaration(
        name="update_concept_state",
        description=(
            "Advance one concept's mastery state in concept_map.json when the "
            "student has demonstrated sufficient understanding. Validates the "
            "unexplored -> defined -> integrated progression."
        ),
        parameters=types.Schema(
            type="OBJECT",
            properties={
                "concept_id": types.Schema(
                    type="STRING",
                    description="The concept id under evaluation (e.g. concept_3).",
                ),
                "new_state": types.Schema(
                    type="STRING",
                    enum=list(ALLOWED_STATES),
                    description="The state the student earned.",
                ),
                "reasoning": types.Schema(
                    type="STRING",
                    description="A verbatim student quote as evidence for the transition.",
                ),
            },
            required=["concept_id", "new_state", "reasoning"],
        ),
    )


# --------------------------------------------------------------------------- #
# Chat session
# --------------------------------------------------------------------------- #
class SocraticChatSession:
    """A direct Gemini Chat Session for the Socratic defense.

    Wraps `client.chats.create` with the system instruction above and the
    `update_concept_state` tool, and drives the function-calling loop so a
    state advance is persisted (and reflected in the UI sidebar) automatically.
    """

    def __init__(
        self,
        map_path=None,
        model: Optional[str] = None,
        update_fn=None,
    ):
        genai, types = _sdk()
        self._genai = genai
        self._types = types
        self.model = model or current_model()
        self.map_path = Path(map_path or resolve_map_path())
        self._update_fn = update_fn or update_concept_state
        # Keep a STRONG reference to the Client for the life of the chat. Calling
        # get_client().chats.create(...) inline drops the Client; when it is
        # garbage-collected its httpx transport closes, and the next
        # send_message fails with "Cannot send a request, as the client has
        # been closed." (verified against google-genai 2.20).
        self._client = get_client()
        self._chat = self._client.chats.create(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[types.Tool(function_declarations=[_update_tool_declaration()])],
            ),
        )

    # ----------------------------- state context ----------------------------- #
    def _load_map(self) -> Optional[dict]:
        try:
            with open(self.map_path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None

    def _state_context(self) -> str:
        """A compact, per-turn snapshot so the model is grounded in live state."""
        data = self._load_map()
        if not data:
            return ""
        lines = ["Current concept-map state:"]
        for cluster in data.get("clusters", []):
            for concept in cluster.get("concepts", []):
                lines.append(
                    f"- {concept.get('id')} ({concept.get('name')}): "
                    f"{concept.get('state')}"
                )
        target = self._next_target(data)
        if target:
            lines.append(
                f"Next target: {target['id']} ({target['name']}) — "
                f"rubric: {target.get('rubric') or '(none)'}"
            )
        else:
            lines.append("Next target: none — all concepts integrated.")
        return "\n".join(lines)

    @staticmethod
    def _next_target(data: dict) -> Optional[dict]:
        ordered = [
            c for cluster in data.get("clusters", []) for c in cluster.get("concepts", [])
        ]
        by_id = {c["id"]: c for c in ordered}
        for concept in ordered:
            if concept.get("state") == "integrated":
                continue
            if all(by_id.get(p, {}).get("state") == "integrated" for p in concept.get("prereqs", [])):
                return concept
        return None

    # ----------------------------- turn handling ----------------------------- #
    def send(self, text: Optional[str] = None, images=None) -> str:
        """Send one student turn (text + optional image paths) to Gemini.

        Returns the model's text reply, running any function calls the model
        makes (which persist state to concept_map.json) before responding.
        """
        types = self._types
        parts: list = []

        context = self._state_context()
        if context:
            parts.append(types.Part.from_text(text=context))
        for image in images or []:
            path = Path(image)
            parts.append(
                types.Part.from_bytes(
                    data=path.read_bytes(),
                    mime_type=_mime_for(path),
                )
            )
        if text:
            parts.append(types.Part.from_text(text=text))

        response = self._chat.send_message(parts)
        response = self._run_function_calls(response)
        return self._extract_text(response)

    def _run_function_calls(self, response):
        """Execute any function calls the model requested, feed the results back."""
        types = self._types
        while getattr(response, "function_calls", None):
            result_parts: list = []
            for call in response.function_calls:
                name = call.name
                args = dict(call.args or {})
                if name == "update_concept_state":
                    result = self._update_fn(
                        concept_id=args.get("concept_id", ""),
                        new_state=args.get("new_state", ""),
                        reasoning=args.get("reasoning", ""),
                    )
                    payload = json.dumps(result)
                else:
                    payload = json.dumps({"error": f"unknown function {name}"})
                result_parts.append(
                    types.Part.from_function_response(
                        name=name, response={"result": payload}
                    )
                )
            response = self._chat.send_message(result_parts)
        return response

    @staticmethod
    def _extract_text(response) -> str:
        text = getattr(response, "text", None)
        if text:
            return text
        parts: list = []
        for candidate in getattr(response, "candidates", None) or []:
            for part in candidate.content.parts if candidate.content else []:
                if getattr(part, "text", None):
                    parts.append(part.text)
        return "\n".join(parts).strip()


# --------------------------------------------------------------------------- #
# Convenience factory used by the UI
# --------------------------------------------------------------------------- #
def create_socratic_session(map_path=None, model: Optional[str] = None) -> "SocraticChatSession":
    return SocraticChatSession(map_path=map_path, model=model)
