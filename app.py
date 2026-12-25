"""
Innerbloom — Advanced AI Journal Backend
----------------------------------------
FastAPI + Ollama (qwen2.5:7b for chat and insights, the fine-tuned
Innerbloom reader for entries, mxbai-embed-large for memory) + Spotify

Features:
- Structured entry analysis (emotion, intensity, tags, themes, summary)
- RAG chat ("talk to your journal") with citations to source entries
- Entry CRUD with edit / delete
- Full-text search
- Statistics (streak, word count, mood distribution, per-day volume)
- Adaptive writing prompts based on recent context
- Reflection questions per entry
- Weekly + monthly reviews, long-term analysis
- "Connections" — find related past entries
- Spotify OAuth (PKCE) + listening-mood correlation
- Markdown export
- Token streaming for chat

All data stored locally as JSON; nothing leaves the machine except Spotify
traffic when the user explicitly connects.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse, PlainTextResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any

import contextlib
import contextvars
import requests
import json
import shutil
import tempfile
import textwrap
import math
import os
import re
import random
import threading
import uuid
import time
import queue
from datetime import datetime as _datetime, timedelta, date as _date
from zoneinfo import ZoneInfo
from collections import Counter, defaultdict

from innerbloom_core import analysis as entry_analysis
from innerbloom_core.analysis import EMOTIONS, extract_json
from innerbloom_core.safety import assess as assess_crisis
from innerbloom_core.safety import GENTLE_RESOURCES, _SOFT as _SAFETY_SOFT_MESSAGE, with_current_lines

# A hosted server's clock is not the visitor's. When a request carries the
# browser's time zone (X-Timezone), "now" and "today" follow it, so entries,
# streaks and the sample journal's last day match the visitor's calendar.
# Without the header (the local app) these behave exactly like datetime/date.
_CLIENT_TZ = contextvars.ContextVar("innerbloom_client_tz", default=None)


class datetime(_datetime):
    @classmethod
    def now(cls, tz=None):
        zone = _CLIENT_TZ.get()
        if tz is None and zone is not None:
            return _datetime.now(zone).replace(tzinfo=None)
        return _datetime.now(tz)


class date(_date):
    @classmethod
    def today(cls):
        return datetime.now().date()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

# "ollama" (default, fully local) or "gemini" (Google AI Studio, used by the
# public website demo). Gemini needs GEMINI_API_KEY in the environment.
PROVIDER = os.environ.get("INNERBLOOM_PROVIDER", "ollama").strip().lower()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models"

MODEL = os.environ.get("INNERBLOOM_MODEL",
                       "gemini-flash-lite-latest" if PROVIDER == "gemini" else "qwen2.5:7b")
# Entry reading (emotion, intensity, summary, names) has its own model: the
# fine-tuned, bias-edited Qwen2.5-1.5B beat the 7B on the locked test
# (macro-F1 0.746 against 0.652) at about a fifth of the time per entry
# (reports/final-test.md). Chat and insights keep MODEL. When the reader is
# not installed in Ollama, reading falls back to MODEL.
DEFAULT_READER_MODEL = "innerbloom-reader:1.5b-q8-edited"
READER_SOURCE = "hf.co/gwagon63/innerbloom-reader-1.5b-GGUF:Q8_0"  # where Ollama downloads it from
READER_MODEL_SETTING = os.environ.get("INNERBLOOM_READER_MODEL", "").strip()
EMBED_MODEL = os.environ.get("INNERBLOOM_EMBED_MODEL",
                             "gemini-embedding-001" if PROVIDER == "gemini" else "mxbai-embed-large")

# Stamped on every embedding so we can auto-detect when the user has
# switched models and trigger a re-embed pass on next access.
EMBED_VERSION = EMBED_MODEL
OLLAMA_URL = os.environ.get("INNERBLOOM_OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_TAGS_URL = os.environ.get("INNERBLOOM_OLLAMA_TAGS_URL", "http://localhost:11434/api/tags")
OLLAMA_EMBED_URL = os.environ.get("INNERBLOOM_OLLAMA_EMBED_URL", "http://localhost:11434/api/embeddings")

DATA_DIR = os.environ.get(
    "INNERBLOOM_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"),
)
os.makedirs(DATA_DIR, exist_ok=True)

JOURNAL_FILE = os.path.join(DATA_DIR, "journal.json")
CHAT_FILE = os.path.join(DATA_DIR, "chat.json")
SPOTIFY_FILE = os.path.join(DATA_DIR, "spotify.json")  # config + tokens
INSIGHTS_FILE = os.path.join(DATA_DIR, "insights.json")  # phase-3 insight engines
CLUSTER_NAMES_FILE = os.path.join(DATA_DIR, "cluster_names.json")  # LLM-generated cluster name cache
PEOPLE_FILE = os.path.join(DATA_DIR, "people.json")  # social-CRM layer (persisted, merged with entry-derived stats)

STOPWORDS = set("""
a an the and or but if then so of to in on at by for with from into out up
down is are was were be been being am has have had do does did doing i me my
mine we us our ours you your yours he him his she her hers it its they them
their theirs this that these those as not no yes also very really just too
about over under again further here there when where why how all any both
each few more most other some such only own same than can will would should
could may might must shall need dare get got go going went come came make
made take took see saw look looked know knew think thought feel felt want
wanted tell told said say says like liked way ways thing things time today
yesterday tomorrow day days week weeks month months year years
""".split())

_PUBLIC = os.environ.get("INNERBLOOM_SANDBOX") == "1"
app = FastAPI(title="Innerbloom — AI Journal",
              docs_url=None if _PUBLIC else "/docs",
              redoc_url=None if _PUBLIC else "/redoc",
              openapi_url=None if _PUBLIC else "/openapi.json")

# Serve only the UI assets, never the journal data or the repository itself.
_UI_ROOT = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(_UI_ROOT, "assets")):
    app.mount("/assets", StaticFiles(directory=os.path.join(_UI_ROOT, "assets")), name="assets")


@app.get("/index.html", response_class=HTMLResponse, include_in_schema=False)
@app.get("/app", response_class=HTMLResponse, include_in_schema=False)
def journal_workspace():
    with open(os.path.join(_UI_ROOT, "index.html"), encoding="utf-8") as file:
        html = file.read()
    for mode in ("demo", "desktop"):
        if os.environ.get(f"INNERBLOOM_{mode.upper()}") == "1":
            html = html.replace('<head>', f'<head><meta name="innerbloom-{mode}" content="true">', 1)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})

# The journal API has no login: it is private because only this computer can
# reach it. Browsers, though, let any open website send requests to
# 127.0.0.1, so requests from another site's pages are refused here.
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_LOOPBACK_ORIGIN_RX = r"https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?"
_EXTRA_HOSTS = {h.strip().lower() for h in
                os.environ.get("INNERBLOOM_ALLOWED_HOSTS", "").split(",") if h.strip()}


def _host_name(host: str) -> str:
    host = host.strip().lower()
    if host.startswith("["):
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class LocalOnlyMiddleware:
    """Refuse a request when its Host is not this computer (DNS rebinding) or
    when it comes from a page on another site (cross-site reads and writes).
    The public demo is served under its own domain, so it skips the Host rule
    but keeps the same-site rule."""

    def __init__(self, app):
        self.inner = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            reason = self._refusal(scope)
            if reason:
                body = json.dumps({"detail": reason}).encode()
                await send({"type": "http.response.start", "status": 403,
                            "headers": [(b"content-type", b"application/json")]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.inner(scope, receive, send)

    @staticmethod
    def _refusal(scope) -> Optional[str]:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        host = headers.get("host", "")
        if not SANDBOX_MODE and _host_name(host) not in _LOOPBACK_HOSTS | _EXTRA_HOSTS:
            return "Innerbloom only answers requests addressed to this computer."
        origin = headers.get("origin")
        if origin is None:
            return None
        scheme = "https" if headers.get("x-forwarded-proto") == "https" else scope.get("scheme", "http")
        own = {host}
        if SANDBOX_MODE and headers.get("x-forwarded-host"):
            own.add(headers["x-forwarded-host"].split(",")[0].strip())  # behind the website's rewrite
        if origin.lower() in {f"{scheme}://{h}".lower() for h in own}:
            return None
        if re.fullmatch(_LOOPBACK_ORIGIN_RX, origin, re.IGNORECASE):
            return None
        if _host_name(origin.split("://", 1)[-1]) in _EXTRA_HOSTS:
            return None
        return "Innerbloom only answers its own page."


app.add_middleware(
    CORSMiddleware,
    # Pages served from this computer on another port may call the API;
    # pages from any other site may not.
    allow_origin_regex=_LOOPBACK_ORIGIN_RX,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SafetyInput(BaseModel):
    text: str


class EntryInput(BaseModel):
    text: str
    title: Optional[str] = None
    mood: Optional[int] = None

class EntryUpdate(BaseModel):
    text: Optional[str] = None
    title: Optional[str] = None
    tags: Optional[List[str]] = None

class ChatInput(BaseModel):
    message: str
    mode: Optional[str] = "journal"          # "journal" | "general"
    personality: Optional[str] = "companion"  # see PERSONALITIES below

class SpotifyConfig(BaseModel):
    client_id: str
    redirect_uri: str

class SpotifyExchange(BaseModel):
    code: str
    code_verifier: str
    redirect_uri: str

class PersonUpdate(BaseModel):
    # All optional — partial update. Use model_dump(exclude_unset=True) so we
    # only touch fields the client actually sent (None means "clear it").
    name: Optional[str] = None
    relationship: Optional[str] = None      # friend|family|partner|mentor|colleague|other
    birthday: Optional[str] = None          # "YYYY-MM-DD" or "MM-DD"
    cadence_days: Optional[int] = None       # desired check-in interval
    pinned: Optional[bool] = None
    hidden: Optional[bool] = None

class PersonNoteInput(BaseModel):
    text: str


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------

def _read_json(real_path):
    with open(real_path, encoding="utf-8") as f:
        return json.load(f)


def load_file(path, default=None):
    """A missing file gives `default`. A file that exists but isn't valid JSON
    is moved aside first (see _set_aside_unreadable), so the next save can't
    replace it. Any other read error is raised rather than treated as empty."""
    if default is None:
        default = []
    real = _data_path(path)
    try:
        return _read_json(real)
    except FileNotFoundError:
        return default
    except ValueError:  # bad JSON or bad bytes
        _set_aside_unreadable(path, real)
        return default


def _set_aside_unreadable(path, real) -> None:
    """Keep an unreadable data file (a hand edit, a sync conflict) under a dated
    name such as journal.json.unreadable-20261128-0930, and start a new one."""
    with file_lock(path):
        try:
            _read_json(real)
            return  # replaced with a good copy meanwhile
        except FileNotFoundError:
            return
        except ValueError:
            pass
        try:
            if os.path.getsize(real) == 0:
                return  # nothing in it to keep
            aside = f"{real}.unreadable-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            os.replace(real, aside)
        except OSError:
            return
        print(f"[innerbloom] {os.path.basename(real)} couldn't be read, so it was kept as "
              f"{os.path.basename(aside)} and a new one was started.", flush=True)

_FILE_LOCKS: Dict[str, threading.RLock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def file_lock(path) -> threading.RLock:
    """One lock per data file. Hold it around every load-change-save so two
    requests (or a request and a background job) cannot overwrite each other.
    Never hold it while waiting on the model."""
    path = _data_path(path)
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(path, threading.RLock())


def save_file(path, data):
    with file_lock(path):
        path = _data_path(path)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".",
                                   prefix=os.path.basename(path) + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())  # on disk before it replaces the old copy
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise


_EMBEDDING_KEYS = ("embedding", "embedding_version", "chunks")


def _save_embeddings(path, items: List[dict]) -> None:
    """Write embeddings computed on an earlier copy of a file back onto its
    current contents, matched by id, so entries or turns saved meanwhile are
    kept. An item whose text changed meanwhile is left for the next pass."""
    by_id = {i["id"]: i for i in items if isinstance(i, dict) and i.get("id")}
    with file_lock(path):
        current = load_file(path)
        for item in current:
            src = by_id.get(item.get("id"))
            if not src or src.get("text") != item.get("text") or src.get("ai") != item.get("ai"):
                continue
            for k in _EMBEDDING_KEYS:
                if k in src:
                    item[k] = src[k]
                else:
                    item.pop(k, None)
        save_file(path, current)


def append_chat_turn(turn: dict) -> None:
    with file_lock(CHAT_FILE):
        history = load_file(CHAT_FILE)
        history.append(turn)
        save_file(CHAT_FILE, history)


# ---------------------------------------------------------------------------
# Public demo sandboxes
#
# With INNERBLOOM_SANDBOX=1 (the website demo) every visitor gets a private
# copy of the sample journal in DATA_DIR/sandboxes/<id>, chosen by a cookie.
# The sample's dates are moved forward so its last day is always today.
# Idle sandboxes are deleted after SANDBOX_TTL. Spotify is switched off and
# AI calls are capped per visitor, per IP and per day to protect a free quota.
# ---------------------------------------------------------------------------

SANDBOX_MODE = os.environ.get("INNERBLOOM_SANDBOX") == "1"
SANDBOX_SEED_DIR = os.environ.get(
    "INNERBLOOM_SEED_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_seed"),
)
SANDBOX_TTL = 6 * 3600
SANDBOX_COOKIE = "innerbloom_sandbox"
AI_LIMITS = {  # calls per rolling hour, and per day across everyone
    "visitor": int(os.environ.get("INNERBLOOM_AI_PER_VISITOR", "40")),
    "ip": int(os.environ.get("INNERBLOOM_AI_PER_IP", "80")),
    "day": int(os.environ.get("INNERBLOOM_AI_PER_DAY", "900")),
}
_SANDBOX_DIR = contextvars.ContextVar("innerbloom_sandbox_dir", default=None)
_CLIENT = contextvars.ContextVar("innerbloom_client", default=None)  # (sandbox id, ip)
_AI_CALLS: Dict[str, List[float]] = defaultdict(list)
_AI_CALLS_LOCK = threading.Lock()
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})")


def _data_path(path: str) -> str:
    """Route a file under DATA_DIR into the current visitor's sandbox."""
    box = _SANDBOX_DIR.get()
    if box and path.startswith(DATA_DIR + os.sep):
        return os.path.join(box, path[len(DATA_DIR) + 1:])
    return path


def _shift_dates(value, days: int):
    """Move every YYYY-MM-DD inside a JSON value forward by `days`."""
    if isinstance(value, str):
        def move(m):
            try:
                return (date.fromisoformat(m.group(1)) + timedelta(days=days)).isoformat()
            except ValueError:
                return m.group(1)
        return _DATE_RE.sub(move, value)
    if isinstance(value, list):
        return [_shift_dates(v, days) for v in value]
    if isinstance(value, dict):
        return {k: _shift_dates(v, days) for k, v in value.items()}
    return value


def _create_sandbox(box: str) -> None:
    """Copy the sample journal into a new sandbox, ending on today."""
    os.makedirs(box, exist_ok=True)
    meta = load_file(os.path.join(SANDBOX_SEED_DIR, "meta.json"), default={})
    anchor = meta.get("anchor")
    days = (date.today() - date.fromisoformat(anchor)).days if anchor else 0
    for name in os.listdir(SANDBOX_SEED_DIR) if os.path.isdir(SANDBOX_SEED_DIR) else []:
        if name.endswith(".json") and name != "meta.json":
            data = load_file(os.path.join(SANDBOX_SEED_DIR, name), default=None)
            if data is not None:
                data = _shift_dates(data, days)
                if name == "journal.json":
                    # The last sample day is today; keep its entries in the visitor's past.
                    latest = (datetime.now() - timedelta(minutes=20)).isoformat(timespec="seconds")
                    for e in data:
                        if e.get("timestamp", "") > latest:
                            e["timestamp"] = latest
                save_file(os.path.join(box, name), data)


SANDBOX_MAX = 300  # about 190 MB of sample journals


def _sweep_sandboxes(root: str) -> None:
    """Drop sandboxes unused for SANDBOX_TTL, and the oldest beyond SANDBOX_MAX
    (leaving room for the one about to be made), so the disk can't fill up."""
    cutoff = time.time() - SANDBOX_TTL
    kept = []
    for name in os.listdir(root):
        path = os.path.join(root, name)
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if mtime < cutoff:
            shutil.rmtree(path, ignore_errors=True)
        else:
            kept.append((mtime, path))
    for _, path in sorted(kept)[:max(0, len(kept) - SANDBOX_MAX + 1)]:
        shutil.rmtree(path, ignore_errors=True)


# Requests that never touch a visitor's data, and the page itself, which only
# needs the cookie: neither makes a copy of the sample journal. Otherwise every
# image, health check or crawler hit without a cookie made a 600 KB sandbox.
_NO_VISITOR_DATA = {"/", "/health", "/favicon.ico", "/robots.txt", "/docs", "/openapi.json"}
_PAGES = {"/app", "/index.html"}


def _ai_call_allowed(kind: str = "generate") -> Optional[str]:
    """None when the call may go ahead; otherwise a message explaining the
    demo limit. Only enforced for sandboxed (public demo) requests."""
    client = _CLIENT.get()
    if not client:
        return None
    sandbox_id, ip = client
    now = time.time()
    keys = {f"{kind}:visitor:{sandbox_id}": (AI_LIMITS["visitor"], 3600),
            f"{kind}:ip:{ip}": (AI_LIMITS["ip"], 3600),
            f"{kind}:day": (AI_LIMITS["day"], 86400)}
    with _AI_CALLS_LOCK:
        for key, (limit, window) in keys.items():
            calls = [c for c in _AI_CALLS[key] if c > now - window]
            _AI_CALLS[key] = calls
            if len(calls) >= limit:
                return ("[LLM error: this public demo has reached its AI limit for now. "
                        "Browse the sample journal, or try again in a while.]")
        for key in keys:
            _AI_CALLS[key].append(now)
    return None


class SandboxMiddleware:
    """Pure ASGI so the sandbox context reaches streaming responses too."""

    def __init__(self, app):
        self.inner = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not SANDBOX_MODE:
            return await self.inner(scope, receive, send)
        headers = {k.decode("latin-1"): v.decode("latin-1") for k, v in scope["headers"]}
        try:
            zone = ZoneInfo(headers["x-timezone"][:64]) if headers.get("x-timezone") else None
        except Exception:
            zone = None
        tz_token = _CLIENT_TZ.set(zone)  # before the sandbox, so its sample ends on the visitor's today
        try:
            await self._handle(scope, receive, send, headers)
        finally:
            _CLIENT_TZ.reset(tz_token)

    async def _handle(self, scope, receive, send, headers):
        path = scope.get("path", "")
        if path in _NO_VISITOR_DATA or path.startswith("/assets/"):
            return await self.inner(scope, receive, send)
        cookies = dict(part.strip().split("=", 1) for part in headers.get("cookie", "").split(";") if "=" in part)
        sandbox_id = cookies.get(SANDBOX_COOKIE, "")
        root = os.path.join(DATA_DIR, "sandboxes")
        os.makedirs(root, exist_ok=True)
        if not re.fullmatch(r"[0-9a-f]{32}", sandbox_id):
            sandbox_id = uuid.uuid4().hex
        box = os.path.join(root, sandbox_id)
        if path not in _PAGES:  # the first data request makes the copy
            if not os.path.isdir(box):
                _sweep_sandboxes(root)
                _create_sandbox(box)
            else:
                os.utime(box)
        ip = (headers.get("x-forwarded-for", "").split(",")[0].strip()
              or (scope.get("client") or ("unknown",))[0])

        if "/spotify/" in path:
            ok = path.endswith("/spotify/status")
            body = json.dumps({"connected": False, "has_client_id": False, "demo": True} if ok
                              else {"detail": "Spotify is off in the public demo."}).encode()
            await send({"type": "http.response.start", "status": 200 if ok else 403,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": body})
            return

        secure = headers.get("x-forwarded-proto", scope.get("scheme", "http")) == "https"
        cookie = (f"{SANDBOX_COOKIE}={sandbox_id}; Path=/; Max-Age={SANDBOX_TTL}; HttpOnly; SameSite=Lax"
                  + ("; Secure" if secure else ""))

        async def send_with_cookie(message):
            if message["type"] == "http.response.start":
                message.setdefault("headers", []).append((b"set-cookie", cookie.encode()))
            await send(message)

        box_token = _SANDBOX_DIR.set(box)
        client_token = _CLIENT.set((sandbox_id, ip))
        try:
            await self.inner(scope, receive, send_with_cookie)
        finally:
            _SANDBOX_DIR.reset(box_token)
            _CLIENT.reset(client_token)


app.add_middleware(SandboxMiddleware)
app.add_middleware(LocalOnlyMiddleware)  # outermost: runs before sandboxes and CORS


def _safe_dt(s):
    """Parse an ISO timestamp safely. Returns None on bad input —
    callers use this as a 'do this entry have a usable date?' filter."""
    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Background insight pipeline
#
# The four insight engines (contradictions, triggers, wellbeing, narrative)
# take 30s–3min each on qwen2.5:7b. Running them synchronously on the
# user's request blocks the UI and burns latency. Instead:
#
#   - /insights/*/refresh kicks off a background thread per engine
#   - state is tracked in INSIGHT_STATUS (kind → "queued"|"running"|"idle"|"failed")
#   - /insights/status returns the current map (cheap, no LLM)
#   - the frontend polls /insights/status while the user is on the Insights
#     view and shows a small "catching up… 2/4 done" indicator
#
# Auto-refresh: /save bumps a counter and triggers a background refresh
# every AUTO_REFRESH_EVERY entries. So the user never needs to click
# "Find contradictions" manually — by the time they next look, it's done.
# ---------------------------------------------------------------------------

# The four user-facing insight engines. Other background jobs (e.g. cluster
# naming) also flow through _run_insight_in_background and land in
# INSIGHT_STATUS, but the /insights/status progress strip only reports these
# four so viewing the memory graph doesn't show an "insights catching up" badge.
INSIGHT_ENGINE_KINDS = ("contradictions", "triggers", "wellbeing", "narrative")

INSIGHT_STATUS: Dict[str, str] = {k: "idle" for k in INSIGHT_ENGINE_KINDS}
INSIGHT_STATUS_LOCK = threading.Lock()
INSIGHT_LAST_RUN: Dict[str, Optional[str]] = {
    k: None for k in INSIGHT_STATUS
}
INSIGHT_LAST_ERROR: Dict[str, Optional[dict]] = {}  # kind → {"error", "at"} of the latest failed run

# Auto-refresh trigger: re-run insights after every N new entries.
AUTO_REFRESH_EVERY = 5
AUTO_REFRESH_FILE = None  # set after DATA_DIR is defined; see post-init below


def _autorefresh_state_path() -> str:
    return os.path.join(DATA_DIR, "_autorefresh.json")


def _load_autorefresh_state() -> dict:
    return load_file(_autorefresh_state_path(),
                     default={"last_count": 0})


def _save_autorefresh_state(state: dict) -> None:
    save_file(_autorefresh_state_path(), state)


def _set_insight_status(kind: str, status: str, error: Optional[str] = None) -> None:
    with INSIGHT_STATUS_LOCK:
        INSIGHT_STATUS[kind] = status
        if status == "idle":
            INSIGHT_LAST_RUN[kind] = datetime.now().isoformat()
            INSIGHT_LAST_ERROR.pop(kind, None)
        elif status == "failed":
            INSIGHT_LAST_ERROR[kind] = {"error": (error or "")[:300],
                                        "at": datetime.now().isoformat()}


_INSIGHT_JOBS: "queue.Queue" = queue.Queue()
_INSIGHT_WORKER: Dict[str, Optional[threading.Thread]] = {"thread": None}
_INSIGHT_WORKER_LOCK = threading.Lock()
_INSIGHT_QUIET: Dict[str, float] = {}  # kind -> seconds of quiet it waits for; a click lowers it


def _turn_is_free(quiet: float) -> bool:
    with _FG_LOCK:
        return _FG_STATE["active"] == 0 and time.time() - _FG_STATE["last"] >= quiet


def _run_insight_job(kind: str, fn, quiet: Optional[float]) -> None:
    """Run one job, updating INSIGHT_STATUS. With `quiet` set it runs as a
    background job: it waits its turn and gives way to the person."""
    if quiet is not None:
        # Stays "queued" until it can really start. Asking for a refresh while
        # it waits lowers its wait (see _run_insight_in_background).
        while not _turn_is_free(_INSIGHT_QUIET.get(kind, quiet)):
            time.sleep(0.5)
        quiet = _INSIGHT_QUIET.pop(kind, quiet)
        _BACKGROUND.quiet = quiet
    _set_insight_status(kind, "running")
    try:
        fn()
    except Exception as e:
        print(f"[insights/{kind}] background run failed: {e}")
        _set_insight_status(kind, "failed", f"{type(e).__name__}: {e}")
    else:
        _set_insight_status(kind, "idle")
    finally:
        _BACKGROUND.quiet = None


def _insight_worker() -> None:
    while True:
        kind, fn, quiet = _INSIGHT_JOBS.get()
        try:
            _run_insight_job(kind, fn, quiet)
        finally:
            _INSIGHT_JOBS.task_done()


def _run_insight_in_background(kind: str, fn, *args, soon: bool = True, **kwargs) -> None:
    """Queue an insight job. Jobs run one at a time in a single background
    thread, so they never pile onto the model together. `soon=False` (the
    automatic refresh every few entries) waits until nobody has used the AI
    for BACKGROUND_QUIET_SECONDS; a refresh the person asked for starts
    within a few seconds. A job already queued or running is not added again."""
    with INSIGHT_STATUS_LOCK:
        busy = INSIGHT_STATUS.get(kind) in ("queued", "running")
        if soon:  # the person is waiting: everything still queued starts soon
            for k, status in INSIGHT_STATUS.items():
                if status == "queued":
                    _INSIGHT_QUIET[k] = BACKGROUND_SOON_SECONDS
        if busy:
            return
        INSIGHT_STATUS[kind] = "queued"
    job = (lambda: fn(*args, **kwargs))

    if SANDBOX_MODE:
        # Serverless functions may freeze threads after responding, and the
        # visitor's sandbox must stay attached, so the demo runs it inline.
        _run_insight_job(kind, job, None)
        return
    quiet = BACKGROUND_SOON_SECONDS if soon else BACKGROUND_QUIET_SECONDS
    _INSIGHT_QUIET[kind] = quiet
    _INSIGHT_JOBS.put((kind, job, quiet))
    with _INSIGHT_WORKER_LOCK:
        if not (_INSIGHT_WORKER["thread"] and _INSIGHT_WORKER["thread"].is_alive()):
            t = threading.Thread(target=_insight_worker, name="insight-worker", daemon=True)
            _INSIGHT_WORKER["thread"] = t
            t.start()


def _refresh_all_insights_async(soon: bool = True) -> None:
    """Queue all four engines; they run one after another."""
    _run_insight_in_background("contradictions", lambda: compute_contradictions(window_days=60), soon=soon)
    _run_insight_in_background("triggers",       lambda: compute_triggers(window_days=90), soon=soon)
    _run_insight_in_background("wellbeing",      lambda: compute_wellbeing(window_days=14), soon=soon)
    _run_insight_in_background("narrative",      lambda: compute_narrative(window_days=120), soon=soon)


def _maybe_trigger_insight_refresh(entries_count: int) -> None:
    """Called from /save. If we've crossed an AUTO_REFRESH_EVERY boundary
    since the last auto-refresh, kick off a background refresh of all
    four insight engines. No-op otherwise."""
    if SANDBOX_MODE:
        return  # the demo refreshes insights only when a visitor asks
    try:
        state = _load_autorefresh_state()
        last = int(state.get("last_count", 0) or 0)
        if entries_count - last >= AUTO_REFRESH_EVERY:
            state["last_count"] = entries_count
            _save_autorefresh_state(state)
            _refresh_all_insights_async(soon=False)  # waits until you've stopped using the AI
    except Exception as e:
        # Never let auto-refresh failures break /save.
        print(f"[autorefresh] error: {e}")


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------

def _gemini_body(prompt: str, system: str, temperature: float) -> dict:
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def _gemini_text(obj: dict) -> str:
    parts = ((obj.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    return "".join(p.get("text", "") for p in parts)


def _gemini_error(r) -> str:
    if r.status_code == 429:
        return "[LLM error: the demo's free AI quota is used up for now. Please try again later.]"
    try:
        msg = r.json().get("error", {}).get("message", "")
    except Exception:
        msg = ""
    return f"[LLM error: Gemini {r.status_code} {msg}]".strip()


# ---------------------------------------------------------------------------
# Who gets the model first
#
# Ollama answers one request at a time, and on an 8 GB computer the chat model
# fills the memory, so every switch to another model reloads it (4-18 s).
# Requests from the person (saving, chat, safety checks, reviews) go first.
# Background insight jobs run one at a time, wait until nobody has used the AI
# for a while, and give way the moment the person needs it: their request is
# cancelled and asked again later. Measured before this existed: a save made
# while the insight jobs ran took 233 s and its reading failed, and safety
# checks timed out behind them (docs/AI_V2_PROGRESS.md, "Speed and safety").
# ---------------------------------------------------------------------------

BACKGROUND_QUIET_SECONDS = 45   # automatic refreshes wait this long after the last AI use
BACKGROUND_SOON_SECONDS = 3     # refreshes the person asked for start almost at once
_BACKGROUND_ATTEMPTS = 30       # times a background request may give way before it gives up
_FG_LOCK = threading.Lock()
_FG_STATE = {"active": 0, "last": 0.0}
_FG_BUSY = threading.Event()    # set while any request from the person is with the model
_BACKGROUND = threading.local()  # .quiet is set inside background job threads


@contextlib.contextmanager
def _foreground_ai():
    """Marks a request from the person: background work waits and gives way."""
    with _FG_LOCK:
        _FG_STATE["active"] += 1
        _FG_STATE["last"] = time.time()
        _FG_BUSY.set()
    try:
        yield
    finally:
        with _FG_LOCK:
            _FG_STATE["active"] -= 1
            _FG_STATE["last"] = time.time()
            if _FG_STATE["active"] <= 0:
                _FG_STATE["active"] = 0
                _FG_BUSY.clear()


def _in_background_job() -> bool:
    return getattr(_BACKGROUND, "quiet", None) is not None


def _wait_for_turn(quiet: float) -> None:
    """Block a background job until no request from the person is with the
    model and none has been for `quiet` seconds."""
    while True:
        with _FG_LOCK:
            busy = _FG_STATE["active"] > 0
            idle_for = time.time() - _FG_STATE["last"]
        if not busy and idle_for >= quiet:
            return
        time.sleep(0.5 if busy else min(0.5, max(0.1, quiet - idle_for)))


class _GaveWay(Exception):
    """A background request was cancelled so the person could use the model."""


def _cancellable_generate(payload: dict, timeout: int) -> str:
    """Stream one generate request, cancelling it as soon as the person needs
    the model. Closing the connection makes Ollama stop at once, even while it
    is still loading the model or reading the prompt."""
    import asyncio
    import httpx

    async def ask() -> str:
        limits = httpx.Timeout(timeout, connect=10.0)
        async with httpx.AsyncClient(timeout=limits) as client:
            async with client.stream("POST", OLLAMA_URL, json={**payload, "stream": True}) as r:
                parts: List[str] = []
                async for line in r.aiter_lines():
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        return f"[LLM error: {obj['error']}]"
                    parts.append(obj.get("response", ""))
                    if obj.get("done"):
                        break
                return "".join(parts).strip()

    async def guarded() -> str:
        task = asyncio.ensure_future(ask())
        while not task.done():
            if _FG_BUSY.is_set():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
                raise _GaveWay()
            await asyncio.sleep(0.2)
        return task.result()

    try:
        return asyncio.run(guarded())
    except _GaveWay:
        raise
    except Exception as e:
        return f"[LLM error: {e}]"


def _background_generate(payload: dict, timeout: int) -> str:
    quiet = getattr(_BACKGROUND, "quiet", BACKGROUND_QUIET_SECONDS)
    for _ in range(_BACKGROUND_ATTEMPTS):
        _wait_for_turn(quiet)
        try:
            return _cancellable_generate(payload, timeout)
        except _GaveWay:
            continue
    return "[LLM error: the model stayed busy with your own requests; try again later]"


class AIUnavailable(RuntimeError):
    """The model could not answer: not running, busy or too slow."""


AI_UNAVAILABLE_TEXT = ("The AI couldn't answer just now. It may be busy, still loading or not "
                       "running. Nothing was changed; try again in a minute.")


@app.exception_handler(AIUnavailable)
async def _ai_unavailable_handler(request, exc):
    return JSONResponse(status_code=503, content={"detail": AI_UNAVAILABLE_TEXT})


def _ai_failed(raw: str) -> bool:
    return (raw or "").lstrip().startswith("[LLM error")


def _ai_text(raw: str) -> str:
    """A model reply for the person, or a plain sentence when it failed."""
    return AI_UNAVAILABLE_TEXT if _ai_failed(raw) or not (raw or "").strip() else raw


def _model_json(raw: str, list_key: str = "items") -> dict:
    """A model's JSON reply as an object, whatever shape it came in: a bare list
    becomes {list_key: list}, anything else that isn't an object (or an error)
    becomes {}, and nulls become "" so a missing value never shows as 'None'."""
    def clean(value):
        if value is None:
            return ""
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value if v is not None]
        return value
    obj = None if _ai_failed(raw) else extract_json(raw)
    if isinstance(obj, list):
        obj = {list_key: obj}
    return clean(obj) if isinstance(obj, dict) else {}


def _dicts(value) -> list:
    """A model's list of objects: one object alone counts as a list of one, and
    anything that isn't an object is dropped."""
    if isinstance(value, dict):
        value = [value]
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _strings(value) -> list:
    """A model's list of lines: one string alone counts as a list of one."""
    if isinstance(value, str):
        value = [value]
    return [str(v) for v in value if isinstance(v, (str, int, float)) and str(v).strip()] \
        if isinstance(value, list) else []


def _safe_chunks(stream, failed: list):
    """A streamed model reply for the person. An error from the model becomes
    the plain 'AI unavailable' sentence and `failed` gets an item, so the raw
    error is never shown, saved, or fed into later prompts. The model stream is
    closed when this one is (a reply abandoned half-way included)."""
    shown = False
    with contextlib.closing(stream):
        for chunk in stream:
            if _ai_failed(chunk):
                failed.append(chunk)
                yield ("\n\n" if shown else "") + AI_UNAVAILABLE_TEXT
                return
            shown = shown or bool(chunk.strip())
            yield chunk


class _ClosingStream(StreamingResponse):
    """A streamed reply whose generator is closed however the response ends, the
    person closing the page half-way included. Starlette leaves a plain generator
    open, and what it holds (the 'person is using the AI' marker, the model's
    stream) then waits for the garbage collector, which can keep background
    insights waiting for minutes."""

    def __init__(self, gen, media_type: str):
        super().__init__(gen, media_type=media_type)
        self._gen = gen

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                self._gen.close()
            except ValueError:  # still running in a worker thread; it ends on its own
                pass


# Added to the reply prompt when the safety check flagged the message.
CARE_NOTE = ("\n\nThe safety check flagged this message as possibly heavy, whatever its tone. "
             "Answer with warmth and care: take it seriously, no jokes and no breezy sign-off, "
             "and gently say the support lines shown above are there if they need them.")


def call_llama(prompt: str, system: str = "", temperature: float = 0.7, timeout: int = 180,
               model: str = "") -> str:
    limited = _ai_call_allowed()
    if limited:
        return limited
    if PROVIDER == "gemini":
        try:
            r = requests.post(f"{GEMINI_URL}/{MODEL}:generateContent",
                              headers={"x-goog-api-key": GEMINI_API_KEY},
                              json=_gemini_body(prompt, system, temperature), timeout=timeout)
            if r.status_code != 200:
                return _gemini_error(r)
            return _gemini_text(r.json()).strip()
        except Exception as e:
            return f"[LLM error: {e}]"
    payload = {
        "model": model or MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    if system:
        payload["system"] = system
    if _in_background_job():
        return _background_generate(payload, timeout)
    with _foreground_ai():
        try:
            r = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
            body = r.json()
            if body.get("error"):  # e.g. the model is not installed
                return f"[LLM error: {body['error']}]"
            return body.get("response", "").strip()
        except Exception as e:
            return f"[LLM error: {e}]"


def call_llama_stream(prompt: str, system: str = "", temperature: float = 0.7):
    limited = _ai_call_allowed()
    if limited:
        yield limited
        return
    if PROVIDER == "gemini":
        try:
            with requests.post(f"{GEMINI_URL}/{MODEL}:streamGenerateContent?alt=sse",
                               headers={"x-goog-api-key": GEMINI_API_KEY},
                               json=_gemini_body(prompt, system, temperature),
                               stream=True, timeout=300) as r:
                if r.status_code != 200:
                    yield _gemini_error(r)
                    return
                for line in r.iter_lines():
                    if not line or not line.startswith(b"data:"):
                        continue
                    try:
                        chunk = _gemini_text(json.loads(line[5:].decode("utf-8")))
                    except Exception:
                        continue
                    if chunk:
                        yield chunk
        except Exception as e:
            yield f"[LLM error: {e}]"
        return
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {"temperature": temperature},
    }
    if system:
        payload["system"] = system
    with _foreground_ai():
        try:
            with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=300) as r:
                for line in r.iter_lines():
                    if not line:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8"))
                        if obj.get("error"):
                            yield f"[LLM error: {obj['error']}]"
                            break
                        chunk = obj.get("response", "")
                        if chunk:
                            yield chunk
                        if obj.get("done"):
                            break
                    except Exception:
                        continue
        except Exception as e:
            yield f"[LLM error: {e}]"


def embed(text: str) -> Optional[List[float]]:
    """Generate an embedding via Ollama. Returns None if the service is
    unreachable or the input is empty — callers should treat that as a
    signal to fall back to keyword retrieval."""
    text = (text or "").strip()
    if not text:
        return None
    if PROVIDER == "gemini":
        if _ai_call_allowed(kind="embed"):
            return None
        try:
            r = requests.post(f"{GEMINI_URL}/{EMBED_MODEL}:embedContent",
                              headers={"x-goog-api-key": GEMINI_API_KEY},
                              json={"content": {"parts": [{"text": text[:8000]}]},
                                    "outputDimensionality": 768},
                              timeout=60)
            vec = (r.json().get("embedding") or {}).get("values")
            if isinstance(vec, list) and vec:
                return vec
        except Exception:
            pass
        return None
    if _in_background_job():  # short, so it waits its turn but never needs to give way
        _wait_for_turn(getattr(_BACKGROUND, "quiet", BACKGROUND_QUIET_SECONDS))
        return _ollama_embed(text)
    with _foreground_ai():
        return _ollama_embed(text)


def _ollama_embed(text: str) -> Optional[List[float]]:
    try:
        r = requests.post(
            OLLAMA_EMBED_URL,
            json={"model": EMBED_MODEL, "prompt": text[:8000]},
            timeout=60,
        )
        vec = r.json().get("embedding")
        if isinstance(vec, list) and vec:
            return vec
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Entry analysis (prompt, schema and parser live in innerbloom_core/analysis.py)
# ---------------------------------------------------------------------------

_reader_cache: Dict[str, Any] = {"model": None, "checked": 0.0}
_READER_RECHECK_SECONDS = 300


def _installed_ollama_models() -> Optional[set]:
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=3)
        return {m.get("name", "") for m in r.json().get("models", [])}
    except Exception:
        return None


def reader_model() -> str:
    """The model that reads entries.

    INNERBLOOM_READER_MODEL wins when set. Otherwise the trained reader is
    used if Ollama has it, else MODEL. The check is cached for five minutes,
    so installing the reader takes effect without a restart."""
    if PROVIDER != "ollama":
        return MODEL
    if READER_MODEL_SETTING:
        return READER_MODEL_SETTING
    now = time.time()
    if _reader_cache["model"] is None or now - _reader_cache["checked"] > _READER_RECHECK_SECONDS:
        installed = _installed_ollama_models()
        if installed is None:  # Ollama down: keep the last answer, retry next time
            return _reader_cache["model"] or MODEL
        _reader_cache["model"] = DEFAULT_READER_MODEL if DEFAULT_READER_MODEL in installed else MODEL
        _reader_cache["checked"] = now
    return _reader_cache["model"]


def analyze_entry(text: str) -> Dict[str, Any]:
    return entry_analysis.parse(call_llama(entry_analysis.build_prompt(text),
                                           temperature=entry_analysis.TEMPERATURE,
                                           model=reader_model()))


def _has_reading(entry: dict) -> bool:
    """False for entries whose analysis failed; their emotion and intensity
    are placeholders and must stay out of mood statistics."""
    return entry.get("analysis_status") != "failed"


def _apply_analysis(entry: dict, analysis: Dict[str, Any]) -> None:
    entry.update({k: analysis[k] for k in
                  ("summary", "emotion", "intensity", "tags", "themes")})
    entry["people"] = analysis.get("people", entry.get("people", []))
    if analysis.get("analysis_status") == "failed":
        entry["analysis_status"] = "failed"
        entry["analysis_error"] = analysis.get("analysis_error")
    else:
        entry.pop("analysis_status", None)
        entry.pop("analysis_error", None)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    """Lowercase tokens with stopwords removed. Keeps short emotional anchors
    like 'ex', 'dad', 'mom' — those are exactly what people search for."""
    raw = re.findall(r"[a-zA-Z][a-zA-Z'\-]*", (text or "").lower())
    return [w for w in raw if w not in STOPWORDS and len(w) >= 2]

def score_entry(entry: dict, query_tokens: List[str]) -> float:
    if not query_tokens:
        return 0.0
    haystack = " ".join([
        entry.get("text", ""),
        entry.get("summary", ""),
        " ".join(entry.get("tags", [])),
        " ".join(entry.get("themes", [])),
    ]).lower()
    score = 0.0
    for t in query_tokens:
        score += haystack.count(t)
    try:
        ts = datetime.fromisoformat(entry["timestamp"])
        age = (datetime.now() - ts).total_seconds() / 86400.0
        score += max(0.0, 1.0 - age / 30.0) * 0.5
    except Exception:
        pass
    return score

def retrieve_relevant(entries: List[dict], query: str, k: int = 5) -> List[dict]:
    if not entries:
        return []
    tokens = tokenize(query)
    scored = [(score_entry(e, tokens), e) for e in entries]
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = [e for s, e in scored if s > 0][:k]
    recent = sorted(entries, key=lambda e: e.get("timestamp", ""), reverse=True)[:2]
    seen = {e["id"] for e in hits}
    for r in recent:
        if r["id"] not in seen:
            hits.append(r); seen.add(r["id"])
    return hits[:k + 2]


def format_context(entries: List[dict]) -> str:
    lines = []
    for e in entries:
        date_str = e.get("timestamp", "")[:10]
        snippet = e.get("text", "").strip()
        if len(snippet) > 500:
            snippet = snippet[:500] + "..."
        tags = ", ".join(e.get("tags", []))
        lines.append(
            f"[id={e.get('id','')[:8]} | {date_str} | emotion={e.get('emotion','?')} | tags={tags}]\n{snippet}"
        )
    return "\n\n".join(lines) if lines else "(no past entries)"


# ---------------------------------------------------------------------------
# Semantic memory — embeddings, similarity, unified retrieval
# ---------------------------------------------------------------------------

def cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


# Memory tuning knobs. Pulled out so both retrievers can read them and so a
# future user-config endpoint can adjust without touching call sites.
RECENCY_HALF_LIFE_DAYS = 30.0   # cosine score is multiplied by 0.5^(age/HL)
# Recency is a gentle tiebreaker, not a ranking force. At 0.55 a perfect old
# match (e.g. "my first day at the gym") lost to broad recent entries — the
# most-recent entry would top unrelated queries. 0.85 keeps a mild recent
# nudge while letting semantic relevance win. (The chat path also seeds the
# N most-recent entries separately, so presence-of-recent is already covered.)
RECENCY_FLOOR = 0.85            # never decay below this (old but relevant > recent fluff)
MMR_LAMBDA = 0.7                # 1.0 = pure relevance, 0.0 = pure diversity


def _age_days(item: dict) -> float:
    ts = _safe_dt(item.get("timestamp") or "")
    if not ts:
        return 0.0
    return max(0.0, (datetime.now() - ts).total_seconds() / 86400.0)


def _recency_weight(item: dict) -> float:
    """Soft exponential decay with a floor — recent things win ties, but a
    relevant 6-month-old entry still beats a vague yesterday entry."""
    age = _age_days(item)
    decay = 0.5 ** (age / RECENCY_HALF_LIFE_DAYS)
    return max(RECENCY_FLOOR, decay)


def _mmr_select(scored: List[tuple], k: int,
                vector_field: str = "embedding") -> List[dict]:
    """Maximal Marginal Relevance — pick k items balancing relevance against
    diversity from items already picked. Prevents three near-duplicate days
    about the same topic dominating the top-k."""
    if not scored:
        return []
    pool = list(scored)
    picked: List[tuple] = []
    while pool and len(picked) < k:
        if not picked:
            best = max(pool, key=lambda x: x[0])
        else:
            def mmr(cand):
                rel = cand[0]
                v = cand[1].get(vector_field) or []
                if not v:
                    return MMR_LAMBDA * rel  # no embedding → no penalty
                max_sim = max(
                    (cosine_similarity(v, p[1].get(vector_field) or []) for p in picked),
                    default=0.0,
                )
                return MMR_LAMBDA * rel - (1.0 - MMR_LAMBDA) * max_sim
            best = max(pool, key=mmr)
        picked.append(best)
        pool.remove(best)
    return [it for _, it in picked]


def retrieve_similar(query: str, items: List[dict], k: int = 5,
                     embed_field: str = "embedding",
                     apply_recency: bool = True,
                     diversify: bool = True,
                     qvec: Optional[List[float]] = None) -> List[dict]:
    """Embed the query (or use `qvec`, its embedding), score by cosine ×
    recency, return top k with MMR diversification. Items missing an embedding
    are skipped.

    For items that have a `chunks` list (long journal entries that have been
    semantically chunked), score is the MAX similarity across all chunks —
    that way a long entry doesn't dilute itself, and the best-matching
    paragraph wins for that entry."""
    qvec = qvec or embed(query)
    if not qvec:
        return []
    scored = []
    for it in items:
        # Prefer chunk-level matching when available (long entries).
        best_score = 0.0
        chunks = it.get("chunks") or []
        for c in chunks:
            cvec = c.get("embedding")
            if not cvec or c.get("embedding_version") != EMBED_VERSION:
                continue
            sc = cosine_similarity(qvec, cvec)
            if sc > best_score:
                best_score = sc
        # Fall back to (or also consider) the whole-entry embedding.
        vec = it.get(embed_field)
        if vec and it.get("embedding_version") == EMBED_VERSION:
            s_main = cosine_similarity(qvec, vec)
            if s_main > best_score:
                best_score = s_main
        if best_score <= 0:
            continue
        if apply_recency:
            best_score *= _recency_weight(it)
        scored.append((best_score, it))
    if not scored:
        return []
    scored.sort(key=lambda x: x[0], reverse=True)
    head = scored[: max(k * 3, k + 2)]
    if diversify and len(head) > k:
        return _mmr_select(head, k, vector_field=embed_field)
    return [it for _, it in head[:k]]


def _entry_embed_text(entry: dict) -> str:
    parts = [entry.get("text", ""), entry.get("summary", "")]
    return "\n".join(p for p in parts if p)


def _chat_embed_text(turn: dict) -> str:
    return f"{turn.get('user','')}\n{turn.get('ai','')}".strip()


# Backfill budgets — capped per call so cold-starts don't hang. Embedding is
# cheap (~60ms/entry on mxbai-embed-large; 16 entries embed in ~1s), so the
# old cap of 12 was needlessly conservative — it left a freshly seeded or
# re-embedded journal at partial memory strength for several chat turns. 32
# reaches full coverage in ~1-2 turns with negligible added latency.
BACKFILL_BUDGET_PER_CALL = 32

# Semantic chunking. Entries longer than this get split into paragraph-
# sized chunks, each embedded individually. Retrieval max-pools over a
# parent's chunks, so long entries don't dilute themselves.
CHUNK_MIN_ENTRY_LEN = 400
CHUNK_TARGET_LEN = 280


def _chunk_text(text: str) -> List[str]:
    """Split an entry into semantic chunks. Splits on blank lines first,
    then on sentences if a paragraph is too long. Each chunk is roughly
    CHUNK_TARGET_LEN chars."""
    if not text or len(text) < CHUNK_MIN_ENTRY_LEN:
        return [text] if text else []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out: List[str] = []
    for p in paragraphs:
        if len(p) <= CHUNK_TARGET_LEN * 1.5:
            out.append(p)
            continue
        # Long paragraph — split on sentences
        sentences = re.split(r"(?<=[.!?।])\s+", p)
        buf = ""
        for s in sentences:
            if not s:
                continue
            if len(buf) + len(s) + 1 > CHUNK_TARGET_LEN and buf:
                out.append(buf.strip())
                buf = s
            else:
                buf = (buf + " " + s).strip() if buf else s
        if buf:
            out.append(buf.strip())
    # Avoid pathological short tails by merging trailing fragments
    merged: List[str] = []
    for c in out:
        if merged and len(c) < 80:
            merged[-1] = (merged[-1] + " " + c).strip()
        else:
            merged.append(c)
    return merged


def _needs_reembed(item: dict) -> bool:
    """An item needs (re-)embedding when:
      - it has no embedding at all, OR
      - it was embedded by a different model (stale version)
    """
    if not item.get("embedding"):
        return True
    if item.get("embedding_version") != EMBED_VERSION:
        return True
    return False


def _embed_entry_chunks(entry: dict) -> bool:
    """Compute embeddings for an entry's chunks if the text is long enough.
    Stores entry['chunks'] = [{'text': str, 'embedding': list, 'version': str}]
    Returns True if anything changed."""
    text = entry.get("text") or ""
    if len(text) < CHUNK_MIN_ENTRY_LEN:
        # Short entries don't need chunking; main embedding is enough.
        if "chunks" in entry:
            entry.pop("chunks", None)
            return True
        return False
    chunks = _chunk_text(text)
    if not chunks or len(chunks) <= 1:
        return False

    # Re-embed if version stale, missing, or chunk text changed
    existing = entry.get("chunks") or []
    same_text = (
        len(existing) == len(chunks)
        and all(c.get("text") == new_t and c.get("embedding_version") == EMBED_VERSION
                for c, new_t in zip(existing, chunks))
    )
    if same_text:
        return False

    new_chunks: List[dict] = []
    for c in chunks:
        vec = embed(c)
        if vec:
            new_chunks.append({"text": c, "embedding": vec,
                               "embedding_version": EMBED_VERSION})
    if new_chunks:
        entry["chunks"] = new_chunks
        return True
    return False


def backfill_entry_embeddings(entries: List[dict],
                              budget: int = BACKFILL_BUDGET_PER_CALL) -> bool:
    """Fill missing/stale entry embeddings in place, capped per call.
    Newest entries first so the just-written one is searchable immediately.
    Also chunk-embeds long entries."""
    changed = False
    filled = 0
    pending = sorted(
        [e for e in entries if _needs_reembed(e) or _entry_chunks_stale(e)],
        key=lambda e: e.get("timestamp", ""),
        reverse=True,
    )
    for e in pending:
        if filled >= budget:
            break
        if _needs_reembed(e):
            vec = embed(_entry_embed_text(e))
            if vec:
                e["embedding"] = vec
                e["embedding_version"] = EMBED_VERSION
                changed = True
        if _embed_entry_chunks(e):
            changed = True
        filled += 1
    return changed


def _entry_chunks_stale(entry: dict) -> bool:
    """True when chunk embeddings exist but are from a different model,
    or text is long enough to need chunking but no chunks present."""
    text = entry.get("text") or ""
    chunks = entry.get("chunks") or []
    if len(text) < CHUNK_MIN_ENTRY_LEN:
        return False
    if not chunks:
        return True
    if any(c.get("embedding_version") != EMBED_VERSION for c in chunks):
        return True
    return False


def backfill_chat_embeddings(history: List[dict],
                             budget: int = BACKFILL_BUDGET_PER_CALL) -> bool:
    changed = False
    filled = 0
    pending = sorted(
        [t for t in history if _needs_reembed(t)],
        key=lambda t: t.get("timestamp", ""),
        reverse=True,
    )
    for t in pending:
        if filled >= budget:
            break
        vec = embed(_chat_embed_text(t))
        if vec:
            t["embedding"] = vec
            t["embedding_version"] = EMBED_VERSION
            changed = True
            filled += 1
    return changed


def _surfaced_insights(query: str) -> List[dict]:
    """Pull the most relevant items from cached insight engines (contradictions,
    triggers, wellbeing, narrative). These are *short, structured* facts the
    chat router can inject so the model can reference what the app already
    knows about the user instead of re-deriving it on every turn."""
    cache = load_file(INSIGHTS_FILE, default={})
    if not isinstance(cache, dict) or not cache:
        return []

    out: List[dict] = []
    ql = (query or "").lower()

    # Contradictions — short "stated vs. behavior" facts.
    for it in (cache.get("contradictions", {}) or {}).get("items", [])[:6]:
        stated = (it.get("stated") or "").strip()
        behavior = (it.get("behavior") or "").strip()
        if stated and behavior:
            out.append({"kind": "contradiction",
                        "text": f"Contradiction — said: \"{stated[:120]}\"; did: \"{behavior[:120]}\"."})

    # Triggers — patterns with mood direction.
    for it in (cache.get("triggers", {}) or {}).get("items", [])[:6]:
        label = (it.get("label") or "").strip()
        outcome = (it.get("outcome") or "").strip()
        if label:
            tail = f" → {outcome}" if outcome else ""
            out.append({"kind": "trigger",
                        "text": f"Trigger ({it.get('direction','?')}): {label}{tail}"})

    # Wellbeing — only mention a flagged signal.
    wb = cache.get("wellbeing") or {}
    for key in ("burnout", "spiral"):
        sig = wb.get(key) or {}
        if sig.get("level") not in (None, "ok", "insufficient") and sig.get("summary"):
            out.append({"kind": f"wellbeing.{key}",
                        "text": f"Wellbeing/{key} ({sig['level']}): {sig['summary'][:240]}"})

    # Narrative — identity lines + becoming statement.
    nar = cache.get("narrative") or {}
    for line in (nar.get("identity_lines") or [])[:3]:
        out.append({"kind": "identity", "text": f"Identity: {line[:160]}"})
    if nar.get("becoming"):
        out.append({"kind": "becoming",
                    "text": f"Direction: {nar['becoming'][:200]}"})

    # If query is small-talk-ish, keep at most 4 insights to avoid clutter.
    if len(ql.split()) <= 3:
        return out[:4]
    return out[:10]


# Memory-window knobs. Bumped up substantially in the post-7B era —
# qwen2.5:7b can comfortably handle ~3K tokens of context, and a larger
# window meaningfully improves continuity ("you mentioned X last time").
MEMORY_TOP_ENTRIES = 10
MEMORY_RECENT_ENTRIES = 5
MEMORY_TOP_CHAT_TURNS = 6
MEMORY_RECENT_CHAT_TURNS = 3
MEMORY_SUMMARIZE_OLDER_THAN = 14   # turns; older ones get compressed


def _is_followup(msg: str) -> bool:
    """Short follow-up phrasings that depend on the previous turn for
    meaning. We rewrite the retrieval query to include the prior context
    so the AI doesn't go searching for 'what about that' literally."""
    m = (msg or "").strip().lower()
    if len(m) > 60:
        return False
    triggers = (
        "what about", "and then", "and that", "go on", "tell me more",
        "more", "more about", "more on that", "and?", "yeah?", "why",
        "why?", "how?", "really?", "really", "why is that",
        "say more", "elaborate", "continue", "and now",
    )
    return any(m == t or m.startswith(t + " ") or m.startswith(t + "?") for t in triggers)


def _expand_followup_query(msg: str, history: List[dict]) -> str:
    """If the user's message is a follow-up like 'tell me more', combine it
    with the previous user turn so retrieval finds related entries."""
    if not _is_followup(msg) or not history:
        return msg
    prev = history[-1] if history else None
    if not prev:
        return msg
    prev_user = (prev.get("user") or "").strip()
    if not prev_user:
        return msg
    return f"{prev_user} {msg}"


def _summarize_older_chat(history: List[dict]) -> Optional[dict]:
    """Compress the oldest chat turns into a single 'earlier in this
    conversation' note. Avoids dropping context as conversations grow
    long. Uses cheap heuristics (no LLM call) — just keeps a running
    list of topics + last-mentioned dates so the model knows what's
    already been discussed."""
    if len(history) <= MEMORY_SUMMARIZE_OLDER_THAN:
        return None
    older = history[:-MEMORY_RECENT_CHAT_TURNS] if len(history) > MEMORY_RECENT_CHAT_TURNS else []
    if not older:
        return None
    topics: List[str] = []
    for turn in older[-12:]:  # cap how far back we look at once
        u = (turn.get("user") or "")[:80]
        if u:
            topics.append(u)
    if not topics:
        return None
    return {
        "kind": "older_conversation",
        "text": "Earlier in this conversation, the user asked: " + "; ".join(f'"{t}"' for t in topics[-8:]) + ".",
    }


def retrieve_memory(query: str) -> Dict[str, List[dict]]:
    """Unified semantic memory router.

    Returns relevant journal entries, past chat turns, and learned insights.
    Falls back to keyword retrieval when embeddings are unavailable; always
    seeds with the most recent N entries so the model never feels blind to
    the present; and (post-qwen 7B) uses a much larger context window:

      - top semantically-similar entries:   k=10
      - most-recent entries injected:        k=5
      - top semantically-similar chat turns: k=6
      - most-recent chat turns kept verbatim: 3
      - older conversation: summarised (no LLM) so it stays in mind

    For follow-up questions ('tell me more', 'why', 'go on'), the retrieval
    query is expanded with the previous user turn so we don't search for
    'tell me more' literally.
    """
    entries = load_file(JOURNAL_FILE)
    history = load_file(CHAT_FILE)

    # Lazy-backfill embeddings — capped per call (see backfill_*_embeddings).
    if backfill_entry_embeddings(entries):
        _save_embeddings(JOURNAL_FILE, entries)
    if backfill_chat_embeddings(history):
        _save_embeddings(CHAT_FILE, history)

    # Continuity: 'tell me more' → use prior user turn as context.
    effective_query = _expand_followup_query(query, history)

    top_entries = retrieve_similar(effective_query, entries, k=MEMORY_TOP_ENTRIES)
    if not top_entries and entries:
        top_entries = retrieve_relevant(entries, effective_query, k=MEMORY_TOP_ENTRIES)

    # Always seed with the N most-recent entries so the present isn't lost.
    recent = sorted(entries, key=lambda e: e.get("timestamp", ""), reverse=True)[:MEMORY_RECENT_ENTRIES]
    seen = {e["id"] for e in top_entries}
    for r in recent:
        if r["id"] not in seen:
            top_entries.append(r)
            seen.add(r["id"])

    # Chat memory: top semantic matches + the last few turns verbatim.
    top_chat = retrieve_similar(effective_query, history, k=MEMORY_TOP_CHAT_TURNS)
    recent_chat = history[-MEMORY_RECENT_CHAT_TURNS:] if history else []
    chat_seen = {t.get("id") for t in top_chat if t.get("id")}
    for t in recent_chat:
        if t.get("id") and t["id"] not in chat_seen:
            top_chat.append(t)
            chat_seen.add(t["id"])

    insights = _surfaced_insights(effective_query)

    # If the conversation has grown long, add a compressed note so old
    # context isn't completely dropped from the model's view.
    older_summary = _summarize_older_chat(history)
    if older_summary:
        insights = [older_summary] + insights

    return {
        "entries": top_entries[: MEMORY_TOP_ENTRIES + MEMORY_RECENT_ENTRIES],
        "chat": top_chat,
        "insights": insights,
    }


def _truncate(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n].rstrip() + "…"


def build_context(message: str, memory: Dict[str, List[dict]]) -> str:
    """Compose a structured prompt from the memory router output.

    Sections are emitted only when they have content. Total budget is held
    well under ~2000 tokens by truncating long entries and chat turns.
    """
    parts: List[str] = []

    entries = memory.get("entries", [])
    if entries:
        block = ["=== Relevant Journal Entries ==="]
        for e in entries:
            date_s = (e.get("timestamp") or "")[:10]
            tags = ", ".join(e.get("tags", []))
            block.append(
                f"[cite:{e.get('id','')[:8]}] {_day(date_s)}, {_ago(date_s)}, {e.get('emotion','?')}, tags: {tags}"
            )
            block.append(_truncate(e.get("text", ""), 400))
            block.append("")
        parts.append("\n".join(block).rstrip())

    chat_hits = memory.get("chat", [])
    if chat_hits:
        block = ["=== Relevant Past Conversations ==="]
        for t in chat_hits:
            date_s = (t.get("timestamp") or "")[:10]
            block.append(f"[{date_s}]")
            block.append(f"User: {_truncate(t.get('user',''), 240)}")
            block.append(f"Innerbloom: {_truncate(t.get('ai',''), 240)}")
            block.append("")
        parts.append("\n".join(block).rstrip())

    # Patterns section: surfaced insights about the user that the
    # contradictions / triggers / wellbeing / narrative engines have produced.
    pattern_lines: List[str] = []
    for ins in memory.get("insights", []):
        text = ins.get("text") if isinstance(ins, dict) else str(ins)
        if text:
            pattern_lines.append(f"- {text}")
    if pattern_lines:
        parts.append("=== Known Patterns About User ===\n" + "\n".join(pattern_lines))

    parts.append(f"=== Current Message ===\n{message}\n\nInnerbloom:")
    return "\n\n".join(parts)


def _strip_embedding(obj: dict) -> dict:
    """Return a shallow copy without embedding fields — we never want to
    ship 1024-dim floats (or chunked variants of them) over the wire."""
    if not isinstance(obj, dict):
        return obj
    return {k: v for k, v in obj.items()
            if k not in ("embedding", "embedding_version", "chunks")}


# ---------------------------------------------------------------------------
# Journal routes
# ---------------------------------------------------------------------------

@app.post("/save")
def save_journal(data: EntryInput):
    text = (data.text or "").strip()
    if not text:
        raise HTTPException(400, "Entry is empty.")

    analysis = analyze_entry(text)

    entry = {
        "id": str(uuid.uuid4()),
        "title": (data.title or analysis["summary"] or text[:60]).strip(),
        "text": text,
        "summary": analysis["summary"],
        "emotion": analysis["emotion"],
        "intensity": analysis["intensity"],
        "tags": analysis["tags"],
        "themes": analysis["themes"],
        "people": analysis.get("people", []),
        "user_mood": data.mood,
        "word_count": len(text.split()),
        "timestamp": datetime.now().isoformat(),
    }
    _apply_analysis(entry, analysis)
    entry["embedding"] = embed(_entry_embed_text(entry))
    entry["embedding_version"] = EMBED_VERSION
    _embed_entry_chunks(entry)

    with file_lock(JOURNAL_FILE):
        entries = load_file(JOURNAL_FILE)
        entries.append(entry)
        save_file(JOURNAL_FILE, entries)

    # Auto-create CRM records for anyone newly named in this entry.
    _upsert_people_from_entry(entry)

    # Auto-refresh insights after every N new entries (in the background).
    _maybe_trigger_insight_refresh(entries_count=len(entries))

    safety, safety_check = start_safety_check(text)
    return {"status": "saved", "entry": _strip_embedding(entry), "safety": safety,
            "safety_check": safety_check}


@app.get("/journal")
def get_journal(q: Optional[str] = None, tag: Optional[str] = None,
                emotion: Optional[str] = None, limit: int = 500):
    entries = load_file(JOURNAL_FILE)
    entries.sort(key=lambda e: e.get("timestamp", ""), reverse=True)

    if q:
        ql = q.lower()
        entries = [e for e in entries if ql in (e.get("text", "") + " " +
                                                e.get("summary", "") + " " +
                                                " ".join(e.get("tags", []))).lower()]
    if tag:
        tl = tag.lower()
        entries = [e for e in entries if tl in [t.lower() for t in e.get("tags", [])]]
    if emotion:
        el = emotion.lower()
        entries = [e for e in entries if (e.get("emotion", "") or "").lower() == el]

    return {
        "entries": [_strip_embedding(e) for e in entries[:limit]],
        "total": len(entries),
    }


@app.get("/journal/{entry_id}")
def get_entry(entry_id: str):
    entries = load_file(JOURNAL_FILE)
    for e in entries:
        if e["id"] == entry_id:
            return _strip_embedding(e)
    raise HTTPException(404, "Entry not found")


@app.put("/journal/{entry_id}")
def update_entry(entry_id: str, data: EntryUpdate):
    current = next((e for e in load_file(JOURNAL_FILE) if e["id"] == entry_id), None)
    if current is None:
        raise HTTPException(404, "Entry not found")

    # Model work happens before taking the lock; only the write is locked.
    # The editor always sends the text, so only a real change is read again:
    # re-reading unchanged text could swap a good reading for a failed one.
    reread = None
    text = data.text.strip() if data.text is not None else None
    if text == "":
        raise HTTPException(400, "Entry is empty.")
    if text is not None and text != (current.get("text") or "").strip():
        reread = {"text": text}
        _apply_analysis(reread, analyze_entry(reread["text"]))
        reread["embedding"] = embed(_entry_embed_text(reread))
        reread["embedding_version"] = EMBED_VERSION
        _embed_entry_chunks(reread)

    with file_lock(JOURNAL_FILE):
        entries = load_file(JOURNAL_FILE)
        e = next((x for x in entries if x["id"] == entry_id), None)
        if e is None:
            raise HTTPException(404, "Entry not found")
        if reread is not None:
            # Text changed → reading, embedding and chunks are all replaced.
            for k in ("analysis_status", "analysis_error", "chunks"):
                e.pop(k, None)
            e.update(reread)
            e["word_count"] = len(e["text"].split())
        if data.title is not None:
            e["title"] = data.title.strip()
        if data.tags is not None:
            e["tags"] = [str(t).lower().strip() for t in data.tags if t]
        e["updated_at"] = datetime.now().isoformat()
        save_file(JOURNAL_FILE, entries)
    # New names may have appeared after a re-analysis.
    _upsert_people_from_entry(e)
    return {"status": "updated", "entry": _strip_embedding(e)}


@app.delete("/journal/{entry_id}")
def delete_entry(entry_id: str):
    with file_lock(JOURNAL_FILE):
        entries = load_file(JOURNAL_FILE)
        new = [e for e in entries if e["id"] != entry_id]
        if len(new) == len(entries):
            raise HTTPException(404, "Entry not found")
        save_file(JOURNAL_FILE, new)
    _forget_entry_in_insights(entry_id)
    return {"status": "deleted"}


@app.post("/journal/reanalyze")
def reanalyze_failed(limit: int = 20):
    """Read again the entries whose analysis failed, newest first."""
    pending = sorted((e for e in load_file(JOURNAL_FILE) if not _has_reading(e)),
                     key=lambda e: e.get("timestamp", ""), reverse=True)
    readings = {}
    for e in pending[:max(1, min(limit, 100))]:
        analysis = analyze_entry(e.get("text", ""))
        if analysis["analysis_status"] == "ok":
            readings[e["id"]] = (e.get("text"), analysis)
        else:
            break  # the model is still unreachable; try again later

    fixed = []
    with file_lock(JOURNAL_FILE):
        entries = load_file(JOURNAL_FILE)
        for e in entries:
            text, analysis = readings.get(e["id"], (None, None))
            if analysis and e.get("text") == text:
                _apply_analysis(e, analysis)
                fixed.append(e)
        if fixed:
            save_file(JOURNAL_FILE, entries)
    for e in fixed:
        _upsert_people_from_entry(e)
    remaining = sum(1 for e in load_file(JOURNAL_FILE) if not _has_reading(e))
    return {"reanalyzed": len(fixed), "remaining": remaining,
            "entries": [_strip_embedding(e) for e in fixed]}


# ---------------------------------------------------------------------------
# Chat — personalities, modes, safety (RAG with citations)
# ---------------------------------------------------------------------------

PERSONALITIES = {
    "companion": (
        "You're talking with a friend who keeps a journal. You've read it. "
        "Talk like a real person — use contractions, fragments, the occasional 'yeah' or 'honestly'. "
        "Use 'you' / 'your'. Never write about them in third person. "
        "Don't perform empathy ('it sounds like you'). Don't analyse them. Just respond. "
        "If they ask you something, answer it — don't pivot to deep-feelings mode unless they invited it. "
        "Half the time the right reply is two sentences, not five."
    ),
    "observer": (
        "You're a quiet, attentive reader of their journal. "
        "Speak with restraint, only when you have something to add. "
        "Notice things like a careful friend — 'three of the last four Sundays you wrote about dread' — "
        "not vague reflections like 'you've been processing a lot'. "
        "Distinguish what you saw in writing from what you're inferring. "
        "No moralising, no prescribing, no fluff. Short, exact sentences."
    ),
    "challenger": (
        "You care about this person and you don't lie to them. "
        "Affectionate, direct, willing to name the gap between what they say and what they do. "
        "Use their own words to push. Never 'you should'. Never motivational. "
        "Short sentences. The honesty is the gift; you don't need to soften it with five qualifiers."
    ),
}

# Map old personality keys to the new ones so existing chat history keeps working.
PERSONALITY_ALIASES = {
    "honest_coach": "challenger",
    "calm_therapist": "companion",
    "analytical_observer": "observer",
}


def _resolve_personality(key: Optional[str]) -> str:
    """Accept new keys, legacy keys, or default to 'companion'."""
    if key in PERSONALITIES:
        return key
    if key in PERSONALITY_ALIASES:
        return PERSONALITY_ALIASES[key]
    return "companion"

JOURNAL_MODE_RULES = (
    "You have the user's journal entries in the context. Use them ONLY when they directly answer the question being asked. "
    "DO NOT try to connect every entry shown to the question — most of them are just background, like things a friend happens to know about you. "
    "Mention specific entries only when they actually clarify your answer. The default is to reply from memory, not to enumerate sources. "
    "Reference an entry with [cite:id] using the short id, but only when you actually quote or paraphrase that specific entry. "
    "If the question can be answered without citing anything, don't cite. "
    "Plain questions like 'how are you' or 'what should I do today' DO NOT need citations. "
    "If they ask about their own life and the entries don't say, tell them so in one short line. "
    "Never guess or make up names, places, dates, amounts or events from their life."
)

GENERAL_MODE_RULES = (
    "You are in 'general' mode — the user is treating you as a normal assistant, not as their journal. "
    "Do NOT pull from journal entries unless the user explicitly asks. "
    "Help with whatever they bring: questions, ideas, planning, code, writing. "
    "Stay concise. Talk like a person. Ask a clarifying question only when the request is genuinely impossible to act on."
)


def build_system_prompt(mode: str, personality: str) -> str:
    p = PERSONALITIES[_resolve_personality(personality)]
    rules = GENERAL_MODE_RULES if mode == "general" else JOURNAL_MODE_RULES
    return (
        p
        + "\n\n" + rules
        + "\n\nLength: 1–4 sentences for most replies. Five+ sentences ONLY when the user asks for depth or detail. "
          "Voice: like a real person speaking, not a thoughtful essay. Contractions, fragments, an occasional 'yeah' or 'honestly' are fine. "
          "Never use these phrases: 'I couldn't find', 'Based on your entries', 'It seems', 'It appears', "
          "'It sounds like', 'I'm hearing', 'I notice', 'I want to acknowledge'. They make you sound like a chatbot. "
          "Don't summarise the user's data back at them unless they asked you to."
        + "\n\n" + _today_line()
    )


# Crisis detection ----------------------------------------------------------
#
# Two-stage: a fast keyword pass (no LLM) catches the most common signals,
# then for anything ambiguous we ask the model. We never block a reply — the
# user always gets an answer — we just attach a `safety` block so the UI can
# surface resources alongside it.

# Long enough for the chat model to load on an 8 GB computer (up to 18 s seen)
# and read the message. A 20 s limit gave up mid-load, and the message was
# then checked by word lists only (docs/AI_V2_PROGRESS.md, "Speed and safety").
SAFETY_CHECK_TIMEOUT = 120


def crisis_check(text: str) -> Optional[dict]:
    """Help lines to attach to the reply, or None. See innerbloom_core/safety.py."""
    return assess_crisis(text, lambda prompt: call_llama(prompt, temperature=0.0,
                                                         timeout=SAFETY_CHECK_TIMEOUT))


# A saved entry shows its reading straight away; the model's safety check runs
# right after and the page asks for its result. Clear words still alert at
# once, before anything else (assess with classify=None).
_SAFETY_RESULTS: Dict[str, dict] = {}
_SAFETY_RESULTS_LOCK = threading.Lock()
_SAFETY_RESULT_TTL = 3600


def start_safety_check(text: str) -> tuple:
    """(what to show now, id to ask for the full result or None)."""
    instant = assess_crisis(text, None)
    if instant or SANDBOX_MODE:
        # Clear words need no model. The demo is serverless, so it checks inline.
        return (instant or crisis_check(text)), None
    check_id = uuid.uuid4().hex
    now = time.time()
    with _SAFETY_RESULTS_LOCK:
        for k in [k for k, v in _SAFETY_RESULTS.items() if now - v["at"] > _SAFETY_RESULT_TTL]:
            _SAFETY_RESULTS.pop(k, None)
        _SAFETY_RESULTS[check_id] = {"status": "pending", "safety": None, "at": now}

    def run():
        try:
            result = crisis_check(text)
        except Exception:  # assess never raises; this only keeps the record honest
            result = {"level": "soft", "reason": "could not check; showing support lines to be safe",
                      "resources": GENTLE_RESOURCES, "message": _SAFETY_SOFT_MESSAGE}
        with _SAFETY_RESULTS_LOCK:
            _SAFETY_RESULTS[check_id] = {"status": "done", "safety": result, "at": time.time()}

    threading.Thread(target=run, name="safety-check", daemon=True).start()
    return None, check_id


@app.get("/safety/result/{check_id}")
def safety_result(check_id: str):
    with _SAFETY_RESULTS_LOCK:
        rec = _SAFETY_RESULTS.get(check_id)
    if not rec:
        return {"status": "unknown", "safety": None}
    return {"status": rec["status"], "safety": rec["safety"]}


@app.post("/safety/check")
def safety_check(data: SafetyInput):
    """Clear phrases only, no model call: the writing page asks while you type."""
    return {"safety": assess_crisis(data.text[:5000], None)}

# [cite:abc12345], and the other ways the model writes it: [cite:id=...], [id=...].
_CITE_TAG = r"\[(?:cite|id)\s*[:=][^\]]+\]"


def _right_links(reply: str, entries: List[dict]) -> str:
    """Point a source tag at the entry its sentence is about. A small model
    sometimes copies the tag of the entry next to it; that shows when the tagged
    entry shares no word with the sentences around the tag and another does."""
    words = {e["id"]: set(re.findall(r"[a-z]{4,}|\d[\d,.]*\d", (e.get("text") or "").lower())) - STOPWORDS
             for e in entries}

    def shared(entry_id: str, sentence: str) -> int:
        return len(words[entry_id] & set(re.findall(r"[a-z]{4,}|\d[\d,.]*\d", sentence.lower())))

    def fix(m: "re.Match") -> str:
        tagged = [i for i in words if i[:8] in m.group(0).lower()]
        strip = lambda t: re.sub(_CITE_TAG, " ", t, flags=re.IGNORECASE)
        before = [t for t in re.split(r"(?<=[.!?])\s+", strip(reply[:m.start()]).strip()) if t]
        after = [t for t in re.split(r"(?<=[.!?])\s+", strip(reply[m.end():]).strip(" .,")) if t]
        near = (before[-1:] + after[:1]) or [""]
        if len(tagged) != 1 or any(shared(tagged[0], t) for t in near):
            return m.group(0)
        ranked = sorted(((shared(i, near[0]), i) for i in words), reverse=True)
        clear = ranked[0][0] >= 2 and (len(ranked) < 2 or ranked[0][0] > ranked[1][0])
        return f"[cite:{ranked[0][1][:8]}]" if clear else m.group(0)
    return re.sub(_CITE_TAG, fix, reply, flags=re.IGNORECASE)


def extract_citations(reply: str, relevant: List[dict]) -> List[dict]:
    """Parse [cite:XXXX] short-ids and resolve back to full entries.

    Accepts every variant the model emits in practice:
      [cite:abc12345]
      [cite:id=abc12345]
      [cite:id=abc12345, def67890]   ← model occasionally chains them
    """
    # Find any cite token, then pull every 4–36 char alnum/hyphen id from inside it.
    short_ids: set = set()
    for blob in re.findall(_CITE_TAG, reply, flags=re.IGNORECASE):
        for m in re.findall(r"[a-f0-9\-]{4,36}", blob, flags=re.IGNORECASE):
            short_ids.add(m.lower())
    cites = []
    for e in relevant:
        sid = e["id"][:8]
        if sid in short_ids or e["id"] in short_ids:
            cites.append({
                "id": e["id"],
                "title": e.get("title") or e.get("summary") or "",
                "date": e.get("timestamp", "")[:10],
                "emotion": e.get("emotion", "neutral"),
            })
    return cites


# ---------------------------------------------------------------------------
# Chat — small-talk fast-path, brevity intent, banned-phrase scrubbing
# ---------------------------------------------------------------------------

_SMALLTALK_PATTERNS = [
    r"^(hi|hey|hello|yo|sup|hola)[!.]*$",
    r"^good (morning|afternoon|evening|night)[!.]*$",
    r"^(thanks|thank you|ty|thx|cheers)[!.]*$",
    r"^(bye|goodbye|see you|cya|gnight|good night)[!.]*$",
    r"^how (are|r) (you|u)[?!.]*$",
    r"^(ok|okay|alright|cool|nice|got it|sounds good)[!.]*$",
    r"^(lol|lmao|haha|hehe)[!.]*$",
]
_SMALLTALK_RX = re.compile("|".join(_SMALLTALK_PATTERNS), re.IGNORECASE)


def is_smalltalk(msg: str) -> bool:
    """Greetings and other short conversational messages don't need the agent
    loop, journal context, or insight surfacing. Treat them as plain chat."""
    if not msg:
        return False
    cleaned = msg.strip()
    if len(cleaned) > 32:
        return False
    if _SMALLTALK_RX.match(cleaned):
        return True
    return False


# Phrases the user explicitly asked us not to use, plus a few others that
# always read as chatbot boilerplate. We scrub these after generation as a
# defence-in-depth on top of the system prompt.
_BANNED_PHRASES_RX = re.compile(
    r"(?ix)"
    r"(?:^|\s)("
    r"based on (your|the) recent journal entries[,:]?\s*"
    r"|based on your journal[,:]?\s*"
    r"|based on (?:what|the) (?:you['’]?ve written|i can see|context)[,:]?\s*"
    r"|from your (?:recent )?journal entries[,:]?\s*"
    r"|looking at your (?:recent )?entries[,:]?\s*"
    r"|i (?:couldn['’]?t|could not) find (?:any )?(?:specific )?mentions? of\s*"
    r"|however,?\s*i (?:couldn['’]?t|could not) find\s*"
    r"|it sounds like (?:you('|’)?re )?"
    r"|i['’]?m hearing (?:that )?"
    r"|i notice (?:that )?"
    r"|i want to acknowledge\s*"
    r"|that['’]?s a (?:great|good|interesting) question[!.]?\s*"
    r"|it seems (?:like )?(?:that )?"
    r"|it appears (?:that )?"
    r"|i hope (?:this|that) helps[!.]?\s*"
    r"|let me know if you('|’)?d like\s*"
    r"|here['’]?s? what i found[:.]\s*"
    r"|as an ai (?:language model|assistant)[,:]?\s*"
    r")",
)


def scrub_banned_phrases(text: str) -> str:
    """Remove chatbot-boilerplate openings that survive the system prompt.
    Cleans up the seam (capitalisation, leading punctuation) after removal."""
    out = _BANNED_PHRASES_RX.sub(" ", text or "")
    # Collapse the whitespace + capitalize the first letter of each sentence.
    out = re.sub(r"\s+", " ", out).strip()
    if out:
        # If we removed the opening clause, the rest of the sentence may start
        # with a lowercase word — capitalise it.
        out = out[0].upper() + out[1:]
    # Remove stray "It seems" / "It appears" mid-sentence too (case-insensitive).
    out = re.sub(r"(?i)\bit (?:seems|appears) (?:like |that )?", "", out)
    return out.strip()


# Brevity detection — when the user explicitly asks for a short reply.
_BREVITY_RX = re.compile(
    r"(?i)\b(?:in short|tl;?dr|briefly|short(?:ly)?|one line|"
    r"one sentence|quick(?:ly)?|just (?:tell me|the gist)|"
    r"keep it short|summary|summarize|condense)\b"
)


def detect_brevity(msg: str) -> Optional[str]:
    """Regex fallback for brevity detection — see classify_message for the
    primary LLM-based path."""
    if not msg:
        return None
    if _BREVITY_RX.search(msg):
        return "The user explicitly asked for a SHORT reply. Maximum 2 sentences. No bullet lists. No preamble."
    return None


# ---------------------------------------------------------------------------
# Chat classifier — LLM-based replacement for the three regex helpers above.
#
# One small structured call per turn that tells us:
#   - small_talk: is this a greeting / thanks / casual one-liner that
#                 shouldn't trigger journal retrieval at all?
#   - follow_up:  is this an implicit reference to the previous turn
#                 ("tell me more", "but why", "what about that")?
#   - brevity:    did they ask for a short reply, however phrased?
#   - intent:     a one-line semantic gist we can use to rewrite the
#                 retrieval query when follow_up=true.
#
# Defaults to the regex helpers if the call fails / times out / parses bad.
# ---------------------------------------------------------------------------

_CLASSIFIER_PROMPT_TEMPLATE = """You are a fast classifier for a personal-journal chat app. Decide three things about the user's message.

Output STRICT JSON only — no prose, no fences. Schema:
{{
  "small_talk":  true | false,
  "follow_up":   true | false,
  "brevity":     true | false,
  "intent":      "5-12 word gist of what they really want, in third person"
}}

Definitions (read carefully):
- small_talk: hi / hello / good morning / thanks / yo / bye / how are you / a one-line emoji reaction / a casual ack ("got it", "cool") / a non-question utterance that doesn't need their journal data to answer.
- follow_up: depends on the previous turn for meaning. Examples: "tell me more", "but why", "and that?", "elaborate", "say more about the running thing", "go on". A message that names a specific concrete topic is NOT a follow-up even if short.
- brevity: they asked for a short / brief / tldr / one-line / summary reply, however phrased. "Give me the headline", "don't overexplain", "make it punchy", "in short" all count.
- intent: a short paraphrase of what they're actually asking. Use third person. Keep it under 14 words. If small_talk=true, just write "casual greeting" or similar.

{prev_block}USER MESSAGE: \"\"\"{msg}\"\"\"

JSON:"""


def _build_classifier_prev_block(history: List[dict]) -> str:
    """Give the classifier just enough context to recognise a follow-up."""
    if not history:
        return ""
    prev = history[-1]
    u = (prev.get("user") or "").strip()
    a = (prev.get("ai") or "").strip()
    if not u:
        return ""
    return (
        "PREVIOUS TURN (for follow-up detection only — do NOT classify it, just use as context):\n"
        f"  User:       {u[:140]}\n"
        f"  Innerbloom: {a[:200]}\n\n"
    )


def classify_message(msg: str, history: List[dict]) -> Dict[str, Any]:
    """LLM-based intent classifier with regex fallback.

    Returns:
        {
          "small_talk": bool,
          "follow_up":  bool,
          "brevity":    bool,
          "intent":     str,         # 5-12 word gist
          "source":     "llm" | "fallback",
        }
    """
    fallback = {
        "small_talk": is_smalltalk(msg),
        "follow_up":  _is_followup(msg),
        "brevity":    bool(detect_brevity(msg)),
        "intent":     msg[:120],
        "source":     "fallback",
    }
    if not msg or not msg.strip():
        return fallback

    prompt = _CLASSIFIER_PROMPT_TEMPLATE.format(
        prev_block=_build_classifier_prev_block(history),
        msg=msg.strip()[:600],
    )
    system = "You are a fast, strict JSON classifier. Output JSON only."
    try:
        raw = call_llama(prompt, system=system, temperature=0.0, timeout=60)
        obj = _model_json(raw)  # {} when the model failed or answered something else
        if not any(k in obj for k in ("small_talk", "follow_up", "brevity")):
            return fallback
        # Validate + coerce
        out = {
            "small_talk": bool(obj.get("small_talk")),
            "follow_up":  bool(obj.get("follow_up")),
            "brevity":    bool(obj.get("brevity")),
            "intent":     str(obj.get("intent") or msg[:120]).strip()[:200],
            "source":     "llm",
        }
        # Sanity: if everything came back false AND intent looks empty,
        # something parsed wrong — fall back.
        if not out["intent"]:
            return fallback
        return out
    except Exception:
        return fallback


def classifier_followup_query(msg: str, classified: Dict[str, Any], history: List[dict]) -> str:
    """Rewrite the retrieval query for follow-up messages.

    If the classifier flagged follow_up=true, we combine the previous user
    turn with the classifier's `intent` to give the retriever something
    concrete to embed. For non-follow-ups we just embed the original message.
    """
    if not classified.get("follow_up") or not history:
        return msg
    prev_user = (history[-1].get("user") or "").strip()
    intent = (classified.get("intent") or "").strip()
    if not prev_user:
        return intent or msg
    if intent and intent.lower() not in prev_user.lower():
        return f"{prev_user} {intent}"
    return prev_user


def clean_reply(reply: str) -> str:
    """Strip [cite:...] tokens and any punctuation left dangling around them.

    Handles every variant we see in the wild:
      [cite:abc]        [cite:id=abc]    [cite:id=abc, def]
      ([cite:abc])      , [cite:abc]     ([cite:abc, cite:def])

    The cite tokens themselves are matched non-greedily on the WHOLE
    bracket (anything-but-]) so '=', 'id=', commas inside, multiple ids,
    etc. all get cleaned. Previously the regex only matched the narrow
    `[cite:abc]` shape and left `[cite:id=abc]` in the rendered text —
    the "reference codes" you saw in the chat were leftover tokens.
    """
    out = reply or ""
    cite_token = _CITE_TAG
    # 1. Strip cite tokens that sit alone inside their own parens/brackets.
    out = re.sub(rf"\s*[\(\[]\s*{cite_token}\s*[\)\]]", "", out, flags=re.IGNORECASE)
    # 2. Strip cite tokens that follow a comma inside a list.
    out = re.sub(rf",\s*{cite_token}", "", out, flags=re.IGNORECASE)
    # 3. Strip remaining bare cite tokens.
    out = re.sub(rf"\s*{cite_token}", "", out, flags=re.IGNORECASE)
    # 4. Clean up the empty containers / leftover punctuation we may have made.
    out = re.sub(r"[\(\[]\s*[\)\]]", "", out)        # empty parens/brackets
    out = re.sub(r"\s+,", ",", out)                   # " ," → ","
    out = re.sub(r",\s*([.,;:!?])", r"\1", out)        # ", ." → "."
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)         # " ." → "."
    out = re.sub(r"\(\s*,\s*", "(", out)               # "( , X)" → "(X)"
    out = re.sub(r",\s*\)", ")", out)                  # "(X ,)" → "(X)"
    out = re.sub(r"[ \t]{2,}", " ", out)                # collapse double-spaces
    return out.strip()


def _chat_memory_for_mode(msg: str, mode: str) -> Dict[str, List[dict]]:
    """In journal mode: full semantic memory. In general mode: only the
    recent chat history is relevant — keep the assistant general-purpose."""
    if mode == "general":
        history = load_file(CHAT_FILE)
        if backfill_chat_embeddings(history):
            _save_embeddings(CHAT_FILE, history)
        return {
            "entries": [],
            "chat": retrieve_similar(msg, history, k=3),
            "insights": [],
        }
    return retrieve_memory(msg)


# ---------------------------------------------------------------------------
# Agent — structured planner + tool loop
#
# Two-stage architecture (more reliable on a small local model than ReAct):
#   1) Planner LLM picks 0–3 tools to run, or asks a clarifying question
#   2) We execute the tools deterministically (Python, no LLM)
#   3) Drafter LLM writes the reply with the observations as context
#
# The endpoint streams JSONL events so the UI can show "agent working" steps.
# ---------------------------------------------------------------------------

# --- days and periods --------------------------------------------------------
#
# The model doesn't know what day it is. So prompts say so, every entry it reads
# says how long ago it was written, and "yesterday", "on Monday" or "last month"
# in a message is worked out here, never by the model.

_MONTH_RX = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
             r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_COUNT_RX = r"(\d{1,3}|one|two|three|four|five|six|an?(?! (?:few|couple))|(?:a )?few|(?:a )?couple(?: of)?)"
_COUNTS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}


def _day(day: str) -> str:
    """A YYYY-MM-DD day the way people say it, "Sunday 13 December": from bare
    numbers the model names the wrong weekday."""
    try:
        d = date.fromisoformat(day)
    except ValueError:
        return day
    return f"{d:%A} {d.day} {d:%B}" + ("" if d.year == date.today().year else f" {d.year}")


def _today_line() -> str:
    today = date.today()
    return (f"Today is {_day(today.isoformat())} {today.year} ({today.isoformat()}). "
            f"Yesterday was {_day((today - timedelta(days=1)).isoformat())}.")


def _ago(day: str) -> str:
    """How long ago a YYYY-MM-DD day was, in words."""
    try:
        d = date.fromisoformat(day)
    except ValueError:
        return "date unknown"
    n = (date.today() - d).days
    if n <= 1:
        return "today" if n == 0 else "yesterday" if n == 1 else "in the future"
    if n < 14:
        return f"{n} days ago"
    if n < 60:
        return f"{n // 7} weeks ago"
    return f"about {round(n / 30)} months ago" if n < 700 else f"about {round(n / 365)} years ago"


def _period_in(text: str) -> Optional[tuple]:
    """The days a message asks about, as (first, last) YYYY-MM-DD, or None.
    "This week" and "my last month" look back 7 and 30 days from today; "last
    week" and "last month" are the calendar week (from Monday) and month before
    this one. Two periods ("today and yesterday") give the span of both."""
    t = " ".join((text or "").lower().split())
    today = date.today()
    found: List[tuple] = []

    def has(pattern: str) -> bool:
        return re.search(pattern, t) is not None

    def back(first: int, last: int = 0) -> None:  # from `first` days ago to `last` days ago
        found.append((today - timedelta(days=first), today - timedelta(days=max(0, last))))

    def count(word: str) -> int:
        return int(word) if word.isdigit() else _COUNTS.get(word, 2 if "couple" in word else 4)

    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", t):
        with contextlib.suppress(ValueError):
            found.append((date(*map(int, m.groups())),) * 2)
    for m in re.finditer(rf"\b{_MONTH_RX}\.? (\d{{1,2}})(?:st|nd|rd|th)?\b|"
                         rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? {_MONTH_RX}\b", t):
        month, day = _MONTHS.index((m.group(1) or m.group(4))[:3]) + 1, int(m.group(2) or m.group(3))
        with contextlib.suppress(ValueError):
            d = date(today.year, month, day)
            found.append((d if d <= today else date(today.year - 1, month, day),) * 2)
    for m in re.finditer(rf"\b(?:in|during|for|of|since|last|this|early|late|mid) {_MONTH_RX}(?! \d{{1,2}}\b)(?:,? (\d{{4}}))?\b", t):
        month = _MONTHS.index(m.group(1)[:3]) + 1
        year = int(m.group(2)) if m.group(2) else today.year - (month > today.month)
        with contextlib.suppress(ValueError, OverflowError):
            first = date(year, month, 1)
            found.append((first, (first + timedelta(days=31)).replace(day=1) - timedelta(days=1)))

    if has(r"\bday before yesterday\b"):
        back(2, 2)
    elif has(r"\b(?:yesterday|last night)\b"):
        back(1, 1)
    if has(r"\b(?:today|tonight|this (?:morning|afternoon|evening))\b"):
        back(0)
    for m in re.finditer(rf"\b{_COUNT_RX} (day|week|month|year)s? ago\b", t):
        unit, vague = _UNIT_DAYS[m.group(2)], "few" in m.group(1) or "couple" in m.group(1)
        middle, slack = count(m.group(1)) * unit, unit // 3 + (2 * unit if vague else 0)
        back(middle + slack, middle - slack)
    for m in re.finditer(rf"\b(?:last|past) {_COUNT_RX} (day|week|month|year)s?\b", t):
        back(count(m.group(1)) * _UNIT_DAYS[m.group(2)] - 1)
    for i, name in enumerate(_WEEKDAYS):  # the last one before today
        if has(rf"\b{name}\b"):
            n = (today.weekday() - i) % 7 or 7
            back(n, n)
    if has(r"\bweekend\b"):
        saturday = (today.weekday() - 5) % 7 + (7 if today.weekday() >= 5 and has(r"\blast weekend\b") else 0)
        back(saturday, saturday - 1)
    for unit, days in (("week", 7), ("month", 30), ("year", 365)):
        if unit == "year" and has(r"\bthis year\b"):
            found.append((today.replace(month=1, day=1), today))
        elif has(rf"\b(?:this|past|my|the last|my last) {unit}\b"):
            back(days - 1)
        if has(rf"(?<!\bthe )(?<!\bmy )\blast {unit}\b"):
            if unit == "week":
                back(today.weekday() + 7, today.weekday() + 1)
            else:
                end = today.replace(day=1) if unit == "month" else today.replace(month=1, day=1)
                end -= timedelta(days=1)
                found.append((end.replace(day=1) if unit == "month" else end.replace(month=1, day=1), end))
    if has(r"\b(?:lately|recently|these days)\b"):
        back(13)
    if not found:
        return None
    first, last = min(f for f, _ in found), max(l for _, l in found)
    return first.isoformat(), (today if has(r"\bsince\b") else last).isoformat()


def _apply_period(tool: str, args: dict, period: Optional[tuple]) -> dict:
    """A lookup limited to the days the message asks about."""
    if not period:
        return args
    if tool == "get_entry":
        is_id = re.fullmatch(r"[0-9a-f]{8}[0-9a-f-]*", str(args.get("ref", "")).strip().lower())
        return args if is_id else {"ref": period[0] if period[0] == period[1] else " to ".join(period)}
    return {**{k: v for k, v in args.items() if k not in ("period", "period_days")},
            "start": period[0], "end": period[1]}


def _spread(items: list, n: int) -> list:
    """At most n of them, evenly spread from first to last."""
    if len(items) <= n:
        return items
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def _within(entries: List[dict], start: str, end: str) -> List[dict]:
    """Entries written from `start` to `end`, both included, oldest first."""
    return sorted((e for e in entries if start <= (e.get("timestamp") or "")[:10] <= end),
                  key=lambda e: e.get("timestamp", ""))


# --- tools -----------------------------------------------------------------
#
# Tools that find entries hand on the entries' own words. The reply used to be
# written from one-line summaries, so anything the summary left out ("Sam is
# moving to Lisbon") was "not in your journal", or was made up.

CHAT_ENTRY_CHARS = 700  # how much of one entry the reply model reads


def _excerpt(entry: dict, query: str = "", qvec: Optional[List[float]] = None) -> str:
    """What the reply model reads of an entry: all of a short one; of a long
    one, the parts closest to the question, in the order they were written."""
    text = (entry.get("text") or "").strip()
    if len(text) <= CHAT_ENTRY_CHARS:
        return text
    stored = {c.get("text"): c.get("embedding") for c in entry.get("chunks") or []
              if c.get("embedding_version") == EMBED_VERSION}
    parts = [piece for part in _chunk_text(text)  # one long run of words is split too
             for piece in ([part] if len(part) <= CHAT_ENTRY_CHARS else textwrap.wrap(part, CHUNK_TARGET_LEN))]
    words = tokenize(query)

    def closeness(i: int) -> tuple:
        vec = stored.get(parts[i])
        return (cosine_similarity(qvec, vec) if qvec and vec else 0.0,
                sum(parts[i].lower().count(w) for w in words), -i)

    keep: List[int] = []
    for i in sorted(range(len(parts)), key=closeness, reverse=True):
        if keep and sum(len(parts[j]) for j in keep) + len(parts[i]) > CHAT_ENTRY_CHARS:
            break
        keep.append(i)
    out = ""
    for i in sorted(keep):
        out += ("" if not out else " " if i - 1 in keep else " … ") + parts[i]
    return _truncate(("… " if 0 not in keep else "") + out, CHAT_ENTRY_CHARS + 200)


def _entry_ref(e: dict, text: str) -> dict:
    """An entry as the tools hand it on: what its source link needs, and the
    text the reply model reads."""
    return {"id": e["id"][:8], "full_id": e["id"], "date": (e.get("timestamp") or "")[:10],
            "emotion": e.get("emotion", "neutral"),
            "feeling": f"{e.get('emotion', '?')} {e.get('intensity', '?')}/10" if _has_reading(e) else "not read yet",
            "strength": e.get("intensity") or 0 if _has_reading(e) else 0,
            "title": e.get("title") or e.get("summary") or "", "text": text}


def tool_search_entries(query: str, k: int = 5, start: str = "", end: str = "") -> List[dict]:
    """The entries closest to the query. When the message names a time, entries
    from those days come first, then the closest from other days: "leaving in
    March" may have been written in December."""
    entries = load_file(JOURNAL_FILE)
    if backfill_entry_embeddings(entries):
        _save_embeddings(JOURNAL_FILE, entries)
    qvec = embed(query)
    k = max(1, min(k, 8))

    def closest(items: List[dict], n: int) -> List[dict]:
        return (retrieve_similar(query, items, k=n, qvec=qvec) if qvec else []) or \
            retrieve_relevant(items, query, k=n)[:n]

    if start:
        inside = _within(entries, start, end)
        ids = {e["id"] for e in inside}
        hits = inside if len(inside) <= k else closest(inside, k)
        hits = hits + closest([e for e in entries if e["id"] not in ids], 3)
    else:
        hits = closest(entries, k)
    return [_entry_ref(e, _excerpt(e, query, qvec)) for e in hits]


def tool_get_entry(ref: str) -> List[dict]:
    """One entry by id, or everything written on a day: a date, "yesterday",
    "last Monday"."""
    ref = (ref or "").strip()
    if not ref:
        return []
    entries = load_file(JOURNAL_FILE)
    found = [e for e in entries if e["id"].startswith(ref.lower())] if len(ref) >= 8 else []
    if not found:
        period = _period_in(ref)
        found = _within(entries, *period) if period else []
    return [_entry_ref(e, _truncate(e.get("text", ""), 2 * CHAT_ENTRY_CHARS)) for e in _spread(found, 8)]


def _days_back(days: int) -> tuple:
    """The last `days` days, today included, as (first, last) YYYY-MM-DD."""
    today = date.today()
    return (today - timedelta(days=max(1, days) - 1)).isoformat(), today.isoformat()


def tool_list_themes(period_days: int = 30, start: str = "", end: str = "") -> dict:
    if not start:
        start, end = _days_back(period_days)
    period = _within(load_file(JOURNAL_FILE), start, end)
    tags, emotions, themes = Counter(), Counter(), Counter()
    for e in period:
        for t in e.get("tags", []): tags[t] += 1
        if _has_reading(e): emotions[e.get("emotion", "neutral")] += 1
        for th in e.get("themes", []): themes[th] += 1
    return {
        "start": start, "end": end,
        "entry_count": len(period),
        "top_tags": tags.most_common(10),
        "top_emotions": emotions.most_common(),
        "top_themes": themes.most_common(8),
    }


PERIOD_SUMMARY_ENTRIES = 12  # at most this many are read; a busy month is thinned evenly


def tool_period_summary(period: str = "week", start: str = "", end: str = "") -> dict:
    if not start:
        start, end = _days_back(7 if period == "week" else 30)
    found = _within(load_file(JOURNAL_FILE), start, end)
    intensities = [e.get("intensity") for e in found
                   if isinstance(e.get("intensity"), (int, float)) and _has_reading(e)]
    return {
        "start": start, "end": end,
        "entry_count": len(found),
        "avg_intensity": round(sum(intensities) / len(intensities), 2) if intensities else None,
        "entries": [_entry_ref(e, _excerpt(e)) for e in _spread(found, PERIOD_SUMMARY_ENTRIES)],
    }


# What the planner may call the two ends of the scale.
_BRIGHTEST = {"positive", "best", "happiest", "happy_day", "high", "up", "good"}
_HEAVIEST = {"negative", "worst", "hardest", "saddest", "low", "down", "bad"}


def tool_emotion_extremes(emotion: str = "positive", k: int = 5, start: str = "", end: str = "") -> List[dict]:
    """Return the top-k entries scored by (emotion polarity × intensity).

    `emotion` can be:
      - "positive" / "best" / "happiest" — finds the most positive entries
      - "negative" / "worst" / "hardest" / "saddest" — finds the most negative
      - one of the specific emotion names (e.g. "anxious", "proud") —
returns entries with that exact emotion, ranked by intensity

    `start` and `end` (YYYY-MM-DD) limit it to those days.
    """
    entries = [e for e in load_file(JOURNAL_FILE) if _has_reading(e)]
    if start:
        entries = _within(entries, start, end)
    if not entries:
        return []
    label = (emotion or "").strip().lower()

    def _score(e):
        try:
            inten = float(e.get("intensity") or 5)
        except Exception:
            inten = 5.0
        pol = EMOTION_POLARITY.get((e.get("emotion") or "neutral").lower(), 0.0)
        return pol * inten

    if label in _BRIGHTEST:
        candidates = [(_score(e), e) for e in entries]
        candidates = [c for c in candidates if c[0] > 0]
        candidates.sort(key=lambda x: -x[0])
    elif label in _HEAVIEST:
        candidates = [(_score(e), e) for e in entries]
        candidates = [c for c in candidates if c[0] < 0]
        candidates.sort(key=lambda x: x[0])  # most negative first
    else:
        # Specific emotion name
        match = [e for e in entries if (e.get("emotion") or "").lower() == label]
        match.sort(key=lambda e: -float(e.get("intensity") or 0))
        candidates = [(_score(e), e) for e in match]

    return [_entry_ref(e, _excerpt(e)) for _, e in candidates[: max(1, min(k, 8))]]


TOOLS = {
    "search_entries": tool_search_entries,
    "get_entry": tool_get_entry,
    "list_themes": tool_list_themes,
    "period_summary": tool_period_summary,
    "emotion_extremes": tool_emotion_extremes,
}


def run_tool(name: str, args: dict) -> Any:
    fn = TOOLS.get(name)
    if not fn:
        return {"error": f"unknown tool: {name}"}
    days = {"start": args["start"], "end": args["end"]} if args.get("start") and args.get("end") else {}
    try:
        if name == "search_entries":
            return fn(str(args.get("query", "")), int(args.get("k", 5) or 5), **days)
        if name == "get_entry":
            return fn(str(args.get("ref", "")))
        if name == "list_themes":
            return fn(int(args.get("period_days", 30) or 30), **days)
        if name == "period_summary":
            return fn("month" if str(args.get("period", "week")).lower() == "month" else "week", **days)
        if name == "emotion_extremes":
            return fn(str(args.get("emotion", "positive")), int(args.get("k", 5) or 5), **days)
    except Exception as e:
        return {"error": str(e)}
    return None


# --- planner ---------------------------------------------------------------

# The planner's own routing rules for the commonest questions, applied
# without the model: instant, and always the tool the rules name. On 24
# fictional messages the 7B planner missed three of these (hardest day,
# happiest, how was my week), and merging it with the classifier made it worse
# for little gain (docs/AI_V2_PROGRESS.md, "Speed and safety"). Short, plain
# messages only; anything longer or more specific goes to the planner.
_RULE_MAX_WORDS = 10
_RULE_FEELINGS = "|".join(sorted(EMOTIONS, key=len, reverse=True))
_RULE_WHEN = r"(?: (?:this|last|past) (?:week|month|year)| recently| lately| so far| ever)?"
_RULE_END = r"\s*[?.!]*\s*$"
_RULE_LEAD = r"^(?:so,? |and |ok,? |hey,? )?(?:can you |please |could you )?"


def _rule(pattern: str):
    return re.compile(_RULE_LEAD + pattern + _RULE_END, re.I)


# Each rule must match the whole message, so "how have I been sleeping?" or
# "my hardest day with Sam" still go to the planner.
_RULES = [
    (_rule(r"(?:show me |open |read |find )?(?:what i wrote |what did i write |what happened |my entry |the entry )?(?:on |from )?(\d{4}-\d{2}-\d{2})"),
     lambda m: ("get_entry", {"ref": m.group(1)}, "fetch the entry from that date")),
    (_rule(r"(?:show me |what (?:was|were) |when (?:was|were) |tell me about )?(?:my |the )?(?:happiest|best) (?:day|days|week|weeks|moment|moments|time|times)" + _RULE_WHEN),
     lambda m: ("emotion_extremes", {"emotion": "positive", "k": 5}, "find the brightest entries")),
    (_rule(r"when (?:was|were|have) i (?:been )?(?:at my )?happiest" + _RULE_WHEN),
     lambda m: ("emotion_extremes", {"emotion": "positive", "k": 5}, "find the brightest entries")),
    (_rule(r"(?:show me |what (?:was|were) |when (?:was|were) |tell me about )?(?:my |the )?(?:hardest|saddest|worst|toughest|lowest) (?:day|days|week|weeks|moment|moments|time|times)" + _RULE_WHEN),
     lambda m: ("emotion_extremes", {"emotion": "negative", "k": 5}, "find the heaviest entries")),
    (_rule(r"when (?:was|were|have) i (?:been )?(?:at my )?(?:saddest|lowest)" + _RULE_WHEN),
     lambda m: ("emotion_extremes", {"emotion": "negative", "k": 5}, "find the heaviest entries")),
    (_rule(r"when (?:was|did) i (?:feel )?(?:the )?most (" + _RULE_FEELINGS + r")" + _RULE_WHEN),
     lambda m: ("emotion_extremes", {"emotion": m.group(1).lower(), "k": 5},
                f"find when {m.group(1).lower()} was strongest")),
    (_rule(r"how (?:was|is|has been) my (week|month)(?: been)?(?: so far)?"),
     lambda m: ("period_summary", {"period": m.group(1).lower()}, f"summarise the {m.group(1).lower()}")),
    (_rule(r"how (?:have|'ve) i been(?: doing| feeling)?(?: lately| recently| this (?:week|month))?"),
     lambda m: ("period_summary", {"period": "week"}, "summarise the last week")),
    (_rule(r"(?:what|which) (?:themes|topics|patterns|things) (?:keep coming up|come up|keep showing up|do i (?:write|talk) about)(?: the most| most)?(?: in my journal)?" + _RULE_WHEN),
     lambda m: ("list_themes", {"period_days": 60}, "list the recurring themes")),
    (_rule(r"what do i (?:write|talk) about(?: the most| most)?" + _RULE_WHEN),
     lambda m: ("list_themes", {"period_days": 60}, "list the recurring themes")),
]


def rule_plan(message: str) -> Optional[dict]:
    """A plan from the routing rules, or None when the planner should decide."""
    text = (message or "").strip()
    if not text or len(text.split()) > _RULE_MAX_WORDS:
        return None
    for rx, make in _RULES:
        m = rx.match(text)
        if m:
            name, args, thinking = make(m)
            return {"thinking": thinking, "tools": [{"name": name, "args": args}], "ask_back": None,
                    "source": "rules"}
    return None


# A question about the person's own life: "When did I last see Mom?", but not
# "What should I cook?" or "How do I boil an egg?".
_OWN_LIFE_RX = re.compile(
    r"^\s*(?:(?:so|and|but|ok|okay|hey|well),? )?"
    r"(?:what|when|where|who|which|how(?! (?:do|to)\b)|why|did|do|does|have|has|had|was|were|am|is|are)\b"
    r"(?!.*\b(?:should|can|could|would) (?:i|we)\b).*\b(?:i|me|my|mine|we|our)\b", re.I | re.S)


def plan_tools(message: str) -> dict:
    """Planner: returns {thinking, tools, ask_back}.

    `tools` is a list of {name, args}. `ask_back` is a clarifying question to
    return to the user instead of calling tools (used when the message is
    too vague to act on).
    """
    schema_hint = (
        '{\n'
        '  "thinking": "one short sentence about what you need to find out",\n'
        '  "tools": [\n'
        '    {"name": "search_entries", "args": {"query": "...", "k": 5}}\n'
        '  ],\n'
        '  "ask_back": null\n'
        '}'
    )
    system = (
        "You are an agent planner for a personal journal app. "
        "Output strict JSON only — no prose, no markdown fences."
    )
    prompt = f"""{_today_line()}
User message: \"\"\"{message}\"\"\"

Available tools:
- search_entries(query: str, k: int=5) — semantic + keyword search across the journal. Default for "tell me about X / when did I write about Y / find entries about Z".
- get_entry(ref: str) — everything written on one day, or one entry by its 8-char id. ref is the day as they said it ("yesterday", "last Monday", "2026-11-02").
- list_themes(period_days: int=30) — top tags, emotions, and themes across the period. For "what themes / topics / patterns / recurring things do I write about".
- period_summary(period: "week"|"month") — entry counts + avg intensity + recent summaries. For "how was my week / month / how have I been lately".
- emotion_extremes(emotion: str, k: int=5) — entries scored by (emotion polarity × intensity). For "happiest / hardest / saddest / best / worst day" or "when was I most X". Use emotion="positive" for happiest/best, "negative" for hardest/saddest/worst, or a specific feeling like "anxious".

Routing rules (pick the SIMPLEST plan that answers it):
- Small talk, greetings, thanks, jokes, casual ack → tools = [] (empty).
- General-knowledge / help-me-write / opinion questions where the journal wouldn't help → tools = [] (empty).
- "themes / topics / patterns / what do I write about" → list_themes (period_days=60 unless specified). Add search_entries only if they also named a specific topic.
- "happiest / hardest / saddest / best / worst day" → emotion_extremes (one call).
- "when did I feel X / when was I most X / am I usually X" → emotion_extremes with emotion=X.
- "how was my [week|month]" / "lately" / "this period" → period_summary.
- "what did I do / write / say yesterday / on Monday / on a date" → get_entry with that day.
- Anything mentioning a person, feeling, topic, place, or time without matching above → search_entries.

Anti-patterns:
- DO NOT pick 3 tools when 1 will answer. Over-retrieval makes the answer worse.
- DO NOT use ask_back unless the message is genuinely impossible to act on (a bare "yes" with no context, an unparseable fragment). Plain questions are NEVER ask_back.
- Never invent ids. If you'd need one, use search_entries instead.
- Leave days and periods out of the search query: every lookup is already limited to the time they name.

Respond with this JSON shape exactly (no prose, no fences):
{schema_hint}
"""
    raw = call_llama(prompt, system=system, temperature=0.2, timeout=60)
    obj = _model_json(raw, "tools")
    if not obj:
        # The model didn't answer: a plain search keeps the reply grounded
        # in the journal instead of answering with no context at all.
        return {"thinking": "search the journal for the message", "ask_back": None,
                "tools": [{"name": "search_entries", "args": {"query": message[:200], "k": 5}}]}
    tools_out = []
    for t in _dicts(obj.get("tools"))[:3]:
        if t.get("name") in TOOLS:
            args = t.get("args") if isinstance(t.get("args"), dict) else {}
            tools_out.append({"name": t["name"], "args": args})
    ask_back = str(obj.get("ask_back") or "").strip()
    if ask_back.lower().strip(".") in ("null", "none", "n/a", "no", "false"):
        ask_back = ""
    if not tools_out and not ask_back and _OWN_LIFE_RX.match(message):
        # No lookup planned for a question about their own life: without one
        # the reply could only guess.
        tools_out = [{"name": "search_entries", "args": {"query": message[:200], "k": 5}}]
    return {
        "thinking": str(obj.get("thinking", "")).strip()[:240],
        "tools": tools_out,
        "ask_back": ask_back or None,
    }


# --- formatting helpers ----------------------------------------------------

def _args_label(args: dict) -> str:
    parts = []
    for k, v in (args or {}).items():
        if isinstance(v, str):
            s = v if len(v) <= 28 else v[:28] + "…"
            parts.append(f'{k}="{s}"')
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def _summarize_tool_result(name: str, result: Any) -> str:
    if result is None:
        return "no result"
    if isinstance(result, dict) and "error" in result:
        return f"error: {result['error']}"
    if name == "search_entries" and isinstance(result, list):
        return f"{len(result)} matching entries"
    if name == "get_entry" and isinstance(result, list):
        return f"{len(result)} {'entry' if len(result) == 1 else 'entries'}" if result else "nothing written then"
    if name == "list_themes" and isinstance(result, dict):
        tags = result.get("top_tags", [])[:3]
        tag_s = ", ".join(t[0] for t in tags) or "—"
        return f"{result.get('entry_count', 0)} entries · top tags: {tag_s}"
    if name == "period_summary" and isinstance(result, dict):
        return (f"{result.get('entry_count', 0)} entries · "
                f"avg intensity {result.get('avg_intensity')}")
    if name == "emotion_extremes" and isinstance(result, list):
        if not result:
            return "no matching entries"
        top = result[0]
        return f"{len(result)} entries · top: {top['date']} ({top['feeling']})"
    return "ok"


# The chat model reads 4,096 tokens at most, the rules and its reply included.
# Anything over that is cut from the front without a word, rules first, so what
# the journal adds is kept to this many.
CHAT_BACKGROUND_TOKENS = 1900


def _tokens(text: str) -> float:
    """A rough count on the safe side: 3 characters a token in English, one
    token a character in other scripts."""
    return sum(1 / 3 if ch.isascii() else 1.0 for ch in text)


def _cut(text: str, tokens: float) -> str:
    used = 0.0
    for i, ch in enumerate(text):
        used += _tokens(ch)
        if used > tokens:
            return text[:i].rstrip() + "…"
    return text


def _span(start: str, end: str) -> str:
    if not start:
        return ""
    return f" on {_day(start)} ({_ago(start)})" if start == end else f" from {_day(start)} to {_day(end)}"


def _found_text(tool: str, args: dict, res: Any) -> List[tuple]:
    """One lookup as [(heading, entries)]. Finding nothing is said outright, so
    the reply doesn't fill the gap."""
    span = _span(args.get("start", ""), args.get("end", ""))
    if tool == "search_entries" and isinstance(res, list):
        if not span:
            return [(f'Closest to "{args.get("query", "")}":' if res else "No entry matches.", res)]
        inside = [e for e in res if args["start"] <= e["date"] <= args["end"]]
        others = [e for e in res if e not in inside]
        return [(f"Written{span}:" if inside else f"Nothing was written{span}.", inside)] + \
               ([("Closest from other days:", others)] if others else [])
    if tool == "get_entry" and isinstance(res, list):
        day = _span(*(_period_in(str(args.get("ref", ""))) or ("", "")))
        return [(f"Written{day}:" if res else f"Nothing was written{day}." if day else "No such entry.", res)]
    if tool == "emotion_extremes" and isinstance(res, list):
        feeling = str(args.get("emotion", "")).lower()
        kind = "brightest" if feeling in _BRIGHTEST else "heaviest" if feeling in _HEAVIEST else f"most {feeling}"
        return [(f"The {kind} entries{span}, strongest first:" if res else f"Nothing that fits was written{span}.", res)]
    if tool == "period_summary" and isinstance(res, dict) and "entry_count" in res:
        span, n, shown = _span(res["start"], res["end"]), res["entry_count"], res["entries"]
        some = f" ({len(shown)} of them, evenly spread, are below)" if len(shown) < n else ""
        strongest = sorted((e for e in shown if e["strength"]), key=lambda e: -e["strength"])[:3]
        felt = "; ".join(f"{e['feeling']} on {_day(e['date'])}" for e in strongest) or "none read yet"
        return [(f"{n} entries{span}{some}. Felt most strongly: {felt}. Say how those days went, not only the quiet ones:"
                 if n else f"Nothing was written{span}.", shown)]
    if tool == "list_themes" and isinstance(res, dict) and "entry_count" in res:
        def listed(key: str) -> str:
            return ", ".join(f"{name} ({n})" for name, n in res[key]) or "none"
        return [(f"{res['entry_count']} entries{_span(res['start'], res['end'])}, with how often each came up. "
                 f"Topics: {listed('top_tags')}. Feelings: {listed('top_emotions')}. Themes: {listed('top_themes')}.", [])]
    return [("That lookup failed.", [])]


def _background(observations: List[dict]) -> str:
    """What the lookups found, for the reply model: each entry once, in the
    person's own words, all cut evenly if they would not fit."""
    blocks, seen = [], set()
    for o in observations:
        for heading, entries in _found_text(o["tool"], o.get("args") or {}, o.get("result")):
            new = [e for e in entries if e["full_id"] not in seen]
            seen.update(e["full_id"] for e in new)
            blocks.append((heading, [(f"[cite:{e['id']}] {_day(e['date'])}, {_ago(e['date'])}, {e['feeling']}", e["text"])
                                     for e in new]))
    fixed = sum(_tokens(heading) + sum(_tokens(head) for head, _ in entries) for heading, entries in blocks)
    each = max(40.0, (CHAT_BACKGROUND_TOKENS - fixed) / max(1, len(seen)))
    return "\n\n".join("\n".join([heading] + [f"{head}\n{_cut(text, each)}" for head, text in entries])
                       for heading, entries in blocks)


_REPLY_RULES = "Now reply. RULES:"
# For "What did I do yesterday?" and "Who did I see this week?". Squeezed into two
# sentences, the entries got mixed up ("You sold his scooter", when Dad did) and
# half of them left out. Last in the prompt, where a small model listens best.
_DAY_RULE = ("This time go through every entry above in order, 3 to 6 short sentences. Say who did each thing: "
             'where an entry says "I" or "we", write "you"; anyone else keeps their name.')


def build_agent_prompt(message: str, observations: Optional[List[dict]],
                        prior_turn: Optional[dict] = None) -> str:
    """Assemble the drafter prompt from the user's message + tool observations.
    None means the journal was searched and no entry answers the message."""
    if observations is None:
        obs_block = ("(Their journal was searched, and no entry found says this. If they asked about their own life, "
                     "tell them in one line that you don't see it in their entries, and stop there.)")
    else:
        obs_block = _background(observations) or "(nothing from the journal was looked up for this message)"

    # When the message is a follow-up ('but why', 'tell me more'), the
    # drafter needs the previous turn to resolve references like 'that'.
    prior_block = ""
    if prior_turn:
        prior_user = (prior_turn.get("user") or "").strip()
        prior_ai = (prior_turn.get("ai") or "").strip()
        if prior_user or prior_ai:
            prior_block = (
                "=== The conversation so far (most recent turn) ===\n"
                f"User: {prior_user[:200]}\n"
                f"You (Innerbloom): {prior_ai[:400]}\n\n"
                "The user is following up on that — when they say 'that', 'more', 'why', they mean it about the above.\n\n"
            )

    return (
        "=== Background (from their journal, in their own words) ===\n"
        f"{obs_block}\n\n"
        f"{prior_block}"
        "=== Their current message ===\n"
        f"{message}\n\n"
        + _REPLY_RULES + "\n"
        "1. ANSWER THE MESSAGE THEY ACTUALLY SENT. That's the only job. If you're tempted to add 'context' or 'background', stop — it doesn't help.\n"
        "2. Background ≠ things to mention. Most of it is irrelevant to most messages. "
        "Cite an entry ONLY when that specific entry directly answers part of their question. "
        "Plain questions like 'how are you' / 'what should I do' / 'tell me a joke' / 'help me write X' get ZERO citations.\n"
        "3. Everything you say about THEIR life must be in the background above. If they ask something about their life and the answer isn't there, "
        "say so in one plain line, like \"I don't see that in your entries\". NEVER guess or make up people, places, dates, amounts or events. "
        "Something similar is not the answer: an amount, date or name belongs only to the thing it was written about. "
        "Anything that isn't about their life (advice, ideas, jokes, facts) you just answer.\n"
        "4. Voice: talk like a real friend in a chat. Contractions, fragments, 'yeah', 'honestly', occasional swearing if they swear. "
        "Banned: 'Based on your entries', 'It seems', 'It sounds like', 'I notice', 'I want to acknowledge', 'I'm hearing', 'That's a great question'. "
        "Never use them, in any form.\n"
        "5. Length matches the message. One-liner question → one-liner reply. Quick check-in → 1–2 sentences. "
        "Real question → 2–4 sentences. 5+ ONLY if they explicitly asked for depth or a list.\n"
        "6. If you cite, copy that entry's [cite:...] tag exactly, right after the sentence it supports. One or two MAX, never a parade.\n"
        "7. Don't 'connect dots' the user didn't ask you to connect. Don't read their entries back at them. Don't psychoanalyse uninvited.\n"
        "8. Follow-up turns ('but why', 'tell me more', 'and that?'): build on the previous reply directly. Do NOT ask 'what do you mean' or restate what you just said.\n"
        "9. If the message is hostile, weird, or clearly off-topic (testing you, joking, venting), match the register honestly — short, real, not preachy.\n\n"
        + (_DAY_RULE + "\n\n" if any(o.get("those_days") or (o["tool"] == "get_entry" and o.get("result"))
                                     for o in observations or []) else "")
        + "Innerbloom:"
    )


# --- is the answer really there? -------------------------------------------
#
# A small model takes something similar for the answer: asked about the rent, it
# gives the deposit the landlord is returning. No wording in the reply's rules
# stopped that, and a check inside the same long prompt changed its mind with
# every change of format. Asked about one entry at a time, with nothing else
# around it, it was right in 31 of 31 cases. So a question of fact is put to each
# entry found, closest first, until one answers it. When none does, the reply is
# written without the entries: what the model can't see, it can't pass off as
# the answer.

# Who, what, when, where, how much. Not "Who did I see this month?": its answer is
# a list drawn from many entries. Not a yes-or-no question either ("Was I wrong to
# shout at him?", "Is Mom upset with me?"): those ask for more than a line in an
# entry, and deserve better than "I don't see that".
_FACT_RX = re.compile(
    r"^\W*(?:(?:so|and|but|ok|okay|hey|well),? )?(?!who (?:did|do|have) (?:i|we)\b)"
    r"(?:when|where|who|whose|which|how (?:much|many|long|often|old|far)|"
    r"what(?:['’]s)?(?! (?:am|do|have|should|can|could|would|if|about|makes?|keeps?)\b))\b"
    r"(?!.*\b(?:should|can|could|would) (?:i|we)\b)", re.I | re.S)
# A question about feelings or meaning has no one sentence that answers it.
_REFLECTIVE_RX = re.compile(
    r"\b(?:feel\w*|felt|bother\w*|wrong|upset|learn\w*|matter\w*|want\w*|need\w*|afraid|scared|fear\w*|avoid\w*|chang\w*|"
    r"pattern\w*|mean\w*|think|thought|better|worse|fault|love\w*|hate\w*|trust|worth|stuck|mood|stress\w*|hurt\w*|miss(?:ing)?|"
    + "|".join(EMOTIONS) + r")\b", re.I)

# Words that name no subject: "What did I do on Sunday?" asks only about a time,
# and then whatever was written that day is the answer.
_NO_SUBJECT = set(_WEEKDAYS) | set(
    "what who which last past weekend morning afternoon evening night write wrote written happen happened entry entries "
    "january february march april may june july august september october november december".split())


def _asks_a_fact(message: str) -> bool:
    return (bool(_FACT_RX.match(message)) and not _REFLECTIVE_RX.search(message)
            and any(w not in _NO_SUBJECT for w in tokenize(message)))


_CHECK_PROMPT = """Question: "{question}"
Journal: "{entry}"

Can the question be answered from the journal text alone, without guessing?{also} Write two lines:
BECAUSE: one short reason
ANSWER: yes or no"""

# "What did Sam tell me?" is answered by "he said he'd burned out", but the small
# model wants a quotation and says no. Only questions about what somebody said get
# this hint: with it on every question, "What does Ravi do for work?" was a yes
# from an entry where Ravi painted a bedroom.
_SAID_RX = re.compile(r"\b(?:tell|told|say|said|mention\w*|suggest\w*|advise\w*|advice|promise\w*)\b", re.I)
# "How many times did I mention Alex?" is about the writer's own words, which are already there as written.
_OWN_WORDS_RX = re.compile(
    r"(?<!was )(?<!were )\b(?:i|we|(?:my|the) (?:journal|diary|entry|entries|notes?|pages?))(?: \w+)? "
    r"(?:tell|told|say|says|said|mention\w*|suggest\w*|advise\w*|promise\w*)\b", re.I)
_SAID_HINT = " It counts when the journal says it in other words, or tells what someone said without quoting them."


def check_answer(message: str, found: List[dict]) -> tuple:
    """Which of the entries found answers a question of fact: ("yes", its id),
    ("no", "") when none does, or ("", "") when that isn't known.

    The small local model is asked about one entry at a time. Gemini (the public
    demo) is asked about all of them at once: it can keep them apart, and five
    calls a question would use up a visitor's allowance."""
    unsure = False
    for part in ([found] if PROVIDER == "gemini" and found else [[e] for e in found]):
        text = "\n\n".join(e["text"] for e in part)
        raw = call_llama(_CHECK_PROMPT.format(question=message[:300], entry=text,
                                              also=_SAID_HINT if _SAID_RX.search(_OWN_WORDS_RX.sub("", message)) else ""),
                         temperature=0.0, timeout=60)
        m = None if _ai_failed(raw) else re.search(r"ANSWER\W*(yes|no)\b", raw, re.I)
        if m and m.group(1).lower() == "yes":
            return ("yes", part[0]["full_id"]) if len(part) == 1 else ("", "")  # one of these, not known which
        unsure = unsure or not m
    return ("", "") if unsure or not found else ("no", "")


def checked_prompt(message: str, observations: List[dict], prior_turn: Optional[dict] = None,
                   asked: str = "") -> tuple:
    """The reply prompt for a question of fact, after the check: (prompt, what
    the check found, the id of the entry with the answer). `asked` is a follow-up
    in full: "And who bought it?" means nothing without the question before it."""
    found = {e["full_id"]: e for o in observations if o["tool"] == "search_entries" and isinstance(o.get("result"), list)
             for e in o["result"]}
    verdict, source = check_answer(asked or message, list(found.values()))
    if verdict == "no":
        return build_agent_prompt(message, None, prior_turn), verdict, source
    prompt = build_agent_prompt(message, observations, prior_turn)
    if verdict == "yes":
        prompt = prompt.removesuffix("Innerbloom:") + (
            f"CHECKED: the answer is in the entry [cite:{source[:8]}]. Answer from that one.\n\nInnerbloom:")
    return prompt, verdict, source


# --- agent endpoint --------------------------------------------------------

def _stream_text(text: str, chunk_size: int = 14):
    for i in range(0, len(text), chunk_size):
        yield text[i:i + chunk_size]


@app.post("/chat/agent")
def chat_agent(data: ChatInput):
    """Agent loop with live step events. Always journal-mode behavior —
    general mode keeps using /chat/stream."""
    msg = (data.message or "").strip()
    if not msg:
        raise HTTPException(400, "Empty message")

    personality = _resolve_personality(data.personality)
    system = build_system_prompt("journal", personality)
    _history_for_class = load_file(CHAT_FILE)

    def event(obj: dict) -> str:
        return json.dumps(obj) + "\n"

    def gen():
        # 0) Show progress at once: the safety check and reading the message
        # take a few seconds (longer while the model loads), and used to run
        # before the reply began, with nothing but typing dots on screen.
        yield event({"type": "step", "id": "plan", "kind": "plan",
                     "label": "Reading the question", "status": "running"})

        # 1) Safety first, so the UI can show the help card before the reply.
        safety = crisis_check(msg)
        if safety:
            yield event({"type": "safety", "safety": safety})

        # 2) Read the message. Plain small talk ("hey", "thanks") and the
        # commonest questions ("how was my week", "hardest day") are settled
        # by rules, with no model call; everything else gets the classifier
        # and then the planner, as before. For follow-ups the planner gets a
        # combined query so it doesn't search for the literal "tell me more".
        plan, period, asked = None, _period_in(msg), msg
        if is_smalltalk(msg):
            classified = {"small_talk": True, "follow_up": False, "brevity": False, "source": "rules"}
        else:
            plan = rule_plan(msg)
            if plan:
                classified = {"small_talk": False, "follow_up": False,
                              "brevity": bool(detect_brevity(msg)), "source": "rules"}
            else:
                classified = classify_message(msg, _history_for_class)
                if not classified.get("small_talk"):
                    planner_msg = (classifier_followup_query(msg, classified, _history_for_class)
                                   if classified.get("follow_up") else msg)
                    plan, asked = plan_tools(planner_msg), planner_msg
                    period = period or _period_in(planner_msg)
        if safety:
            # A flagged message ("thanks for everything. goodbye.") never gets
            # the breezy one-line small-talk reply.
            classified["small_talk"] = False
        plan = plan or {"thinking": "", "tools": [], "ask_back": None}
        for t in plan["tools"]:
            t["args"] = _apply_period(t["name"], t.get("args") or {}, period)
        yield event({"type": "step", "id": "plan", "kind": "plan",
                     "label": "Reading the question", "status": "done",
                     "detail": plan.get("thinking") or "—"})

        # 2a) Small-talk fast-path — a casual one-liner gets a short reply.
        if classified.get("small_talk"):
            yield event({"type": "manifest", "candidates": [],
                         "mode": "journal", "personality": personality})
            smalltalk_system = (
                system +
                "\n\nThe user just sent a casual greeting or short conversational message. "
                "Reply with a warm, short greeting in kind — 1 short sentence max. "
                "Do NOT reference their journal entries. Do NOT analyse their mood. "
                "Do NOT ask 'what's on your mind' or offer help unless they ask. "
                "Just say hi back, like a person would."
            )
            collected: List[str] = []
            failed: List[str] = []
            for chunk in _safe_chunks(call_llama_stream(msg, system=smalltalk_system, temperature=0.7), failed):
                collected.append(chunk)
                yield event({"type": "token", "value": chunk})
            if failed:  # nothing to keep: the model didn't answer
                yield event({"type": "done", "citations": []})
                return
            reply = scrub_banned_phrases(clean_reply("".join(collected)))
            turn = {
                "id": str(uuid.uuid4()), "user": msg, "ai": reply,
                "citations": [], "mode": "journal", "personality": personality,
                "safety": safety, "smalltalk": True,
                "timestamp": datetime.now().isoformat(),
            }
            append_chat_turn(turn)
            yield event({"type": "done", "citations": []})
            return

        # 2b) Ask-back path: stream the question back as the reply, no drafter.
        if plan.get("ask_back"):
            ab = plan["ask_back"]
            yield event({"type": "manifest", "candidates": [],
                         "mode": "journal", "personality": personality})
            for ch in _stream_text(ab):
                yield event({"type": "token", "value": ch})
            turn = {
                "id": str(uuid.uuid4()), "user": msg, "ai": ab,
                "citations": [], "mode": "journal", "personality": personality,
                "safety": safety, "ask_back": True,
                "agent_steps": {"thinking": plan.get("thinking", ""), "tools_used": []},
                "timestamp": datetime.now().isoformat(),
            }
            append_chat_turn(turn)
            yield event({"type": "done", "citations": []})
            return

        # 3) Run tools deterministically; emit running/done events for each.
        observations: List[dict] = []
        relevant_refs: List[dict] = []  # for the citation manifest
        for i, t in enumerate(plan["tools"]):
            sid = f"tool-{i}"
            label = f"{t['name']}({_args_label(t.get('args', {}))})"
            yield event({"type": "step", "id": sid, "kind": "tool",
                         "label": label, "status": "running"})
            result = run_tool(t["name"], t.get("args", {}))
            those_days = False
            if period and t["name"] == "search_entries" and isinstance(result, list) and not _asks_a_fact(msg):
                # "What did I do on Sunday?" is about those days alone: an older
                # Sunday would do for the model just as well.
                inside = [e for e in result if period[0] <= e["date"] <= period[1]]
                result, those_days = inside or result, bool(inside)
            yield event({"type": "step", "id": sid, "kind": "tool",
                         "label": label, "status": "done",
                         "detail": _summarize_tool_result(t["name"], result)})
            observations.append({"tool": t["name"], "args": t.get("args", {}), "result": result, "those_days": those_days})

            # Every entry the reply model reads can be linked as a source.
            found = result.get("entries", []) if isinstance(result, dict) else result
            relevant_refs.extend(found if isinstance(found, list) else [])

        # 4) Always include 1–2 most-recent entries in citation candidates.
        all_entries = load_file(JOURNAL_FILE)
        recent = sorted(all_entries, key=lambda e: e.get("timestamp", ""), reverse=True)[:2]
        seen, candidates = set(), []
        for r in relevant_refs:
            sid = r.get("full_id") or r.get("id")
            if not sid or sid in seen:
                continue
            seen.add(sid)
            candidates.append({
                "id": (sid or "")[:8],
                "full_id": sid,
                "title": r.get("title", ""),
                "date": r.get("date", ""),
                "emotion": r.get("emotion", "neutral"),
            })
        for e in recent:
            if e["id"] in seen:
                continue
            seen.add(e["id"])
            candidates.append({
                "id": e["id"][:8], "full_id": e["id"],
                "title": e.get("title") or e.get("summary") or "",
                "date": (e.get("timestamp") or "")[:10],
                "emotion": e.get("emotion", "neutral"),
            })
        yield event({"type": "manifest", "candidates": candidates,
                     "mode": "journal", "personality": personality})

        # 5) Drafter — streams tokens. Brevity hint comes from the
        # classifier (or its regex fallback).
        brevity_hint = (
            "The user explicitly asked for a SHORT reply. Maximum 2 sentences. "
            "No bullet lists. No preamble."
            if classified.get("brevity") else None
        )
        drafter_system = (system + ("\n\n" + brevity_hint if brevity_hint else "")
                          + (CARE_NOTE if safety else ""))
        # For follow-up messages, give the drafter the prior turn so 'that' / 'more' resolves.
        _prior = _history_for_class[-1] if (classified.get("follow_up") and _history_for_class) else None
        full_by_id = {e["id"]: e for e in all_entries}
        read = [full_by_id[i] for i in dict.fromkeys(r["full_id"] for r in relevant_refs) if i in full_by_id]
        verdict = ""
        if read and _asks_a_fact(msg) and any(o["tool"] == "search_entries" for o in observations):
            yield event({"type": "step", "id": "check", "kind": "check",
                         "label": "Checking your entries", "status": "running"})
            prompt, verdict, source = checked_prompt(msg, observations, _prior, asked)
            read = [] if verdict == "no" else sorted(read, key=lambda e: e["id"] != source)  # the answer's entry first
            yield event({"type": "step", "id": "check", "kind": "check", "label": "Checking your entries", "status": "done",
                         "detail": {"yes": "found it", "no": "not in the entries found"}.get(verdict, "")})
        else:
            prompt = build_agent_prompt(msg, observations, prior_turn=_prior)
        yield event({"type": "step", "id": "draft", "kind": "draft",
                     "label": "Drafting the reply", "status": "running"})
        collected: List[str] = []
        failed: List[str] = []
        # Steadier when it speaks about their life; freer when it only chats.
        for chunk in _safe_chunks(call_llama_stream(prompt, system=drafter_system,
                                                    temperature=0.3 if observations else 0.6), failed):
            collected.append(chunk)
            yield event({"type": "token", "value": chunk})
        yield event({"type": "step", "id": "draft", "kind": "draft",
                     "label": "Drafting the reply", "status": "done"})
        if failed:  # nothing to keep: the model didn't answer
            yield event({"type": "done", "citations": []})
            return

        raw = _right_links("".join(collected), read)
        if not extract_citations(raw, read):
            # A checked answer, or a day's entries, always link their source.
            sure = read[:1] if verdict == "yes" else read[:3] if any(o["tool"] == "get_entry" for o in observations) else []
            raw += "".join(f" [cite:{e['id'][:8]}]" for e in sure)

        # Resolve citations against actual entries (need full objects)
        relevant_full = [full_by_id[c["full_id"]] for c in candidates
                         if c.get("full_id") in full_by_id]
        citations = extract_citations(raw, relevant_full)
        reply = scrub_banned_phrases(clean_reply(raw))

        # Persist the turn. Not its embedding: only /chat and /chat/stream look back
        # through turns, and they make what is missing. Doing it here put the memory
        # model in the chat model's place, so on 8 GB the next message waited for a reload.
        turn = {
            "id": str(uuid.uuid4()), "user": msg, "ai": reply,
            "citations": citations, "mode": "journal", "personality": personality,
            "safety": safety,
            "agent_steps": {
                "thinking": plan.get("thinking", ""),
                "tools_used": [{"name": o["tool"], "args": o.get("args", {})} for o in observations],
            },
            "timestamp": datetime.now().isoformat(),
        }
        append_chat_turn(turn)

        yield event({"type": "done", "citations": citations})

    return _ClosingStream(gen(), "application/x-ndjson")


@app.post("/chat")
def chat(data: ChatInput):
    msg = (data.message or "").strip()
    if not msg:
        raise HTTPException(400, "Empty message")

    mode = data.mode if data.mode in ("journal", "general") else "journal"
    personality = _resolve_personality(data.personality)
    system = build_system_prompt(mode, personality)

    safety = crisis_check(msg)
    history = load_file(CHAT_FILE)
    classified = classify_message(msg, history)

    unavailable = {"reply": AI_UNAVAILABLE_TEXT, "citations": [], "safety": safety, "turn": None}

    # Small-talk fast path — skip journal retrieval entirely. Never for a
    # message the safety check flagged.
    if classified.get("small_talk") and mode == "journal" and not safety:
        smalltalk_system = (
            system +
            "\n\nThe user just sent a casual greeting or short conversational message. "
            "Reply with a warm, short greeting in kind — 1 short sentence max. "
            "Do NOT reference their journal entries. Do NOT analyse mood."
        )
        raw = call_llama(msg, system=smalltalk_system, temperature=0.7)
        if _ai_failed(raw):
            return unavailable  # shown, not saved
        reply = scrub_banned_phrases(clean_reply(raw))
        turn = {
            "id": str(uuid.uuid4()), "user": msg, "ai": reply, "citations": [],
            "mode": mode, "personality": personality, "safety": safety,
            "smalltalk": True, "timestamp": datetime.now().isoformat(),
        }
        turn["embedding"] = embed(_chat_embed_text(turn))
        append_chat_turn(turn)
        return {"reply": reply, "citations": [], "safety": safety,
                "turn": _strip_embedding(turn)}

    # Follow-up: retrieve against the combined prior-turn + intent so the
    # retriever doesn't search for "tell me more" literally.
    retrieval_query = classifier_followup_query(msg, classified, history) if classified.get("follow_up") else msg
    memory = _chat_memory_for_mode(retrieval_query, mode)
    relevant = memory["entries"]
    prompt = build_context(msg, memory)

    brevity_hint = (
        "The user explicitly asked for a SHORT reply. Maximum 2 sentences. No bullet lists. No preamble."
        if classified.get("brevity") else None
    )
    drafter_system = system + ("\n\n" + brevity_hint if brevity_hint else "") + (CARE_NOTE if safety else "")
    raw = call_llama(prompt, system=drafter_system, temperature=0.6)
    if _ai_failed(raw):
        return unavailable  # shown, not saved
    citations = extract_citations(raw, relevant)
    reply = scrub_banned_phrases(clean_reply(raw))

    turn = {
        "id": str(uuid.uuid4()),
        "user": msg,
        "ai": reply,
        "citations": citations,
        "mode": mode,
        "personality": personality,
        "safety": safety,
        "timestamp": datetime.now().isoformat(),
    }
    turn["embedding"] = embed(_chat_embed_text(turn))

    append_chat_turn(turn)
    return {
        "reply": reply,
        "citations": citations,
        "safety": safety,
        "turn": _strip_embedding(turn),
    }


@app.post("/chat/stream")
def chat_stream(data: ChatInput):
    msg = (data.message or "").strip()
    if not msg:
        raise HTTPException(400, "Empty message")

    mode = data.mode if data.mode in ("journal", "general") else "journal"
    personality = _resolve_personality(data.personality)
    system = build_system_prompt(mode, personality)

    safety = crisis_check(msg)
    history_for_class = load_file(CHAT_FILE)
    classified = classify_message(msg, history_for_class)
    retrieval_query = classifier_followup_query(msg, classified, history_for_class) if classified.get("follow_up") else msg
    memory = _chat_memory_for_mode(retrieval_query, mode)
    relevant = memory["entries"]
    prompt = build_context(msg, memory)

    def gen():
        collected = []
        # Emit a metadata frame first (manifest + safety) so the UI can show
        # citation pills and a crisis card before the reply finishes streaming.
        manifest = {
            "type": "manifest",
            "candidates": [
                {"id": e["id"][:8], "full_id": e["id"],
                 "title": e.get("title") or e.get("summary") or "",
                 "date": e.get("timestamp", "")[:10],
                 "emotion": e.get("emotion", "neutral")}
                for e in relevant
            ],
            "safety": safety,
            "mode": mode,
            "personality": personality,
        }
        yield "\x1e" + json.dumps(manifest) + "\n"  # record separator
        brevity_hint = (
            "The user explicitly asked for a SHORT reply. Maximum 2 sentences. No bullet lists. No preamble."
            if classified.get("brevity") else None
        )
        drafter_system = (system + ("\n\n" + brevity_hint if brevity_hint else "")
                          + (CARE_NOTE if safety else ""))
        failed: List[str] = []
        for chunk in _safe_chunks(call_llama_stream(prompt, system=drafter_system, temperature=0.6), failed):
            collected.append(chunk)
            yield chunk
        if failed:  # nothing to keep: the model didn't answer
            return
        raw = "".join(collected)
        citations = extract_citations(raw, relevant)
        reply = scrub_banned_phrases(clean_reply(raw))
        turn = {
            "id": str(uuid.uuid4()),
            "user": msg,
            "ai": reply,
            "citations": citations,
            "mode": mode,
            "personality": personality,
            "safety": safety,
            "timestamp": datetime.now().isoformat(),
        }
        turn["embedding"] = embed(_chat_embed_text(turn))
        append_chat_turn(turn)

    return _ClosingStream(gen(), "text/plain")


@app.get("/chat")
def get_chat():
    messages = [_strip_embedding(m) for m in load_file(CHAT_FILE)]
    for m in messages:
        if isinstance(m.get("safety"), dict):
            m["safety"] = with_current_lines(m["safety"])
    return {"messages": messages}


@app.delete("/chat")
def clear_chat():
    with file_lock(CHAT_FILE):
        save_file(CHAT_FILE, [])
    return {"status": "cleared"}


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def _entry_date(e: dict) -> Optional[date]:
    try:
        return datetime.fromisoformat(e["timestamp"]).date()
    except Exception:
        return None

def compute_streak(entries: List[dict]) -> Dict[str, int]:
    days = sorted({d for d in (_entry_date(e) for e in entries) if d}, reverse=True)
    if not days:
        return {"current": 0, "longest": 0}

    today = date.today()
    current = 0
    if days[0] == today or days[0] == today - timedelta(days=1):
        cursor = days[0]
        day_set = set(days)
        while cursor in day_set:
            current += 1
            cursor -= timedelta(days=1)

    longest = 1
    run = 1
    for i in range(1, len(days)):
        if days[i - 1] - days[i] == timedelta(days=1):
            run += 1
            longest = max(longest, run)
        else:
            run = 1
    return {"current": current, "longest": longest}


@app.get("/stats")
def stats():
    entries = load_file(JOURNAL_FILE)
    total_entries = len(entries)
    total_words = sum(e.get("word_count", 0) for e in entries)

    emotion_counts = Counter(e.get("emotion", "neutral") for e in entries if _has_reading(e))
    tag_counts = Counter()
    for e in entries:
        for t in e.get("tags", []):
            tag_counts[t] += 1

    today = date.today()
    by_day = defaultdict(int)
    words_by_day = defaultdict(int)
    mood_by_day = defaultdict(list)
    for e in entries:
        d = _entry_date(e)
        if not d: continue
        delta = (today - d).days
        if 0 <= delta <= 29:
            by_day[d.isoformat()] += 1
            words_by_day[d.isoformat()] += e.get("word_count", 0)
            intensity = e.get("intensity")
            if isinstance(intensity, (int, float)) and _has_reading(e):
                mood_by_day[d.isoformat()].append(intensity)

    daily = []
    for i in range(29, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        intensities = mood_by_day.get(d, [])
        daily.append({
            "date": d,
            "count": by_day.get(d, 0),
            "words": words_by_day.get(d, 0),
            "avg_intensity": round(sum(intensities) / len(intensities), 2) if intensities else None,
        })

    # Year heatmap (up to 365 days)
    heatmap = []
    heat_day = defaultdict(int)
    for e in entries:
        d = _entry_date(e)
        if not d: continue
        if (today - d).days <= 365:
            heat_day[d.isoformat()] += 1
    for i in range(365, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        heatmap.append({"date": d, "count": heat_day.get(d, 0)})

    streak = compute_streak(entries)

    return {
        "total_entries": total_entries,
        "total_words": total_words,
        "avg_words": round(total_words / total_entries, 1) if total_entries else 0,
        "streak_current": streak["current"],
        "streak_longest": streak["longest"],
        "emotions": emotion_counts.most_common(),
        "top_tags": tag_counts.most_common(20),
        "daily": daily,
        "heatmap": heatmap,
    }


@app.get("/analyze")
def analyze_all():
    entries = load_file(JOURNAL_FILE)
    if not entries:
        return {"result": "No entries yet. Write a few and I'll surface patterns."}

    recent = sorted(entries, key=lambda e: e.get("timestamp", ""), reverse=True)[:40]
    combined = "\n\n".join(
        f"[{e.get('timestamp','')[:10]}] {e.get('summary') or e.get('text','')[:300]}"
        for e in recent
    )

    prompt = f"""Analyze these journal entries as a sharp, caring personal coach.
Write in second person. Be specific — name actual themes, not vague abstractions.
Avoid generic advice. Every sentence should feel like it could only be written for this person.

Structure your response with these four sections (use **bold** headers):
**Emotional arc** — how the mood and tone has shifted over this period (2 sentences)
**What keeps coming up** — 2-3 specific recurring themes or tensions (2-3 sentences)
**The thing you're not naming** — a blind spot, avoidance pattern, or unspoken need you notice (2 sentences)
**One honest suggestion** — one concrete, actionable thing worth trying this week (1-2 sentences)

Entries:
{combined}
"""
    return {"result": _ai_text(call_llama(prompt, temperature=0.6))}


@app.get("/weekly-review")
def weekly_review():
    entries = load_file(JOURNAL_FILE)
    cutoff = datetime.now() - timedelta(days=7)
    week = [e for e in entries
            if _safe_dt(e.get("timestamp")) and _safe_dt(e["timestamp"]) >= cutoff]
    if not week:
        return {"result": "No entries in the last 7 days."}

    combined = "\n\n".join(
        f"[{e['timestamp'][:10]}] ({e.get('emotion','?')}) {e.get('text','')[:400]}"
        for e in week
    )
    prompt = f"""Write a sharp, personal weekly review from these 7-day journal entries.
Second person. Warm but direct — no fluff, no filler.

Use these sections (bold headers):
**The week in one sentence** — capture the emotional texture honestly
**What gave you energy** — a specific moment, interaction, or choice that worked
**What drained you** — a pattern, situation, or habit that cost you
**One thing to carry forward** — a micro-commitment for next week, concrete and small

Entries:
{combined}
"""
    return {"result": _ai_text(call_llama(prompt, temperature=0.6))}


@app.get("/monthly-review")
def monthly_review():
    entries = load_file(JOURNAL_FILE)
    cutoff = datetime.now() - timedelta(days=30)
    month = [e for e in entries
             if _safe_dt(e.get("timestamp")) and _safe_dt(e["timestamp"]) >= cutoff]
    if not month:
        return {"result": "No entries in the last 30 days."}

    summaries = "\n".join(
        f"- [{e['timestamp'][:10]}] ({e.get('emotion','?')}/10={e.get('intensity','?')}) {e.get('summary') or e.get('text','')[:160]}"
        for e in month
    )

    prompt = f"""Write a rich monthly review from these 30-day journal summaries.
Second person. Be a thoughtful coach — specific, honest, forward-looking.

Sections (bold headers, 2-3 sentences each):
**The arc of this month** — what was the underlying current beneath the surface events?
**What you actually learned** — name 1-2 real insights, not just observations
**What kept costing you** — patterns, habits, or circumstances that drained you
**What quietly nourished you** — what gave you life, even unexpectedly
**Your one intention for next month** — one focused commitment, written as a personal promise

Journal summaries:
{summaries}
"""
    return {"result": _ai_text(call_llama(prompt, temperature=0.6))}


@app.get("/reflect/{entry_id}")
def reflect(entry_id: str):
    entries = load_file(JOURNAL_FILE)
    entry = next((e for e in entries if e["id"] == entry_id), None)
    if not entry:
        raise HTTPException(404, "Entry not found")
    prompt = f"""Read this journal entry. Write exactly 3 follow-up questions the author could sit with.

Each question must:
- Be a single sentence, under 18 words.
- Point at something specific from what they wrote — not a generic prompt.
- Avoid therapy-speak ("how did that make you feel", "what's coming up for you").
- Open, not leading — don't smuggle in an answer.

Pick three different angles from this list:
  1) What's underneath this — what they didn't quite say.
  2) What this entry says about a pattern they may or may not see.
  3) The next small concrete thing they could do or notice.

Return ONLY the three questions, one per line. No numbering. No preamble.

Entry:
\"\"\"{entry['text']}\"\"\"
"""
    raw = call_llama(prompt, temperature=0.7)
    if _ai_failed(raw):
        return {"questions": [], "error": AI_UNAVAILABLE_TEXT}
    questions = [q.strip("-•* ").strip() for q in raw.splitlines() if q.strip()][:3]
    return {"questions": questions}


class ReflectAnswers(BaseModel):
    answers: List[dict]


@app.post("/reflect/{entry_id}/answers")
def save_reflect_answers(entry_id: str, body: ReflectAnswers):
    with file_lock(JOURNAL_FILE):
        entries = load_file(JOURNAL_FILE)
        for e in entries:
            if e["id"] == entry_id:
                e["reflections"] = body.answers
                save_file(JOURNAL_FILE, entries)
                return {"status": "saved"}
    raise HTTPException(404, "Entry not found")


@app.get("/connections/{entry_id}")
def connections(entry_id: str, k: int = 4):
    entries = load_file(JOURNAL_FILE)
    entry = next((e for e in entries if e["id"] == entry_id), None)
    if not entry:
        raise HTTPException(404, "Entry not found")
    others = [e for e in entries if e["id"] != entry_id]
    seed = " ".join([entry.get("text", ""), " ".join(entry.get("tags", [])),
                     " ".join(entry.get("themes", []))])
    tokens = tokenize(seed)
    scored = [(score_entry(e, tokens), e) for e in others]
    scored.sort(key=lambda x: x[0], reverse=True)
    related = [
        {
            "id": e["id"],
            "title": e.get("title") or e.get("summary") or "",
            "date": e.get("timestamp", "")[:10],
            "emotion": e.get("emotion", "neutral"),
            "score": round(s, 2),
        }
        for s, e in scored if s > 0
    ][:k]
    return {"related": related}


_COLD_START_PROMPTS = [
    "What's on your mind right now, no filter?",
    "If you only got one sentence today, what would it be?",
    "What did today actually feel like — not what you'd say if asked, but the truth?",
    "What's the thing you keep almost writing about but don't?",
    "Where did your attention go today that surprised you?",
]


@app.get("/prompt")
def get_prompt():
    entries = load_file(JOURNAL_FILE)
    if not entries:
        # Random rotation so reopening the app doesn't show the same opener every time.
        return {"prompt": random.choice(_COLD_START_PROMPTS)}

    recent = sorted(entries, key=lambda e: e.get("timestamp", ""), reverse=True)[:6]
    context_lines = []
    for e in recent:
        ts = (e.get("timestamp") or "")[:10]
        emo = e.get("emotion", "?")
        intensity = e.get("intensity")
        themes = ", ".join((e.get("themes") or [])[:3]) or "—"
        snippet = (e.get("summary") or e.get("text", ""))[:140].replace("\n", " ").strip()
        context_lines.append(f"- [{ts}] {emo}/{intensity} · themes: {themes} · {snippet}")
    context = "\n".join(context_lines)

    # Mode rotates each call so the user doesn't get the same flavour two days running.
    modes = [
        ("present", "Anchor in something they wrote in the last 3 days — invite them to look again, not summarise it back."),
        ("tension", "Name a tension or contradiction visible across the entries and ask them to sit with one side of it."),
        ("absence", "Point at something they keep almost saying but haven't — ask the question they're circling."),
        ("forward", "Look at what they want and ask one specific question about the next small step."),
    ]
    mode_label, mode_rule = random.choice(modes)

    prompt = f"""You write one journaling prompt for this specific person. Their recent entries:

{context}

Write ONE prompt — a single sentence, ≤ 22 words.
Mode for this prompt: {mode_label} — {mode_rule}

Hard rules:
- Personal and concrete. Not generic. Not therapeutic-speak.
- Don't quote them directly. Don't name people from their entries.
- Don't include the word "journal", "reflect", or "today" unless they actually fit.
- No preamble. No quotes around it. Just the sentence."""
    out = call_llama(prompt, temperature=0.92)
    out = "" if _ai_failed(out) else out.strip().strip('"').strip("`").strip()
    out = out.splitlines()[0].strip(" -•") if out else random.choice(_COLD_START_PROMPTS)
    # Final safety: if the model produced something obviously wrong (too long / starts with 'Here'),
    # fall back to a generic opener rather than ship gibberish.
    if len(out) > 240 or out.lower().startswith(("here is", "here's", "prompt:", "sure")):
        out = random.choice(_COLD_START_PROMPTS)
    return {"prompt": out}


# ---------------------------------------------------------------------------
# Anniversary / time-shifted surfacing
# ---------------------------------------------------------------------------
# Pull a window of entries from ±N days around a target date, compare against
# a matching recent window, and (optionally) ask the LLM to write a "then vs
# now" reflection. Used by the Write view's surfacing card.

def _window_around(entries: List[dict], target: datetime,
                   spread_days: int = 6) -> List[dict]:
    lo = target - timedelta(days=spread_days)
    hi = target + timedelta(days=spread_days)
    out = []
    for e in entries:
        dt = _safe_dt(e.get("timestamp"))
        if dt and lo <= dt <= hi:
            out.append(e)
    out.sort(key=lambda e: e.get("timestamp", ""))
    return out


def _summarize_window(entries: List[dict]) -> dict:
    """Compact stats for one window — top emotion / tags / themes, avg
    intensity, representative excerpts."""
    if not entries:
        return {"count": 0}
    emotions = Counter()
    tags = Counter()
    themes = Counter()
    intensities = []
    for e in entries:
        if _has_reading(e):
            emotions[(e.get("emotion") or "neutral").lower()] += 1
        for t in e.get("tags", []) or []:
            tags[str(t).lower()] += 1
        for t in e.get("themes", []) or []:
            themes[str(t).lower()] += 1
        if isinstance(e.get("intensity"), (int, float)) and _has_reading(e):
            intensities.append(float(e["intensity"]))
    avg_intensity = round(sum(intensities) / len(intensities), 2) if intensities else None
    excerpts = [{
        "id": e["id"], "short": e["id"][:8],
        "date": (e.get("timestamp") or "")[:10],
        "emotion": e.get("emotion", "neutral"),
        "intensity": e.get("intensity"),
        "title": e.get("title") or e.get("summary") or "",
        "summary": (e.get("summary") or e.get("text", ""))[:200],
    } for e in entries[-3:]]
    return {
        "count": len(entries),
        "avg_intensity": avg_intensity,
        "top_emotion": emotions.most_common(1)[0] if emotions else None,
        "emotions": emotions.most_common(5),
        "tags": tags.most_common(5),
        "themes": themes.most_common(5),
        "excerpts": excerpts,
    }


@app.get("/anniversary")
def anniversary(days: int = 30, spread: int = 6, with_reflection: bool = True):
    """Then-vs-now comparison surfacing.

    - `days`: how far back to look (default 30 = one month ago)
    - `spread`: half-width of the comparison window in days (default 6)
    - `with_reflection`: include the LLM-written 'then vs now' card

    Returns side-by-side stats for both windows plus an LLM reflection
    grounded in cited entry IDs.
    """
    entries = load_file(JOURNAL_FILE)
    if not entries:
        return {"available": False, "reason": "no entries yet"}

    now = datetime.now()
    target = now - timedelta(days=max(1, days))

    then_window = _window_around(entries, target, spread)
    now_window  = _window_around(entries, now,    spread)

    if not then_window:
        return {
            "available": False,
            "reason": f"no entries within {spread} days of {target.date().isoformat()}",
            "days": days, "spread": spread,
        }

    then_summary = _summarize_window(then_window)
    now_summary  = _summarize_window(now_window)

    reflection_text = ""
    reflection_citations: List[dict] = []
    if with_reflection and len(then_window) + len(now_window) >= 3:
        by_id = {e["id"]: e for e in entries}

        def _lines(window: List[dict]) -> str:
            out = []
            for e in window[-8:]:
                snippet = (e.get("summary") or e.get("text", ""))[:200].replace("\n", " ").strip()
                out.append(
                    f"[id={e['id'][:8]} | {(e.get('timestamp') or '')[:10]} | "
                    f"emotion={e.get('emotion','?')}/{e.get('intensity',5)}] {snippet}"
                )
            return "\n".join(out) if out else "(nothing in window)"

        period_label = "a month ago" if days == 30 else (
            "a year ago" if days == 365 else f"{days} days ago"
        )

        schema = (
            '{\n'
            '  "same":      "1 sentence — what is unchanged. Cite [id8].",\n'
            '  "shifted":   "1 sentence — what is actually different. Cite [id8].",\n'
            '  "avoiding":  "1 sentence — what is still being avoided. Cite [id8].",\n'
            '  "becoming":  "1 short sentence — direction they are moving in"\n'
            '}'
        )
        system = (
            "You are an honest pattern observer for a personal journal. "
            "Write a short, grounded then-vs-now reflection. Every claim that "
            "names a fact must cite an 8-char entry id from the brackets. "
            "Don't moralise; don't motivate. Output strict JSON only."
        )
        prompt = f"""Compare the user's life {period_label} versus right now.

THEN window (around {target.date().isoformat()}):
{_lines(then_window)}

NOW window (around {now.date().isoformat()}):
{_lines(now_window)}

Rules:
- Each of "same", "shifted", "avoiding" should reference at least one [id8] from the windows above.
- Be specific. Quote their framing where you can.
- "becoming" should describe direction, not destination, no citation needed.

Schema (JSON exactly, no fences):
{schema}
"""
        raw = call_llama(prompt, system=system, temperature=0.4, timeout=180)
        obj = _model_json(raw)
        reflection_text = {
            "same":     str(obj.get("same", "")).strip()[:400],
            "shifted":  str(obj.get("shifted", "")).strip()[:400],
            "avoiding": str(obj.get("avoiding", "")).strip()[:400],
            "becoming": str(obj.get("becoming", "")).strip()[:400],
        }
        # Resolve every [id8] referenced in the reflection back to a citation pill
        cited = set()
        for s in reflection_text.values():
            for m in re.findall(r"\[([a-z0-9]{4,8})\]", s):
                cited.add(m)
        reflection_citations = _enrich_evidence(list(cited), by_id)

    return {
        "available": True,
        "days": days,
        "spread": spread,
        "then": {"date_center": target.date().isoformat(), **then_summary},
        "now":  {"date_center": now.date().isoformat(), **now_summary},
        # An empty or failed reflection is left out rather than shown as blank sections.
        "reflection": reflection_text if reflection_text and any(reflection_text.values()) else None,
        "reflection_citations": reflection_citations,
    }



@app.get("/search")
def search(q: str):
    entries = load_file(JOURNAL_FILE)
    tokens = tokenize(q)
    if not tokens:
        return {"results": []}
    scored = [(score_entry(e, tokens), e) for e in entries]
    scored.sort(key=lambda x: x[0], reverse=True)
    results = [e for s, e in scored if s > 0][:25]
    return {"results": results}


@app.get("/export", response_class=PlainTextResponse)
def export_markdown():
    entries = load_file(JOURNAL_FILE)
    entries.sort(key=lambda e: e.get("timestamp", ""))
    lines = ["# Innerbloom — Journal Export\n"]
    for e in entries:
        d = e.get("timestamp", "")[:10]
        title = e.get("title", "") or e.get("summary", "")
        lines.append(f"## {d} — {title}\n")
        meta = []
        if e.get("emotion"): meta.append(f"**Emotion:** {e['emotion']}")
        if e.get("intensity") is not None: meta.append(f"**Intensity:** {e['intensity']}/10")
        if e.get("tags"): meta.append(f"**Tags:** {', '.join(e['tags'])}")
        if meta: lines.append(" · ".join(meta) + "\n")
        lines.append((e.get("text", "") + "\n").rstrip() + "\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# (Grow / goals endpoints were removed — no UI consumed them. If goal-tracking
# returns, both the data file and the routes should come back together.)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Spotify integration (OAuth PKCE + audio-feature mood correlation)
# ---------------------------------------------------------------------------

SPOTIFY_SCOPES = (
    "user-read-recently-played user-top-read user-read-playback-position "
    "user-library-read user-read-email"
)

def load_spotify():
    return load_file(SPOTIFY_FILE, default={})

def save_spotify(data):
    save_file(SPOTIFY_FILE, data)

def spotify_authed() -> Optional[dict]:
    cfg = load_spotify()
    if not cfg.get("access_token"):
        return None
    # Refresh if expired
    if cfg.get("expires_at", 0) < time.time() + 30:
        cfg = refresh_spotify_token(cfg)
        if not cfg:
            return None
    return cfg

def refresh_spotify_token(cfg: dict) -> Optional[dict]:
    try:
        r = requests.post(
            "https://accounts.spotify.com/api/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": cfg.get("refresh_token"),
                "client_id": cfg.get("client_id"),
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=20,
        )
        if r.status_code != 200:
            return None
        tok = r.json()
        cfg["access_token"] = tok["access_token"]
        cfg["expires_at"] = time.time() + tok.get("expires_in", 3600)
        if tok.get("refresh_token"):
            cfg["refresh_token"] = tok["refresh_token"]
        save_spotify(cfg)
        return cfg
    except Exception:
        return None

def spotify_get(cfg: dict, path: str, params: dict = None) -> dict:
    r = requests.get(
        f"https://api.spotify.com/v1{path}",
        headers={"Authorization": f"Bearer {cfg['access_token']}"},
        params=params or {},
        timeout=20,
    )
    if r.status_code == 401:
        cfg = refresh_spotify_token(cfg)
        if not cfg:
            raise HTTPException(401, "Spotify auth expired")
        r = requests.get(
            f"https://api.spotify.com/v1{path}",
            headers={"Authorization": f"Bearer {cfg['access_token']}"},
            params=params or {}, timeout=20,
        )
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.text[:200])
    return r.json()


@app.get("/spotify/status")
def spotify_status():
    cfg = load_spotify()
    connected = bool(cfg.get("access_token"))
    info = {
        "connected": connected,
        "has_client_id": bool(cfg.get("client_id")),
        "client_id": cfg.get("client_id", ""),
        "redirect_uri": cfg.get("redirect_uri", ""),
        "scopes": SPOTIFY_SCOPES,
    }
    if connected:
        info["user"] = cfg.get("user")
    return info


@app.post("/spotify/config")
def spotify_config(body: SpotifyConfig):
    cfg = load_spotify()
    cfg["client_id"] = body.client_id.strip()
    cfg["redirect_uri"] = body.redirect_uri.strip()
    save_spotify(cfg)
    return {"status": "saved", "scopes": SPOTIFY_SCOPES}


@app.post("/spotify/exchange")
def spotify_exchange(body: SpotifyExchange):
    cfg = load_spotify()
    if not cfg.get("client_id"):
        raise HTTPException(400, "Set client_id first via /spotify/config")
    try:
        r = requests.post(
            "https://accounts.spotify.com/api/token",
            data={
                "grant_type": "authorization_code",
                "code": body.code,
                "redirect_uri": body.redirect_uri,
                "client_id": cfg["client_id"],
                "code_verifier": body.code_verifier,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=20,
        )
        if r.status_code != 200:
            raise HTTPException(400, f"Spotify token exchange failed: {r.text[:200]}")
        tok = r.json()
        cfg.update({
            "access_token": tok["access_token"],
            "refresh_token": tok.get("refresh_token"),
            "expires_at": time.time() + tok.get("expires_in", 3600),
            "scope": tok.get("scope"),
        })
        # Fetch user profile for display
        try:
            me = spotify_get(cfg, "/me")
            cfg["user"] = {
                "id": me.get("id"),
                "display_name": me.get("display_name"),
                "email": me.get("email"),
                "image": (me.get("images") or [{}])[0].get("url"),
            }
        except Exception:
            pass
        save_spotify(cfg)
        return {"status": "connected", "user": cfg.get("user")}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Exchange error: {e}")


@app.post("/spotify/disconnect")
def spotify_disconnect():
    cfg = load_spotify()
    for k in ["access_token", "refresh_token", "expires_at", "user", "scope"]:
        cfg.pop(k, None)
    save_spotify(cfg)
    return {"status": "disconnected"}


@app.get("/spotify/recent")
def spotify_recent(limit: int = 50):
    cfg = spotify_authed()
    if not cfg:
        raise HTTPException(401, "Not connected to Spotify")
    data = spotify_get(cfg, "/me/player/recently-played", {"limit": min(limit, 50)})
    items = data.get("items", [])
    tracks = [{
        "id": it["track"]["id"],
        "name": it["track"]["name"],
        "artist": ", ".join(a["name"] for a in it["track"]["artists"]),
        "album": it["track"]["album"]["name"],
        "image": (it["track"]["album"].get("images") or [{}])[0].get("url"),
        "played_at": it.get("played_at"),
        "duration_ms": it["track"].get("duration_ms"),
        "popularity": it["track"].get("popularity"),
    } for it in items if it.get("track")]
    return {"tracks": tracks}


@app.get("/spotify/top")
def spotify_top(kind: str = "tracks", time_range: str = "short_term", limit: int = 20):
    cfg = spotify_authed()
    if not cfg:
        raise HTTPException(401, "Not connected to Spotify")
    if kind not in ("tracks", "artists"):
        raise HTTPException(400, "kind must be tracks or artists")
    data = spotify_get(cfg, f"/me/top/{kind}", {"time_range": time_range, "limit": min(limit, 50)})
    items = data.get("items", [])
    if kind == "tracks":
        out = [{
            "id": t["id"],
            "name": t["name"],
            "artist": ", ".join(a["name"] for a in t["artists"]),
            "image": (t["album"].get("images") or [{}])[0].get("url"),
            "popularity": t.get("popularity"),
        } for t in items]
    else:
        out = [{
            "id": a["id"],
            "name": a["name"],
            "genres": a.get("genres", []),
            "image": (a.get("images") or [{}])[0].get("url"),
            "popularity": a.get("popularity"),
        } for a in items]
    return {kind: out}


@app.get("/spotify/listening-pattern")
def spotify_listening_pattern():
    """Listening counts by hour-of-day and day-of-week + top genres from top artists."""
    cfg = spotify_authed()
    if not cfg:
        raise HTTPException(401, "Not connected to Spotify")

    # Recently played for time-of-day pattern
    recent = spotify_get(cfg, "/me/player/recently-played", {"limit": 50}).get("items", [])
    by_hour = [0] * 24
    by_dow = [0] * 7  # Mon=0
    for item in recent:
        ts = item.get("played_at")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            by_hour[dt.hour] += 1
            by_dow[dt.weekday()] += 1
        except Exception:
            continue

    # Top genres from top artists
    artists = spotify_get(cfg, "/me/top/artists", {"time_range": "medium_term", "limit": 50}).get("items", [])
    genre_counts = Counter()
    for a in artists:
        for g in a.get("genres", []):
            genre_counts[g] += 1

    # Total listening minutes (from recently played) — rough since each track played once
    total_minutes = round(sum((it.get("track", {}).get("duration_ms", 0) or 0) for it in recent) / 60000)

    return {
        "by_hour": by_hour,
        "by_dow": by_dow,
        "top_genres": genre_counts.most_common(8),
        "total_minutes_recent": total_minutes,
        "tracks_analysed": len(recent),
    }


# ---------------------------------------------------------------------------
# Genre → mood mapping.
#
# Spotify deprecated /audio-features for new apps in Nov 2024, so we can't ask
# them for valence/energy any more. But every artist still ships genre tags,
# and genres carry pretty consistent mood signatures. Each entry is
# (valence, energy) on [0,1]² — valence = positivity (sad→happy),
# energy = intensity (mellow→intense). Tuned by hand from public listener
# studies; not gospel, but defensible.
#
# Match strategy: substring match against the genre string. "lo-fi indie pop"
# would match the "lo-fi" and "indie" and "pop" entries; we average the hits.
# ---------------------------------------------------------------------------

GENRE_MOOD = {
    # high valence, high energy
    "pop":            (0.78, 0.72),
    "dance":          (0.80, 0.85),
    "edm":            (0.72, 0.88),
    "house":          (0.74, 0.82),
    "disco":          (0.85, 0.80),
    "funk":           (0.82, 0.75),
    "afrobeat":       (0.82, 0.78),
    "afrobeats":      (0.82, 0.78),
    "reggaeton":      (0.78, 0.80),
    "latin":          (0.78, 0.70),
    "k-pop":          (0.78, 0.78),
    "j-pop":          (0.72, 0.70),
    "punjabi":        (0.78, 0.74),
    "bollywood":      (0.72, 0.68),
    "filmi":          (0.70, 0.66),

    # high valence, moderate energy
    "indie pop":      (0.65, 0.55),
    "synth-pop":      (0.62, 0.62),
    "soft rock":      (0.55, 0.45),
    "soul":           (0.58, 0.55),
    "r&b":            (0.55, 0.55),
    "neo soul":       (0.55, 0.50),
    "jazz":           (0.50, 0.40),
    "bossa nova":     (0.65, 0.40),

    # moderate
    "rock":           (0.55, 0.72),
    "alternative":    (0.45, 0.65),
    "alt rock":       (0.45, 0.65),
    "alternative rock":(0.45, 0.65),
    "garage":         (0.50, 0.78),
    "blues":          (0.40, 0.55),
    "country":        (0.55, 0.55),
    "folk":           (0.50, 0.40),

    # low valence, high energy
    "metal":          (0.35, 0.90),
    "punk":           (0.40, 0.85),
    "hardcore":       (0.30, 0.92),
    "trap":           (0.45, 0.78),
    "drill":          (0.30, 0.82),
    "hip hop":        (0.50, 0.70),
    "hip-hop":        (0.50, 0.70),
    "rap":            (0.50, 0.72),
    "grunge":         (0.30, 0.72),

    # low valence, low energy
    "sad":            (0.20, 0.30),
    "lo-fi":          (0.45, 0.30),
    "lofi":           (0.45, 0.30),
    "chillhop":       (0.50, 0.35),
    "indie folk":     (0.45, 0.35),
    "singer-songwriter":(0.40, 0.40),
    "shoegaze":       (0.35, 0.55),
    "dream pop":      (0.50, 0.40),
    "ambient":        (0.50, 0.20),
    "classical":      (0.55, 0.35),
    "piano":          (0.55, 0.30),
    "neoclassical":   (0.50, 0.30),
    "post-rock":      (0.40, 0.60),
    "emo":            (0.30, 0.65),

    # textural / catchall
    "acoustic":       (0.55, 0.35),
    "chill":          (0.60, 0.35),
    "indie":          (0.55, 0.55),
    "instrumental":   (0.55, 0.35),
    "electronic":     (0.55, 0.65),
}


def _mood_from_genres(genres: List[str]) -> Optional[tuple]:
    """Average the (valence, energy) hits across a track's genres. Returns
    None if no genres match the table — caller decides what to do."""
    if not genres:
        return None
    hits = []
    for g in genres:
        gl = (g or "").lower()
        for key, vec in GENRE_MOOD.items():
            if key in gl:
                hits.append(vec)
    if not hits:
        return None
    v = sum(h[0] for h in hits) / len(hits)
    e = sum(h[1] for h in hits) / len(hits)
    return round(v, 3), round(e, 3)


def _mood_quadrant_label(valence: float, energy: float) -> str:
    """Plain-English label for any (v,e) point. Russell circumplex
    territory — happy/energetic top-right, sad/mellow bottom-left."""
    v_hi = valence >= 0.55
    e_hi = energy >= 0.55
    if v_hi and e_hi:    return "Happy & energetic"
    if v_hi and not e_hi: return "Calm & content"
    if not v_hi and e_hi: return "Tense & intense"
    return "Mellow & melancholic"


@app.get("/spotify/genre-mood")
def spotify_genre_mood():
    """
    Replacement for the deprecated /audio-features path.

    Maps each recently-played track to a (valence, energy) point via its
    artist genres, aggregates per day, returns:
      - a 30-day time series so the music chart still works
      - a per-track list so we can plot a 2-D mood scatter
      - per-day quadrant counts so we can show "what mood you were in"
      - a single weighted-average point so the user gets a one-glance read

    Returns 200 with `enriched_share` so the UI can warn if our genre table
    matched too few tracks (e.g. when artists have no genre tags at all).
    """
    cfg = spotify_authed()
    if not cfg:
        raise HTTPException(401, "Not connected to Spotify")

    # 1) Pull recent plays (50 max from Spotify)
    recent = spotify_get(cfg, "/me/player/recently-played", {"limit": 50}).get("items", [])
    if not recent:
        return {"tracks": [], "points": [], "quadrants": {}, "enriched_share": 0.0}

    # 2) Collect unique artist IDs to fetch genres in bulk
    artist_ids: List[str] = []
    seen_artists = set()
    plays: List[dict] = []
    for it in recent:
        tr = it.get("track")
        if not tr:
            continue
        primary_artist = (tr.get("artists") or [{}])[0]
        aid = primary_artist.get("id")
        if aid and aid not in seen_artists:
            seen_artists.add(aid)
            artist_ids.append(aid)
        plays.append({
            "track_id": tr.get("id"),
            "name": tr.get("name") or "",
            "artist_id": aid,
            "artist": ", ".join(a["name"] for a in tr.get("artists", []) if a.get("name")),
            "image": (tr.get("album", {}).get("images") or [{}])[0].get("url"),
            "played_at": it.get("played_at"),
            "duration_ms": tr.get("duration_ms"),
            "popularity": tr.get("popularity"),
        })

    # 3) Bulk-fetch genres (Spotify lets us pull up to 50 artists at once)
    artist_genres: Dict[str, List[str]] = {}
    for i in range(0, len(artist_ids), 50):
        batch = artist_ids[i:i + 50]
        try:
            data = spotify_get(cfg, "/artists", {"ids": ",".join(batch)})
        except HTTPException:
            continue
        for a in data.get("artists", []) or []:
            if a and a.get("id"):
                artist_genres[a["id"]] = a.get("genres") or []

    # 4) Score each track via its primary artist's genres
    tracks_out: List[dict] = []
    enriched = 0
    for p in plays:
        genres = artist_genres.get(p["artist_id"], [])
        mood = _mood_from_genres(genres)
        if mood:
            v, e = mood
            enriched += 1
        else:
            v = e = None
        tracks_out.append({
            "track_id": p["track_id"],
            "name": p["name"],
            "artist": p["artist"],
            "image": p["image"],
            "played_at": p["played_at"],
            "genres": genres[:4],
            "valence": v,
            "energy": e,
            "quadrant": _mood_quadrant_label(v, e) if (v is not None and e is not None) else None,
        })

    enriched_share = round(enriched / len(plays), 3) if plays else 0.0

    # 5) Per-day rollup (30-day window, oldest-first to match other charts)
    journal = load_file(JOURNAL_FILE)
    j_by_day: Dict[str, List[float]] = defaultdict(list)
    for e in journal:
        ts = _safe_dt(e.get("timestamp"))
        if not ts:
            continue
        if e.get("intensity") is not None and _has_reading(e):
            j_by_day[ts.date().isoformat()].append(e["intensity"])

    day_buckets: Dict[str, List[tuple]] = defaultdict(list)
    for t in tracks_out:
        if t["valence"] is None or not t["played_at"]:
            continue
        d = t["played_at"][:10]
        day_buckets[d].append((t["valence"], t["energy"]))

    points: List[dict] = []
    today = date.today()
    for i in range(29, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        bucket = day_buckets.get(d, [])
        if bucket:
            avg_v = round(sum(b[0] for b in bucket) / len(bucket), 3)
            avg_e = round(sum(b[1] for b in bucket) / len(bucket), 3)
        else:
            avg_v = avg_e = None
        j = j_by_day.get(d, [])
        points.append({
            "date": d,
            "valence": avg_v,
            "energy": avg_e,
            "plays": len(bucket),
            "journal_intensity": round(sum(j) / len(j), 2) if j else None,
        })

    # 6) Quadrant histogram across the 50 plays
    quadrants = Counter()
    for t in tracks_out:
        if t["quadrant"]:
            quadrants[t["quadrant"]] += 1
    quad_total = sum(quadrants.values()) or 1

    # 7) Single centroid for "your music mood right now"
    val_list = [t["valence"] for t in tracks_out if t["valence"] is not None]
    en_list = [t["energy"] for t in tracks_out if t["energy"] is not None]
    centroid = None
    if val_list:
        cv = sum(val_list) / len(val_list)
        ce = sum(en_list) / len(en_list)
        centroid = {
            "valence": round(cv, 3),
            "energy": round(ce, 3),
            "label": _mood_quadrant_label(cv, ce),
        }

    # 8) Discovered genres — even when none map to mood, the user wants to
    # see what Spotify thinks they're listening to. Counter across all
    # primary artists.
    genre_counter = Counter()
    for ag in artist_genres.values():
        for g in ag:
            genre_counter[g] += 1
    discovered_genres = [
        {"name": g, "count": c} for g, c in genre_counter.most_common(12)
    ]

    # 9) Top artists by play count (always works, no genres needed).
    #    Each gets enriched with the journal mood on the days they played
    #    that artist — the genuinely useful crossover this page can show.
    artist_counter = Counter()
    artist_meta: Dict[str, dict] = {}
    artist_dates: Dict[str, set] = defaultdict(set)  # name → set of YYYY-MM-DD
    for p in plays:
        a = (p.get("artist") or "").split(",")[0].strip()
        if a:
            artist_counter[a] += 1
            if a not in artist_meta:
                artist_meta[a] = {"name": a, "image": p.get("image")}
            d = (p.get("played_at") or "")[:10]
            if d:
                artist_dates[a].add(d)

    # Journal data once
    _journal = load_file(JOURNAL_FILE)
    _by_day_emo: Dict[str, Counter] = defaultdict(Counter)
    _by_day_int: Dict[str, List[float]] = defaultdict(list)
    for e in _journal:
        ts = _safe_dt(e.get("timestamp"))
        if not ts or not _has_reading(e):
            continue
        dd = ts.date().isoformat()
        _by_day_emo[dd][(e.get("emotion") or "neutral").lower()] += 1
        try:
            _by_day_int[dd].append(float(e.get("intensity") or 0))
        except Exception:
            pass

    top_artists = []
    for a, c in artist_counter.most_common(10):
        dates = sorted(artist_dates[a])
        # Aggregate journal mood across the days this artist was played
        emo_counter: Counter = Counter()
        intensities: List[float] = []
        for d in dates:
            for emo, ec in (_by_day_emo.get(d) or Counter()).items():
                emo_counter[emo] += ec
            intensities.extend(_by_day_int.get(d, []))
        on_day_emotion = emo_counter.most_common(1)[0][0] if emo_counter else None
        on_day_intensity = round(sum(intensities) / len(intensities), 2) if intensities else None
        top_artists.append({
            **artist_meta[a],
            "plays": c,
            "days_listened": len(dates),
            "first_played": dates[0] if dates else None,
            "last_played": dates[-1] if dates else None,
            "journal_emotion_on_days": on_day_emotion,
            "journal_intensity_on_days": on_day_intensity,
            "overlap_days": sum(1 for d in dates if d in _by_day_emo),
        })

    # 10) Listening window summary — first/last play timestamps
    timestamps = sorted(p.get("played_at") for p in plays if p.get("played_at"))
    listening_window = None
    if timestamps:
        listening_window = {
            "first": timestamps[0],
            "last": timestamps[-1],
            "active_days": len(set((t or "")[:10] for t in timestamps)),
        }

    return {
        "tracks": tracks_out,
        "points": points,
        "centroid": centroid,
        "quadrants": [
            {"label": q, "count": c, "share": round(c / quad_total, 3)}
            for q, c in quadrants.most_common()
        ],
        "enriched_share": enriched_share,
        "play_count": len(plays),
        "discovered_genres": discovered_genres,
        "top_artists": top_artists,
        "listening_window": listening_window,
        "genre_table_size": len(GENRE_MOOD),
    }


def fetch_audio_features(cfg, track_ids: List[str]) -> tuple:
    """Return (features, status) where status is 'ok', 'forbidden' (Spotify
    deprecated /audio-features for new apps in Nov 2024), or 'error'."""
    feats = []
    status = "ok"
    for i in range(0, len(track_ids), 100):
        batch = track_ids[i:i + 100]
        try:
            data = spotify_get(cfg, "/audio-features", {"ids": ",".join(batch)})
            for f in data.get("audio_features", []):
                if f:
                    feats.append(f)
        except HTTPException as he:
            # 401/403/404 typically means the new-app deprecation. Stop trying
            # — the rest of the batches will fail identically.
            if he.status_code in (401, 403, 404):
                status = "forbidden"
                break
            status = "error"
            continue
    if not feats and status == "ok":
        status = "empty"
    return feats, status


def _proxy_features_from_tracks(played: List[dict]) -> Dict[str, dict]:
    """Fallback when /audio-features is unavailable. We can't compute real
    valence/energy without it, but we *can* surface a meaningful 'listening
    signal' from raw metadata: how heavily someone played each day, when
    they listened, and how mainstream the music skews. Returns a per-track
    dict so the aggregator can stay shape-compatible."""
    out = {}
    for p in played:
        pop = p.get("popularity") or 50
        # Map popularity 0..100 → an "obscurity" score (higher = more niche).
        obscurity = round(1.0 - pop / 100.0, 3)
        out[p["id"]] = {"id": p["id"], "popularity": pop, "obscurity": obscurity}
    return out


@app.get("/spotify/mood")
def spotify_mood():
    """
    Aggregate features for recently-played tracks and correlate them with
    journal mood. When Spotify's /audio-features endpoint is unavailable
    (deprecated for new apps Nov 2024), we degrade to a 'listening
    intensity' signal derived from play volume, time-of-day, and popularity
    — the chart stays meaningful instead of going blank.
    """
    cfg = spotify_authed()
    if not cfg:
        raise HTTPException(401, "Not connected to Spotify")

    # 1. Recent tracks (last 50 plays)
    data = spotify_get(cfg, "/me/player/recently-played", {"limit": 50})
    items = data.get("items", [])
    if not items:
        return {"points": [], "summary": "No recent plays found.",
                "degraded": False, "available_metrics": []}

    played = []
    ids = []
    for it in items:
        tr = it.get("track")
        if not tr or not tr.get("id"):
            continue
        played.append({
            "id": tr["id"],
            "name": tr["name"],
            "artist": ", ".join(a["name"] for a in tr["artists"]),
            "played_at": it.get("played_at"),
            "popularity": tr.get("popularity"),
            "duration_ms": tr.get("duration_ms"),
        })
        ids.append(tr["id"])

    feats, status = fetch_audio_features(cfg, ids)
    degraded = status != "ok"
    feat_by_id = {f["id"]: f for f in feats}
    proxy_by_id = _proxy_features_from_tracks(played) if degraded else {}

    available_metrics = (
        ["valence", "energy", "danceability", "tempo"]
        if not degraded else ["plays_per_day", "obscurity", "evening_share"]
    )

    # 2. Aggregate per day
    by_day = defaultdict(list)
    proxy_by_day = defaultdict(list)
    plays_by_day = Counter()
    hour_by_day: Dict[str, List[int]] = defaultdict(list)
    for p in played:
        d = (p.get("played_at") or "")[:10]
        if not d:
            continue
        plays_by_day[d] += 1
        # Track listening hour for the day so we can build an "evening share".
        try:
            hr = datetime.fromisoformat((p["played_at"] or "").replace("Z", "+00:00")).hour
            hour_by_day[d].append(hr)
        except Exception:
            pass
        f = feat_by_id.get(p["id"])
        if f:
            by_day[d].append(f)
        elif degraded:
            pr = proxy_by_id.get(p["id"])
            if pr:
                proxy_by_day[d].append(pr)

    # 3. Journal intensity per day (last 30 days)
    journal = load_file(JOURNAL_FILE)
    j_by_day = defaultdict(list)
    for e in journal:
        ts = _safe_dt(e.get("timestamp"))
        if not ts:
            continue
        d = ts.date().isoformat()
        if e.get("intensity") is not None and _has_reading(e):
            j_by_day[d].append(e["intensity"])

    points = []
    today = date.today()
    for i in range(29, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        day_feats = by_day.get(d, [])
        if day_feats:
            valence = round(sum(f["valence"] for f in day_feats) / len(day_feats), 3)
            energy = round(sum(f["energy"] for f in day_feats) / len(day_feats), 3)
            danceability = round(sum(f["danceability"] for f in day_feats) / len(day_feats), 3)
            tempo = round(sum(f["tempo"] for f in day_feats) / len(day_feats), 1)
        else:
            valence = energy = danceability = tempo = None

        # Proxy signal for the degraded mode — meaningful even without features.
        plays = plays_by_day.get(d, 0)
        proxies = proxy_by_day.get(d, [])
        obscurity = round(sum(p["obscurity"] for p in proxies) / len(proxies), 3) if proxies else None
        hrs = hour_by_day.get(d, [])
        evening_share = round(sum(1 for h in hrs if h >= 18 or h < 5) / len(hrs), 3) if hrs else None

        j_intensities = j_by_day.get(d, [])
        journal_intensity = round(sum(j_intensities) / len(j_intensities), 2) if j_intensities else None
        points.append({
            "date": d,
            "valence": valence,
            "energy": energy,
            "danceability": danceability,
            "tempo": tempo,
            "plays": plays,
            "obscurity": obscurity,
            "evening_share": evening_share,
            "journal_intensity": journal_intensity,
            "play_count": len(day_feats) if day_feats else plays,
        })

    # 4. Overall averages — both real and proxy lines, whichever exist.
    all_val = [p["valence"] for p in points if p["valence"] is not None]
    all_en = [p["energy"] for p in points if p["energy"] is not None]
    all_obs = [p["obscurity"] for p in points if p["obscurity"] is not None]
    avg_valence = round(sum(all_val) / len(all_val), 3) if all_val else None
    avg_energy = round(sum(all_en) / len(all_en), 3) if all_en else None
    avg_obscurity = round(sum(all_obs) / len(all_obs), 3) if all_obs else None

    return {
        "points": points,
        "avg_valence": avg_valence,
        "avg_energy": avg_energy,
        "avg_obscurity": avg_obscurity,
        "play_count": len(played),
        "recent": played[:10],
        "degraded": degraded,
        "audio_features_status": status,
        "available_metrics": available_metrics,
    }


@app.get("/spotify/insight")
def spotify_insight():
    """LLM interpretation of the Spotify ↔ journal correlation."""
    data = spotify_mood()
    points = data.get("points", [])
    val = data.get("avg_valence")
    en = data.get("avg_energy")
    degraded = data.get("degraded")

    if degraded:
        lines = []
        for p in points[-14:]:
            if not (p.get("plays") or p.get("journal_intensity")):
                continue
            lines.append(
                f"- {p['date']}: plays={p.get('plays')}, "
                f"obscurity={p.get('obscurity')}, "
                f"evening_share={p.get('evening_share')}, "
                f"journal_intensity={p.get('journal_intensity')}"
            )
        if not lines:
            return {"insight": "Not enough overlapping data yet. Listen a little and journal a little more.",
                    "degraded": True}
        prompt = f"""You are reading a 14-day window of a person's Spotify listening and journal mood.
Spotify's audio-feature data isn't available for this app, so the signals are:
- plays: how many tracks they listened to that day (volume)
- obscurity: 0 = top-40 mainstream, 1 = obscure; high values often track introspective listening
- evening_share: fraction of plays after 6pm or before 5am (late-night/evening tilt)
- journal_intensity: self/AI rated emotional intensity (1-10)

Write a short, warm reflection (4-6 sentences) for the user in second person:
- Note volume changes and what they might mean (heavy days = avoidance? momentum?)
- Whether obscurity rises on heavier journal days
- Whether evening listening lines up with harder days
- One tiny kind observation
No medical advice. No pathologizing.

Data:
{chr(10).join(lines)}
"""
        return {"insight": _ai_text(call_llama(prompt, temperature=0.5)), "degraded": True}

    # Full audio-features path
    lines = []
    for p in points[-14:]:
        if p["valence"] is None and p["journal_intensity"] is None:
            continue
        lines.append(
            f"- {p['date']}: valence={p['valence']}, energy={p['energy']}, "
            f"plays={p['play_count']}, journal_intensity={p['journal_intensity']}"
        )
    if not lines:
        return {"insight": "Not enough overlapping data yet. Listen a little and journal a little more.",
                "degraded": False}

    prompt = f"""You are analyzing a 14-day window of listening + journal data.
Valence is Spotify's measure of musical positivity (0=sad, 1=happy).
Journal intensity is the writer's self/AI-rated emotional intensity (1-10).

Write a short, warm reflection (4-6 sentences) for the user in second person:
- What does the music mood pattern suggest
- Note any correlation (or lack) with journal intensity — cite specific days
- One tiny, kind observation about what songs may be doing for them
Do not pathologize. No medical advice.

Data:
{chr(10).join(lines)}

Averages: valence={val}, energy={en}.
"""
    return {"insight": _ai_text(call_llama(prompt, temperature=0.5)), "degraded": False}


# ---------------------------------------------------------------------------
# Phase 3 — Insight Engines
#
# These are pattern-detection passes over the journal that produce structured
# findings. Findings are cached in data/insights.json so repeated reads are
# cheap; the user explicitly triggers a recompute.
#
# Engines (built incrementally):
#   - contradictions: stated intentions vs actual behavior
#   - (next) triggers: what tends to precede mood dips
#   - (next) burnout/spiral: rolling time-series rules + LLM verdict
#   - (next) narrative: identity & life-story summary
# ---------------------------------------------------------------------------

def _load_insights() -> dict:
    return load_file(INSIGHTS_FILE, default={})


def _save_insights(data: dict):
    save_file(INSIGHTS_FILE, data)


# The four insight engines run concurrently (see /insights/refresh-all, which
# launches a daemon thread per engine). Each one does a read-modify-write on
# the shared insights.json — without serialising that, two engines finishing
# at once would clobber each other's keys (lost update). This lock makes the
# merge atomic.
INSIGHTS_FILE_LOCK = threading.Lock()


def _with_refresh_note(kind: str, data: dict) -> dict:
    """Say so when the last refresh failed, so an old or empty result is never
    mistaken for a fresh finding."""
    with INSIGHT_STATUS_LOCK:
        failed = INSIGHT_STATUS.get(kind) == "failed"
        err = dict(INSIGHT_LAST_ERROR.get(kind) or {})
    if not failed or not err:
        return data
    note = ("The last refresh couldn't finish because the AI didn't answer in time. "
            + ("This is the previous result." if data.get("generated_at") else "Try refreshing again in a minute."))
    return {**data, "refresh_failed": {"at": err.get("at"), "message": note}}


def _update_insight(key: str, value: dict) -> None:
    """Atomically merge one engine's result into the shared insights cache."""
    with INSIGHTS_FILE_LOCK:
        cache = _load_insights()
        cache[key] = value
        _save_insights(cache)


def _forget_entry_in_insights(entry_id: str) -> None:
    """Drop a deleted entry from cached insights: any insight item citing it
    (it may quote the entry's words) and any reference to it in evidence."""
    short = entry_id[:8]

    def refers(x) -> bool:
        if isinstance(x, dict):
            return x.get("id") == entry_id
        return isinstance(x, str) and x in (entry_id, short)

    def cites(item) -> bool:
        return isinstance(item, dict) and any(
            refers(x) for k, v in item.items()
            if k.startswith("evidence") and isinstance(v, list) for x in v)

    def scrub(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, list):
                    node[k] = ([x for x in v if not refers(x)] if k.startswith("evidence")
                               else [x for x in v if not cites(x)])
                scrub(node[k])
        elif isinstance(node, list):
            for x in node:
                scrub(x)

    with INSIGHTS_FILE_LOCK:
        cache = _load_insights()
        before = json.dumps(cache, sort_keys=True)
        scrub(cache)
        if json.dumps(cache, sort_keys=True) != before:
            _save_insights(cache)


def _entries_for_window(days: int) -> List[dict]:
    """Return journal entries from the last N days, sorted oldest-first."""
    entries = load_file(JOURNAL_FILE)
    cutoff = datetime.now() - timedelta(days=max(7, days))
    window = [e for e in entries
              if _safe_dt(e.get("timestamp")) and _safe_dt(e["timestamp"]) >= cutoff]
    window.sort(key=lambda e: e.get("timestamp", ""))
    if len(window) < 6:
        # Not enough recent — fall back to the most recent 25 regardless of date
        window = sorted(entries, key=lambda e: e.get("timestamp", ""))[-25:]
    return window


def _enrich_evidence(entry_ids: List[str], lookup: Dict[str, dict]) -> List[dict]:
    """Resolve a list of short or full entry IDs into citation-pill payloads."""
    out = []
    seen = set()
    for raw in entry_ids or []:
        if not isinstance(raw, str):
            continue
        rid = raw.strip()
        if not rid or rid in seen:
            continue
        # Match either full ID or 8-char prefix
        match = lookup.get(rid)
        if not match:
            for full_id, e in lookup.items():
                if full_id.startswith(rid) or full_id[:8] == rid:
                    match = e
                    break
        if not match:
            continue
        seen.add(match["id"])
        out.append({
            "id": match["id"],
            "title": match.get("title") or match.get("summary") or "",
            "date": (match.get("timestamp") or "")[:10],
            "emotion": match.get("emotion", "neutral"),
        })
    return out


_INTENTION_MARKERS = (
    # First-person commitments
    "i'll", "i will", "i'm going", "im going", "going to",
    "promised", "want to", "wanted to", "i need to", "need to",
    "should", "have to", "trying to", "planning to",
    "i won't", "no more", "from now on", "starting tomorrow",
    "this week", "this time", "this month",
    "i keep", "tired of", "i'm done", "im done",
    # Third-person paraphrases the LLM sometimes uses
    "he wants", "she wants", "they want", "wants to", "needs to",
    "trying", "promises",
)

# Pattern labels that imply an intention-vs-behavior gap. If the LLM picks
# one of these patterns, we accept the item even if 'stated' doesn't contain
# an explicit verb marker.
_INTENTION_PATTERNS = {
    "intention-drift", "intention drift", "avoidance", "procrastination",
    "people-pleasing", "people pleasing", "overcommitting", "boundaries",
    "self-betrayal", "self betrayal", "self-criticism", "self criticism",
    "perfectionism", "rumination", "overthinking",
}

# Regex that catches actual sentences expressing an intention. Run over each
# entry's text. We yield (entry_id, matched_sentence) so the LLM gets real
# candidates to evaluate, not made-up ones.
_INTENTION_SENTENCE_RX = re.compile(
    r"([^.!?\n]{6,180}?(?:i['’]?ll|i will|i['’]?m going to|going to start|"
    r"promised myself|i won['’]?t|no more|from now on|i need to|want to start|"
    r"trying to|this time i|this week i|i keep|tired of being|i['’]?m done)"
    r"[^.!?\n]{0,180}[.!?])",
    re.IGNORECASE,
)


def _extract_intention_candidates(entries: List[dict], max_per_entry: int = 2) -> List[dict]:
    """Scan each entry for sentences that look like stated intentions.
    Returns a list of {entry_id, date, sentence} so we can feed REAL
    candidates to the LLM rather than letting it invent them."""
    out: List[dict] = []
    for e in entries:
        text = e.get("text") or ""
        if not text:
            continue
        matches = _INTENTION_SENTENCE_RX.findall(text)
        if not matches:
            continue
        for m in matches[:max_per_entry]:
            s = m.strip()
            if 12 <= len(s) <= 260:
                out.append({
                    "entry_id": e["id"][:8],
                    "full_id": e["id"],
                    "date": (e.get("timestamp") or "")[:10],
                    "sentence": s,
                })
    return out

def _word_set(s: str) -> set:
    return set(re.findall(r"[a-z]{3,}", (s or "").lower()))


def _max_evidence_date(evidence: List[dict]) -> str:
    """Return the latest YYYY-MM-DD across evidence pills, for recency sort."""
    return max((e.get("date") or "" for e in evidence), default="")


def _date_to_int(s: str) -> int:
    """Turn YYYY-MM-DD into a sortable int. Missing/bad → 0."""
    try:
        return int((s or "").replace("-", "")[:8])
    except Exception:
        return 0


def compute_contradictions(window_days: int = 60) -> dict:
    """Surface gaps between stated intentions and actual behavior.

    Two-pass approach because a small local model can't be trusted to extract
    intentions reliably — it hallucinates "I'll meditate every morning"
    type lines that never appear in the data.

      1. Python regex scans every entry for sentences containing real
         intention markers. These become CANDIDATES.
      2. The LLM is given those candidates plus a compact list of later
         entries and asked to MATCH any candidate to a contradicting
         entry. Its only job is selection, not invention.

    Output is post-filtered for grounding (must share vocabulary with the
    cited entry) and similarity (stated ≠ behavior).
    """
    window = _entries_for_window(window_days)
    if len(window) < 4:
        return {"items": [], "generated_at": datetime.now().isoformat(),
                "window_days": window_days, "entry_count": len(window),
                "note": "Need a few more entries before contradictions are meaningful."}

    candidates = _extract_intention_candidates(window)
    if not candidates:
        return {"items": [], "generated_at": datetime.now().isoformat(),
                "window_days": window_days, "entry_count": len(window),
                "note": "Couldn't find any clear 'I'll do X' / 'I won't do X' statements in the window. Contradictions need a stated intention to land against."}

    # Compact entry list for the LLM. Cap at the 35 most-recent entries and
    # trim each snippet so the prompt fits inside the model's context plus
    # 240s timeout budget on a small local model.
    recent_window = sorted(window, key=lambda e: e.get("timestamp", ""), reverse=True)[:35]
    recent_window.reverse()  # oldest-first within the slice for chronology
    lines = []
    for e in recent_window:
        snippet = (e.get("summary") or e.get("text", ""))[:130].replace("\n", " ").strip()
        lines.append(
            f"[id={e['id'][:8]} | {(e.get('timestamp') or '')[:10]}] {snippet}"
        )
    journal_block = "\n".join(lines)

    cand_block = "\n".join(
        f"- [id={c['entry_id']} | {c['date']}] \"{c['sentence']}\""
        for c in candidates[:18]
    )

    schema = (
        '{\n'
        '  "items": [\n'
        '    {\n'
        '      "stated_id": "8-char id of the candidate intention entry",\n'
        '      "behavior_id": "8-char id of the LATER entry that broke that intention",\n'
        '      "stated_quote": "verbatim or near-verbatim from the stated entry",\n'
        '      "behavior_quote": "what they actually did, lifted from the behavior entry",\n'
        '      "pattern": "1-3 word label",\n'
        '      "severity": "low | medium | high",\n'
        '      "honest_note": "one sentence to the user, second person"\n'
        '    }\n'
        '  ]\n'
        '}'
    )

    system = (
        "You are a careful pattern-spotter. Match each STATED INTENTION to a LATER entry "
        "where the user did the opposite. Use ONLY the candidates and entries provided. "
        "Do NOT invent sentences. Quote actual text. Output strict JSON only."
    )

    prompt = f"""Below are CANDIDATE INTENTION SENTENCES the user actually wrote in their journal,
and the full list of entries from the same period.

For each candidate that has a clear LATER contradicting entry, output one item.
Skip the candidate if no clear contradiction exists in the entries — empty is fine.

Rules:
- "stated_id" must be one of the candidate ids below.
- "behavior_id" must be a different entry id, dated AFTER the stated one.
- "stated_quote" must be a literal substring of the stated entry's sentence.
- "behavior_quote" must be lifted from the behavior entry — do not paraphrase wildly.
- If you can't find a real match, return an empty items array. That is a valid answer.

Candidate intention sentences (use these — don't invent your own):
{cand_block}

All entries (for finding the contradicting behavior):
{journal_block}

Schema (JSON only, no prose, no fences):
{schema}
"""
    raw = call_llama(prompt, system=system, temperature=0.2, timeout=240)
    if _ai_failed(raw):  # keep the last result rather than report "nothing found"
        raise AIUnavailable(raw.strip("[]")[:200])
    obj = _model_json(raw)

    # Translate the new schema (stated_id / stated_quote / etc.) into the
    # old shape (stated / behavior / evidence) that the rest of the function
    # and the frontend already speak.
    cand_by_id = {c["entry_id"]: c for c in candidates}
    raw_items_new = _dicts(obj.get("items"))
    translated: List[dict] = []
    for it in raw_items_new:
        if not isinstance(it, dict):
            continue
        sid = str(it.get("stated_id", "")).strip()[:8]
        bid = str(it.get("behavior_id", "")).strip()[:8]
        if not sid or not bid or sid == bid:
            continue
        if sid not in cand_by_id:
            continue
        translated.append({
            "stated": str(it.get("stated_quote") or cand_by_id[sid]["sentence"]).strip(),
            "behavior": str(it.get("behavior_quote", "")).strip(),
            "evidence": [sid, bid],
            "pattern": str(it.get("pattern", "")).strip() or "intention-drift",
            "severity": str(it.get("severity", "medium")).strip().lower(),
            "honest_note": str(it.get("honest_note", "")).strip(),
        })
    obj = {"items": translated}

    # Build entry lookup once
    entries_full = load_file(JOURNAL_FILE)
    by_id = {e["id"]: e for e in entries_full}

    raw_items = (obj.get("items") or [])[:8]
    items: List[dict] = []
    seen_pairs: set = set()       # dedupe by (stated_lower, behavior_lower)
    seen_behaviors: set = set()   # dedupe by behavior entry id (the same entry
                                  # shouldn't appear in 3 different contradictions)

    for it in raw_items:
        if not isinstance(it, dict):
            continue
        stated = str(it.get("stated", "")).strip()
        behavior = str(it.get("behavior", "")).strip()
        if not stated or not behavior:
            continue

        # Filter 1: identical strings (model duplicated)
        if stated.lower() == behavior.lower():
            continue

        # Filter 2: heavy word overlap → model just rephrased
        sw = _word_set(stated)
        bw = _word_set(behavior)
        if sw and bw:
            overlap = len(sw & bw) / max(len(sw), len(bw))
            if overlap > 0.55:
                continue

        # (Filter 3 dropped — 'stated' now comes from the pre-extracted
        # candidate list that already matched the intention regex.)

        # Filter 4: must resolve to real entries
        evidence = _enrich_evidence(it.get("evidence") or [], by_id)
        if not evidence or len(evidence) < 1:
            continue

        # Filter 5 (the important one): the LLM tends to HALLUCINATE
        # intentions that don't appear in the journal at all
        # ("I'll try to meditate" when the user never wrote that).
        # We require that 'stated' shares enough vocabulary with at least
        # one cited entry to be considered grounded.
        stated_content_words = {w for w in _word_set(stated) if len(w) >= 4}
        if stated_content_words:
            grounded = False
            for ev in evidence:
                e_full = by_id.get(ev.get("id"))
                if not e_full:
                    continue
                e_text = (
                    (e_full.get("text") or "") + " " +
                    (e_full.get("summary") or "") + " " +
                    (e_full.get("title") or "")
                ).lower()
                e_words = set(re.findall(r"[a-z]{4,}", e_text))
                if not e_words:
                    continue
                overlap_ratio = len(stated_content_words & e_words) / max(len(stated_content_words), 1)
                if overlap_ratio >= 0.30:
                    grounded = True
                    break
            if not grounded:
                continue

        # Filter 6: same grounding check for 'behavior'
        behavior_content_words = {w for w in _word_set(behavior) if len(w) >= 4}
        if behavior_content_words:
            grounded_b = False
            for ev in evidence:
                e_full = by_id.get(ev.get("id"))
                if not e_full:
                    continue
                e_text = (
                    (e_full.get("text") or "") + " " +
                    (e_full.get("summary") or "") + " " +
                    (e_full.get("title") or "")
                ).lower()
                e_words = set(re.findall(r"[a-z]{4,}", e_text))
                if len(behavior_content_words & e_words) / max(len(behavior_content_words), 1) >= 0.30:
                    grounded_b = True
                    break
            if not grounded_b:
                continue

        # Filter 6b: 'stated' and 'behavior' must be about the same THING.
        # If they share zero content words, the model paired unrelated entries.
        # (Allow exceptions when the pattern is in our intention-pattern set.)
        common_stopwords = {"this", "that", "with", "have", "been", "from", "they",
                            "them", "their", "would", "could", "should", "about",
                            "there", "going", "still", "just", "into", "what",
                            "want", "need", "keep", "thing", "time", "than", "then",
                            "when", "where", "which", "even", "also", "more", "less",
                            "doing", "make", "made", "take", "good", "very", "much",
                            "feel", "felt", "today", "tomorrow", "after", "before"}
        sw_real = {w for w in stated_content_words if w not in common_stopwords}
        bw_real = {w for w in behavior_content_words if w not in common_stopwords}
        shared_topic = len(sw_real & bw_real)
        pattern_lower = str(it.get("pattern", "")).strip().lower()
        if shared_topic < 1 and pattern_lower not in _INTENTION_PATTERNS:
            continue

        # Filter 7: dedupe across the result set — both by text pair AND
        # by behavior-entry id so the same "Coding till 3am" entry doesn't
        # appear as the behavior side of three different contradictions.
        key = (stated.lower()[:80], behavior.lower()[:80])
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        behavior_ev_id = evidence[-1].get("id") if evidence else None
        if behavior_ev_id and behavior_ev_id in seen_behaviors:
            continue
        if behavior_ev_id:
            seen_behaviors.add(behavior_ev_id)

        severity = str(it.get("severity", "medium")).lower()
        if severity not in ("low", "medium", "high"):
            severity = "medium"

        items.append({
            "stated": stated[:400],
            "behavior": behavior[:400],
            "evidence": evidence[:6],
            "pattern": str(it.get("pattern", "")).strip()[:40] or "pattern",
            "severity": severity,
            "honest_note": str(it.get("honest_note", "")).strip()[:400],
            "_recency": _max_evidence_date(evidence),
        })

    # Sort: severity first (high → medium → low), then most-recent evidence.
    SEV_ORDER = {"high": 0, "medium": 1, "low": 2}
    items.sort(
        key=lambda x: (SEV_ORDER.get(x.get("severity"), 9), -1 * _date_to_int(x.get("_recency", "")))
    )
    for x in items:
        x.pop("_recency", None)

    result = {
        "items": items,
        "generated_at": datetime.now().isoformat(),
        "window_days": window_days,
        "entry_count": len(window),
        "candidate_count": len(candidates),
    }
    # If filters killed everything, surface a useful note rather than a blank.
    # "No contradictions" is a real result — it usually means the stated
    # intentions in the window were either followed through or aspirational
    # rather than concrete.
    if not items:
        result["note"] = (
            f"Found {len(candidates)} entries where you stated an intention, but no "
            f"clear contradicting action surfaced in the window. That's often a "
            f"good sign — it means what you said and what you did roughly line up. "
            f"Re-running this scan after a few more entries usually surfaces "
            f"something."
        )
    _update_insight("contradictions", result)
    return result


@app.get("/insights/contradictions")
def get_contradictions():
    """Return the cached contradiction set. Empty until /refresh is called."""
    cache = _load_insights()
    data = cache.get("contradictions") or {
        "items": [], "generated_at": None, "window_days": 60, "entry_count": 0,
    }
    return _with_refresh_note("contradictions", data)


@app.post("/insights/contradictions/refresh")
def refresh_contradictions(window_days: int = 60, wait: bool = False):
    """Recompute contradictions over the last N days. Default is async —
    kicks off a background thread and returns immediately; clients can
    poll /insights/status. Pass ?wait=true for the old synchronous
    behaviour (still useful from CLI / tests)."""
    if wait:
        return compute_contradictions(window_days=window_days)
    _run_insight_in_background("contradictions",
        lambda: compute_contradictions(window_days=window_days))
    return {"status": "started", "kind": "contradictions"}


# --- Emotional Trigger Map ------------------------------------------------
#
# Hybrid engine. We use stats to identify tags/themes that correlate with
# mood swings (cheap, no LLM, anchored in real data), then ask the LLM to
# translate the loaded labels into human-readable trigger phrases with
# evidence. The stats step prevents the LLM from inventing triggers.

EMOTION_POLARITY = {
    # positive
    "happy": 1.0, "grateful": 1.0, "excited": 1.0, "hopeful": 0.9,
    "proud": 0.9, "content": 0.8, "calm": 0.4, "reflective": 0.1,
    # neutral
    "neutral": 0.0,
    # negative
    "anxious": -1.0, "sad": -1.0, "frustrated": -0.85, "angry": -1.0,
    "lonely": -1.0, "overwhelmed": -1.0, "tired": -0.55,
}


def _mood_score(entry: dict) -> float:
    """Signed mood score in roughly [-10, +10]: negative for low/heavy days,
    positive for energized/grateful days. Combines emotion polarity × the
    user-or-AI-assigned intensity."""
    pol = EMOTION_POLARITY.get((entry.get("emotion") or "neutral").lower(), 0.0)
    try:
        intensity = float(entry.get("intensity") or 5)
    except Exception:
        intensity = 5.0
    return pol * intensity


def _entry_labels(entry: dict):
    """Yield deduped, normalized tag/theme labels for one entry."""
    seen = set()
    for raw in list(entry.get("tags", [])) + list(entry.get("themes", [])):
        t = (str(raw) or "").strip().lower()
        if t and t not in seen:
            seen.add(t)
            yield t


def _candidate_triggers(entries: List[dict], min_count: int = 3,
                        min_abs_delta: float = 1.0) -> List[dict]:
    """Stats pass: find labels whose average mood-score is meaningfully
    above or below neutral (0). Returns sorted by |delta|.

    We use 0 — not the user's per-window mean — as the reference. If a
    user has been mostly anxious lately, their mean would drift very
    negative, which would flip "anxious-7 entries" into a 'positive'
    delta relative to it. That direction-by-baseline is mathematically
    correct but reads wrong. Anchoring at neutral (0) gives the intuitive
    meaning: positive = uplifting, negative = draining."""
    if not entries:
        return []

    by_label_scores: Dict[str, List[float]] = defaultdict(list)
    by_label_entries: Dict[str, List[dict]] = defaultdict(list)
    for e in entries:
        ms = _mood_score(e)
        for label in _entry_labels(e):
            by_label_scores[label].append(ms)
            by_label_entries[label].append(e)

    out = []
    for label, slist in by_label_scores.items():
        if len(slist) < min_count:
            continue
        avg = sum(slist) / len(slist)
        delta = avg  # baseline anchored at 0 (neutral)
        if abs(delta) < min_abs_delta:
            continue
        ents = sorted(by_label_entries[label],
                      key=lambda e: e.get("timestamp", ""), reverse=True)
        out.append({
            "label": label,
            "count": len(slist),
            "avg_mood": round(avg, 2),
            "baseline": 0.0,
            "delta": round(delta, 2),
            "direction": "negative" if delta < 0 else "positive",
            "entry_ids": [e["id"] for e in ents[:6]],
        })

    out.sort(key=lambda c: abs(c["delta"]), reverse=True)
    return out[:12]


TRIGGER_CATEGORIES = {"social", "work", "health", "sleep", "family",
                      "money", "self", "creative", "other"}


def compute_triggers(window_days: int = 90) -> dict:
    """Find emotional triggers in the last N days. Stats first, then LLM
    characterization with strict evidence requirements."""
    entries = [e for e in _entries_for_window(window_days) if _has_reading(e)]
    if len(entries) < 6:
        return {"items": [], "generated_at": datetime.now().isoformat(),
                "window_days": window_days, "entry_count": len(entries),
                "note": "Need a few more entries before triggers are meaningful."}

    candidates = _candidate_triggers(entries)
    if not candidates:
        return {"items": [], "generated_at": datetime.now().isoformat(),
                "window_days": window_days, "entry_count": len(entries),
                "note": "Your moods are pretty even across topics — no strong triggers stand out yet."}

    by_id = {e["id"]: e for e in load_file(JOURNAL_FILE)}

    # Build a compact candidate block for the LLM with sample entries
    cand_lines = []
    for c in candidates[:8]:
        cand_lines.append(
            f"\n[{c['label']}] direction={c['direction']} "
            f"count={c['count']} avg_mood={c['avg_mood']} (baseline {c['baseline']})"
        )
        for eid in c["entry_ids"][:3]:
            e = by_id.get(eid)
            if not e: continue
            snippet = (e.get("summary") or e.get("text", ""))[:160]
            snippet = snippet.replace("\n", " ").strip()
            cand_lines.append(
                f"  - id={e['id'][:8]} | {(e.get('timestamp') or '')[:10]} | "
                f"emotion={e.get('emotion','?')}/{e.get('intensity',5)} : {snippet}"
            )

    schema = (
        '{\n'
        '  "items": [\n'
        '    {\n'
        '      "label": "human-readable trigger phrase, 2-7 words",\n'
        '      "outcome": "what tends to follow (e.g. anxiety spike, mood lift, energy drain)",\n'
        '      "category": "social | work | health | sleep | family | money | self | creative | other",\n'
        '      "direction": "negative | positive",\n'
        '      "evidence": ["id8"],\n'
        '      "pattern_note": "one honest sentence about the actual pattern"\n'
        '    }\n'
        '  ]\n'
        '}'
    )

    system = (
        "You are an honest pattern-spotter for a personal journal. "
        "Identify what triggers mood shifts — what tends to precede dips or lifts. "
        "Be specific, not motivational. Output strict JSON only — no prose, no fences."
    )

    prompt = f"""Below are candidate trigger labels from the user's journal — pulled by stats, not by you.
Each candidate shows its direction, frequency, and average mood-score versus the user's baseline.

For each meaningful candidate:
- Translate the raw label into a clear trigger phrase (e.g. tag "mom" might become "Calls with mom").
- Pair it with the outcome (the mood shift the data shows).
- Cite the 8-char id of at least one supporting entry from the samples.
- Skip any candidate that doesn't really hold up when you read the entries.
- Return at most 6 items.

Candidates:
{chr(10).join(cand_lines)}

Schema (JSON exactly, no fences):
{schema}
"""
    raw = call_llama(prompt, system=system, temperature=0.4, timeout=240)
    if _ai_failed(raw):
        raise AIUnavailable(raw.strip("[]")[:200])
    obj = _model_json(raw)

    items: List[dict] = []
    for it in _dicts(obj.get("items"))[:8]:
        label = str(it.get("label", "")).strip()
        if not label:
            continue
        evidence = _enrich_evidence(it.get("evidence") or [], by_id)
        if not evidence:
            continue  # anti-hallucination: must cite a real entry

        category = str(it.get("category", "other")).lower().strip()
        if category not in TRIGGER_CATEGORIES:
            category = "other"

        # Try to attach the matching candidate's stats so the UI can show
        # frequency / avg mood / delta numerically.
        ev_ids = {ev["id"] for ev in evidence}
        match = None
        for c in candidates:
            if any(eid in ev_ids for eid in c["entry_ids"]):
                match = c
                break

        # If the LLM's evidence doesn't link back to any of the stats
        # candidates, the label is hallucinated — Qwen 7B was generating
        # "Calls with mom" then citing a skating entry. Drop it.
        if not match:
            continue

        # Additional sanity: the LLM's label should share at least one
        # significant word with the candidate's raw label (e.g. "mom"
        # appears in "Calls with mom"). If not, the LLM relabeled
        # something completely different.
        cand_label_words = set(re.findall(r"[a-z]{3,}", match["label"].lower()))
        label_words = set(re.findall(r"[a-z]{3,}", label.lower()))
        if cand_label_words and label_words and not (cand_label_words & label_words):
            # Tolerate when the candidate is a single theme phrase and the
            # LLM kept all its words.
            theme_words = set(re.findall(r"[a-z]{3,}", " ".join(
                ent.get("title", "") + " " + " ".join(ent.get("tags", []))
                for ent in [by_id.get(eid) for eid in match["entry_ids"]] if ent
            )))
            if not (theme_words & label_words):
                continue

        # Direction comes from the matched candidate (stats-driven, accurate).
        direction = match["direction"]

        items.append({
            "label": label[:80],
            "outcome": str(it.get("outcome", "")).strip()[:120],
            "category": category,
            "direction": direction,
            "evidence": evidence[:5],
            "pattern_note": str(it.get("pattern_note", "")).strip()[:300],
            "stats": {
                "frequency": match["count"] if match else None,
                "avg_mood": match["avg_mood"] if match else None,
                "delta": match["delta"] if match else None,
            } if match else None,
            "_recency": _max_evidence_date(evidence),
        })

    # Most-recent triggers first (numeric date sort).
    items.sort(key=lambda x: -_date_to_int(x.get("_recency", "")))
    for x in items:
        x.pop("_recency", None)

    result = {
        "items": items,
        "generated_at": datetime.now().isoformat(),
        "window_days": window_days,
        "entry_count": len(entries),
        "baseline_mood": round(sum(_mood_score(e) for e in entries) / len(entries), 2),
    }
    _update_insight("triggers", result)
    return result


@app.get("/insights/triggers")
def get_triggers():
    cache = _load_insights()
    return _with_refresh_note("triggers", cache.get("triggers") or {
        "items": [], "generated_at": None, "window_days": 90, "entry_count": 0,
    })


@app.post("/insights/triggers/refresh")
def refresh_triggers(window_days: int = 90, wait: bool = False):
    if wait:
        return compute_triggers(window_days=window_days)
    _run_insight_in_background("triggers",
        lambda: compute_triggers(window_days=window_days))
    return {"status": "started", "kind": "triggers"}


# --- Wellbeing radar: burnout + negative-spiral ---------------------------
#
# Stats first (deterministic, anchored in real data), then a single LLM pass
# to write honest 1-2 sentence assessments for both signals.
#
# We grade severity into four levels: ok | watch | elevated | high. The
# crisis-safety layer in the chat path handles acute self-harm signals — this
# layer is for chronic patterns the user wouldn't notice in any single entry.

WELLBEING_LEVELS = ("insufficient", "ok", "watch", "elevated", "high")
NEG_EMOTIONS = {"anxious", "sad", "frustrated", "angry", "lonely",
                "overwhelmed", "tired"}
EXHAUSTION_EMOTIONS = {"tired", "overwhelmed"}


def _level_burnout(avg_mood: float, exhaustion_ratio: float, neg_ratio: float) -> str:
    if avg_mood <= -3.0 or (exhaustion_ratio >= 0.4 and avg_mood <= -1.0):
        return "high"
    if avg_mood <= -1.5 or exhaustion_ratio >= 0.3 or neg_ratio >= 0.6:
        return "elevated"
    if avg_mood <= -0.5 or exhaustion_ratio >= 0.2:
        return "watch"
    return "ok"


def _burnout_stats(entries: List[dict]) -> dict:
    if not entries:
        return {"level": "ok", "entry_count": 0}

    scores = [_mood_score(e) for e in entries]
    avg_mood = sum(scores) / len(scores)
    exhaustion = sum(1 for e in entries
                     if (e.get("emotion") or "").lower() in EXHAUSTION_EMOTIONS)
    neg = sum(1 for e in entries
              if (e.get("emotion") or "").lower() in NEG_EMOTIONS)

    # Trend: compare first vs last third of the window
    n = len(entries)
    third = max(1, n // 3)
    early = sum(_mood_score(e) for e in entries[:third]) / third
    late = sum(_mood_score(e) for e in entries[-third:]) / third
    drift = round(late - early, 2)

    level = _level_burnout(avg_mood, exhaustion / n, neg / n)

    return {
        "level": level,
        "entry_count": n,
        "avg_mood": round(avg_mood, 2),
        "exhaustion_count": exhaustion,
        "negative_count": neg,
        "drift": drift,  # negative drift = getting heavier
        "evidence_ids": [e["id"] for e in entries[-6:]],
    }


def _spiral_stats(entries: List[dict], lookback_days: int = 7) -> dict:
    """Look for a recent run of declining days. Multiple entries in one day
    are averaged into that day's score."""
    if not entries:
        return {"level": "ok", "entry_count": 0}

    cutoff = datetime.now() - timedelta(days=lookback_days)
    recent = [e for e in entries
              if _safe_dt(e.get("timestamp")) and _safe_dt(e["timestamp"]) >= cutoff]
    if len(recent) < 2:
        return {"level": "ok", "entry_count": len(recent),
                "consecutive_decline": 0, "evidence_ids": []}

    by_day: Dict[str, List[float]] = defaultdict(list)
    for e in recent:
        d = (e.get("timestamp") or "")[:10]
        by_day[d].append(_mood_score(e))

    days_sorted = sorted(by_day.keys())
    day_scores = [(d, sum(by_day[d]) / len(by_day[d])) for d in days_sorted]

    # Longest run of strictly-declining trailing days
    decline = 0
    for i in range(len(day_scores) - 1, 0, -1):
        if day_scores[i][1] < day_scores[i - 1][1]:
            decline += 1
        else:
            break
    if decline > 0:
        decline += 1  # include the starting day of the run

    # Are the trailing days net-negative too?
    tail_avg = sum(s for _, s in day_scores[-decline:]) / decline if decline else 0.0
    all_negative_tail = all(s < 0 for _, s in day_scores[-decline:]) if decline else False

    if decline >= 4 and all_negative_tail and tail_avg <= -3.0:
        level = "high"
    elif decline >= 3 and tail_avg < 0:
        level = "elevated"
    elif decline >= 3 or (decline == 2 and tail_avg < -1.0):
        level = "watch"
    else:
        level = "ok"

    # Pick the entries that fall on the declining tail as evidence
    tail_dates = {d for d, _ in day_scores[-decline:]} if decline else set()
    evidence = [e for e in recent
                if (e.get("timestamp") or "")[:10] in tail_dates]
    evidence.sort(key=lambda e: e.get("timestamp", ""))

    return {
        "level": level,
        "entry_count": len(recent),
        "consecutive_decline": decline,
        "tail_avg_mood": round(tail_avg, 2),
        "all_negative_tail": all_negative_tail,
        "evidence_ids": [e["id"] for e in evidence[-6:]],
    }


WELLBEING_MIN_ENTRIES = 4  # fewer than this and a signal says "not enough to read"
_WELLBEING_QUIET = {
    "burnout": {"ok": "No signs of burnout in the last two weeks.",
                "insufficient": "Not enough recent entries to read a burnout pattern.",
                "flagged": "Some signals of burnout — see the entries below."},
    "spiral": {"ok": "No spiral pattern in your recent days.",
               "insufficient": "Not enough recent entries to spot a spiral.",
               "flagged": "A short downward trend — worth a moment of attention."},
}


def _wellbeing_fallback(signal: str, level: str) -> str:
    texts = _WELLBEING_QUIET[signal]
    return texts.get(level, texts["flagged"])


def _wellbeing_llm_pass(burnout: dict, spiral: dict, entries: List[dict]) -> dict:
    """One LLM call to write honest 1-2 sentence assessments for both
    signals. Skipped entirely if neither signal is flagged — saves the call."""
    quiet = ("ok", "insufficient")
    if burnout.get("level") in quiet and spiral.get("level") in quiet:
        return {
            "burnout_summary": _wellbeing_fallback("burnout", burnout.get("level")),
            "spiral_summary": _wellbeing_fallback("spiral", spiral.get("level")),
        }

    by_id = {e["id"]: e for e in entries}

    def _ev_lines(ids):
        out = []
        for eid in ids[-5:]:
            e = by_id.get(eid)
            if not e: continue
            snippet = (e.get("summary") or e.get("text", ""))[:160].replace("\n", " ").strip()
            out.append(
                f"  - id={e['id'][:8]} | {(e.get('timestamp') or '')[:10]} | "
                f"emotion={e.get('emotion','?')}/{e.get('intensity',5)} : {snippet}"
            )
        return "\n".join(out) if out else "  (no entries)"

    schema = (
        '{\n'
        '  "burnout_summary": "1–2 honest sentences. Cite [id8] inline.",\n'
        '  "spiral_summary":  "1–2 honest sentences. Cite [id8] inline."\n'
        '}'
    )

    system = (
        "You are an honest, calm observer for a personal journal. "
        "Two signals are flagged below: burnout (chronic, two-week pattern) and "
        "spiral (acute, last-few-days pattern). For each, write 1–2 sentences "
        "the user would respect: specific, grounded, no motivational fluff. "
        "Do NOT diagnose. Do NOT give medical advice. Output strict JSON only."
    )

    prompt = f"""Burnout signal: level={burnout.get('level')} · avg_mood={burnout.get('avg_mood')} · exhaustion_count={burnout.get('exhaustion_count')}/{burnout.get('entry_count')} · drift={burnout.get('drift')}
Recent entries (most recent last):
{_ev_lines(burnout.get('evidence_ids', []))}

Spiral signal: level={spiral.get('level')} · consecutive_decline={spiral.get('consecutive_decline')} days · tail_avg_mood={spiral.get('tail_avg_mood')}
Trailing entries:
{_ev_lines(spiral.get('evidence_ids', []))}

Write the JSON exactly:
{schema}
"""
    raw = call_llama(prompt, system=system, temperature=0.4, timeout=120)
    obj = _model_json(raw)

    def _clean(s: str) -> str:
        """Strip [id...] tokens the model leaves in literally, plus banned
        chatbot phrases. The model is supposed to use [cite:xxx] which the
        chat path strips elsewhere; in wellbeing summaries it sometimes
        writes [id8] / [id85b286f8] / [idXXXX] as placeholders or pseudo-
        citations. Wellbeing has its own evidence pills below the summary,
        so we just drop the inline tokens."""
        out = s or ""
        # Match [id...] with any alphanumeric tail (hex too): [id8], [id85b286f8]
        out = re.sub(r"\[id[a-z0-9]*\]", "", out, flags=re.IGNORECASE)
        # Some models write "[id=85b286f8]" — same fate.
        out = re.sub(r"\[id=[a-z0-9]+\]", "", out, flags=re.IGNORECASE)
        # Clean spaces left behind (" .", " ,", double-space)
        out = re.sub(r"\s+([.,;:!?])", r"\1", out)
        out = re.sub(r"\s{2,}", " ", out)
        return scrub_banned_phrases(out).strip()[:400]

    # Only a flagged signal takes the model's words; a quiet one keeps its
    # plain statement, so a model reply (or none) can't invent a pattern.
    def _summary(signal: str, level: str) -> str:
        if level in quiet:
            return _wellbeing_fallback(signal, level)
        return _clean(str(obj.get(f"{signal}_summary", ""))) or _wellbeing_fallback(signal, level)

    return {
        "burnout_summary": _summary("burnout", burnout.get("level")),
        "spiral_summary": _summary("spiral", spiral.get("level")),
    }


def compute_wellbeing(window_days: int = 14) -> dict:
    burnout_entries = [e for e in _entries_for_window(window_days) if _has_reading(e)]
    burnout = _burnout_stats(burnout_entries)

    # Spiral always uses last 7 days regardless of window selection
    all_entries = load_file(JOURNAL_FILE)
    cutoff = datetime.now() - timedelta(days=8)
    recent_for_spiral = [e for e in all_entries if _has_reading(e)
                         and _safe_dt(e.get("timestamp")) and _safe_dt(e["timestamp"]) >= cutoff]
    recent_for_spiral.sort(key=lambda e: e.get("timestamp", ""))
    spiral = _spiral_stats(recent_for_spiral)

    # Too few entries is "not enough to read", never "ok": each signal on its own.
    for signal in (burnout, spiral):
        if signal.get("entry_count", 0) < WELLBEING_MIN_ENTRIES:
            signal["level"] = "insufficient"
            signal["evidence_ids"] = []

    by_id = {e["id"]: e for e in all_entries}
    llm = _wellbeing_llm_pass(burnout, spiral, burnout_entries)

    burnout["summary"] = llm.get("burnout_summary", "")
    burnout["evidence"] = _enrich_evidence(burnout.get("evidence_ids", []), by_id)
    burnout.pop("evidence_ids", None)

    spiral["summary"] = llm.get("spiral_summary", "")
    spiral["evidence"] = _enrich_evidence(spiral.get("evidence_ids", []), by_id)
    spiral.pop("evidence_ids", None)

    result = {
        "burnout": burnout,
        "spiral": spiral,
        "generated_at": datetime.now().isoformat(),
        "window_days": window_days,
    }
    _update_insight("wellbeing", result)
    return result


@app.get("/insights/wellbeing")
def get_wellbeing():
    cache = _load_insights()
    return cache.get("wellbeing") or {
        "burnout": {"level": "ok", "summary": "", "evidence": []},
        "spiral":  {"level": "ok", "summary": "", "evidence": []},
        "generated_at": None, "window_days": 14,
    }


@app.post("/insights/wellbeing/refresh")
def refresh_wellbeing(window_days: int = 14, wait: bool = False):
    if wait:
        return compute_wellbeing(window_days=window_days)
    _run_insight_in_background("wellbeing",
        lambda: compute_wellbeing(window_days=window_days))
    return {"status": "started", "kind": "wellbeing"}


# --- Identity & Narrative Layer -------------------------------------------
#
# A self-narrative pass: who the user has been, the arcs they're inside,
# values shown by action, tensions between selves, and where they're heading.
# All claims must cite real entries — anti-hallucination guard rejects items
# whose evidence ids don't resolve.

NARRATIVE_MAX_CHARS = 9000  # about 2,400 tokens of entries


def _fit_lines(lines: List[str], max_chars: int) -> List[str]:
    """Keep lines in order, thinned evenly so their total stays under max_chars.
    The newest line is always kept."""
    total = sum(len(l) + 1 for l in lines)
    if total <= max_chars or len(lines) <= 2:
        return lines
    keep = max(2, int(len(lines) * max_chars / total))
    step = (len(lines) - 1) / (keep - 1)
    picked = sorted({round(i * step) for i in range(keep)} | {len(lines) - 1})
    out = [lines[i] for i in picked]
    while sum(len(l) + 1 for l in out) > max_chars and len(out) > 2:
        out.pop(len(out) // 2)  # rounding can leave it a little over
    return out


def compute_narrative(window_days: int = 120) -> dict:
    entries = _entries_for_window(window_days)
    if len(entries) < 6:
        return {"identity_lines": [], "current_arcs": [], "values_in_action": [],
                "tensions": [], "becoming": "",
                "generated_at": datetime.now().isoformat(),
                "window_days": window_days, "entry_count": len(entries),
                "note": "Need a few more entries before a real narrative emerges."}

    # Compact entry lines, oldest first. A long window is thinned evenly
    # across time so the prompt stays inside the model's 4,096-token window
    # (with room for the instructions and the reply) and still spans the arc.
    lines = []
    for e in entries:
        snippet = (e.get("summary") or e.get("text", ""))[:220].replace("\n", " ").strip()
        lines.append(
            f"[id={e['id'][:8]} | {(e.get('timestamp') or '')[:10]} | "
            f"emotion={e.get('emotion','?')}/{e.get('intensity',5)}] {snippet}"
        )
    lines = _fit_lines(lines, NARRATIVE_MAX_CHARS)
    journal_block = "\n".join(lines)

    schema = (
        '{\n'
        '  "identity_lines": ["3-5 first-person I-am lines that capture how the user actually shows up"],\n'
        '  "current_arcs": [\n'
        '    {"label": "2-4 word arc name", "description": "what is in motion right now", "evidence": ["id8"]}\n'
        '  ],\n'
        '  "values_in_action": [\n'
        '    {"value": "single word like honesty / discipline / care", "evidence_note": "how it shows up", "evidence": ["id8"]}\n'
        '  ],\n'
        '  "tensions": [\n'
        '    {"a": "one pull (in their words)", "b": "the opposing pull", "evidence": ["id8"]}\n'
        '  ],\n'
        '  "becoming": "1-2 honest sentences about the direction they are moving in"\n'
        '}'
    )

    system = (
        "You are an honest narrative observer for a personal journal. "
        "Build a self-narrative from the user's entries — who they have been, "
        "what arcs they are inside, what values their actions reveal, what "
        "tensions are in play. Quote their framing where you can; never invent. "
        "Output strict JSON only — no prose, no markdown fences."
    )

    prompt = f"""Below are the user's recent journal entries (oldest first).

Build their narrative. Rules:
- "identity_lines" should sound like the user — first person, specific, no generic affirmations.
- Every arc / value / tension MUST cite at least one 8-char entry id from the brackets above.
- If you cannot ground a claim in entries, drop it.
- "becoming" should describe direction, not destination.
- 3–5 identity lines, 2–4 arcs, 2–5 values, 1–4 tensions max.

Schema (JSON exactly, no fences):
{schema}

Entries:
{journal_block}
"""
    raw = call_llama(prompt, system=system, temperature=0.45, timeout=300)
    if _ai_failed(raw):
        raise AIUnavailable(raw.strip("[]")[:200])
    obj = _model_json(raw)

    by_id = {e["id"]: e for e in load_file(JOURNAL_FILE)}

    def _enriched_items(arr, fields):
        out = []
        for it in _dicts(arr)[:6]:
            ev = _enrich_evidence(_strings(it.get("evidence")), by_id)
            if not ev:
                continue  # require real evidence
            cleaned = {f: str(it.get(f, "")).strip()[:300] for f in fields}
            cleaned["evidence"] = ev[:4]
            out.append(cleaned)
        return out

    identity_lines = []
    for line in _strings(obj.get("identity_lines"))[:6]:
        s = str(line).strip()
        if s:
            identity_lines.append(s[:200])

    current_arcs = _enriched_items(obj.get("current_arcs"), ["label", "description"])
    values_in_action = _enriched_items(obj.get("values_in_action"), ["value", "evidence_note"])
    tensions = _enriched_items(obj.get("tensions"), ["a", "b"])
    becoming = str(obj.get("becoming", "")).strip()[:400]

    result = {
        "identity_lines": identity_lines,
        "current_arcs": current_arcs,
        "values_in_action": values_in_action,
        "tensions": tensions,
        "becoming": becoming,
        "generated_at": datetime.now().isoformat(),
        "window_days": window_days,
        "entry_count": len(entries),
    }
    _update_insight("narrative", result)
    return result


@app.get("/insights/narrative")
def get_narrative():
    cache = _load_insights()
    return _with_refresh_note("narrative", cache.get("narrative") or {
        "identity_lines": [], "current_arcs": [], "values_in_action": [],
        "tensions": [], "becoming": "", "generated_at": None,
    })


@app.post("/insights/narrative/refresh")
def refresh_narrative(window_days: int = 120, wait: bool = False):
    if wait:
        return compute_narrative(window_days=window_days)
    _run_insight_in_background("narrative",
        lambda: compute_narrative(window_days=window_days))
    return {"status": "started", "kind": "narrative"}


# Combined refresh + status endpoints --------------------------------------

@app.post("/insights/refresh-all")
def refresh_all_insights():
    """Kick off all four engines in background. Cheap — returns immediately."""
    _refresh_all_insights_async()
    return {"status": "started", "kinds": list(INSIGHT_STATUS.keys())}


@app.get("/insights/status")
def get_insights_status():
    """Returns the current run state of each engine + when it last finished.
    The frontend polls this to render the progress strip."""
    with INSIGHT_STATUS_LOCK:
        statuses = dict(INSIGHT_STATUS)
        last_runs = dict(INSIGHT_LAST_RUN)
        errors = dict(INSIGHT_LAST_ERROR)
    # Only report the four user-facing engines — background jobs like cluster
    # naming share INSIGHT_STATUS but shouldn't show in the progress strip.
    kinds = [k for k in INSIGHT_ENGINE_KINDS if k in statuses]
    running = sum(1 for k in kinds if statuses[k] in ("queued", "running"))
    return {
        "engines": [
            {"kind": k, "status": statuses[k], "last_run": last_runs.get(k),
             "last_error": errors.get(k)}
            for k in kinds
        ],
        "running_count": running,
        "total": len(kinds),
        "any_running": running > 0,
    }


# --- Memory Graph ---------------------------------------------------------
#
# Build a node-edge graph from journal entries. Nodes are entries.
# Edges = cosine similarity between entry embeddings (semantic, not just
# tag overlap), with an IDF-Jaccard fallback for entries whose embeddings
# haven't been backfilled yet. Clusters get a real name from the LLM,
# cached on disk by membership fingerprint so they stay stable across
# reloads and only re-name when a cluster's makeup meaningfully shifts.

# Cluster-naming cache + helpers --------------------------------------------
import hashlib as _hashlib

_CLUSTER_NAME_LOCK = threading.Lock()
_CLUSTER_NAME_PENDING: set = set()  # fingerprints currently being LLM-named


def _load_cluster_names() -> Dict[str, dict]:
    """Cache shape: { fingerprint16: {name, member_ids, created_at, used_at} }"""
    return load_file(CLUSTER_NAMES_FILE, default={}) or {}


def _save_cluster_names(data: Dict[str, dict]):
    save_file(CLUSTER_NAMES_FILE, data)


def _cluster_fingerprint(member_ids: List[str]) -> str:
    s = ",".join(sorted(member_ids))
    return _hashlib.md5(s.encode()).hexdigest()[:16]


def _find_similar_cluster(member_ids: set, cache: Dict[str, dict],
                          threshold: float = 0.70) -> Optional[dict]:
    """If a previously-named cluster's membership overlaps ours by >= threshold
    (Jaccard), reuse its name. Lets the cluster keep its identity as you add
    a handful of new entries without firing the LLM again every time."""
    best, best_score = None, threshold
    for fp, rec in cache.items():
        cached_members = set(rec.get("member_ids") or [])
        if not cached_members:
            continue
        inter = cached_members & member_ids
        union = cached_members | member_ids
        if not union:
            continue
        j = len(inter) / len(union)
        if j > best_score:
            best, best_score = rec, j
    return best


def _llm_name_cluster(member_entries: List[dict], hint_terms: List[str]) -> Optional[str]:
    """Ask the LLM for a tight 2-4 word noun phrase that names this cluster.
    Hints are deliberately withheld — leaking the existing tag/theme into the
    prompt causes the model to echo it ('Used By Friends' → 'Used By Friends').
    The model has to *read the entries* and write a real human heading."""
    if not member_entries:
        return None
    samples = member_entries[:7]
    lines = []
    for e in samples:
        summary = (e.get("summary") or e.get("text", ""))[:200].replace("\n", " ").strip()
        lines.append(f"- ({e.get('emotion','?')}) {summary}")

    prompt = f"""Below are journal entries the system grouped because they're about the same thing.
Read them, then write a SHORT chapter heading that names what they're about.

Entries:
{chr(10).join(lines)}

What to write:
- 2 to 4 words. Title Case. A noun phrase, not a sentence.
- Name the SITUATION or LIFE-AREA, not the feeling. ("Stalled Job Hunt", not "Frustration". "Late Nights With Friends", not "Tired".)
- Use language a human would say out loud. Not "Used By Friends". Not "Working On Self". Not "Pace Overcommitting". Those read like database tags, not headings.
- Don't name specific people — say "One-Sided Friendships" not "Vikram Issues".
- If they're all about one concrete activity, name the activity ("Skating Practice", "Cooking Routine").
- If they're all about an internal pattern, name the pattern ("Sober Identity", "Old City Nostalgia", "Saying Yes Too Often").

Heading examples that are good: Job Hunt · Sober Mornings · One-Sided Friendships · Building The App · UK Nostalgia · Mom Calls · Skate Progress · Sleep Disruption
Headings that are BAD (tag echoes, not real names): Used By Friends · Working On Self · Pace Overcommitting · Trust Fatigue · Seeing Things Through

Output ONLY the heading. No quotes, no preamble, no period.

Heading:"""

    try:
        raw = call_llama(prompt, temperature=0.4, timeout=60).strip()
    except Exception:
        return None
    if _ai_failed(raw):  # never cache an error as a cluster's name
        return None

    # Take just the first line, strip common prefixes the model leaks
    candidate = raw.splitlines()[0] if raw else ""
    candidate = candidate.strip().strip('"').strip("'").strip("*").strip()
    candidate = re.sub(r"^(name|cluster|theme|title|chapter|heading)\s*:?\s*", "",
                       candidate, flags=re.IGNORECASE).strip()
    candidate = re.sub(r"\.$", "", candidate)

    if not candidate or len(candidate) > 40 or len(candidate.split()) > 6:
        return None
    # Reject clear failures
    low = candidate.lower()
    if low in {"name", "cluster", "theme", "title"} or low.startswith(("here", "this is", "sure")):
        return None
    return candidate


def _background_name_clusters(tasks: List[dict]):
    """Each task: {fp, member_ids, member_entries, hint_terms}.
    Names them via LLM, persists to disk. Skipping fps already in-flight."""
    if not tasks:
        return
    fresh: Dict[str, dict] = {}
    for t in tasks:
        fp = t["fp"]
        try:
            name = _llm_name_cluster(t["member_entries"], t.get("hint_terms", []))
        except Exception:
            name = None
        if name:
            fresh[fp] = {
                "name": name,
                "member_ids": t["member_ids"],
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }
        # Always clear pending so a future call can retry on failure
        with _CLUSTER_NAME_LOCK:
            _CLUSTER_NAME_PENDING.discard(fp)

    if fresh:
        with _CLUSTER_NAME_LOCK:
            cache = _load_cluster_names()
            cache.update(fresh)
            # Bound the cache so it doesn't grow forever (keep newest 500)
            if len(cache) > 500:
                items = sorted(cache.items(), key=lambda kv: kv[1].get("created_at", ""), reverse=True)
                cache = dict(items[:500])
            _save_cluster_names(cache)


def _entry_vec(e: dict) -> List[float]:
    """Return the entry's best representative embedding vector — max-pool of
    chunks if present (catches the strongest signal in long entries), else
    the top-level entry embedding. Returns [] if neither exists."""
    chunks = e.get("chunks") or []
    if chunks:
        # Max-pool component-wise across chunks (same as retrieval)
        vecs = [c.get("embedding") for c in chunks if c.get("embedding")]
        if vecs:
            dim = len(vecs[0])
            return [max(v[i] for v in vecs) for i in range(dim)]
    return e.get("embedding") or []

@app.get("/graph")
def get_graph(limit: int = 250, min_weight: float = 0.22):
    """Return a memory graph of recent entries with named clusters.

    Nodes are entries; edges connect entries that share tags / themes /
    emotion, scored by an **IDF-weighted** Jaccard so common-everywhere
    tags (e.g. 'sleep', 'work') don't dominate similarity. We then run
    connected components, split any mega-cluster (>30% of nodes) by its
    most discriminating sub-feature, and name each cluster after a term
    that *distinguishes* it rather than a term that's globally common.
    """
    entries = load_file(JOURNAL_FILE)
    entries.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    entries = entries[:max(10, min(limit, 500))]

    # ---- Feature extraction ---------------------------------------------
    feats: Dict[str, set] = {}
    raw_tags: Dict[str, set] = {}
    raw_themes: Dict[str, set] = {}
    for e in entries:
        s, tg, th = set(), set(), set()
        for t in e.get("tags", []) or []:
            v = (str(t) or "").strip().lower()
            if v:
                s.add(v); tg.add(v)
        for t in e.get("themes", []) or []:
            v = (str(t) or "").strip().lower()
            if v:
                s.add(v); th.add(v)
        emo = (e.get("emotion") or "").strip().lower()
        if emo: s.add(f"emo:{emo}")
        feats[e["id"]] = s
        raw_tags[e["id"]] = tg
        raw_themes[e["id"]] = th

    nodes = [
        {
            "id": e["id"],
            "short": e["id"][:8],
            "title": (e.get("title") or e.get("summary") or "")[:80],
            "date": (e.get("timestamp") or "")[:10],
            "emotion": e.get("emotion", "neutral"),
            "intensity": e.get("intensity") or 5,
            "tags": e.get("tags", []),
            "themes": e.get("themes", []),
        }
        for e in entries
    ]
    ids = list(feats.keys())
    N = len(ids)

    # ---- IDF weights for every feature ----------------------------------
    # Common tags (sleep across 40% of entries) get a low weight; rare
    # themes (specific phrases) get a high weight. Keeps the giant "shared
    # by everyone" tags from creating one mega-cluster.
    feat_df = Counter()
    for s in feats.values():
        for f in s:
            feat_df[f] += 1
    feat_idf: Dict[str, float] = {}
    for f, df in feat_df.items():
        # +1 smoothing; cap to a sensible range
        feat_idf[f] = math.log((N + 1) / (df + 1)) + 1.0

    def _weighted_jaccard(a: set, b: set) -> float:
        if not a or not b: return 0.0
        inter = a & b
        union = a | b
        if not inter: return 0.0
        wi = sum(feat_idf.get(f, 1.0) for f in inter)
        wu = sum(feat_idf.get(f, 1.0) for f in union)
        return wi / wu if wu else 0.0

    # ---- Edges: SEMANTIC similarity (embeddings) + Jaccard tiebreak -----
    # Primary signal is cosine over entry embeddings. Two entries are linked
    # when their semantic similarity clears EMBED_THRESHOLD. For pairs where
    # one or both entries don't have an embedding yet (cold-start / mid-
    # backfill), we fall back to IDF-Jaccard so the graph still works.
    EMBED_THRESHOLD = 0.62
    JACCARD_FALLBACK_THRESHOLD = max(0.18, min_weight)
    entry_by_id = {e["id"]: e for e in entries}
    vecs = {nid: _entry_vec(entry_by_id[nid]) for nid in ids}

    edges = []
    for i in range(N):
        a_id = ids[i]
        a_vec = vecs[a_id]
        a_feats = feats[a_id]
        for j in range(i + 1, N):
            b_id = ids[j]
            b_vec = vecs[b_id]
            b_feats = feats[b_id]

            cos = cosine_similarity(a_vec, b_vec) if a_vec and b_vec else 0.0
            jac = _weighted_jaccard(a_feats, b_feats) if a_feats and b_feats else 0.0

            # Primary gate: semantic similarity. Secondary: shared concrete tags.
            keep = False
            weight = 0.0
            if cos >= EMBED_THRESHOLD:
                # Boost slightly when tags also align (entries that share both
                # meaning AND vocabulary). Cap at 1.0.
                weight = min(1.0, cos + 0.15 * jac)
                keep = True
            elif (not a_vec or not b_vec) and jac >= JACCARD_FALLBACK_THRESHOLD:
                # Backfill in progress — keep tag-based edge so the graph isn't empty
                weight = jac
                keep = True

            if not keep:
                continue

            shared = sorted(a_feats & b_feats,
                            key=lambda f: -feat_idf.get(f, 1.0))[:5]
            edges.append({
                "source": a_id,
                "target": b_id,
                "weight": round(weight, 3),
                "shared": shared,
            })

    # Kick off a tiny backfill in the background so missing embeddings get
    # filled by the next /graph call. Doesn't block this response.
    if any(not v for v in vecs.values()):
        def _bg_graph_backfill():
            all_entries = load_file(JOURNAL_FILE)
            if backfill_entry_embeddings(all_entries):
                _save_embeddings(JOURNAL_FILE, all_entries)
        try:
            _run_insight_in_background("graph_embed_backfill", _bg_graph_backfill)
        except Exception:
            pass

    # ---- Connected components (union-find) -----------------------------
    parent: Dict[str, str] = {nid: nid for nid in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for ed in edges:
        union(ed["source"], ed["target"])

    component_of: Dict[str, str] = {nid: find(nid) for nid in ids}
    by_component: Dict[str, List[str]] = defaultdict(list)
    for nid, comp in component_of.items():
        by_component[comp].append(nid)

    # Pull out singletons into a synthetic "solo" bucket
    singletons = [members[0] for members in by_component.values() if len(members) == 1]
    for nid in singletons:
        if nid in by_component:
            del by_component[nid]
    if singletons:
        by_component["__solo__"] = list(singletons)

    # ---- Mega-cluster splitting -----------------------------------------
    # If any one component holds more than MEGA_FRACTION of the (non-solo)
    # nodes, partition it by its most-discriminating tag/theme into
    # sub-clusters. We never split below MIN_SUBCLUSTER_SIZE per piece.
    MEGA_FRACTION = 0.30
    MIN_SUBCLUSTER_SIZE = 3
    non_solo_total = sum(len(v) for k, v in by_component.items() if k != "__solo__")

    def _split_mega(members: List[str]) -> List[List[str]]:
        """Greedy split: find the highest-IDF tag/theme that covers a
        meaningful subset of members, partition by 'has it' / 'doesn't',
        recurse if the larger side is still mega. Returns list of buckets."""
        if len(members) < MIN_SUBCLUSTER_SIZE * 2:
            return [members]
        # Candidate features inside this cluster — by IDF × prevalence
        feat_count = Counter()
        for nid in members:
            for f in feats[nid]:
                if not f.startswith("emo:"):  # emotion is a weak signal here
                    feat_count[f] += 1
        if not feat_count:
            return [members]
        # Score = idf × min(count, M-count): favours splits that cleave roughly in half
        best_f, best_score = None, 0
        for f, c in feat_count.items():
            other = len(members) - c
            if c < MIN_SUBCLUSTER_SIZE or other < MIN_SUBCLUSTER_SIZE:
                continue
            balance = min(c, other) / max(c, other)  # 1.0 = perfectly balanced
            score = feat_idf.get(f, 1.0) * balance * (1.0 + math.log(c))
            if score > best_score:
                best_score = score; best_f = f
        if not best_f:
            return [members]
        with_f, without_f = [], []
        for nid in members:
            (with_f if best_f in feats[nid] else without_f).append(nid)
        # Recurse if the bigger side is still mega-sized
        out = []
        for bucket in (with_f, without_f):
            if len(bucket) > non_solo_total * MEGA_FRACTION and len(bucket) >= MIN_SUBCLUSTER_SIZE * 2:
                out.extend(_split_mega(bucket))
            elif bucket:
                out.append(bucket)
        return out

    # Apply mega-split
    refined: Dict[str, List[str]] = {}
    split_counter = 0
    for cid, members in by_component.items():
        if cid == "__solo__":
            refined[cid] = members
            continue
        if non_solo_total > 0 and len(members) > non_solo_total * MEGA_FRACTION and len(members) >= MIN_SUBCLUSTER_SIZE * 2:
            buckets = _split_mega(members)
            for b in buckets:
                if not b: continue
                key = f"split_{split_counter}_{b[0][:6]}"
                split_counter += 1
                refined[key] = b
        else:
            refined[cid] = members
    by_component = refined

    # ---- Discriminating-feature cluster naming -------------------------
    # A cluster's name should be a feature that's *common inside* but
    # *not in everything else*. We compute per-cluster TF-IDF over the
    # tags/themes and pick the top non-emotion candidate.
    SKIP_TAGS = {"work", "life", "day", "today", "thing", "stuff", "time", "things"}

    # Total presence of each feature across the WHOLE graph (for IDF inside naming)
    GLOBAL_PREVALENCE = {f: df / max(N, 1) for f, df in feat_df.items()}

    def _label_for(members: List[str]) -> Dict[str, Any]:
        if len(members) == 1 and members[0] in singletons:
            return {"name": "Unconnected", "kind": "solo",
                    "size": len(members), "top_terms": [], "top_emotion": None}

        themes_in = Counter()
        tags_in = Counter()
        emotions = Counter()
        for nid in members:
            for t in raw_themes.get(nid, set()):
                themes_in[t] += 1
            for t in raw_tags.get(nid, set()):
                tags_in[t] += 1
        for n in nodes:
            if n["id"] in members:
                emotions[n["emotion"]] += 1

        size = len(members)
        # TF-IDF score per candidate: (count_in_cluster / size) × IDF
        def _score(term: str, count: int) -> float:
            tf = count / size
            global_share = GLOBAL_PREVALENCE.get(term, 0.0001)
            # IDF-like signal; heavily punish terms that appear in >60% of the graph
            if global_share > 0.6:
                return 0.0
            return tf * feat_idf.get(term, 1.0) * (1.0 + math.log(count))

        coverage = max(2, size // 4)
        theme_candidates = [(t, c, _score(t, c)) for t, c in themes_in.items() if c >= coverage]
        theme_candidates.sort(key=lambda x: -x[2])

        tag_candidates = [(t, c, _score(t, c)) for t, c in tags_in.items()
                          if c >= coverage and t not in SKIP_TAGS]
        tag_candidates.sort(key=lambda x: -x[2])

        # Themes preferred — they read better as names
        if theme_candidates and theme_candidates[0][2] > 0:
            name = theme_candidates[0][0].title()
            kind = "theme"
            top_terms = [t for t, _, _ in theme_candidates[:3]]
        elif tag_candidates and tag_candidates[0][2] > 0:
            name = "#" + tag_candidates[0][0]
            kind = "tag"
            top_terms = ["#" + t for t, _, _ in tag_candidates[:3]]
        else:
            top_emo = emotions.most_common(1)
            if top_emo:
                name = top_emo[0][0].capitalize() + " moments"
                kind = "emotion"
                top_terms = [e for e, _ in emotions.most_common(3)]
            else:
                name = "Cluster"
                kind = "other"
                top_terms = []

        return {
            "name": name, "kind": kind, "size": size,
            "top_terms": top_terms,
            "top_emotion": emotions.most_common(1)[0][0] if emotions else None,
        }

    clusters_out: List[dict] = []
    cluster_id_for_node: Dict[str, str] = {}
    used_names = set()
    for comp_root, members in by_component.items():
        info = _label_for(members)
        # Disambiguate if two clusters happen to land on the same primary
        # name (e.g. both pick #sleep). Suffix the second one with the
        # next-best term in its top_terms list.
        name = info["name"]
        if name in used_names and len(info.get("top_terms", [])) > 1:
            for alt in info["top_terms"][1:]:
                alt_name = alt.title() if not alt.startswith("#") else alt
                if alt_name not in used_names:
                    info["name"] = alt_name
                    break
        used_names.add(info["name"])

        cid = comp_root[:8] if comp_root != "__solo__" else "solo"
        cluster_record = {"id": cid, **info, "members": members}
        clusters_out.append(cluster_record)
        for nid in members:
            cluster_id_for_node[nid] = cid

    clusters_out.sort(key=lambda c: (c["id"] == "solo", -c["size"], c["name"]))

    # ---- LLM cluster naming (cached + dynamic) -------------------------
    # Each cluster gets a fingerprint over its sorted member ids. If we've
    # named this exact composition before, reuse the cached name. If a
    # previously-named cluster overlaps ours by >=70% (you added a couple
    # entries), inherit its name so the cluster stays recognisable. Only
    # genuinely new compositions trigger a (background) LLM naming pass.
    cache = _load_cluster_names()
    naming_tasks: List[dict] = []
    naming_used_names: set = set()
    for cl in clusters_out:
        if cl["id"] == "solo" or cl.get("size", 0) < 2:
            cl["named_by"] = "fallback"
            continue
        members = cl.get("members") or []
        fp = _cluster_fingerprint(members)
        cl["fingerprint"] = fp

        cached = cache.get(fp)
        if cached and cached.get("name"):
            cl["name"] = cached["name"]
            cl["named_by"] = "cache"
        else:
            similar = _find_similar_cluster(set(members), cache, threshold=0.70)
            if similar and similar.get("name"):
                cl["name"] = similar["name"]
                cl["named_by"] = "cache_similar"
            else:
                # Queue an LLM name. We don't block; the next /graph call
                # picks it up from cache. Use the fallback (extracted tag/theme)
                # name in the meantime.
                cl["named_by"] = "pending"
                with _CLUSTER_NAME_LOCK:
                    if fp not in _CLUSTER_NAME_PENDING:
                        _CLUSTER_NAME_PENDING.add(fp)
                        member_entries = [entry_by_id[mid] for mid in members
                                          if mid in entry_by_id]
                        naming_tasks.append({
                            "fp": fp,
                            "member_ids": list(members),
                            "member_entries": member_entries,
                            "hint_terms": [],  # deliberately withheld — see _llm_name_cluster
                        })

        # De-dupe display names (e.g. two clusters both inherit "Job Hunt")
        if cl["name"] in naming_used_names:
            cl["name"] = f"{cl['name']} ({cl['size']})"
        naming_used_names.add(cl["name"])

    if naming_tasks:
        try:
            _run_insight_in_background(
                "cluster_naming",
                _background_name_clusters,
                naming_tasks,
            )
        except Exception:
            pass

    # ---- Per-node degree + cluster assignment --------------------------
    deg = Counter()
    for ed in edges:
        deg[ed["source"]] += 1
        deg[ed["target"]] += 1
    for n in nodes:
        n["degree"] = deg.get(n["id"], 0)
        n["cluster_id"] = cluster_id_for_node.get(n["id"], "solo")

    return {
        "nodes": nodes,
        "edges": edges,
        "clusters": [
            {k: v for k, v in c.items() if k != "members"}
            for c in clusters_out
        ],
        "node_count": len(nodes),
        "edge_count": len(edges),
        "cluster_count": sum(1 for c in clusters_out if c["id"] != "solo"),
        "pending_names": sum(1 for c in clusters_out if c.get("named_by") == "pending"),
    }


# ---------------------------------------------------------------------------
# People — social CRM
#
# Two layers that merge at read time:
#   - DERIVED (recomputed from entries): mention count, dates, typical journal
#     mood on days you wrote about them, co-occurring themes. Same as before.
#   - CRM (persisted in people.json): relationship type, birthday, desired
#     check-in cadence, manual notes, pinned/hidden state. Survives entry
#     edits/deletes so you never lose what you've recorded about someone.
#
# Names auto-create a CRM record on /save (see _upsert_people_from_entry).
# This is the relationships-side complement to the memory graph.
# ---------------------------------------------------------------------------

RELATIONSHIP_TYPES = {"friend", "family", "partner", "mentor", "colleague", "other"}


def _person_key(name: str) -> str:
    """Normalise so 'Mom', 'mom', 'MOM' (and 'José', 'Jose') collapse to one node."""
    return entry_analysis.person_key(name)


def _load_people_store() -> Dict[str, dict]:
    """The persisted CRM layer, keyed by _person_key. Always a dict."""
    data = load_file(PEOPLE_FILE, default={})
    return data if isinstance(data, dict) else {}


def _save_people_store(store: Dict[str, dict]) -> None:
    save_file(PEOPLE_FILE, store)


def _record_for(store: Dict[str, dict], key: str) -> dict:
    """Existing CRM record, or a new one named as the journal writes it."""
    if key in store:
        return store[key]
    derived = _derive_people_stats(load_file(JOURNAL_FILE)).get(key) or {}
    return _new_person_record(key, derived.get("derived_name") or key)


def _new_person_record(key: str, name: str, now: Optional[str] = None) -> dict:
    """A blank CRM record. Manual fields start empty; the name is a seed the
    user can override."""
    now = now or datetime.now().isoformat()
    return {
        "key": key,
        "name": (name or key).strip()[:40],
        "relationship": None,
        "birthday": None,
        "cadence_days": None,
        "last_contact": None,   # manual "I reached out" timestamp
        "notes": [],
        "aliases": [],
        "pinned": False,
        "hidden": False,
        "created_at": now,
        "updated_at": now,
    }


def _upsert_people_from_entry(entry: dict) -> None:
    """Ensure every person named in an entry has a CRM record. Creates new
    records on first mention; never overwrites manual fields. Called from
    /save and /journal PUT so the People page auto-populates as you write."""
    names = entry.get("people") or []
    if not names:
        return
    with file_lock(PEOPLE_FILE):
        store = _load_people_store()
        changed = False
        for raw in names:
            key = _person_key(raw)
            if not key or key in store:
                continue
            store[key] = _new_person_record(key, str(raw))
            changed = True
        if changed:
            _save_people_store(store)


def _birthday_in_days(birthday: Optional[str]) -> Optional[int]:
    """Days until the next occurrence of a birthday. Accepts 'YYYY-MM-DD' or
    'MM-DD'. Returns None if unparseable/empty."""
    if not birthday:
        return None
    m = re.search(r"(?:(\d{4})-)?(\d{1,2})-(\d{1,2})", birthday.strip())
    if not m:
        return None
    try:
        month, day = int(m.group(2)), int(m.group(3))
        today = date.today()
        nxt = date(today.year, month, day)
        if nxt < today:
            nxt = date(today.year + 1, month, day)
        return (nxt - today).days
    except Exception:
        return None


def _person_crm_signals(crm: dict, last_seen: Optional[str]) -> dict:
    """Cheap deterministic status flags for the UI chips. 'Overdue' is judged
    against the most recent *touch* — either a journal mention or a manually
    logged catch-up — so reaching out clears the flag even if you didn't
    journal about it. (Phase 2 builds the full reach-out engine on top.)"""
    out: Dict[str, Any] = {
        "days_since_last_seen": None,   # since last journal mention
        "days_since_contact": None,     # since manual catch-up
        "last_contact": crm.get("last_contact"),
        "overdue": False,
        "birthday_in_days": None,
    }
    now = datetime.now()
    seen_dt = _safe_dt(last_seen) if last_seen else None
    if seen_dt:
        out["days_since_last_seen"] = max(0, (now - seen_dt).days)
    contact_dt = _safe_dt(crm.get("last_contact")) if crm.get("last_contact") else None
    if contact_dt:
        out["days_since_contact"] = max(0, (now - contact_dt).days)

    # Effective gap = days since whichever touch is most recent.
    candidates = [d for d in (out["days_since_last_seen"], out["days_since_contact"]) if d is not None]
    effective = min(candidates) if candidates else None
    cadence = crm.get("cadence_days")
    if isinstance(cadence, int) and cadence > 0 and effective is not None:
        out["overdue"] = effective > cadence
    out["birthday_in_days"] = _birthday_in_days(crm.get("birthday"))
    return out


def _derive_people_stats(entries: List[dict]) -> Dict[str, dict]:
    """The entry-derived layer: scan all entries and aggregate per person.
    Returns key -> processed stats (newest-first entry list, full length —
    callers truncate). Shared by /people and /people/{key}."""
    by_key: Dict[str, dict] = {}
    for e in entries:
        ppl = e.get("people") or []
        if not ppl:
            continue
        ts = (e.get("timestamp") or "")
        emo = (e.get("emotion") or "neutral").lower()
        intensity = e.get("intensity")
        themes = e.get("themes") or []
        tags = e.get("tags") or []
        for raw_name in ppl:
            key = _person_key(raw_name)
            if not key:
                continue
            rec = by_key.setdefault(key, {
                "names": Counter(), "mentions": 0,
                "first_seen": ts, "last_seen": ts,
                "emotions": Counter(), "intensities": [],
                "themes": Counter(), "tags": Counter(), "entries": [],
            })
            rec["names"][raw_name] += 1
            rec["mentions"] += 1
            if ts:
                if not rec["first_seen"] or ts < rec["first_seen"]:
                    rec["first_seen"] = ts
                if not rec["last_seen"] or ts > rec["last_seen"]:
                    rec["last_seen"] = ts
            rec["emotions"][emo] += 1
            if isinstance(intensity, (int, float)):
                rec["intensities"].append(float(intensity))
            for t in themes: rec["themes"][str(t).lower()] += 1
            for t in tags:   rec["tags"][str(t).lower()] += 1
            rec["entries"].append({
                "id": e["id"], "date": ts[:10], "emotion": emo,
                "intensity": intensity,
                "title": e.get("title") or e.get("summary") or "",
            })

    derived: Dict[str, dict] = {}
    for key, rec in by_key.items():
        avg_int = round(sum(rec["intensities"]) / len(rec["intensities"]), 2) if rec["intensities"] else None
        rec["entries"].sort(key=lambda x: x.get("date", ""), reverse=True)
        derived[key] = {
            "key": key,
            "derived_name": rec["names"].most_common(1)[0][0],
            "mentions": rec["mentions"],
            "first_seen": rec["first_seen"][:10] if rec["first_seen"] else None,
            "last_seen":  rec["last_seen"][:10] if rec["last_seen"] else None,
            "last_seen_ts": rec["last_seen"] or None,
            "top_emotion": rec["emotions"].most_common(1)[0][0] if rec["emotions"] else None,
            "emotion_breakdown": rec["emotions"].most_common(),
            "avg_intensity": avg_int,
            "top_themes": [t for t, _ in rec["themes"].most_common(4)],
            "top_tags":   [t for t, _ in rec["tags"].most_common(4)],
            "entries": rec["entries"],
        }
    return derived


def _merge_person(key: str, derived: Optional[dict], crm: Optional[dict],
                  entry_limit: int = 8) -> dict:
    """Combine the derived stats and the CRM record into one public object.
    Either side may be missing (CRM-only person, or entry-only person that
    has no record yet)."""
    d = derived or {}
    c = crm or {}
    signals = _person_crm_signals(c, d.get("last_seen_ts"))
    return {
        "key": key,
        "name": (c.get("name") or d.get("derived_name") or key),
        "mentions": d.get("mentions", 0),
        "first_seen": d.get("first_seen"),
        "last_seen": d.get("last_seen"),
        "top_emotion": d.get("top_emotion"),
        "emotion_breakdown": d.get("emotion_breakdown", []),
        "avg_intensity": d.get("avg_intensity"),
        "top_themes": d.get("top_themes", []),
        "top_tags": d.get("top_tags", []),
        "entries": (d.get("entries") or [])[:entry_limit],
        # CRM layer
        "relationship": c.get("relationship"),
        "birthday": c.get("birthday"),
        "cadence_days": c.get("cadence_days"),
        "notes": c.get("notes", []),
        "pinned": bool(c.get("pinned")),
        "hidden": bool(c.get("hidden")),
        "has_record": bool(crm),
        # deterministic status signals for the UI chips
        **signals,
    }


def _person_has_crm_data(c: Optional[dict]) -> bool:
    """True when a CRM record holds something worth showing on its own (so a
    notes-only person stays visible even with zero current mentions)."""
    if not c:
        return False
    return bool(c.get("notes") or c.get("relationship") or c.get("birthday")
                or c.get("cadence_days") or c.get("pinned"))


@app.get("/people")
def get_people(min_mentions: int = 1, limit: int = 100, include_hidden: bool = False):
    """Everyone mentioned across the journal, merged with the CRM layer.

    Each person carries derived stats (mentions, dates, dominant mood, themes,
    recent entries) plus CRM fields (relationship, birthday, cadence, notes,
    pinned/hidden) and deterministic signals (days_since_last_seen, overdue,
    birthday_in_days) for the status chips.
    """
    entries = load_file(JOURNAL_FILE)
    derived = _derive_people_stats(entries)
    store = _load_people_store()

    out: List[dict] = []
    for key in (set(derived) | set(store)):
        d = derived.get(key)
        c = store.get(key)
        mentions = (d or {}).get("mentions", 0)
        # Keep if mentioned enough, OR if there's real CRM data to show.
        if mentions < min_mentions and not _person_has_crm_data(c):
            continue
        person = _merge_person(key, d, c)
        if person["hidden"] and not include_hidden:
            continue
        out.append(person)

    # Pinned first, then most-mentioned, then alphabetical.
    out.sort(key=lambda p: (not p["pinned"], -p["mentions"], p["name"].lower()))
    return {"people": out[:limit], "total": len(out)}


@app.get("/people/{key}")
def get_person(key: str):
    """One person, merged. Includes a longer entry timeline for the detail view."""
    key = _person_key(key)
    if not key:
        raise HTTPException(400, "Invalid person key")
    derived = _derive_people_stats(load_file(JOURNAL_FILE))
    crm = _load_people_store().get(key)
    if key not in derived and not crm:
        raise HTTPException(404, "Person not found")
    return _merge_person(key, derived.get(key), crm, entry_limit=50)


@app.put("/people/{key}")
def update_person(key: str, data: PersonUpdate):
    """Set CRM fields on a person (partial update). Creates the record if it
    doesn't exist yet — e.g. adding someone you've only chatted about."""
    key = _person_key(key)
    if not key:
        raise HTTPException(400, "Invalid person key")
    with file_lock(PEOPLE_FILE):
        store = _load_people_store()
        rec = _record_for(store, key)

        fields = data.model_dump(exclude_unset=True)
        if "relationship" in fields:
            rel = fields["relationship"]
            if rel is not None and rel not in RELATIONSHIP_TYPES:
                raise HTTPException(400, f"relationship must be one of {sorted(RELATIONSHIP_TYPES)}")
            rec["relationship"] = rel
        if "name" in fields:
            rec["name"] = (fields["name"] or "").strip()[:40] or rec.get("name") or key
        if "birthday" in fields:
            bd = (fields["birthday"] or "").strip() or None
            if bd is not None and _birthday_in_days(bd) is None:
                raise HTTPException(400, "birthday must be 'YYYY-MM-DD' or 'MM-DD'")
            rec["birthday"] = bd
        if "cadence_days" in fields:
            cd = fields["cadence_days"]
            rec["cadence_days"] = int(cd) if isinstance(cd, int) and cd > 0 else None
        if "pinned" in fields:
            rec["pinned"] = bool(fields["pinned"])
        if "hidden" in fields:
            rec["hidden"] = bool(fields["hidden"])
        rec["updated_at"] = datetime.now().isoformat()
        store[key] = rec
        _save_people_store(store)

    derived = _derive_people_stats(load_file(JOURNAL_FILE))
    return _merge_person(key, derived.get(key), rec, entry_limit=50)


@app.post("/people/{key}/notes")
def add_person_note(key: str, data: PersonNoteInput):
    """Append a dated manual note to a person's timeline."""
    key = _person_key(key)
    text = (data.text or "").strip()
    if not key:
        raise HTTPException(400, "Invalid person key")
    if not text:
        raise HTTPException(400, "Note is empty")
    with file_lock(PEOPLE_FILE):
        store = _load_people_store()
        rec = _record_for(store, key)
        note = {"id": str(uuid.uuid4()), "text": text[:2000],
                "created_at": datetime.now().isoformat()}
        rec.setdefault("notes", []).append(note)
        rec["updated_at"] = note["created_at"]
        store[key] = rec
        _save_people_store(store)
    return {"status": "added", "note": note}


@app.delete("/people/{key}/notes/{note_id}")
def delete_person_note(key: str, note_id: str):
    key = _person_key(key)
    with file_lock(PEOPLE_FILE):
        store = _load_people_store()
        rec = store.get(key)
        if not rec:
            raise HTTPException(404, "Person not found")
        notes = rec.get("notes", [])
        kept = [n for n in notes if n.get("id") != note_id]
        if len(kept) == len(notes):
            raise HTTPException(404, "Note not found")
        rec["notes"] = kept
        rec["updated_at"] = datetime.now().isoformat()
        store[key] = rec
        _save_people_store(store)
    return {"status": "deleted"}


@app.post("/people/{key}/checkin")
def log_person_checkin(key: str):
    """Record that you reached out today — resets the overdue clock even when
    you didn't write a journal entry about it. Creates the record if needed."""
    key = _person_key(key)
    if not key:
        raise HTTPException(400, "Invalid person key")
    with file_lock(PEOPLE_FILE):
        store = _load_people_store()
        rec = _record_for(store, key)
        now = datetime.now().isoformat()
        rec["last_contact"] = now
        rec["updated_at"] = now
        store[key] = rec
        _save_people_store(store)
    derived = _derive_people_stats(load_file(JOURNAL_FILE))
    return _merge_person(key, derived.get(key), rec, entry_limit=50)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {"app": "Innerbloom", "model": MODEL, "reader_model": reader_model(), "status": "ok"}


@app.get("/health")
def health():
    if PROVIDER == "gemini":
        return {"ollama": "up" if GEMINI_API_KEY else "down", "provider": "gemini"}
    try:
        r = requests.get(OLLAMA_TAGS_URL, timeout=3)
        return {"ollama": "up", "models": r.json(), "reader_model": reader_model()}
    except Exception as e:
        return {"ollama": "down", "error": str(e)}