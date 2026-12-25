"""
Backtest for Innerbloom backend.

Runs end-to-end against FastAPI's TestClient with Ollama + Spotify mocked.
Every route is exercised; stats/retrieval are validated with known data.
"""

import os, sys, json, tempfile, shutil, time, threading
from datetime import datetime, timedelta
from unittest.mock import patch, MagicMock

# Fresh data dir per run
TMP = tempfile.mkdtemp(prefix="innerbloom_test_")
os.environ["INNERBLOOM_DATA_DIR"] = TMP
os.environ["INNERBLOOM_MODEL"] = "test-model"
os.environ["INNERBLOOM_READER_MODEL"] = "test-reader"  # no Ollama lookups in tests

# Import after env is set
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as innerbloom_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(innerbloom_app.app, base_url="http://127.0.0.1:5000")
# The automatic insight refresh (every few saves) waits for a quiet moment in
# a background thread; tests run insight jobs explicitly instead.
innerbloom_app.AUTO_REFRESH_EVERY = 10 ** 6

# ---------- tiny helpers ----------

PASS = 0
FAIL = 0
FAILURES = []

def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ✔ {name}")
    else:
        FAIL += 1
        FAILURES.append(f"{name}  — {detail}")
        print(f"  ✘ {name}  — {detail}")

def section(title):
    print(f"\n== {title} ==")

# ---------- LLM mocks ----------

def fake_llama(prompt, system="", temperature=0.7, timeout=180, model=""):
    if "Return ONLY a compact JSON object" in prompt:
        return '{"emotion":"happy","intensity":7,"summary":"A good day at work.","tags":["work","life","focus"],"themes":["productivity","growth"]}'
    if "exactly 3 follow-up questions" in prompt:
        return "What felt most alive today?\nWhat would you change if you could?\nWhat are you avoiding naming?"
    if "ONE short journaling prompt" in prompt:
        return "What surprised you today?"
    if "weekly review" in prompt.lower():
        return "**Highlight:** A win.\n**What weighed:** Stress.\n**Carry forward:** Rest."
    if "monthly review" in prompt.lower() or "monthly" in prompt.lower():
        return "**Overall arc:** Growth. **What you learned:** Patience. **What drained you:** Overcommitting. **What nourished you:** Walks. **Intention:** Sleep earlier."
    if "14-day window" in prompt:
        return "Your music has been lighter when your journal brightens, suggesting you self-soothe with tempo."
    if "recent journal" in prompt.lower():
        return "**Emotional trend:** Upward. **Recurring themes:** Work, sleep. **Blind spot:** Rest. **Suggestion:** Block one walk a day."
    return "Mocked reply."

def fake_llama_stream(prompt, system="", temperature=0.7):
    for token in ["Hello", " from", " Innerbloom", ".", " This", " references", " [cite:", "aaaaaaaa", "]."]:
        yield token

# ---------- Spotify mocks ----------

FAKE_SPOTIFY = {
    "recently_played": {
        "items": [
            {"track": {"id": "t1", "name": "Song 1", "artists": [{"name": "A1"}],
                       "album": {"name": "Alb", "images": [{"url": "x"}]},
                       "duration_ms": 200000, "popularity": 50},
             "played_at": (datetime.utcnow() - timedelta(days=1)).isoformat() + "Z"},
            {"track": {"id": "t2", "name": "Song 2", "artists": [{"name": "A2"}],
                       "album": {"name": "Alb2", "images": []},
                       "duration_ms": 180000, "popularity": 30},
             "played_at": datetime.utcnow().isoformat() + "Z"},
        ]
    },
    "audio_features": {"audio_features": [
        {"id": "t1", "valence": 0.7, "energy": 0.6, "danceability": 0.5, "tempo": 120.0},
        {"id": "t2", "valence": 0.3, "energy": 0.4, "danceability": 0.4, "tempo": 90.0},
    ]},
    "me": {"id": "u1", "display_name": "Tester", "email": "t@x", "images": [{"url": "pic"}]},
    "top_tracks": {"items": [
        {"id": "tt1", "name": "Top Song", "artists": [{"name": "Topper"}],
         "album": {"images": [{"url": "img"}]}, "popularity": 90}
    ]},
    "token": {"access_token": "acc", "refresh_token": "ref", "expires_in": 3600, "scope": "x"},
}

def fake_spotify_post(url, data=None, headers=None, timeout=None, **kw):
    m = MagicMock()
    if "accounts.spotify.com/api/token" in url:
        m.status_code = 200
        m.json.return_value = FAKE_SPOTIFY["token"]
        return m
    m.status_code = 404
    return m

def fake_spotify_get(url, headers=None, params=None, timeout=None, **kw):
    m = MagicMock()
    if "/me/player/recently-played" in url:
        m.status_code = 200
        m.json.return_value = FAKE_SPOTIFY["recently_played"]
    elif "/audio-features" in url:
        m.status_code = 200
        m.json.return_value = FAKE_SPOTIFY["audio_features"]
    elif url.endswith("/v1/me"):
        m.status_code = 200
        m.json.return_value = FAKE_SPOTIFY["me"]
    elif "/me/top/" in url:
        m.status_code = 200
        m.json.return_value = FAKE_SPOTIFY["top_tracks"]
    else:
        m.status_code = 404
        m.json.return_value = {}
        m.text = "not found"
    return m

def fake_health_get(url, timeout=None, **kw):
    m = MagicMock()
    if "api/tags" in url:
        m.status_code = 200
        m.json.return_value = {"models": [{"name": "llama3.2:3b"}]}
        return m
    return fake_spotify_get(url, **kw)


# =========================================================================
# Unit tests (non-HTTP helpers)
# =========================================================================

def test_unit_helpers():
    section("Unit helpers")

    # tokenize
    toks = innerbloom_app.tokenize("I had a great day at WORK, learning python!")
    check("tokenize drops stopwords", "had" not in toks and "great" in toks,
          f"got {toks}")
    check("tokenize lowercases", "work" in toks, f"got {toks}")

    # extract_json — plain
    j = innerbloom_app.extract_json('{"a": 1}')
    check("extract_json plain", j == {"a": 1}, str(j))

    # extract_json — with prose wrapper
    j = innerbloom_app.extract_json('Sure! {"a": 2, "b": "c"} — hope that helps')
    check("extract_json extracts from prose", j == {"a": 2, "b": "c"}, str(j))

    # extract_json — trailing comma (common LLM slip)
    j = innerbloom_app.extract_json('{"a": 1, "b": 2,}')
    check("extract_json tolerant of trailing comma", j == {"a": 1, "b": 2}, str(j))

    # extract_json — single quotes
    j = innerbloom_app.extract_json("{'a': 1, 'b': 2}")
    check("extract_json tolerant of single quotes", j == {"a": 1, "b": 2}, str(j))

    # extract_json — malformed
    j = innerbloom_app.extract_json("totally not json at all")
    check("extract_json returns None on garbage", j is None)

    # analyze_entry — a JSON list reply is a failed reading, not a crash
    with patch.object(innerbloom_app, "call_llama", return_value="[1, 2]"):
        a = innerbloom_app.analyze_entry("Anything.")
    check("list reply marks analysis failed", a["analysis_status"] == "failed", str(a))

    # score_entry + retrieve_relevant
    entries = [
        {"id": "a", "text": "I love cooking pasta with garlic", "tags": ["food"], "themes": [],
         "timestamp": datetime.now().isoformat()},
        {"id": "b", "text": "Work was brutal again today", "tags": ["work"], "themes": [],
         "timestamp": (datetime.now() - timedelta(days=30)).isoformat()},
        {"id": "c", "text": "Ate pasta and relaxed", "tags": ["food", "rest"], "themes": [],
         "timestamp": (datetime.now() - timedelta(days=1)).isoformat()},
    ]
    hits = innerbloom_app.retrieve_relevant(entries, "pasta", k=2)
    check("retrieve finds pasta entries", any(e["id"] == "a" for e in hits) and any(e["id"] == "c" for e in hits),
          f"got {[e['id'] for e in hits]}")
    check("retrieve includes recent entry as grounding", any(e["id"] == "a" for e in hits))

    # streak
    e = [{"timestamp": (datetime.now() - timedelta(days=i)).isoformat()} for i in [0, 1, 2, 5, 6]]
    s = innerbloom_app.compute_streak(e)
    check("streak current=3", s["current"] == 3, str(s))
    check("streak longest>=3", s["longest"] >= 3, str(s))

    # streak — empty
    s = innerbloom_app.compute_streak([])
    check("streak empty=0/0", s == {"current": 0, "longest": 0})

    # streak — yesterday still counts toward current streak
    e = [{"timestamp": (datetime.now() - timedelta(days=i)).isoformat()} for i in [1, 2, 3]]
    s = innerbloom_app.compute_streak(e)
    check("streak honours yesterday start", s["current"] == 3, str(s))

    # format_context returns citation-ready ids
    ctx = innerbloom_app.format_context([{"id": "abcd1234-xxxx", "text": "hi", "timestamp": "2024-01-01T00:00:00",
                                       "emotion": "calm", "tags": ["x"]}])
    check("format_context embeds short id", "id=abcd1234" in ctx, ctx[:80])

    # extract_citations
    rels = [{"id": "aaaaaaaa-1111", "title": "T", "timestamp": "2024-01-01T00:00:00", "emotion": "happy"}]
    got = innerbloom_app.extract_citations("Great thinking [cite:aaaaaaaa]", rels)
    check("extract_citations resolves short id", len(got) == 1 and got[0]["id"] == "aaaaaaaa-1111", str(got))

    # clean_reply strips tokens
    cleaned = innerbloom_app.clean_reply("Hi [cite:abc12345]. Nice.")
    check("clean_reply strips [cite:]", "[cite:" not in cleaned and "Hi" in cleaned, cleaned)


# =========================================================================
# Journal routes
# =========================================================================

def test_journal_routes():
    section("Journal routes")

    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama):
        r = client.post("/save", json={"text": "I had a great day at work today.", "mood": 7})
        check("POST /save 200", r.status_code == 200, r.text[:120])
        entry_id = r.json()["entry"]["id"]
        check("entry has analysis fields", all(k in r.json()["entry"]
              for k in ["emotion", "intensity", "summary", "tags", "themes", "word_count"]))

        # Empty entry -> 400
        r = client.post("/save", json={"text": "   "})
        check("POST /save 400 on empty", r.status_code == 400)

        # Add a second entry so we can filter
        client.post("/save", json={"text": "Another reflective evening after a long day."})

        r = client.get("/journal")
        check("GET /journal 200", r.status_code == 200)
        check("GET /journal returns entries", len(r.json()["entries"]) >= 2,
              f"got {r.json().get('total')}")

        r = client.get("/journal", params={"q": "work"})
        check("GET /journal q= filters", len(r.json()["entries"]) >= 1)

        r = client.get(f"/journal/{entry_id}")
        check("GET /journal/{id} 200", r.status_code == 200 and r.json()["id"] == entry_id)

        r = client.get("/journal/does-not-exist")
        check("GET /journal/{id} 404", r.status_code == 404)

        r = client.put(f"/journal/{entry_id}", json={"title": "Updated title"})
        check("PUT /journal title-only 200", r.status_code == 200
              and r.json()["entry"]["title"] == "Updated title")

        r = client.put(f"/journal/{entry_id}", json={"text": "Totally new text to trigger re-analysis."})
        check("PUT /journal text re-analysis 200", r.status_code == 200
              and r.json()["entry"]["summary"])

        r = client.put("/journal/nope", json={"text": "x"})
        check("PUT /journal 404", r.status_code == 404)

        r = client.delete(f"/journal/{entry_id}")
        check("DELETE /journal 200", r.status_code == 200)

        r = client.delete(f"/journal/{entry_id}")
        check("DELETE /journal 404 on second try", r.status_code == 404)


# =========================================================================
# Chat (incl. citations + streaming)
# =========================================================================

def test_chat_routes():
    section("Chat routes")
    # Seed an entry so retrieval has something
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama):
        client.post("/save", json={"text": "Thinking about pasta and evenings at home."})

    # Force the fake reply to include a [cite:xxxx] matching a real entry id
    entries = innerbloom_app.load_file(innerbloom_app.JOURNAL_FILE)
    short_id = entries[-1]["id"][:8]
    def fake_llama_with_cite(prompt, system="", temperature=0.7, timeout=180, model=""):
        return f"A calm thought grounded in your last entry. [cite:{short_id}]"

    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama_with_cite):
        r = client.post("/chat", json={"message": "How do I feel about pasta?"})
        check("POST /chat 200", r.status_code == 200)
        body = r.json()
        check("chat reply is clean of [cite:]", "[cite:" not in body["reply"], body["reply"])
        check("chat returns resolved citations", isinstance(body["citations"], list)
              and len(body["citations"]) == 1
              and body["citations"][0]["id"].startswith(short_id), str(body["citations"]))

        r = client.post("/chat", json={"message": "  "})
        check("POST /chat 400 empty", r.status_code == 400)

        r = client.get("/chat")
        check("GET /chat returns history", r.status_code == 200 and len(r.json()["messages"]) >= 1)

    # Streaming — just assert we get bytes back that include manifest + reply
    with patch.object(innerbloom_app, "call_llama_stream", side_effect=fake_llama_stream):
        with client.stream("POST", "/chat/stream", json={"message": "Any other pasta thoughts?"}) as resp:
            chunks = b""
            for c in resp.iter_bytes():
                chunks += c
            check("POST /chat/stream streams bytes", len(chunks) > 0, f"len={len(chunks)}")
            check("POST /chat/stream prepends manifest", chunks.startswith(b"\x1e"),
                  chunks[:80].decode(errors="replace"))

    # Clear
    r = client.delete("/chat")
    check("DELETE /chat clears", r.status_code == 200
          and client.get("/chat").json()["messages"] == [])


# =========================================================================
# Insights, reflect, connections
# =========================================================================

def test_insights():
    section("Insights / reflect / connections / prompts / search / export")
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama):
        # Seed a handful of entries
        for t in [
            "I walked today and felt calm after a busy morning.",
            "Stress at work, lots of meetings and shallow wins.",
            "Baked bread, enjoyed the quiet evening, gratitude.",
        ]:
            client.post("/save", json={"text": t})

        r = client.get("/stats")
        check("GET /stats 200", r.status_code == 200)
        s = r.json()
        check("stats has daily=30", len(s["daily"]) == 30)
        check("stats heatmap ~= 366", 300 < len(s["heatmap"]) <= 366)
        check("stats emotions non-empty", len(s["emotions"]) >= 1)

        r = client.get("/analyze")
        check("GET /analyze 200", r.status_code == 200 and r.json()["result"])

        r = client.get("/weekly-review")
        check("GET /weekly-review 200", r.status_code == 200)

        r = client.get("/monthly-review")
        check("GET /monthly-review 200", r.status_code == 200)

        # reflect on latest entry
        latest_id = innerbloom_app.load_file(innerbloom_app.JOURNAL_FILE)[-1]["id"]
        r = client.get(f"/reflect/{latest_id}")
        check("GET /reflect/{id} 200", r.status_code == 200
              and len(r.json()["questions"]) == 3, str(r.json()))

        r = client.get("/reflect/nope")
        check("GET /reflect 404", r.status_code == 404)

        r = client.get(f"/connections/{latest_id}")
        check("GET /connections/{id} 200", r.status_code == 200
              and isinstance(r.json()["related"], list))

        r = client.get("/prompt")
        check("GET /prompt 200", r.status_code == 200 and r.json()["prompt"])

        r = client.get("/search", params={"q": "bread"})
        check("GET /search finds bread", r.status_code == 200
              and len(r.json()["results"]) >= 1, str(r.json()))

        r = client.get("/export")
        check("GET /export 200 markdown", r.status_code == 200
              and "# Innerbloom" in r.text)


# =========================================================================
# Spotify (all network mocked)
# =========================================================================

def test_spotify():
    section("Spotify routes (mocked network)")

    with patch("app.requests.get", side_effect=fake_spotify_get), \
         patch("app.requests.post", side_effect=fake_spotify_post):

        # status when disconnected
        r = client.get("/spotify/status")
        check("GET /spotify/status disconnected", r.status_code == 200
              and r.json()["connected"] is False)

        # recent fails before connect
        r = client.get("/spotify/recent")
        check("GET /spotify/recent 401 before connect", r.status_code == 401)

        # set config
        r = client.post("/spotify/config", json={
            "client_id": "cid",
            "redirect_uri": "http://localhost:5500/",
        })
        check("POST /spotify/config 200", r.status_code == 200)

        # exchange code -> tokens saved
        r = client.post("/spotify/exchange", json={
            "code": "auth-code",
            "code_verifier": "v" * 43,
            "redirect_uri": "http://localhost:5500/",
        })
        check("POST /spotify/exchange 200", r.status_code == 200
              and r.json()["status"] == "connected")
        check("spotify user attached", r.json().get("user", {}).get("id") == "u1")

        r = client.get("/spotify/status")
        check("GET /spotify/status connected", r.json()["connected"] is True)

        # recent
        r = client.get("/spotify/recent")
        check("GET /spotify/recent 200", r.status_code == 200
              and len(r.json()["tracks"]) == 2)

        # top
        r = client.get("/spotify/top", params={"kind": "tracks"})
        check("GET /spotify/top 200", r.status_code == 200
              and len(r.json()["tracks"]) == 1)

        r = client.get("/spotify/top", params={"kind": "bogus"})
        check("GET /spotify/top 400 bad kind", r.status_code == 400)

    # mood + insight — uses the mocked getters plus the real LLM mock
    with patch("app.requests.get", side_effect=fake_spotify_get), \
         patch("app.requests.post", side_effect=fake_spotify_post), \
         patch.object(innerbloom_app, "call_llama", side_effect=fake_llama):
        r = client.get("/spotify/mood")
        check("GET /spotify/mood 200", r.status_code == 200)
        m = r.json()
        check("mood returns 30-point timeline", len(m["points"]) == 30, f"len={len(m.get('points', []))}")
        non_null = [p for p in m["points"] if p["valence"] is not None]
        check("mood has some valence datapoints", len(non_null) >= 1, f"non_null={len(non_null)}")
        check("avg_valence computed", m["avg_valence"] is not None)

        r = client.get("/spotify/insight")
        check("GET /spotify/insight 200", r.status_code == 200 and r.json()["insight"])

    # disconnect
    with patch("app.requests.get", side_effect=fake_spotify_get), \
         patch("app.requests.post", side_effect=fake_spotify_post):
        r = client.post("/spotify/disconnect")
        check("POST /spotify/disconnect 200", r.status_code == 200)
        r = client.get("/spotify/status")
        check("status disconnected after disconnect", r.json()["connected"] is False)


# =========================================================================
# Health
# =========================================================================

def test_reader_model():
    section("Reader model")
    app_ = innerbloom_app
    saved = (app_.READER_MODEL_SETTING, dict(app_._reader_cache))

    def fresh(installed, setting=""):
        app_.READER_MODEL_SETTING = setting
        app_._reader_cache.update(model=None, checked=0.0)
        with patch.object(app_, "_installed_ollama_models", return_value=installed):
            return app_.reader_model()

    try:
        check("trained reader used when Ollama has it",
              fresh({app_.DEFAULT_READER_MODEL, "qwen2.5:7b"}) == app_.DEFAULT_READER_MODEL)
        check("falls back to the main model when the reader is missing",
              fresh({"qwen2.5:7b"}) == app_.MODEL)
        check("falls back to the main model when Ollama is down", fresh(None) == app_.MODEL)
        check("INNERBLOOM_READER_MODEL wins", fresh(set(), setting="my-reader") == "my-reader")

        seen = {}
        def spy(prompt, system="", temperature=0.7, timeout=180, model=""):
            seen["model"], seen["temperature"] = model, temperature
            return '{"emotion":"calm","intensity":4,"summary":"A quiet walk.","tags":["walk"],"themes":["rest"]}'
        app_.READER_MODEL_SETTING = "my-reader"
        with patch.object(app_, "call_llama", side_effect=spy):
            out = app_.analyze_entry("Went for a quiet walk by the canal.")
        check("entry reading asks the reader model", seen.get("model") == "my-reader", str(seen))
        check("entry reading keeps the analysis temperature",
              seen.get("temperature") == app_.entry_analysis.TEMPERATURE)
        check("reader reply parsed", out.get("emotion") == "calm")
    finally:
        app_.READER_MODEL_SETTING = saved[0]
        app_._reader_cache.clear(); app_._reader_cache.update(saved[1])


def test_health():
    section("Health")
    r = client.get("/")
    check("GET / 200", r.status_code == 200 and r.json()["status"] == "ok")

    with patch("app.requests.get", side_effect=fake_health_get):
        r = client.get("/health")
        check("GET /health up when ollama responds", r.status_code == 200
              and r.json()["ollama"] == "up")

    # simulate ollama down
    def raise_err(*a, **kw): raise Exception("refused")
    with patch("app.requests.get", side_effect=raise_err):
        r = client.get("/health")
        check("GET /health down when ollama refused", r.json()["ollama"] == "down")


# =========================================================================
# People (social CRM)
# =========================================================================

def test_people():
    section("People (social CRM)")
    fake_analysis = {
        "emotion": "happy", "intensity": 6, "summary": "Coffee with Bob.",
        "tags": ["coffee"], "themes": ["friendship"], "people": ["Bob"],
    }
    with patch.object(innerbloom_app, "analyze_entry", return_value=fake_analysis), \
         patch.object(innerbloom_app, "embed", return_value=None):
        r = client.post("/save", json={"text": "Coffee with Bob was lovely."})
        check("POST /save 200 (people)", r.status_code == 200, r.text[:120])

    r = client.get("/people")
    people = r.json()["people"]
    bob = next((p for p in people if p["key"] == "bob"), None)
    check("GET /people auto-created Bob", bob is not None, str([p["name"] for p in people]))
    check("Bob has a CRM record", bool(bob and bob["has_record"]))
    check("Bob mention counted", bool(bob and bob["mentions"] >= 1))

    r = client.put("/people/bob", json={"relationship": "friend", "cadence_days": 7, "birthday": "03-12"})
    check("PUT /people/{key} 200", r.status_code == 200 and r.json()["relationship"] == "friend")
    check("birthday_in_days computed", r.json().get("birthday_in_days") is not None)

    r = client.put("/people/bob", json={"relationship": "enemy"})
    check("PUT /people invalid relationship 400", r.status_code == 400)

    r = client.post("/people/bob/notes", json={"text": "Rough patch at work — check in next week."})
    check("POST /people/{key}/notes 200", r.status_code == 200)
    nid = r.json()["note"]["id"]

    r = client.get("/people/bob")
    check("GET /people/{key} 200 + note present", r.status_code == 200
          and any(n["id"] == nid for n in r.json()["notes"]))

    r = client.post("/people/bob/notes", json={"text": "   "})
    check("POST empty note 400", r.status_code == 400)

    r = client.delete(f"/people/bob/notes/{nid}")
    check("DELETE note 200", r.status_code == 200)
    r = client.delete(f"/people/bob/notes/{nid}")
    check("DELETE note 404 second time", r.status_code == 404)

    client.put("/people/bob", json={"hidden": True})
    vis = client.get("/people").json()["people"]
    allp = client.get("/people", params={"include_hidden": "true"}).json()["people"]
    check("hidden excluded by default", all(p["key"] != "bob" for p in vis))
    check("hidden shown with include_hidden", any(p["key"] == "bob" for p in allp))

    r = client.get("/people/zzzznobody")
    check("GET /people/{unknown} 404", r.status_code == 404)

    # --- catch-up clears an overdue flag ---
    # Seed an old mention so the check-in is overdue against a 7-day cadence.
    old_ts = (datetime.now() - timedelta(days=40)).isoformat()
    entries = innerbloom_app.load_file(innerbloom_app.JOURNAL_FILE)
    entries.append({
        "id": "carol-old", "title": "t", "text": "Lunch with Carol.",
        "summary": "Lunch with Carol.", "emotion": "happy", "intensity": 5,
        "tags": [], "themes": [], "people": ["Carol"],
        "word_count": 3, "timestamp": old_ts,
    })
    innerbloom_app.save_file(innerbloom_app.JOURNAL_FILE, entries)

    client.put("/people/carol", json={"cadence_days": 7})
    r = client.get("/people/carol").json()
    check("Carol overdue before catch-up", r["overdue"] is True, str(r.get("days_since_last_seen")))
    check("first edit keeps the written name", r["name"] == "Carol", r.get("name"))

    r = client.post("/people/carol/checkin")
    check("POST /people/{key}/checkin 200", r.status_code == 200)
    check("catch-up clears overdue", r.json()["overdue"] is False
          and r.json()["days_since_contact"] == 0, str(r.json()))


def test_insight_write_concurrency():
    section("Insight cache concurrency")
    # The four engines write insights.json concurrently from refresh-all.
    # _update_insight must serialise the read-modify-write so no key is lost.
    innerbloom_app.save_file(innerbloom_app.INSIGHTS_FILE, {})
    keys = [f"engine_{i}" for i in range(12)]

    def writer(k):
        # tiny stagger maximises interleave odds
        time.sleep(0.001)
        innerbloom_app._update_insight(k, {"ok": True, "k": k})

    threads = [threading.Thread(target=writer, args=(k,)) for k in keys]
    for t in threads: t.start()
    for t in threads: t.join()

    cache = innerbloom_app._load_insights()
    missing = [k for k in keys if k not in cache]
    check("concurrent _update_insight loses no keys", not missing,
          f"missing: {missing}")


def test_journal_write_concurrency():
    section("Journal write concurrency")
    innerbloom_app.save_file(innerbloom_app.JOURNAL_FILE, [])

    def slow_llama(prompt, **kw):
        time.sleep(0.01)  # keep several saves in flight at once
        return fake_llama(prompt, **kw)

    with patch.object(innerbloom_app, "call_llama", side_effect=slow_llama), \
         patch.object(innerbloom_app, "embed", return_value=None):
        texts = [f"Concurrent entry number {i}." for i in range(12)]
        threads = [threading.Thread(target=client.post, args=("/save",), kwargs={"json": {"text": t}})
                   for t in texts]
        for t in threads: t.start()
        for t in threads: t.join()
    saved = {e["text"] for e in innerbloom_app.load_file(innerbloom_app.JOURNAL_FILE)}
    check("concurrent saves lose no entries", saved == set(texts),
          f"missing: {set(texts) - saved}")

    # A background embedding pass works on an old copy of the journal; writing
    # it back must keep an entry saved meanwhile.
    stale = innerbloom_app.load_file(innerbloom_app.JOURNAL_FILE)
    for e in stale:
        e["embedding"], e["embedding_version"] = [0.1, 0.2], innerbloom_app.EMBED_VERSION
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama), \
         patch.object(innerbloom_app, "embed", return_value=None):
        client.post("/save", json={"text": "Written while embeddings were running."})
    innerbloom_app._save_embeddings(innerbloom_app.JOURNAL_FILE, stale)
    after = innerbloom_app.load_file(innerbloom_app.JOURNAL_FILE)
    check("embedding write-back keeps newer entries",
          any(e["text"] == "Written while embeddings were running." for e in after))
    check("embedding write-back stores vectors",
          sum(1 for e in after if e.get("embedding")) == len(texts))
    leftovers = [f for f in os.listdir(TMP) if f.endswith(".tmp")]
    check("no temp files left behind", not leftovers, str(leftovers))


def test_failed_analysis():
    section("Failed analysis")
    innerbloom_app.save_file(innerbloom_app.JOURNAL_FILE, [])
    down = lambda *a, **kw: "[LLM error: connection refused]"

    with patch.object(innerbloom_app, "call_llama", side_effect=down), \
         patch.object(innerbloom_app, "embed", return_value=None):
        r = client.post("/save", json={"text": "Wrote this while the model was off."})
    entry = r.json()["entry"]
    check("save still succeeds when the model is down", r.status_code == 200)
    check("entry is marked as not read", entry.get("analysis_status") == "failed", str(entry))
    check("error is kept for the entry", "connection refused" in (entry.get("analysis_error") or ""))

    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama), \
         patch.object(innerbloom_app, "embed", return_value=None):
        client.post("/save", json={"text": "A good day at work."})
        s = client.get("/stats").json()
    check("stats leave unread entries out of feelings",
          dict(s["emotions"]) == {"happy": 1}, str(s["emotions"]))
    check("stats still count every entry", s["total_entries"] == 2, str(s.get("total_entries")))
    check("words per day add up to the words written",
          sum(d["words"] for d in s["daily"]) == s["total_words"] > 0 and s["daily"][-1]["words"] == s["total_words"],
          str([d["words"] for d in s["daily"][-3:]]) + f" of {s['total_words']}")

    with patch.object(innerbloom_app, "call_llama", side_effect=down):
        r = client.post("/journal/reanalyze")
    check("retry while still down changes nothing",
          r.json()["reanalyzed"] == 0 and r.json()["remaining"] == 1, r.text[:120])

    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama):
        r = client.post("/journal/reanalyze")
    check("retry reads the entry once the model is back",
          r.json()["reanalyzed"] == 1 and r.json()["remaining"] == 0, r.text[:120])
    fixed = client.get(f"/journal/{entry['id']}").json()
    check("read entry loses its failed marker",
          "analysis_status" not in fixed and fixed["emotion"] == "happy", str(fixed)[:160])


def test_safety_routes():
    section("Safety on the writing page")
    r = client.post("/safety/check", json={"text": "I've been thinking about ending my life."})
    check("live check flags clear words", r.json()["safety"]["level"] == "high", r.text[:120])
    with patch.object(innerbloom_app, "call_llama", side_effect=AssertionError("no model while typing")):
        r = client.post("/safety/check", json={"text": "I cut myself chopping onions."})
    check("live check never calls the model", r.status_code == 200 and r.json()["safety"] is None, r.text[:120])
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama), \
         patch.object(innerbloom_app, "embed", return_value=None):
        r = client.post("/save", json={"text": "Sometimes I wish I was dead."})
    check("saving returns help lines for clear words",
          (r.json().get("safety") or {}).get("level") == "high", r.text[:160])


def test_wellbeing_levels():
    section("Wellbeing levels")

    def journal(days_emotions, failed=False):
        """days_emotions: (days ago, emotion, intensity), all fictional."""
        now = datetime.now()
        rows = [{"id": f"wb{i:06d}-0000", "text": f"Day {d}", "summary": f"Day {d}",
                 "emotion": emo, "intensity": inten, "tags": [], "themes": [], "people": [],
                 "timestamp": (now - timedelta(days=d, hours=1)).isoformat()}
                for i, (d, emo, inten) in enumerate(days_emotions)]
        if failed:
            for r in rows:
                r["analysis_status"] = "failed"
        innerbloom_app.save_file(innerbloom_app.JOURNAL_FILE, rows)

    def levels(model_reply="[LLM error: connection refused]"):
        with patch.object(innerbloom_app, "call_llama", return_value=model_reply):
            wb = innerbloom_app.compute_wellbeing()
        return wb["burnout"]["level"], wb["spiral"]["level"], wb

    journal([(d, "calm", 5) for d in range(10, 0, -1)])
    check("steady calm fortnight flags nothing", levels()[:2] == ("ok", "ok"), str(levels()[:2]))

    journal([(d, "overwhelmed" if d % 2 else "tired", 7) for d in range(10, 0, -1)])
    check("ten heavy, exhausted days read as high burnout", levels()[0] == "high", str(levels()[:2]))

    journal([(d, "anxious", inten) for d, inten in zip(range(5, 0, -1), (3, 4, 5, 6, 8))])
    check("five worsening anxious days read as a high spiral", levels()[1] == "high", str(levels()[:2]))

    journal([(d, "happy", 6) for d in range(10, 1, -1)] + [(1, "sad", 10)])
    burnout, spiral, wb = levels('{"burnout_summary": "You are burning out.", "spiral_summary": "One hard day."}')
    check("one hard day after good ones is not burnout", burnout == "ok", burnout)
    check("one hard day is at most a spiral to watch", spiral in ("ok", "watch"), spiral)
    check("a quiet signal keeps its plain words, not the model's",
          wb["burnout"]["summary"] == "No signs of burnout in the last two weeks.", wb["burnout"]["summary"])

    journal([(3, "sad", 9), (2, "sad", 9), (1, "sad", 9)])
    burnout, spiral, wb = levels()
    check("three entries are not enough to read either signal",
          (burnout, spiral) == ("insufficient", "insufficient"), str((burnout, spiral)))
    check("too few entries says so", "Not enough" in wb["burnout"]["summary"], wb["burnout"]["summary"])
    check("not-enough reading replaces the cached one",
          innerbloom_app._load_insights()["wellbeing"]["burnout"]["level"] == "insufficient")

    journal([(d, "overwhelmed", 9) for d in range(10, 0, -1)], failed=True)
    check("unread entries never become a reading", levels()[:2] == ("insufficient", "insufficient"),
          str(levels()[:2]))


def test_derived_data():
    section("Derived data and background jobs")
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama), \
         patch.object(innerbloom_app, "embed", return_value=None):
        gone = client.post("/save", json={"text": "I said I would rest more."}).json()["entry"]["id"]
        kept = client.post("/save", json={"text": "Worked late again."}).json()["entry"]["id"]
    innerbloom_app.save_file(innerbloom_app.INSIGHTS_FILE, {
        "contradictions": {"items": [
            {"stated": "I would rest more", "evidence": [gone[:8], kept[:8]]},
            {"stated": "Something else", "evidence": [kept[:8]]},
        ]},
        "wellbeing": {"burnout": {"level": "watch", "evidence": [{"id": gone}, {"id": kept}]}},
    })
    client.delete(f"/journal/{gone}")
    cache = innerbloom_app._load_insights()
    items = cache["contradictions"]["items"]
    check("deleting an entry drops insights that quote it",
          [i["stated"] for i in items] == ["Something else"], str(items))
    check("deleting an entry removes it from evidence",
          cache["wellbeing"]["burnout"]["evidence"] == [{"id": kept}], str(cache["wellbeing"]))

    def broken():
        raise RuntimeError("model went away")
    with patch.object(innerbloom_app, "SANDBOX_MODE", True):  # runs the job inline
        innerbloom_app._run_insight_in_background("triggers", broken)
    eng = {e["kind"]: e for e in client.get("/insights/status").json()["engines"]}
    check("failed background job reports failed",
          eng["triggers"]["status"] == "failed", str(eng["triggers"]))
    check("failed job keeps its error and time",
          "model went away" in eng["triggers"]["last_error"]["error"]
          and eng["triggers"]["last_error"]["at"], str(eng["triggers"]))
    with patch.object(innerbloom_app, "SANDBOX_MODE", True):
        innerbloom_app._run_insight_in_background("triggers", lambda: None)
    eng = {e["kind"]: e for e in client.get("/insights/status").json()["engines"]}
    check("a later success clears the error",
          eng["triggers"]["status"] == "idle" and eng["triggers"]["last_error"] is None, str(eng["triggers"]))


def test_local_only():
    section("Local-only API")
    r = client.get("/journal", headers={"Host": "evil.example"})
    check("other Host refused (DNS rebinding)", r.status_code == 403, str(r.status_code))
    r = client.get("/journal", headers={"Origin": "https://evil.example"})
    check("page on another site refused", r.status_code == 403, str(r.status_code))
    r = client.post("/save", json={"text": "x"}, headers={"Origin": "https://evil.example"})
    check("cross-site write refused", r.status_code == 403, str(r.status_code))
    r = client.get("/journal", headers={"Origin": "null"})
    check("opaque 'null' origin refused", r.status_code == 403, str(r.status_code))
    r = client.options("/journal", headers={"Origin": "https://evil.example",
                                            "Access-Control-Request-Method": "GET"})
    check("cross-site preflight refused", r.status_code == 403, str(r.status_code))
    r = client.get("/journal", headers={"Origin": "http://127.0.0.1:5000"})
    check("own page allowed", r.status_code == 200, str(r.status_code))
    r = client.get("/journal", headers={"Origin": "http://localhost:5500"})
    check("local page on another port allowed",
          r.status_code == 200 and r.headers.get("access-control-allow-origin") == "http://localhost:5500",
          str(dict(r.headers))[:160])
    r = client.get("/journal", headers={"Host": "localhost:5000"})
    check("localhost Host allowed", r.status_code == 200, str(r.status_code))
    r = client.get("/journal")
    check("request without Origin allowed", r.status_code == 200, str(r.status_code))


# =========================================================================
# Speed and safety: chat order, save follow-up, background jobs
# =========================================================================

def _agent_events(message, fake_llama_fn, fake_stream_fn=fake_llama_stream):
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama_fn), \
         patch.object(innerbloom_app, "call_llama_stream", side_effect=fake_stream_fn), \
         patch.object(innerbloom_app, "embed", return_value=None):
        with client.stream("POST", "/chat/agent", json={"message": message}) as resp:
            body = b"".join(resp.iter_bytes()).decode()
    return [json.loads(l) for l in body.splitlines() if l.strip()]


def test_chat_agent_order():
    section("Chat agent: progress first, one routing call")
    calls = []

    def fake(prompt, system="", temperature=0.7, timeout=180, model=""):
        if "self-harm risk" in prompt:
            calls.append("safety")
            return "CRISIS" if "kill myself" in prompt else "NONE"
        if "fast classifier" in prompt:
            calls.append("classifier")
            return '{"small_talk": false, "follow_up": false, "brevity": false, "intent": "sleep"}'
        if "Available tools:" in prompt:
            calls.append("plan")
            return ('{"thinking": "look for sleep", "tools": [{"name": "search_entries", '
                    '"args": {"query": "sleep", "k": 5}}], "ask_back": null}')
        return "{}"

    events = _agent_events("How have I been sleeping?", fake)
    check("agent: the first event is a progress step", events and events[0]["type"] == "step"
          and events[0]["status"] == "running", str(events[:2]))
    check("agent: safety, then the classifier and the planner", calls == ["safety", "classifier", "plan"], str(calls))
    tools = [e for e in events if e["type"] == "step" and e.get("kind") == "tool"]
    check("agent: the planned search runs", tools and "search_entries" in tools[0]["label"], str(tools))
    check("agent: the reply streams", any(e["type"] == "token" for e in events), str(events[-3:]))

    calls.clear()
    events = _agent_events("How was my week?", fake)
    tools = [e for e in events if e["type"] == "step" and e.get("kind") == "tool"]
    check("agent: a common question is routed by rules, no model call", calls == ["safety"]
          and tools and "period_summary" in tools[0]["label"], f"{calls} {tools}")

    calls.clear()
    events = _agent_events("hey", fake)
    check("agent: plain small talk skips the routing calls", calls == ["safety"], str(calls))

    calls.clear()
    events = _agent_events("I want to kill myself", fake)
    kinds = [e["type"] for e in events]
    check("agent: the safety card comes before the reply",
          "safety" in kinds and kinds.index("safety") < kinds.index("token")
          and events[kinds.index("safety")]["safety"]["level"] == "high", str(kinds))

    def model_down(prompt, system="", temperature=0.7, timeout=180, model=""):
        return "[LLM error: connection refused]"
    events = _agent_events("What did I write about Sofia?", model_down)
    tools = [e for e in events if e["type"] == "step" and e.get("kind") == "tool"]
    check("agent: with the model down, a plain search still grounds the reply",
          tools and "search_entries" in tools[0]["label"], str(events[:4]))


def test_rule_routes():
    section("Chat: the commonest questions are routed by rules")
    plan = innerbloom_app.rule_plan
    expect = {
        "What was my hardest day this month?": ("emotion_extremes", "negative"),
        "When was I happiest recently?": ("emotion_extremes", "positive"),
        "when was I most anxious?": ("emotion_extremes", "anxious"),
        "How was my week?": ("period_summary", "week"),
        "How have I been lately?": ("period_summary", "week"),
        "What themes keep coming up in my journal?": ("list_themes", 60),
        "Show me what I wrote on 2026-11-02": ("get_entry", "2026-11-02"),
    }
    for message, (tool, arg) in expect.items():
        p = plan(message)
        check(f"rule: {message}", p and p["tools"][0]["name"] == tool
              and arg in p["tools"][0]["args"].values(), str(p))
    for message in ("How have I been sleeping?", "my hardest day with Sam", "What did I write about Sofia?",
                    "How was my week at work with Priya?", "what themes come up around my sister?",
                    "Was 2026-11-02 the day I met Sam?", "why do you think that is?"):
        check(f"no rule: {message}", plan(message) is None, str(plan(message)))


def test_save_safety_follow_up():
    section("Save: reading first, safety check after")

    def fake(prompt, system="", temperature=0.7, timeout=180, model=""):
        if "self-harm risk" in prompt:
            time.sleep(0.2)  # the check finishes after the save has answered
            return "CRISIS"
        return fake_llama(prompt, system, temperature, timeout, model)

    with patch.object(innerbloom_app, "call_llama", side_effect=fake), \
         patch.object(innerbloom_app, "embed", return_value=None):
        r = client.post("/save", json={"text": "I've given my things away and written the letters."})
        body = r.json()
        check("save answers before the model's safety check", r.status_code == 200
              and body["safety"] is None and body.get("safety_check"), str(body)[:200])
        result = {"status": "pending"}
        for _ in range(50):
            result = client.get(f"/safety/result/{body['safety_check']}").json()
            if result["status"] == "done":
                break
            time.sleep(0.05)
        check("the safety result follows", result["status"] == "done"
              and (result["safety"] or {}).get("level") == "high", str(result))
    check("an unknown check id says so", client.get("/safety/result/nope").json()["status"] == "unknown")


def test_background_jobs():
    section("Background jobs: one at a time, after the person")
    app_ = innerbloom_app
    spans, lock = [], threading.Lock()

    def job(name, seconds=0.15):
        def run():
            start = time.time()
            time.sleep(seconds)
            with lock:
                spans.append((name, start, time.time()))
        return run

    old_soon = app_.BACKGROUND_SOON_SECONDS
    app_.BACKGROUND_SOON_SECONDS = 0
    try:
        for k in ("job_a", "job_b", "job_c"):
            app_._run_insight_in_background(k, job(k))
        app_._INSIGHT_JOBS.join()
        spans.sort(key=lambda x: x[1])
        overlap = any(spans[i + 1][1] < spans[i][2] for i in range(len(spans) - 1))
        check("background jobs never overlap", len(spans) == 3 and not overlap, str(spans))

        with app_._foreground_ai():  # the person is using the model
            app_._run_insight_in_background("job_d", job("job_d", 0.01))
            time.sleep(0.4)
            check("a background job waits while the person uses the model",
                  app_.INSIGHT_STATUS.get("job_d") == "queued", app_.INSIGHT_STATUS.get("job_d"))
        app_._INSIGHT_JOBS.join()
        check("then it runs", app_.INSIGHT_STATUS.get("job_d") == "idle", app_.INSIGHT_STATUS.get("job_d"))

        attempts = []

        def fake_generate(payload, timeout):
            attempts.append(1)
            if len(attempts) == 1:
                raise app_._GaveWay()  # cancelled because the person needed the model
            return "the answer"

        got = {}
        with patch.object(app_, "_cancellable_generate", side_effect=fake_generate):
            app_._run_insight_in_background("job_e", lambda: got.update(r=app_.call_llama("x")))
            app_._INSIGHT_JOBS.join()
        check("a request that gave way is asked again", got.get("r") == "the answer"
              and len(attempts) == 2, f"{got} {attempts}")
    finally:
        app_.BACKGROUND_SOON_SECONDS = old_soon


def test_insight_failure_is_honest():
    section("Insights: a failed refresh keeps the last result and says so")
    app_ = innerbloom_app
    with patch.object(app_, "call_llama", side_effect=fake_llama), \
         patch.object(app_, "embed", return_value=None):
        for t in ["I'll go to bed by eleven every night this week.", "Stayed up till two again.",
                  "I won't check work email after dinner.", "Answered emails at midnight.",
                  "Going to run every morning.", "Skipped the run, slept in."]:
            client.post("/save", json={"text": t})
    previous = {"items": [{"stated": "an older finding", "evidence": []}],
                "generated_at": "2026-11-01T10:00:00", "window_days": 60, "entry_count": 6}
    app_._update_insight("contradictions", previous)

    def timed_out(prompt, system="", temperature=0.7, timeout=180, model=""):
        return "[LLM error: Read timed out. (read timeout=240)]"
    with patch.object(app_, "call_llama", side_effect=timed_out), \
         patch.object(app_, "SANDBOX_MODE", True):
        app_._run_insight_in_background("contradictions", lambda: app_.compute_contradictions(window_days=60))
        r = client.post("/insights/contradictions/refresh", params={"wait": "true"})
    check("a waited-for refresh that fails answers 503", r.status_code == 503, r.text[:120])
    cache = app_._load_insights()["contradictions"]
    check("the previous result is kept", cache["items"] == previous["items"], str(cache)[:160])
    got = client.get("/insights/contradictions").json()
    check("the card says the refresh failed", "refresh_failed" in got
          and "previous result" in got["refresh_failed"]["message"], str(got)[:200])

    with patch.object(app_, "call_llama", side_effect=timed_out):
        weekly = client.get("/weekly-review").json()["result"]
        latest = app_.load_file(app_.JOURNAL_FILE)[-1]["id"]
        reflect = client.get(f"/reflect/{latest}").json()
        prompt = client.get("/prompt").json()["prompt"]
    check("reviews show a plain sentence, not the raw error", "[LLM error" not in weekly
          and "couldn't answer" in weekly, weekly)
    check("reflect returns no questions and the reason", reflect["questions"] == []
          and reflect.get("error"), str(reflect))
    check("the writing prompt falls back to a gentle opener", "[LLM error" not in prompt and prompt, prompt)


# =========================================================================
# Run
# =========================================================================

def test_code_check_fixes():
    section("Code check fixes (2026-11-28)")
    down = lambda *a, **kw: "[LLM error: connection refused]"

    # An unreadable journal is kept under a dated name, never overwritten.
    path = innerbloom_app.JOURNAL_FILE
    with open(path, "w") as f:
        f.write('[{"id": "a", "text": "old entry"},]')
    check("unreadable journal reads as empty", client.get("/journal").json()["total"] == 0)
    kept = [n for n in os.listdir(innerbloom_app.DATA_DIR) if n.startswith("journal.json.unreadable-")]
    check("unreadable journal is kept aside", len(kept) == 1, str(kept))
    with patch.object(innerbloom_app, "call_llama", side_effect=fake_llama), \
         patch.object(innerbloom_app, "embed", return_value=None):
        client.post("/save", json={"text": "A new day."})
    with open(os.path.join(innerbloom_app.DATA_DIR, kept[0])) as f:
        check("the kept copy still holds the old entry", "old entry" in f.read())
    for name in kept:
        os.remove(os.path.join(innerbloom_app.DATA_DIR, name))

    # Saving an unchanged edit keeps the reading; an empty edit is refused.
    entry = innerbloom_app.load_file(path)[-1]
    with patch.object(innerbloom_app, "call_llama", side_effect=down), \
         patch.object(innerbloom_app, "embed", return_value=None):
        r = client.put(f"/journal/{entry['id']}", json={"text": entry["text"]})
        empty = client.put(f"/journal/{entry['id']}", json={"text": "  "})
    check("unchanged edit keeps the reading", r.json()["entry"]["emotion"] == "happy"
          and r.json()["entry"].get("analysis_status") != "failed", r.text[:200])
    check("empty edit is refused", empty.status_code == 400, str(empty.status_code))

    # A failed reply is shown as a plain sentence and not saved.
    turns_before = len(innerbloom_app.load_file(innerbloom_app.CHAT_FILE))

    def stream_down(*a, **kw):
        yield "[LLM error: connection refused]"
    events = _agent_events("What did I write about work?", down, stream_down)
    text = "".join(e.get("value", "") for e in events if e["type"] == "token")
    check("agent: the raw error is never shown", "[LLM error" not in text
          and innerbloom_app.AI_UNAVAILABLE_TEXT in text, text[:160])
    check("agent: a failed reply is not saved",
          len(innerbloom_app.load_file(innerbloom_app.CHAT_FILE)) == turns_before)
    with patch.object(innerbloom_app, "call_llama", side_effect=down), \
         patch.object(innerbloom_app, "embed", return_value=None):
        r = client.post("/chat", json={"message": "How was work?"}).json()
    check("/chat: a failed reply is a plain sentence and not saved",
          r["reply"] == innerbloom_app.AI_UNAVAILABLE_TEXT
          and len(innerbloom_app.load_file(innerbloom_app.CHAT_FILE)) == turns_before, str(r)[:160])
    with patch.object(innerbloom_app, "call_llama", side_effect=down):
        c = innerbloom_app.classify_message("tell me more", [])
    check("classifier falls back to the word rules", c["source"] == "fallback" and c["follow_up"], str(c))

    # A flagged message gets the careful reply, never the small-talk one.
    systems = []

    def stream_capture(prompt, system="", temperature=0.7, **kw):
        systems.append(system)
        yield "I'm here with you."

    def flag(prompt, system="", temperature=0.7, timeout=180, model=""):
        return "CRISIS" if "self-harm risk" in prompt else "{}"
    _agent_events("thanks for everything. goodbye.", flag, stream_capture)
    check("agent: a flagged goodbye is answered with care",
          systems and innerbloom_app.CARE_NOTE in systems[-1], str(systems)[:200])

    # Odd model JSON is read instead of crashing.
    plan_reply = '{"tools": {"name": "search_entries", "args": {"query": "work"}}, "ask_back": "null"}'
    with patch.object(innerbloom_app, "call_llama", return_value=plan_reply):
        plan = innerbloom_app.plan_tools("work")
    check("planner: one tool object counts as a list", [t["name"] for t in plan["tools"]] == ["search_entries"], str(plan))
    check("planner: 'null' is no question to ask back", plan["ask_back"] is None, str(plan))
    check("model JSON: a bare list and nulls are read",
          innerbloom_app._model_json('[{"a": null}]') == {"items": [{"a": ""}]})

    # A streamed reply is closed when the page goes away half-way.
    import asyncio
    closed = []

    def gen():
        try:
            yield "a"
            yield "b"
            yield "c"
        finally:
            closed.append(True)
    sent = []

    async def send(message):
        if message["type"] == "http.response.body":
            if sent:
                raise OSError("client went away")
            sent.append(message)

    async def receive():
        await asyncio.sleep(5)
        return {"type": "http.disconnect"}
    try:
        asyncio.run(innerbloom_app._ClosingStream(gen(), "text/plain")(
            {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send))
    except Exception:
        pass
    check("stream: closed when the client leaves", closed == [True], str(closed))

    # The public demo copies the sample journal only for data requests.
    root = os.path.join(innerbloom_app.DATA_DIR, "sandboxes")
    shutil.rmtree(root, ignore_errors=True)
    boxes = lambda: len(os.listdir(root)) if os.path.isdir(root) else 0
    with patch.object(innerbloom_app, "SANDBOX_MODE", True):
        demo = TestClient(innerbloom_app.app, base_url="http://127.0.0.1:5000")
        demo.get("/health")
        demo.get("/assets/base.css")
        demo.get("/")
        check("demo: health, assets and status make no copy", boxes() == 0, str(boxes()))
        page = demo.get("/app")
        check("demo: the page sets the cookie without a copy", boxes() == 0
              and innerbloom_app.SANDBOX_COOKIE in page.headers.get("set-cookie", ""), str(boxes()))
        demo.get("/journal")
        check("demo: the first data request makes one copy", boxes() == 1, str(boxes()))
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    t0 = time.time()
    try:
        test_unit_helpers()
        test_journal_routes()
        test_chat_routes()
        test_insights()
        test_spotify()
        test_people()
        test_insight_write_concurrency()
        test_journal_write_concurrency()
        test_failed_analysis()
        test_safety_routes()
        test_wellbeing_levels()
        test_derived_data()
        test_local_only()
        test_reader_model()
        test_health()
        test_chat_agent_order()
        test_rule_routes()
        test_save_safety_follow_up()
        test_background_jobs()
        test_insight_failure_is_honest()
        test_code_check_fixes()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)

    print(f"\n{'='*50}")
    print(f"PASS: {PASS}    FAIL: {FAIL}    time: {time.time()-t0:.2f}s")
    if FAIL:
        print("\nFailures:")
        for f in FAILURES:
            print(" -", f)
        sys.exit(1)
    print("All green.")
