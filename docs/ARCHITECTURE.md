# How Innerbloom works

A plain HTML, CSS and JavaScript page (`index.html` and `assets/`) talks to `app.py` (FastAPI), which talks to a model running in Ollama on the same computer. Everything is stored as JSON in `./data/`. There is no build step and no `node_modules`. Pieces that do not need the web app live in `innerbloom_core/`: the entry-reading prompt, schema and parser (`analysis.py`), used by the app and by benchmarks alike, and crisis detection (`safety.py`).

## Reading an entry

Every saved entry is read once by the model and returned in a strict JSON shape: `emotion`, `intensity` (1 to 10), `summary`, `tags`, `themes` and `people`. Emotion comes from a fixed list of 16 (happy, sad, anxious, calm, grateful, frustrated, excited, reflective, hopeful, tired, angry, content, lonely, proud, overwhelmed, neutral) so stats stay consistent over months.

If the model cannot be reached or its reply cannot be read, the entry is still saved but marked `analysis_status: "failed"` with the error. It shows as "not read yet", stays out of feelings, intensity charts and insights, and can be read again later from Entries (`POST /journal/reanalyze`).

## Memory that understands meaning

- Entries are embedded with `mxbai-embed-large`.
- Long entries are split into paragraph-sized chunks, each embedded on its own. Search takes the best chunk, so a long entry does not dilute itself.
- Search is hybrid: keywords plus similarity of meaning.
- Every embedding is stamped with the model that made it. Switch embedding models and Innerbloom re-embeds as it goes.

## The agent

Chat (`/chat/agent`) is a real agent, streamed as JSONL so you watch each step:

1. **Classify.** Small talk, a follow-up, or a real question? Plain small talk ("hey", "thanks") and the commonest questions ("how was my week", "my hardest day", "what themes come up", an exact date) are settled by rules, instantly and with the tool the planner's own rules name; anything longer or more specific goes to the model.
2. **Plan.** The model chooses tools, or asks you to clarify. If it can't answer, or plans no lookup for a question about your own life, a plain search keeps the reply grounded in the journal.
3. **Tools.** `search_entries`, `get_entry`, `list_themes`, `period_summary`, `emotion_extremes`.
4. **Draft.** The model writes the answer and streams it, citing entries as `[cite:id]`, which become clickable sources. A link on the wrong entry is moved to the one its sentence is about.

What keeps the answer true:

- **The model reads your own words.** It gets each entry found, whole when short, and the parts closest to the question when long. The one-line summary is never used to answer, because what it leaves out would be missing or made up.
- **Days are worked out by the app, not the model.** "Yesterday", "on Monday", "this week" and "last month" limit the lookup to those days. For a search, the closest entries from other days follow, since "leaving in March" may have been written in December. Every prompt carries today's date, and every entry says how long ago it was written.
- **Finding nothing is said outright**, and the model is told to say so rather than guess.
- **A question of fact is checked before the reply.** A small model takes something similar for the answer: asked about the rent, it gives the deposit the landlord is returning, and no wording in its rules stopped that. So each entry found, closest first, is put to the model on its own: "Can the question be answered from the journal text alone, without guessing?" The entry that answers is always linked. When none does, the reply is written without the entries: what the model can't see, it can't pass off as the answer. This costs one short model call for most facts, and one per entry (five) when the answer isn't there; the app shows it as "Checking your entries". A question about what somebody else said also counts reported speech ("he said he'd burned out"). The public demo skips the check: Gemini turned down entries that had the answer, and doesn't guess without it.
- **A question about a time is answered from those days alone**, entry by entry, so that another Sunday isn't taken for the last one and nobody is left out.
- **It all has to fit.** The model reads 4,096 tokens and silently drops the beginning of anything longer, so what the journal adds is capped (`CHAT_BACKGROUND_TOKENS`) and cut evenly.

`python -m ml.chat_eval` asks the real model questions about a fictional journal with known answers. Run it after changing the chat model or its prompts.

Three voices change the system prompt: **Companion** (a warm friend who has read it all), **Observer** (quiet and evidence-first) and **Challenger** (kind, but names the gap between what you say and what you do).

## Insight engines

Four engines, cached in `data/insights.json`, refreshed on request or in the background every few new entries. They run one at a time in a single background thread: an automatic refresh waits until the AI has been unused for 45 seconds, and any request of yours (saving, chat, a safety check) goes first, cancelling a background request that is in the way, which is then asked again later. When a refresh fails, the card keeps its previous result and says the refresh couldn't finish, instead of showing "nothing found".

- **Contradictions.** Real intention sentences ("I'll stop checking email at night") are found in your text first; the model only matches them to later entries, and anything not grounded in your words is dropped.
- **Emotional triggers.** Which tags and people reliably lift or drain your mood, scored statistically, explained in plain language.
- **Wellbeing radar.** Burnout (a 14-day trend) and a low spiral (a 7-day trajectory), each rated ok, watch, elevated or high, or "not enough to read yet" with fewer than four entries. Levels come from the numbers; the model only writes the one-line read for a flagged signal, and entries that could not be read never count.
- **Your story.** Identity, values in action, the tensions you hold, and who you are becoming.

## Memory map

The map is computed in the browser from `/journal`. Entries are linked when they share at least two themes or tags; groups form by weighted label propagation and are named from their two most common terms. `/graph` also builds a server-side graph with IDF-weighted similarity and model-named clusters.

## People

Two layers, merged when read:

- **From your entries:** mentions, first and last seen, dominant emotion, average intensity, themes, recent entries.
- **What you add** (`data/people.json`): relationship, birthday, check-in cadence, dated notes, pinned or hidden.

Anyone you name is added when you save. Each person also gets simple signals (days since last mentioned, overdue for a check-in, birthday soon) that drive the reminders.

## Care

Helplines (Tele-MANAS, Vandrevala Foundation, AASRA, iCall, 988, Samaritans, Find a Helpline) are attached when writing suggests self-harm or suicidal thoughts, in chat, while writing and on save. `innerbloom_core/safety.py` holds the only list; check its numbers and hours against each organisation's own site before every release. The reply itself is never withheld. It is a support prompt, not a diagnosis.

- **Every chat message and saved entry is checked by a small classifier** when the model is available. No list of phrases can cover the ways people say they want to die, so the model always looks. This is one extra model call per message.
- **Clear phrases** ("thinking about ending my life", "i want to stop existing", stockpiling pills) show the full list straight away, without waiting for the model. Told at a distance (negated, in the past, about a book or a friend), they are left to the classifier.
- **If the classifier cannot answer**, the gentle version (Tele-MANAS, 24/7, and Find a Helpline, worldwide) is shown whenever the message holds a warning sign. An unreachable model is never read as "safe".
- The writing page checks clear phrases as you pause (`POST /safety/check`, no model call). Saving shows the reading at once and runs the classifier straight after; the page asks for its result (`GET /safety/result/{id}`) and shows the full or gentle lines when it arrives. Clear phrases alert in the save's own answer.
- The classifier waits up to 120 seconds, because loading the chat model alone can take 18 on an 8 GB computer; a 20-second limit used to give up mid-load, leaving the message to the word lists. In chat it runs inside the stream, so progress shows from the first second.
- In the public demo these checks count towards each visitor's AI limit; clear phrases still work once the limit is reached.

## Storage and privacy

- Each data file has its own lock. Every load-change-save holds it, and model calls happen outside it, so a slow reading never blocks other saves.
- Writes go to a uniquely named temporary file that then replaces the original, so a crash never leaves a half-written journal.
- Background embedding passes write back only their vectors, matched by entry id, so entries saved meanwhile are kept.
- Deleting an entry also removes it from cached insights, including any insight that quoted it.
- The API has no login, so it answers only requests addressed to this computer (`127.0.0.1`, `localhost`, `::1`) and coming from its own page or another page on this computer. This blocks other websites and DNS rebinding. `INNERBLOOM_ALLOWED_HOSTS` adds names for a custom setup.
- Background insight jobs report `queued`, `running`, `idle` or `failed`, with the last error and its time, at `/insights/status`.

## The page

The interface is a warm, quiet room: cream architecture, frosted navigation, near-opaque ivory pages for reading and writing, charcoal controls and one orange accent. Fonts, images, styles and scripts are bundled, with no CDN or analytics. Settings can switch to a plain background or fully opaque panels. Design notes and accessibility work are in [UI-DESIGN.md](UI-DESIGN.md).
