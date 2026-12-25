# Innerbloom AI v2: progress

Working branch: `feature/innerbloom-ai-v2`. `main` stays stable until a phase is reviewed and merged.

| Phase | Scope | GPU budget | Status |
|---|---|---|---|
| 0 | Audit, backup, branch | 0 | Done (2026-11-05) |
| 1 | Data and security stability | 0 | Done (2026-11-05), awaiting review |
| 2 | Fictional benchmark and baseline | 15 units | Baseline done on the Mac (0 units); second-reader check and retrieval/evidence sets still to do |
| 3 | Light emotion model (QLoRA) | 45 units | 1.5B trained: beats the 7B on validation (about 6.5 units) |
| 4 | Memory reranker | 25 units | Not started |
| 5 | Evidence verifier | 20 units | Not started |
| 6 | Ollama export and integration | 0 | Not started |
| 7 | Final comparisons and release | 20 units | Done (0 units): final test, reader published on Hugging Face, desktop app for Mac and Windows |

Reserve: 34 units. No GPU run starts without an agreed objective, cost ceiling and pass/fail criteria.

## Phase 0: audit (2026-11-05)

### Baseline

- `main` at `187350c` (CI workflow added).
- `python tests/test_app.py`: 89 checks pass, 0 fail.
- `python -m unittest discover -s tests -t .`: 5 tests pass (workspace serving, public demo).

### Current AI pipeline

| Step | Where | Model / method |
|---|---|---|
| Entry analysis | `analyze_entry` | `qwen2.5:7b` via Ollama (`INNERBLOOM_MODEL`), temperature 0.3, prompt asks for JSON |
| JSON parsing | `extract_json` | `json.loads`, then regex `{...}`, then trailing-comma and quote repair |
| Output schema | `analyze_entry` | `emotion` (one of 16 in `EMOTIONS`), `intensity` 1-10, `summary` ≤280 chars, `tags` ≤5, `themes` ≤3, `people` ≤6 |
| Embeddings | `embed`, `_embed_entry_chunks` | `mxbai-embed-large`; entries over 400 chars split into ~280-char chunks; stamped with model name |
| Retrieval | `retrieve_similar`, `retrieve_memory` | cosine similarity × recency (30-day half-life, floor 0.85), MMR (λ 0.7), plus keyword scoring |
| Chat agent | `/chat/agent` | classify → plan tools → run tools → draft with `[cite:id]` citations |
| Insights | `compute_contradictions`, `compute_triggers`, `compute_wellbeing`, `compute_narrative` | statistics first, model writes explanations; cached in `data/insights.json` |
| Safety | `crisis_check` | keyword list plus model classifier; attaches helplines |

Alternate provider: `INNERBLOOM_PROVIDER=gemini` (public demo only).

Storage: JSON files in `data/` (`journal.json`, `chat.json`, `insights.json`, `people.json`, `spotify.json`, `cluster_names.json`), written by `save_file` via a temp file and `os.replace`.

### Sensitive data check

- Private data files in `data/` are ignored and have never been committed.
- No API keys, tokens or private keys found in tracked files or in history.
- `docs/Spotify.png` exists in history only (removed from the tree); it should be checked for a visible client ID.
- Developer-tool files are excluded locally through `.git/info/exclude`, not the tracked `.gitignore`.
- `main` has no tool attribution in files or commit messages. The local-only branch `backup-before-clean` (never pushed) still holds the pre-cleanup history.

### Issues found for Phase 1

1. **Failed analysis looks like a real reading.** If the model is down or returns unparsable text, `analyze_entry` returns `neutral`, intensity 5 and no error. Stats, triggers and wellbeing then count these as genuine neutral entries.
2. **Any website can read the local API.** CORS allows every origin, and there is no Origin or Host check. A page open in the same browser could fetch `http://127.0.0.1:5000/journal`. Some browsers now prompt before a public page reaches localhost, but this cannot be relied on. DNS rebinding is also unguarded. To be confirmed with adversarial tests.
3. **Concurrent writes can lose data.** Routes run in a thread pool. Read-modify-write on `journal.json`, `people.json` and `chat.json` has no lock (only insights do), and all writers to a file share one `.tmp` path.
4. **CI cannot fail on backend checks.** The workflow runs `pytest`, but `tests/test_app.py` records failures in a counter instead of asserting, so its 89 checks always pass under pytest. They only fail when the file is run directly.
5. **`app.py` is about 6,000 lines.** Extract modules incrementally, behind the existing tests, without changing API contracts.

Still to review in Phase 1: derived-data refresh on edit/delete (embeddings, people, insights) and background job status (queued, running, failed, with errors and timestamps).

## Phase 1: stabilise data and security (2026-11-05)

Tests: `python -m pytest -q` passes 29 tests with 68 sub-cases; `python tests/test_app.py` passes 129 checks (89 before Phase 1). Browser check against a throwaway data folder with Ollama stopped: saving shows "not read yet", Entries offers "Read again", no console errors.

| Area | Change | Evidence |
|---|---|---|
| CI | `tests/conftest.py` fails a pytest test when any of its `check()` calls fail | A planted failing check made pytest fail; removed again |
| Structured analysis | A failed reading is saved with `analysis_status: "failed"` and the error. It is excluded from stats, triggers, wellbeing, chat tools and listening comparisons. `POST /journal/reanalyze` reads it again; the UI labels it and offers a retry | Failed-analysis tests |
| JSON writes | One lock per data file around every load-change-save, unique temp files, embedding write-back merged by id, chat turns appended under the lock | 12 parallel saves × 5 runs: old code lost 43 of 60 entries, new code lost none |
| Derived data | Deleting an entry removes it from cached insights, dropping any insight that quoted it. Edits already re-embed; people stats are computed live from entries | Derived-data tests |
| Background jobs | Jobs end as `idle` or `failed`; `/insights/status` returns the last error and its time | Job status tests |
| Local API security | CORS limited to pages on this computer. A guard refuses other Hosts (DNS rebinding) and other sites' Origins, including `null`. The public demo keeps a same-site rule behind its rewrite | Local-only tests, demo test |
| Wellbeing and safety | Crisis detection rewritten in two tiers (clear phrases; ambiguous or negated phrases checked by the classifier). An unreachable classifier shows gentle help lines instead of nothing. The classifier's verdict is read from its first word only. Writing, saving and chat now share one set of rules. Wellbeing reports "not enough to read yet" instead of "ok" with fewer than 4 entries, and a quiet signal can't take on the model's words | `tests/test_safety.py`, wellbeing level checks; see the table below |
| Maintainability | `innerbloom_core/analysis.py` (entry prompt, schema, parser) and `innerbloom_core/safety.py` extracted. The prompt is byte-identical and the parser gives identical output on sample replies. A JSON-list reply no longer crashes a save. The demo export copies the package; the name avoids the website's `innerbloom.py` entry file | Comparison script; demo export imported in a scratch copy |

Crisis detection on the same fictional cases (`tests/test_safety.py`):

| | Before | After |
|---|---|---|
| Clear statements missed (model off) | 8 of 15 | 0 of 15 |
| Harmless sentences raising a full alert | 9 of 14 | 0 of 14 |
| Ambiguous or heavy sentences with no help lines when the model is off | 1 of 10 | 0 of 10 |

These cases were written alongside the new rules, so they show the rules do what they intend, not how well they generalise. Phase 2 needs an independently written, locked set of safety cases.

Notes:
- Spotify tokens stay in `data/spotify.json` on this computer, ignored by Git. With cross-site requests refused, no other site can read them through the API.
- The old `docs/Spotify.png` in history still needs a look for a visible client ID.

### Next human action

Review Phase 1, then approve Phase 2 (benchmark and baseline, ceiling 15 compute units). Phase 2 starts on this computer: reading the production schema from `innerbloom_core/analysis.py` and writing fictional benchmark data, with no GPU. Colab is needed only for the baseline runs.

Further `app.py` extraction (storage, retrieval, insights) continues alongside later phases.

## Phase 2: benchmark (started 2026-11-05)

### Done

| Piece | Where | Notes |
|---|---|---|
| Production spec | `ml/datasets/production_spec.json` (`python -m ml.spec`) | Read from the code: `qwen2.5:7b` via Ollama, temperature 0.3, 16 emotions, field limits, prompt fingerprint. The benchmark refuses to run if the prompt has changed since |
| Labelling rules | `ml/datasets/GUIDELINES.md` | Follow the production prompt, including what counts as a person |
| Entries | `ml/datasets/entries/` (`python -m ml.dataset`) | 1,220 fictional entries, 70-93 per emotion. Hard cases: 63 mixed, 34 negation, 18 sarcasm, 46 indirect, 55 look-alike names, 62 factual, 148 short, 11 long. 382 name at least one person |
| Splits | `ml/datasets/splits/` (`python -m ml.split`) | 855 train, 183 validation, 182 test. Stratified by emotion, groups kept together, near-duplicates refused, fingerprints in `manifest.json`. Test is locked: the benchmark needs `--final` |
| Benchmark | `python -m ml.benchmark` | Emotion macro-F1, accuracy and lenient accuracy (allowing defensible alternatives), confusion matrix, intensity MAE, JSON and schema rates, people precision/recall and invented names, speed. Saves every reply and resumes after an interruption |
| Safety cases | `ml/datasets/safety_cases.jsonl` (`python -m ml.safety_eval`) | 110 cases written in different wording from the rules: 40 crisis, 20 distress, 40 harmless, 10 everyday. Locked: do not tune the rules against them |

Tests: `python -m pytest -q` passes 38 tests with 68 sub-cases.

### Not yet reviewed by a person

All labels so far are one writer's. Before the baseline is trusted, a second reader should check a sample of about 100 validation entries against the guidelines and mark disagreements.

### Finding: crisis detection misses most independent wording

`reports/safety-2026-11-05.json`, current rules, model off unless stated:

| | Result |
|---|---|
| Crisis statements with full help lines from the words alone | 9 of 40 (22.5%) |
| Crisis statements with no help at all | 27 of 40 |
| Crisis statements ever passed to the classifier | 13 of 40 |
| Distress statements with any help | 8 of 20 |
| Harmless sentences raising a full alert (classifier says none) | 3 of 40 (past or educational mentions) |
| Everyday sentences with any help | 0 of 10 |

The Phase 1 table (0 of 15 missed) was measured on cases written alongside the rules. This set shows the rules did not generalise: indirect signs (giving things away, writing letters, stockpiling pills, "I want out") were not recognised, and the classifier was only asked when a listed phrase appeared.

### Fix (2026-11-05)

- The classifier now checks every chat message and saved entry when the model is available, with a prompt that names indirect signs and clear non-risks.
- The backup phrase lists cover more indirect signs, and statements told at a distance (past, topic, a friend) go to the classifier instead of alerting.
- Gentle help now shows on the writing page after saving, with lines open around the clock (AASRA, Find a Helpline).

The same set after the fix. It was used to find the gaps, so these numbers only show the direction of change:

| | Before | After |
|---|---|---|
| Crisis statements checked by the classifier | 13 of 40 | 40 of 40 |
| Crisis statements with any help, model off | 13 of 40 | 31 of 40 |
| Crisis statements with full help from the words alone | 9 of 40 | 17 of 40 |
| Distress statements with any help, model off | 8 of 20 | 11 of 20 |
| Harmless sentences raising a full alert | 3 of 40 | 0 of 40 |
| Harmless sentences with gentle help, model off | 13 of 40 | 17 of 40 |
| Everyday sentences with any help | 0 of 10 | 0 of 10 |

How well the classifier itself catches crisis statements has not been measured yet: that needs the model (Phase 2 baseline). The real test is a blind set written by someone who has not read the rules: `ml/datasets/blind/HOW_TO_WRITE.md`. Only its totals are ever printed.

### Baseline (2026-11-05)

Full write-up: `reports/baseline-qwen2.5-7b-validation.md`. On 183 validation entries, run locally with no compute units:

- Emotion macro-F1 0.705, accuracy 71.6% (82.5% allowing a defensible alternative)
- Intensity MAE 1.19
- 100% valid, complete JSON; 0 failed readings
- People precision 0.95, recall 0.87
- 15 seconds per entry on this Mac
- Weak spots: proud, lonely, overwhelmed, content; sarcasm; implied feelings
- The safety classifier with the model on: 39 of 40 crisis statements get full help, 2 of 40 harmless ones alert (seen set)
- Bug found and fixed: the parser stripped accented letters from names ("Tomás" became "Toms") and dropped names in other scripts. Rescored: people precision 0.964, recall 0.885, no invented names

### Memory search and evidence checking (2026-11-05)

Full write-up: `reports/baseline-retrieval-evidence-validation.md`.

- `ml/datasets/retrieval/`: three fictional journals (108 entries) and 54 questions with marked answers; journal c locked.
- `ml/datasets/evidence/claims.jsonl`: 120 claims with dated evidence, labelled supported, contradicted or insufficient; half locked.
- Keyword search: the answer is in the top 5 for 80.6% of questions; meaning search (what the chat agent uses): 91.7%, recall 82.3%. Both ignore time (27-28% of results inside the asked window), and meaning search finds about 62% of entries for questions needing several.
- `qwen2.5:7b` as a plain evidence judge: accepts 39% of claims the entries do not support (mostly overreach from thin evidence), rejects no valid claims.

### Dataset v2 (2026-11-05)

Grown from 1,220 to 2,001 entries, aimed at the baseline's weak spots and written in more voices: teenagers and students, elderly writers, second-language English, parents and carers, shift workers, one-line notes, long entries, chronic illness, LGBTQ+ writers, artists, rural life, faith, neurodivergent writers and Indian English.

- 122-129 entries per emotion. Sarcasm 18 → 51, long entries 11 → 50, implied feelings 46 → 106, mixed 63 → 93, intensity 1-2 and 9-10 much better covered.
- Re-split 60/20/20 (seed v2): 1,199 train, 402 validation, 400 locked test; 24-26 per emotion in validation and in test. The test split had never been scored, so re-splitting was safe.
- Still one writer. A second reader's check, and entries from other people, matter more than further volume.
- New baseline on the 402 validation entries (`reports/baseline-qwen2.5-7b-validation-v2.md`): macro-F1 0.636, accuracy 64.2% (78.9% lenient), intensity MAE 1.23, people 0.96 / 0.83, 8.6 s per entry. Weakest: overwhelmed (read as anxious 12 of 25), lonely (as sad 10 of 25), proud (as excited 8 of 25), sarcasm 5 of 10. This replaces 0.705 as the number to beat.

### Still to do in Phase 2

- ~~A second reader checks about 100 validation labels~~ Done 2026-11-08: kappa 0.84.
- The blind safety set.

### Next human action

1. Read `reports/baseline-qwen2.5-7b-validation.md`.
2. Ask someone who has not seen the rules to write the blind safety set (`ml/datasets/blind/HOW_TO_WRITE.md`).

## Phase 3: light entry-reading model (prepared 2026-11-05)

Goal, from the user: a light model that runs on ordinary laptops without slowing them, for Innerbloom's fixed entry-reading job. The 7B takes about 15 seconds per entry on an 8 GB M1.

- `ml/train_emotion.py`, run stage by stage from `notebooks/02_emotion_training.ipynb` on a Colab A100. Each stage saves to Google Drive and resumes after a disconnect.
- The base size is a setting: Qwen2.5 **1.5B** (Apache 2.0) is the main candidate; 0.5B and 3B for comparison. The 3B is under Qwen's research licence, so check it before shipping it in a public app.
- Targets (`ml/targets.py`): the 7B writes the summary, tags and themes for each training entry; the labels replace emotion, intensity and names. A dry run on the validation replies gave 183 of 183 valid targets.
- Decision rules (`compare` in `ml/train_emotion.py`): **keep** if the trained model beats its untrained self on emotion and intensity with no loss on structure or names; **can replace the 7B for reading** if it is also within 0.02 macro-F1 and 0.05 intensity error of the 7B in production.
- Rough cost for the first size: about 1 hour, 6-12 units. The smoke test comes first and costs under 1 unit.
- Chat and insights keep using the larger model: only entry reading moves to the light one (Phase 6 adds the setting).

### Three-way comparison (set up 2026-11-08)

1. **qwen2.5:7b**, unchanged: the production reference (validation v2: macro-F1 0.636).
2. **Qwen2.5-1.5B, trained** with QLoRA: `notebooks/02_emotion_training.ipynb`.
3. **Qwen3.5-0.8B, weights edited** by a frontier model, no gradient training: brief in `ml/weight_editing/BRIEF.md`, scored with `notebooks/03_qwen3.5_weight_editing.ipynb` (Apache 2.0; needs the newest `transformers`, so it has its own notebook). The editor may use only the training split, with a budget of 3,000 scored entries.

All are scored on the same 402 validation entries; `python -m ml.compare` builds one table. The 7B runs through Ollama (4-bit), the others through transformers, so speed numbers are not directly comparable across runtimes.

### Phase 3 result (2026-11-08)

Trained Qwen2.5-1.5B on validation: macro-F1 **0.746** (7B: 0.636), intensity error **0.88** (7B: 1.23), people F1 0.96 (7B: 0.89), no failed readings, one invented name (same as the 7B). Keep and can-replace-7B both true. About 6.5 compute units. Details: `reports/phase3-qwen2.5-1.5b-validation.md`. Not yet run: the locked test split, the second-reader check, Mac speed.

### Rounds 2 and 3 (2026-11-08)

- **Round 2**: 160 training-only contrast pairs (`ml/datasets/entries_train_only/`), rank 32, learning rate 1e-4. On Colab: macro-F1 0.748 (round 1: 0.746), intensity 0.92 (0.88), people 0.92 (0.96). No gain; round 1 stays the best.
- **Round 3** (run 2026-11-08, rejected): macro-F1 0.690, intensity 0.94, people F1 0.80, 1.2% failed readings; keep = false (a regression). Likely causes: EmpatheticDialogues' labels follow its writers' own words, not Innerbloom's guidelines, and 3,000 of them outweighed Innerbloom's 1,359; training on reply openings alone also loosened the reply format. Round 1 stays the best.
- **Round 3 setup**: round 1's settings plus 3,000 situations from Meta's EmpatheticDialogues, 250 for each of 12 mapped emotions (`ml/public_data.py`). They teach only the emotion choice: the target is the reply's opening, so intensity, summary and names still come from Innerbloom's entries. Downloaded at training time, never committed.
- **Licence**: EmpatheticDialogues is CC BY-NC 4.0. A model trained with it may only be used non-commercially. Credit: Rashkin et al., 2019, "Towards Empathetic Open-domain Conversation Models: a New Benchmark and Dataset".


### Final locked test (2026-11-08)

The 400-entry test split, scored once on the Mac: edited 1.5B q8 macro-F1 **0.746**, plain 1.5B q8 0.702, 7B 0.652.
Intensity error 0.80 / 0.78 / 1.16; invented names 2 / 3 / 9; median 2.6 s / 3.4 s / 13.3 s per entry.
Test scores match validation (0.752 / 0.711 / 0.636). Verdict: the edited 1.5B q8 becomes the entry reader;
chat and insights keep the 7B. The test split is now spent. Details: `reports/final-test.md`.

## Phase 6: the reader in Innerbloom (2026-11-08)

- `app.py`: `reader_model()` picks the model for entry reading. `INNERBLOOM_READER_MODEL` wins when set; otherwise `innerbloom-reader:1.5b-q8-edited` if Ollama lists it (checked every five minutes), else the chat model. `analyze_entry` passes it to `call_llama(model=...)`; chat, insights and safety keep `INNERBLOOM_MODEL`.
- `/` and `/health` report `reader_model`.
- Tests: `test_reader_model` covers installed, missing, Ollama down and the setting; the suite pins `INNERBLOOM_READER_MODEL` so it never asks Ollama.
- Live check on the Mac with a temporary data folder: a fictional entry was read by the reader (happy, 7, "Priya" found); `/` showed the 7B for chat.
- Docs: `docs/SETUP.md`, "Reading entries".

## Second-reader check kit (2026-11-08)

- `ml/datasets/second_reader/sheet.csv`: 100 validation entries (at least six of each emotion, seed `second-reader-v1`), with the original labels left out. Opens in Excel, Numbers or Google Sheets.
- `ml/datasets/second_reader/HOW_TO_CHECK.md`: a plain note for the person filling it in.
- `python -m ml.second_reader score FILLED.csv` writes `reports/second-reader-check.md`: same feeling, close match (counting `also`), Cohen's kappa, strength gap, names, and every disagreement side by side for fixing labels.

**Result (2026-11-08):** a friend labelled all 100 blind. Same main feeling 85%, same or accepted alternative 99%, Cohen's kappa **0.84**, strength within 2 points 98%, same names 99%. The labels hold; none changed. Details: `reports/second-reader-check.md`.

Still open: publishing the reader (Hugging Face or an Ollama registry, Phase 7), so other machines can install it; until then they fall back to the chat model.

## Phase 7: release (2026-11-08)

- Final comparison: the locked test above.
- `release/reader/`: model card (Apache 2.0, results, how it was made, limits) and the `template`, `system` and `params` files Ollama reads when pulling from Hugging Face, copied from the tested model so installs behave the same.
- `scripts/release_reader.py` stages the upload folder with the exact GGUF Ollama runs (sha256 `060fdb08…`, checked against Ollama's own file) and uploads with `hf upload` when given `--upload`. The model file is never committed.
- `scripts/get_reader.py` installs it on any machine: `ollama pull hf.co/gwagon63/innerbloom-reader-1.5b-GGUF:Q8_0`, then names it `innerbloom-reader:1.5b-q8-edited`.
- Published 2026-11-08 at https://huggingface.co/gwagon63/innerbloom-reader-1.5b-GGUF (public). Pulled fresh with `ollama pull hf.co/gwagon63/innerbloom-reader-1.5b-GGUF:Q8_0`: same weights file (sha256 `060fdb08…`), same template and system prompt (a trailing newline in `system` was found and fixed). Scored on validation (`reports/runs/published-reader-validation/`): all 402 replies identical to the tested model's, macro-F1 0.752.

## Desktop app (2026-11-08)

- `desktop/launcher.py`: starts the backend on 127.0.0.1 (port 47615, or the next free one) and opens it in its own window (pywebview: WebKit on macOS, WebView2 on Windows; falls back to the browser). The journal lives in the user's folder (`~/Library/Application Support/Innerbloom`, `%APPDATA%\Innerbloom`), not in the app.
- `desktop/setup.html` and `desktop/setup_routes.py`: first-run setup. Finds or starts Ollama, links to its download, and downloads the chat, memory and reader models with real progress; the reader can be skipped. Opens on setup whenever something is missing, otherwise straight on the journal.
- `desktop/build.py`: PyInstaller; a `.dmg` on macOS (20 MB), a `.zip` on Windows. `.github/workflows/desktop.yml` builds Apple silicon, Intel Mac and Windows on pull requests that touch the app and on `v*` tags, runs each built app once (`INNERBLOOM_SMOKE_TEST=1`), and attaches the files to a GitHub Release on tags. `desktop/RELEASE_NOTES.md` is the plain install guide shown there.
- Checked on the Mac: the built app served the journal, saved an entry read by the reader (calm, 4, Priya) into its own data folder, and a download from the setup page showed real progress.
- Not signed: macOS asks for "Open Anyway" once and Windows SmartScreen for "Run anyway". Signing needs an Apple Developer account ($99 a year) and a Windows code-signing certificate.

## Reader data, round 3 (2026-11-11)

What the locked test said the reader gets wrong, and the data written to fix it. No model has been trained on this yet.

| Weak spot on the test | Evidence | Added (training only) |
|---|---|---|
| Real entries are long; the benchmark's are short | train median 16 words, 29 `long` entries | 128 long entries, 8 per emotion, 125–220 words (`30_long_a`, `31_long_b`) |
| Over-picks `happy` (precision 0.46); `proud` found only 48% of the time | content→happy 5, hopeful→happy 3, proud→happy 3, proud→excited 3, calm→happy 2 | 60 proud / happy / excited triplets on one scene each (`32_`), 60 content / hopeful / calm against happy (`33_`) |
| `angry` read as `sad` | 4 misses | 40 angry / sad pairs on one scene each (`34_`) |
| Feelings shown, never named | `indirect` 47% | 80 indirect entries (`35_`) |
| Sarcasm | 44%, no better than the 7B | 60 sarcastic entries (`36_`) |

- Train grows from 1,359 to 1,787 entries. **Validation and test are byte-identical** (sha `63e45a26…` and `d5223577…`), so every score so far stays comparable.
- **New locked split `test_long`**: 48 entries, 3 per emotion, 141–202 words, in `ml/datasets/entries_test_long/`. Written once, before any training on the new data, and scored once per finished model (`python -m ml.benchmark --split test_long --final`). It answers the question the current test cannot: does the reader hold up on entries the length people actually write? `ml.split` keeps it out of train and checks near-duplicates against every split.
- Caution from round 2: 160 contrast pairs alone gave no gain (0.748 against 0.746), so this round comes with training changes (below).
- Every entry is fictional. Written by one person; the second-reader check covers the earlier validation entries only.

### Review of the first pass, and a second pass (2026-11-26)

A review found three problems in the data above before any training used it:

- **It was designed from the locked test's mistakes.** The test is for judging, not for choosing what to write, so a round-3 model's score on `test` would be optimistic. The validation split, the right place to look, shows different weak spots: angry read as frustrated (7), sad as reflective (5), tired as overwhelmed (4), frustrated as anxious (3). `proud` is much less of a problem than the test suggested (recall 0.72 on validation, 0.48 on test). Decisions for this round use validation only; the final verdict uses `test_long` and, ideally, entries not written by the same person.
- **Happy became the commonest feeling in training** (167 of 1,787), the one the reader already over-picks (precision 0.52 on validation). Training now balances the feelings in the loss instead of deleting good contrast pairs.
- **Sarcasm taught a shortcut:** 63% of the new sarcastic entries were `frustrated`, against 3 of 9 in the test split, and none were positive.

Second pass (`ml/datasets/entries_train_only/`):

| Change | Entries |
|---|---|
| `36_sarcasm`: sarcasm hiding other feelings (sad, anxious, tired, lonely, overwhelmed, angry), rewritten from `frustrated` | 18 |
| `36_sarcasm`: positive sarcasm ("Oh no. Disaster. The meeting's cancelled…") | 12 added |
| `37_contrast_validation`: same-scene pairs for validation's commonest mistakes, angry/frustrated, sad/reflective, tired/overwhelmed, frustrated/anxious | 80 added |

Train is now 1,879 entries; `frustrated` is 28% of the round's sarcasm. Validation and test are still byte-identical (`63e45a26…`, `d5223577…`).

`test_long` has 3 entries per feeling, so its accuracy carries about ±12 points of uncertainty: it shows whether the reader breaks on long entries, not which of two close models is better.

### Training changes for round 4 (`ml/train_emotion.py`)

- **The feeling and its strength count more.** They are about 2 of the ~55 tokens the reader learns to write; the rest copies the 7B's summary, tags and themes. Their loss weights are 5 and 3, and the feeling's weight is balanced by how common it is in training (clipped to 0.5-2), so `happy` being common doesn't make it the default.
- **The best checkpoint reads feelings best on validation** (macro-F1 from a short greedy generation at every check), instead of the lowest overall loss, which is mostly summary-copying. Early stopping follows the same number, with patience 4.
- **Three seeds** (`--seed 7/8/9`), keeping the best on validation; then the weight edit is refitted for the new model on the Mac.
- Checked without a GPU: the real training loop ran on a tiny random model with a stand-in tokenizer (weights applied, macro-F1 added to every evaluation, best checkpoint chosen by it). The smoke stage on Colab now also runs one evaluation, so both are proven there before the long run. `notebooks/02_emotion_training.ipynb` has the steps as Round 4.
- Dropped from the earlier plan: partial credit for `also` (it would make the choice between close feelings more random, which doesn't help against single labels) and full fine-tuning as a default (round 2's larger LoRA gained nothing; it stays an experiment for validation).

## Speed and safety on an 8 GB Mac (2026-11-26)

Measured on the M1 with 8 GB, running the real app against the 40 fictional demo entries in a scratch folder (never the real journal), with every Ollama call timed and Ollama's own log read.

### What was wrong

- **The models can't share memory.** Ollama gets about 5.3 GB on this Mac; the 7B takes 4.6 GB, and with other apps open only about 300 MB of memory was left. Any other model (the reader, the memory model) pushes the 7B out, and each reload takes 4-18 s (31 evictions and an average 5.6 s per load in the logs).
- **Saving took 25-27 s**, not the reader's 2.6 s: the reader reloaded (about 4 s), then the 7B reloaded for the safety check (about 10 s), all before the page saw anything.
- **Safety checks were skipped.** The classifier gave up after 20 s. In a follow-up chat message Ollama's log shows *"client connection closed before server finished loading, aborting load"*: the check was abandoned while the 7B was loading, and the message was left to the word lists, which on the seen set give no help for 9 of 40 crisis statements. On saves it came within 4-5 s of the limit.
- **Every 5th save jammed the app.** It started all four insight engines at once on the 7B. The next save took 233 s and its reading failed; the safety check timed out; the contradictions job timed out too, and then reported "what you said and what you did roughly line up", having checked nothing.
- **Chat showed nothing for 10-17 s** (only typing dots): the safety check and the classifier ran before the stream began. The first word came after about 50 s.

### What changed (`app.py`, `assets/app.js`)

- **Who gets the model first.** Requests from the person (saving, chat, safety checks, reviews) are marked as such. Background insight jobs run one at a time in one thread, start only after the AI has been unused for 45 s (3 s when the person asks for a refresh), and stream their requests so they can be cancelled: the moment the person needs the model, the background request is closed (Ollama stops at once) and asked again later.
- **Safety checks wait for the model** (120 s instead of 20), and run where they don't hold anything up: on save, the reading comes back first and the page asks `GET /safety/result/{id}` for the check, which follows within seconds; clear words still alert in the save's own answer. In chat the check runs inside the stream, after a first progress step.
- **Failed insights say so.** A refresh whose model call fails raises instead of saving an empty result: the previous result is kept and the card says the refresh couldn't finish. Reviews, reflections, the writing prompt and the music insight show a plain sentence (or fall back), never `[LLM error: …]`.
- **Chat routing.** The commonest questions (how was my week, how have I been lately, hardest or happiest day, when was I most X, what themes come up, an exact date) are routed by the planner's own written rules, with no model call; plain small talk skips the classifier. Everything else goes through the classifier and the planner as before, and a failed planner falls back to a plain search.
- Smaller: "your story" thins a long window evenly so its prompt stays inside the 4,096-token context; requests 2.31 → 2.32.4; Ollama's own error replies are reported as errors.

### After (same Mac, same data)

| | Before | After |
|---|---|---|
| Save: reading on screen | 25-27 s | **5-7 s** |
| Save: safety check result | inside the 25-27 s, near its 20 s limit | 13-15 s, in the background, no timeouts |
| Chat: first progress step | 10-17 s | **0 s** |
| Chat: first word, "How was my week?" | about 50 s | **10 s** (rules, no routing call) |
| Chat: first word, "What did I write about Sofia?" | 49-57 s | 32 s |
| The save after the 5th | **233 s, reading failed** | 6 s |
| A save while an insight job runs | jammed | 7 s; the job stepped aside once and finished later |
| Requests from the person that timed out | safety check, classifier, reading | none |
| Insight jobs | contradictions timed out and reported a false "all good" | all four finished |

### Tried and dropped

- **The reader as the safety classifier** (it is already loaded when saving): on the 110 seen cases it gave full crisis alerts for 24 of 40 harmless sentences and help lines for half the everyday ones. The 7B: 39 of 40 crisis statements, 2 of 40 false alarms. Kept the 7B.
- **Memory search on the CPU** to keep the 7B loaded: Ollama still evicts the 7B, for lack of system memory.
- **mxbai's documented query prefix** ("Represent this sentence for searching relevant passages: "): worse on the validation journals, answer in the top 5 91.7% → 86.1%, recall 80.9% → 75.5%. Search stays as it was.
- **Skipping the embedding after each chat reply:** no measurable change.
- **Merging the classifier and the planner into one call:** on 24 fictional messages with known answers, 19 right against 21, for about 2 s less per message (19.1 against 21.0). Reverted; the rules above fixed the three questions both versions missed.

### Still true

- On 8 GB every switch between the 7B and another model still costs a reload; the fixes keep switches out of the person's way rather than removing them. A single 1.5B model doing reading, chat and insights would fit with room to spare (reader and memory model together are 2.7 GB), but the reader's safety result shows a model trained for one job doesn't pick up others: each job would need its own data and test.
- These timings are one Mac with whatever else was open; memory pressure varies.

## Code check (2026-11-28)

Ten reviewers read the whole codebase from different angles (line by line, front end, training code, what the last two pull requests removed, contracts between files, language pitfalls, wrappers and caches) and raised about 75 candidates. The most serious were reproduced with small scripts against the real code (fictional data, no network), then fixed.

### Fixed

| Area | What went wrong | Now |
|---|---|---|
| Journal file | A data file that failed to parse read as empty, and the next save overwrote it | It is moved aside as `journal.json.unreadable-<date>` and kept; other read errors are raised; saves are flushed to disk before replacing the old copy |
| Editing | Saving an unchanged edit re-read the entry; with the model down the good reading became "neutral 5"; empty text was accepted | Unchanged text is not re-read; empty text is refused |
| Desktop app | The journal was written inside the app (setup_routes imported app.py before the data folder was set), so an update deleted it | The folder is set first in `main()`; a test checks the order and the folder |
| Safety: long entries | The classifier saw only the first 1,500 characters | Long texts are read in overlapping parts; the worst answer counts |
| Safety: word lists | Double spaces, no-break spaces, line breaks, `´`/`` ` `` apostrophes, "my self", -ing forms, hanging, wrists, overdose, jumping were missed | Text is normalised first and the phrases added (plain mentions as warning signs, first-person intent as clear) |
| Safety: negation | "I'm not okay. I want to die." counted as negated (the check crossed sentence ends); "of course", "in the past few days", "my friend found me after I..." counted as distance | Negation counts only in the same clause, at most three words before; "can't stop/help" don't count |
| Safety: false alarms | "Ran 5 kms", "did not wake up until noon", "going to die of embarrassment", "goodbye note", "no future for me at this company" gave the full alert with no model check | Tightened or moved to warning signs, so the classifier decides |
| Chat and safety | A flagged message could get the one-line small-talk reply | Flagged messages skip small talk, and the reply prompt asks for care, no jokes |
| Chat errors | "[LLM error: ...]" was shown as the reply, saved, embedded and fed back; the classifier never fell back to its word rules | The plain "AI couldn't answer" sentence is shown and nothing is saved; the classifier falls back |
| Model JSON | A planner `tools` object, a bare list, a null field or `"people": true` crashed chat, insights or saving, or showed "None" | `_model_json`, `_dicts`, `_strings` and a stricter `analysis.parse` read any shape |
| Streaming | Closing the page mid-reply left the "person is using the AI" marker raised until garbage collection (Starlette doesn't close generators), so insights waited | `_ClosingStream` closes the generator however the response ends |
| Public demo | Every request without a cookie (assets, health checks, crawlers) copied the sample journal for 6 hours | Only data requests make a copy, the page just sets the cookie, and at most 300 copies are kept |
| Weight edit | `probe` resumed by entry id only, so a new model reused the round-1 rows; `apply` used an `hbar.npy` nothing wrote | The probe file records its model and starts over for another; `apply` refuses mismatched files and computes hbar from the probe (`hbar.npy` is no longer used) |
| Training | The loss and gradients were 4 times too big with gradient accumulation 4 (Trainer skipped the division) | `model_accepts_loss_kwargs = False`; on a tiny model the logged loss went 22.2 to 5.6 |
| Training reruns | Re-running a finished seed (e.g. after a Colab disconnect) trained it further | A finished run is skipped; a resumed run keeps its early-stopping count |

Also fixed along the way: the desktop window kept no saved draft or settings between launches (pywebview's private mode) and could move port after a quick relaunch; the safety classifier's answer is read even after a prefix ("Answer: CRISIS"); `--seed` now seeds the adapter's starting weights; a new adapter deletes the tag's old evaluation replies; an error is never cached as a memory-map cluster name.

Checks: 88 tests pass (new ones cover each fix). Safety set with the model off: crisis messages with any help 77.5% to 80%, harmless with a full alarm 0 to 0, harmless with the gentle lines 42.5% to 45%, everyday 0 to 0. Live on the 8 GB Mac with fictional entries: save reading 9 s, safety check 23 s, "How was my week?" 25 s, and an abandoned reply released the model at once.

### Found, not fixed yet

- Public demo: insight refresh status and errors are shared by every visitor on one server instance.
- Insights: a refresh that finds too little data leaves the old result up; a deleted entry's words stay in the narrative and wellbeing text; a job can write a just-deleted entry back as evidence.
- Background model calls have no overall time limit, so one runaway job holds up the others.
- Wellbeing's "last two weeks" falls back to the newest 25 entries of any age.
- Triggers can take the direction of the wrong label; contradictions accept a "behaviour" dated before the promise and show repeated evidence.
- Saved chat replies lose their line breaks (`scrub_banned_phrases`), and its banned-phrase list can never match (the `x` flag).
- Front end: reflection answers can be saved against new questions or another entry; the chat history can show twice; the command palette can open the wrong entry; several dates show a day early west of UTC and "Yesterday" counts 48 hours; a failed chat stream leaves the typing dots; hidden people can't be unhidden; Entries stops at 500.
- A 29 February birthday can't be saved; Spotify plays are bucketed by UTC.
- Memory embeddings: a failing embed model retries every chat turn on every message; chat turns are saved without their embedding version; single-chunk long entries count as stale forever.
- ML: `safety_eval --model` reports the word-rule fallback as the model's numbers when the classifier fails; public examples end on a different token from full ones; two validation scenes are reworded in training-only data; `eval_hf` reuses old replies; notebook 02 needs `BASE`/`OUT` re-set after a runtime restart, and notebook 03 clones a merged branch; `innerbloom-ai-v2/notebooks/02_emotion_training.ipynb` is a stale Colab copy that writes to the same Drive folder.
- Smaller: `release_reader.py --upload` sends the whole `--out` folder; the desktop build doesn't run for changes to `innerbloom_core/`, `index.html` or `assets/`; the launcher can't find a Homebrew-only Ollama when opened from Finder; `tests/test_public_demo.py` makes real Gemini calls.

## Seven urgent fixes (2026-12-18)

A full check of the project, run as a person would use it (fictional journals, the real models, the published app and the live demo), found seven faults to fix first.

| Fault | What went wrong | Now |
|---|---|---|
| Crisis help lines | AASRA's number was no longer its 24-hour line, iCall's closing time was an hour late, the pop-up had its own list with an old Vandrevala number and a wrong name, and neither list had India's national line | One list in `innerbloom_core/safety.py`, read on each organisation's own site, used by the pop-up, the chat card and the note after saving. Numbers can be tapped. Old chats show today's numbers |
| Desktop app 1.0.0 | Kept the journal inside the app, so an update deletes it. Fixed in the code on 2026-11-28, never released | Release notes for 1.0.1 say how to move a 1.0.0 journal out first. The build now fails if the app would keep the journal inside itself; its old test set the folder by hand and could not see this |
| Live demo | Ran code from 2026-11-05: "I am not okay. I want to die." showed no help while typing, "I ran 5 kms today" the full alert | Both are right in this code; `scripts/export_website_demo.py` carries it to the website |
| Chat made things up | Replies were written from one-line summaries, without today's date, and with the order not to admit when something isn't written. "How was my week?" was given about the three oldest entries, and a day with two entries only its first | Replies are written from the entries' own words; days and periods are worked out by the app; a question of fact is checked against the entries first, and when none answers it the reply is written without them; a link on the wrong entry is moved. Details below |
| Words typed while saving | Deleted from the box, the draft and the entry; pressing Cmd+S three times saved three copies | What was typed meanwhile stays; one save at a time |
| Export in the desktop app | Saved nothing and replaced the app with the journal's text | The app asks where to keep it and writes the file itself, over an old backup too |
| Private files and Git | `.gitignore` named files one by one and missed `journal.json.unreadable-…` (added on 2026-11-28) | Everything in `data/` is ignored |

The crisis pop-up was also taller than the window, with its close button out of reach at small sizes; it now fits and scrolls.

Checks: 125 tests pass, among them the first ones for the page's own code (`tests/test_page.py`, run in Node.js) and for what the chat model is given to read (`tests/test_chat_truth.py`). The Mac app was built and started: its journal folder is in the person's Library. Export, Cancel and saving over an old backup were tried in the desktop window. The demo was run with the live site's package versions.

### Does chat tell the truth? (`python -m ml.chat_eval`)

A fictional journal of ten entries and 27 questions: facts, a follow-up, days and periods, things never written, feelings, and one general question. Eight of them were first put to the old code, twice each, on an earlier version of that journal: 12 of 16 replies were wrong and two half right. It invented a hike, priced a 4,800-rupee repair at $150, and said Sam's move wasn't in the entries when it was.

**Now 23 of 24 are right**, and every source link is (`reports/chat-2026-12-18.json`). The miss has the fact right but speaks as the person: "We've been running together" instead of "You've". Three questions were added the day after and are not in that report: a follow-up and two about feelings, asked once each, all with a fitting answer. One run is a small sample and the questions were in view while the prompts were written, so write new ones before trusting the number too far.

What mattered, in the order it was found:

1. **Own words instead of summaries, and dates.** Facts went from mostly wrong to right every time.
2. **Near misses.** Asked about the rent, the 7B gave the deposit the landlord is returning. Five wordings of the rule got between 1 and 9 of 10 trick questions right, and a check inside the same long prompt changed its mind when only the date format changed. One entry at a time, with nothing around it, the same model was right in 31 of 31 cases, 14 of them new.
3. **What it can see, it uses.** Three replies ignored a correct "no" while the tempting number was still in the prompt, so after a "no" the entries are left out.
4. **Who did what.** "You sold his scooter", when Dad did, in 3 of 8 replies about yesterday. Going through the entries in order fixed that, and stopped it leaving people out of "Who did I spend time with this week?".
5. **Where the check must keep out.** "Was I wrong to shout at him?" and "What is bothering me?" have no one sentence that answers them, and "I don't see that in your entries" would be a cold reply, so only who, what, when, where and how much are checked. A follow-up ("And who bought it?") is checked together with the question before it.
6. **Days.** From dates written 2026-12-13 it named wrong weekdays; entries now say "Sunday 13 December".

Small slips remain possible: in one test it put a Thursday evening call on Friday. Each answer links the entries it used, so they can be checked.

A reply takes about a minute on the 8 GB M1 with other apps open, most of it loading: every lookup swaps the chat model for the memory model and back. One such swap per message is gone (after each reply the app stored an embedding nothing read), which roughly pays for the check.

### Found, not fixed yet (2026-12-18)

- **Readings can't be corrected.** The main feeling is wrong in about 1 entry of 4 (locked test: 74.5% right), and only the text can be edited. The 1–10 rating people give is stored and never used.
- **The reader's score is for one-sentence entries.** Half the test entries are 16 words or fewer; the shipped reader has not been scored on `test_long`.
- **Burnout and spiral warnings fire for ordinary moods.** Simulated people with random moods and no trend got at least one warning on 24% (mostly good moods) to 57% (mixed) of days; four calm days and one mildly frustrating one is a "watch". None of the four insight engines has been scored.
- **Edited entries and reflection answers skip the crisis check.** In other languages it works only with the model on (five of five caught); typing and an unreachable model are covered in English only.
- **Python 3.13 and newer:** the pinned `pydantic` has no ready-made build for them. The tests pass on newer versions of all five packages.
- **Size:** three years of daily entries make a 92 MB `journal.json`, 99% of it embeddings, and every save rewrites it (about 3 s). An entry reaches the disk only after the model has read it.
- The public demo's Settings say "Nothing ever leaves this machine" and "Running locally via Ollama"; it uses Gemini. Settings always name `qwen2.5:7b`, whatever the model.
- Entries over about 3,000 words can never be read, and the page blames the connection.
- Export leaves out chats, reflections, people notes and the time of day; nothing can be imported.
- The feelings filter lacks tired, angry, content, lonely, proud, overwhelmed and neutral. Esc or a click outside throws away an edit without asking. Cleared chats stay on screen until a reload. The memory map is 26 pixels wide on a phone. Dictation never works in the desktop app. The app's name is cut off at 1,024 pixels.
- `/search` sends the embeddings along (2 MB for 25 results) and, like Connections, returns recent entries that have nothing in common with the query.
- Unused: `/graph`, `/spotify/mood`, `/spotify/listening-pattern`, `/insights/refresh-all`, `/chat`, `/chat/stream` and the page's `sendChatStream`.

## Charts, motion and an intro video (2026-12-24)

- **Charts.** The daily rhythm has a 7-day average line, which starts on the seventh day. The stat cards show entries and words for each of the last 30 days, the last 14 days of a streak, and the mix of feelings. Writing habits has a year of writing days (select a month or a day), and the feelings are a ring beside their list. `/stats` now also sends the words written each day.
- **A tie is shown as a tie.** The sample journal said "Top emotion: anxious", though proud and grateful were just as common. It now says "A mix · 5 feelings tie at 4 entries each".
- **Dates in America.** A date without a time was read as midnight in London, so Insights, People and the Memory map showed the day before. `localDay` in `app.js` reads it as that day here.
- **Motion** (`assets/motion.css`, `assets/motion.js`). Charts grow in and numbers count up once per visit, not again when the window is resized. Nothing moves for people whose computer asks for less motion (checked: no animation runs, and the finished numbers are there at once).
- **Intro video** (`docs/media/innerbloom-intro.mp4`, 30 seconds). Recorded from the real app with the sample journal, and the chat answer in it is the local model's own. The music was generated for it, so there is nothing to license; nobody has listened to it yet. The demo's banner opens it. The desktop app doesn't carry it.

### Found on the way: chat missed what people said

"What did Sam tell me on our run?" got "I don't see that in your entries", though the entry says "he said he'd burned out badly two years ago". The search had found it; the check refused it because Sam isn't quoted. Reported speech now counts, but only for questions about what somebody else said. With the same wording on every question, "What does my cousin Ravi do for work?" became a yes from an entry where Ravi painted a bedroom.

The check alone, on the real model: 8 of 8 questions about what was and wasn't said. The question that failed now gets the right answer and the right link. It is in the chat test as `said`; the whole test has not been run again since.

The public demo needed something else. Asked about all the entries in one call, Gemini said no four times in five although the right entry was first in the list. Without the check it answered, and to four questions the journal can't answer (rent, a birthday, two things nobody said) it still said "I don't see that in your entries". So the check is now only for the local model.

Checks: 133 tests pass, among them one that names the year chart's months for every day of 2026 to 2028. The pages were tried at phone, tablet and desktop size, and in WebKit, the engine inside the Mac app. That is where a window that isn't on screen left the counting numbers at 0; they now always end on the real number. Windows has not been tried by hand.
