"""Benchmark tooling: dataset checks, splits, scoring and resumable runs.

No model is needed: replies are scripted.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from innerbloom_core import analysis  # noqa: E402
from ml import benchmark, dataset, metrics, spec, split  # noqa: E402


def entry(**kw):
    base = {"id": "e9999", "group": "e9999", "text": "Lunch with Sam on Monday.", "emotion": "happy",
            "intensity": 5, "also": [], "people": [], "people_optional": [], "not_people": [], "traits": []}
    return {**base, **kw}


def reply(emotion="happy", intensity=5, people=()):
    return json.dumps({"emotion": emotion, "intensity": intensity, "summary": "x", "tags": ["a"],
                       "themes": ["b"], "people": list(people)})


class Data(unittest.TestCase):
    def test_committed_entries_are_valid(self):
        self.assertEqual(dataset.problems(dataset.load_all()), [])

    def test_checker_catches_bad_labels(self):
        bad = dataset._normalise(entry(emotion="joyful", intensity=11, people=["Priya"]))
        bad["_source"] = "test"
        found = "\n".join(dataset.problems([bad]))
        self.assertIn("not a production emotion", found)
        self.assertIn("intensity", found)
        self.assertIn("'Priya' does not appear", found)

    def test_spec_matches_code(self):
        self.assertEqual(json.loads(spec.SPEC_FILE.read_text())["prompt_sha256"], spec.build()["prompt_sha256"])

    def test_splits_are_current_and_disjoint(self):
        self.assertEqual(split.main(["--check"]), 0)
        groups = {name: {json.loads(l)["group"] for l in (split.SPLIT_DIR / f"{name}.jsonl").read_text().splitlines() if l}
                  for name in ("train", "validation", "test")}
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])
        self.assertFalse(groups["train"] & groups["validation"])

    def test_every_emotion_reaches_the_test_split(self):
        rows = [json.loads(l) for l in (split.SPLIT_DIR / "test.jsonl").read_text().splitlines() if l]
        self.assertEqual({r["emotion"] for r in rows}, set(analysis.EMOTIONS))

    def test_long_test_split_is_long_locked_and_apart(self):
        rows = [json.loads(l) for l in (split.SPLIT_DIR / "test_long.jsonl").read_text().splitlines() if l]
        self.assertEqual({r["emotion"] for r in rows}, set(analysis.EMOTIONS))
        self.assertTrue(all(len(r["text"].split()) > 120 and "long" in r["traits"] for r in rows))
        others = {json.loads(l)["id"] for name in ("train", "validation", "test")
                  for l in (split.SPLIT_DIR / f"{name}.jsonl").read_text().splitlines() if l}
        self.assertFalse({r["id"] for r in rows} & others)
        self.assertIn("test_long", json.loads(split.MANIFEST.read_text())["locked"])
        self.assertEqual(benchmark.main(["--split", "test_long"]), 2)


class People(unittest.TestCase):
    def test_title_and_partial_names_match(self):
        self.assertTrue(metrics.same_person("Mr. Haddad", "Haddad"))
        self.assertTrue(metrics.same_person("uncle raj", "Uncle Raj"))
        self.assertFalse(metrics.same_person("Lucy", "Lucía"))

    def test_counts(self):
        e = entry(text="Lunch with Sam and my sister on Monday.", people=["Sam"],
                  people_optional=["my sister"], not_people=["Monday"])
        c = metrics.people_counts(e, ["Sam", "my sister", "Monday", "Priya"])
        self.assertEqual((c["tp"], c["fp"], c["fn"]), (1, 2, 0))
        self.assertEqual((c["not_people"], c["invented"]), (1, 1))


class Scoring(unittest.TestCase):
    def test_perfect_and_failed_readings(self):
        es = [entry(id="e0001", emotion="happy", intensity=5),
              entry(id="e0002", emotion="sad", intensity=7, also=["lonely"]),
              entry(id="e0003", emotion="calm", intensity=3)]
        raws = {"e0001": reply("happy", 5), "e0002": reply("lonely", 6), "e0003": "[LLM error: down]"}
        preds = {i: {"raw": r, "parsed": analysis.parse(r), "seconds": 1.0} for i, r in raws.items()}
        m = metrics.score(es, preds)
        self.assertEqual(m["emotion"]["accuracy"], round(1 / 3, 3))
        self.assertEqual(m["emotion"]["lenient_accuracy"], round(2 / 3, 3))
        self.assertEqual(m["emotion"]["confusion"]["calm"], {"<failed>": 1})
        self.assertEqual(m["intensity"]["mae"], 0.5)  # failed reading not scored for intensity
        self.assertEqual(m["structure"]["failed_rate"], round(1 / 3, 3))


class Retrieval(unittest.TestCase):
    def test_answers_and_windows_match_the_journals(self):
        from datetime import datetime
        from ml import retrieval_eval as r
        now = datetime.now()
        journals = {n: {e["id"]: e for e in r.load_journal(n, now)} for n in ("a", "b", "c")}
        queries = r.load_queries(("a", "b", "c"))
        self.assertEqual(len({q["id"] for q in queries}), len(queries))
        for q in queries:
            with self.subTest(q=q["id"]):
                entries = journals[q["journal"]]
                self.assertTrue(set(q["relevant"]) <= set(entries))
                self.assertIn(2, q["relevant"].values())
                if q.get("window"):
                    lo, hi = q["window"]
                    best = [i for i, g in q["relevant"].items() if g == 2]
                    self.assertTrue(all(lo <= entries[i]["days_ago"] <= hi for i in best))

    def test_scores(self):
        from ml import retrieval_eval as r
        q = {"id": "q", "relevant": {"x": 2, "y": 1}, "window": [0, 5]}
        row = r.score_query(q, ["z", "x", "w", "v", "u"], {"x": 3, "y": 9, "z": 1, "w": 20, "v": 30, "u": 40})
        self.assertEqual((row["recall"], row["answer_found"], row["mrr"]), (0.5, True, 0.5))
        self.assertEqual(row["in_window"], 0.4)
        self.assertTrue(0 < row["ndcg"] < 1)
        self.assertEqual(r.main(["--split", "test"]), 2)


class Evidence(unittest.TestCase):
    def test_claims_are_well_formed_and_pairs_share_a_half(self):
        from ml import evidence_eval as ev
        items = ev.load()
        self.assertEqual(len({i["id"] for i in items}), len(items))
        halves = {}
        for i in items:
            with self.subTest(i=i["id"]):
                self.assertIn(i["label"], ev.LABELS)
                self.assertTrue(i["evidence"])
            halves.setdefault(ev.group_of(i), set()).add(ev.split_of(i))
        self.assertTrue(all(len(s) == 1 for s in halves.values()))

    def test_reply_parsing_and_scores(self):
        from ml import evidence_eval as ev
        self.assertEqual(ev.parse_label("SUPPORTED - clearly"), "supported")
        self.assertEqual(ev.parse_label("**Contradicted**"), "contradicted")
        self.assertIsNone(ev.parse_label("Maybe?"))
        rows = [{"label": "supported", "pred": "supported", "traits": []},
                {"label": "contradicted", "pred": "supported", "traits": []},
                {"label": "insufficient", "pred": "insufficient", "traits": []}]
        m = ev.score(rows)
        self.assertEqual(m["unsupported_claims_accepted"], 0.5)
        self.assertEqual(m["valid_claims_rejected"], 0.0)
        self.assertEqual(ev.main(["--split", "test"]), 2)


class TrainingTargets(unittest.TestCase):
    def test_labels_replace_fields_and_base_keeps_the_rest(self):
        from ml import targets
        e = dataset._normalise(entry(text="Lunch with Sam and my sister.", emotion="calm", intensity=3,
                                     people=["Sam"], people_optional=["my sister"]))
        base = reply("happy", 8, ["Sam", "my sister", "Priya"])
        t = json.loads(targets.target_reply(e, base))
        self.assertEqual(list(t), ["emotion", "intensity", "summary", "tags", "themes", "people"])
        self.assertEqual((t["emotion"], t["intensity"]), ("calm", 3))
        self.assertEqual((t["summary"], t["tags"], t["themes"]), ("x", ["a"], ["b"]))
        self.assertEqual(t["people"], ["Sam", "my sister"])  # invented Priya dropped, optional kept
        self.assertEqual(analysis.parse(json.dumps(t))["analysis_status"], "ok")

    def test_failed_base_reply_still_gives_labelled_target(self):
        from ml import targets
        e = dataset._normalise(entry(people=["Sam"]))
        t = json.loads(targets.target_reply(e, "[LLM error: down]"))
        self.assertEqual((t["emotion"], t["summary"], t["people"]), ("happy", "", ["Sam"]))

    def test_every_train_entry_needs_a_reply(self):
        from ml import targets
        with self.assertRaises(ValueError):
            targets.build([dataset._normalise(entry())], {})

    def test_prompt_is_the_production_prompt(self):
        from ml import targets
        rec = targets.chat_record(dataset._normalise(entry()), reply())
        self.assertEqual(rec["messages"][0]["content"], analysis.build_prompt("Lunch with Sam on Monday."))


class Training(unittest.TestCase):
    def test_only_the_reply_is_learned(self):
        from ml import train_emotion as te

        class FakeTok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "<user>" + messages[0]["content"] + "<assistant>"

            def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
                out = {"input_ids": [ord(c) for c in text]}
                if return_offsets_mapping:
                    out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
                return out

        rec = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
        enc = te.encode(FakeTok(), rec, 1024)
        prompt_len = len("<user>hi<assistant>")
        self.assertEqual(enc["labels"][:prompt_len], [-100] * prompt_len)
        self.assertEqual(enc["labels"][prompt_len:], [ord(c) for c in "ok<|im_end|>"])
        self.assertEqual(len(enc["input_ids"]), len(enc["labels"]))

    def test_feeling_and_strength_weigh_more(self):
        from ml import train_emotion as te

        class FakeTok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "<p>"

            def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
                out = {"input_ids": [ord(c) for c in text]}
                if return_offsets_mapping:
                    out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
                return out
        reply = '{"emotion": "proud", "intensity": 7, "summary": "Finished the quilt."}'
        rec = {"messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": reply}]}
        enc = te.encode(FakeTok(), rec, 4096, {"proud": 2.0})
        learned = [(chr(t), w) for t, l, w in zip(enc["input_ids"], enc["labels"], enc["loss_weights"]) if l != -100]
        heavy = "".join(c for c, w in learned if w > 1)
        self.assertEqual(heavy, "proud7")
        self.assertEqual({w for c, w in learned if c in "proud" and w > 1}, {te.CONFIG["emotion_weight"] * 2.0})
        self.assertEqual(enc["loss_weights"][:3], [0.0, 0.0, 0.0])  # the prompt is never learned

    def test_class_weights_balance_common_feelings(self):
        from ml import train_emotion as te
        rec = lambda e: {"messages": [{}, {"content": f'{{"emotion": "{e}", "intensity": 5}}'}]}
        w = te.class_weights([rec("happy")] * 6 + [rec("calm")] * 2)
        self.assertLess(w["happy"], 1.0)
        self.assertGreater(w["calm"], 1.0)
        lo, hi = te.CONFIG["class_weight_range"]
        self.assertTrue(all(lo <= v <= hi for v in w.values()))

    def test_checkpoints_are_chosen_by_feelings(self):
        from ml import train_emotion as te
        self.assertEqual(te.CONFIG["select_by"], "eval_macro_f1")
        self.assertEqual(te.first_emotion('{"emotion": "calm", "intens'), "calm")
        self.assertEqual(te.first_emotion("no json"), "<failed>")
        self.assertEqual(te.macro_f1(["a", "a", "b"], ["a", "a", "b"]), 1.0)
        self.assertAlmostEqual(te.macro_f1(["a", "b"], ["a", "a"]), round((2 / 3 + 0) / 2, 4))

    def test_keep_only_when_better_without_regressions(self):
        from ml import train_emotion as te

        def m(f1, mae, failed=0.0, people=0.9, invented=0):
            return {"emotion": {"macro_f1": f1, "lenient_accuracy": f1}, "intensity": {"mae": mae},
                    "structure": {"failed_rate": failed}, "people": {"f1": people, "invented": invented}}
        base = m(0.70, 1.2)
        self.assertTrue(te.compare(base, m(0.75, 1.0), base)["keep"])
        self.assertFalse(te.compare(base, m(0.75, 1.3), base)["keep"])
        self.assertFalse(te.compare(base, m(0.75, 1.0, people=0.8), base)["keep"])
        self.assertFalse(te.compare(base, m(0.75, 1.0, invented=2), base)["keep"])

    def test_notebook_runs_every_stage_in_order(self):
        nb = json.loads((ROOT / "notebooks" / "02_emotion_training.ipynb").read_text())
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        positions = [code.find(f"--stage {s}") for s in ("check", "replies", "smoke", "train", "evaluate")]
        self.assertTrue(all(p >= 0 for p in positions))
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn("--split test", code)


class ThreeWayComparison(unittest.TestCase):
    def test_eval_hf_strips_thinking_and_guards_test(self):
        from ml import eval_hf
        self.assertEqual(eval_hf.strip_thinking("<think>hmm</think>\n{\"emotion\":\"sad\"}"), '{"emotion":"sad"}')
        self.assertEqual(eval_hf.strip_thinking('{"emotion":"sad"}'), '{"emotion":"sad"}')
        self.assertEqual(eval_hf.main(["--model", "x", "--split", "test"]), 2)

    def test_compare_marks_the_best(self):
        from ml import compare
        def m(f1, mae):
            return {"scored": 402, "emotion": {"macro_f1": f1, "accuracy": f1, "lenient_accuracy": f1},
                    "intensity": {"mae": mae}, "structure": {"failed_rate": 0, "schema_complete_rate": 1},
                    "people": {"f1": 0.9, "invented": 0}, "by_trait": {}, "seconds": {"p50": 1.0}}
        t = compare.table([("7b", m(0.636, 1.23)), ("0.8b", m(0.70, 1.1))])
        self.assertIn("**0.7**", t)
        self.assertIn("**1.1**", t)
        self.assertNotIn("Warning", t)

    def test_notebook_keeps_validation_and_test_away_from_editing(self):
        brief = (ROOT / "ml" / "weight_editing" / "BRIEF.md").read_text()
        self.assertIn("must not use", brief)
        nb = json.loads((ROOT / "notebooks" / "03_qwen3.5_weight_editing.ipynb").read_text())
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertNotIn("--split test", code)
        self.assertIn("Qwen/Qwen3.5-0.8B", code)


class PublicData(unittest.TestCase):
    def test_mapping_targets_are_production_emotions(self):
        from ml import public_data
        self.assertTrue(set(public_data.MAP.values()) <= set(analysis.EMOTIONS))

    def test_records_teach_only_the_emotion(self):
        from ml import public_data, train_emotion as te
        rows = {f"c{i}": ("proud" if i % 2 else "terrified", f"I did a thing number {i} today") for i in range(10)}
        chosen = public_data.select(rows, per_emotion=3)
        self.assertEqual(sorted({c[0] for c in chosen}), ["anxious", "proud"])
        rec = public_data.record(*chosen[0])
        self.assertTrue(rec["messages"][1]["content"].startswith('{"emotion": "'))
        self.assertFalse(rec["messages"][1]["content"].endswith("}"))

        class FakeTok:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return "<p>"

            def __call__(self, text, add_special_tokens, return_offsets_mapping=False):
                out = {"input_ids": [ord(c) for c in text]}
                if return_offsets_mapping:
                    out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
                return out
        enc = te.encode(FakeTok(), rec, 4096)
        learned = "".join(chr(t) for t, l in zip(enc["input_ids"], enc["labels"]) if l != -100)
        self.assertEqual(learned, rec["messages"][1]["content"])  # no end token after the emotion


class BlindSafetySet(unittest.TestCase):
    def test_only_totals_leave_the_blind_set(self):
        from ml import safety_eval
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "crisis.txt").write_text("a secret test sentence\nanother one\n")
            with patch.object(safety_eval, "BLIND_DIR", Path(tmp)):
                totals = safety_eval.blind_totals(safety_eval.run(safety_eval.load_blind()))
        dumped = json.dumps(totals)
        self.assertNotIn("secret", dumped)
        self.assertNotIn("crisis.txt", dumped)
        self.assertEqual(totals["counts"]["crisis"], 2)


class Runs(unittest.TestCase):
    def test_smoke_run_resumes_and_refuses_locked_test(self):
        self.assertEqual(benchmark.main(["--split", "test"]), 2)
        with tempfile.TemporaryDirectory() as tmp, patch.object(benchmark, "RUNS_DIR", Path(tmp)):
            calls = []

            def fake(url, model, prompt, seed, timeout):
                calls.append(prompt)
                if len(calls) == 3:
                    raise benchmark.requests.ConnectionError("ollama stopped")
                return {"raw": reply(), "seconds": 0.1, "eval_count": 10, "prompt_eval_count": 50}

            with patch.object(benchmark, "ollama_generate", side_effect=fake):
                benchmark.main(["--split", "validation", "--limit", "4", "--run", "smoke"])
                done = (Path(tmp) / "smoke" / "predictions.jsonl").read_text().splitlines()
                self.assertEqual(len(done), 2)  # stopped cleanly at the third
                benchmark.main(["--split", "validation", "--limit", "4", "--run", "smoke"])
            rows = (Path(tmp) / "smoke" / "predictions.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({json.loads(r)["id"] for r in rows}), 4)
            report = json.loads((Path(tmp) / "smoke" / "report.json").read_text())
            self.assertEqual(report["metrics"]["scored"], 4)
            self.assertEqual(report["prompt_sha256"], report["spec_prompt_sha256"])


if __name__ == "__main__":
    unittest.main()


class SecondReader(unittest.TestCase):
    def test_sheet_is_blind_balanced_and_scores_back(self):
        import csv, tempfile
        from ml import second_reader as sr
        from innerbloom_core.analysis import EMOTIONS
        entries = sr.load_validation()
        chosen = sr.pick(entries)
        self.assertEqual(len(chosen), 100)
        self.assertEqual(len({e["id"] for e in chosen}), 100)
        counts = {emo: sum(e["emotion"] == emo for e in chosen) for emo in EMOTIONS}
        self.assertTrue(all(c >= 6 for c in counts.values()), counts)
        self.assertEqual([e["id"] for e in sr.pick(entries)], [e["id"] for e in chosen])

        with tempfile.TemporaryDirectory() as d:
            sheet = Path(d) / "sheet.csv"
            sr.make(sheet)
            rows = list(csv.DictReader(sheet.open(encoding="utf-8-sig")))
            self.assertEqual(set(rows[0]), set(sr.COLUMNS))  # entry text and code only: no original labels
            for r in rows:
                self.assertFalse(any(r[c] for c in sr.COLUMNS[2:7]))
            by_id = {e["id"]: e for e in entries}
            for i, r in enumerate(rows):
                e = by_id[r["Code (leave as is)"]]
                if i == 0:
                    r["Main feeling"] = "sad" if e["emotion"] != "sad" else "happy"
                    r["How strong (1-10)"] = "1" if e["intensity"] > 5 else "10"
                elif i == 1:
                    r["Main feeling"] = "meh"
                elif i == 2:
                    continue
                else:
                    r["Main feeling"] = e["emotion"].upper()
                    r["How strong (1-10)"] = str(e["intensity"])
                    r["Names of people"] = ", ".join(e["people"])
            filled = Path(d) / "filled.csv"
            with filled.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            result = sr.compare(by_id, sr.read_sheet(filled))
            self.assertEqual(result["checked"], 98)
            self.assertEqual(len(result["skipped"]), 1)
            self.assertEqual(result["unknown"][0][1], "meh")
            self.assertAlmostEqual(result["exact"], 97 / 98, places=3)
            self.assertGreater(result["kappa"], 0.95)
            text = sr.report(result)
            self.assertIn("Entries to look at again", text)
            self.assertIn(rows[0]["Code (leave as is)"], text)


class ReaderRelease(unittest.TestCase):
    def test_release_kit_matches_the_app(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import get_reader
        import app
        kit = ROOT / "release" / "reader"
        self.assertEqual(get_reader.NAME, app.DEFAULT_READER_MODEL)
        self.assertEqual(get_reader.SOURCE, app.READER_SOURCE)
        self.assertTrue(get_reader.SOURCE.startswith("hf.co/") and get_reader.SOURCE.endswith(":Q8_0"))
        self.assertEqual(json.loads((kit / "params").read_text())["temperature"], analysis.TEMPERATURE)
        self.assertIn(".System", (kit / "template").read_text())
        card = (kit / "README.md").read_text(encoding="utf-8")
        self.assertIn("{REPO}", card)
        self.assertIn("license: apache-2.0", card)
        for e in analysis.EMOTIONS:
            self.assertIn(e, card)


class DesktopSetup(unittest.TestCase):
    def test_setup_status_ready_and_skip(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        with tempfile.TemporaryDirectory() as d:
            import app as backend
            from desktop import setup_routes as sr
            from desktop import launcher
            with patch.object(sr, "CHOICES", Path(d) / "desktop.json"):
                client = TestClient(backend.app, base_url="http://127.0.0.1:47615")
                if not any(getattr(r, "path", "") == "/setup/status" for r in backend.app.routes):
                    backend.app.include_router(sr.router)
                names = [m["name"] for m in sr.models()]
                with patch.object(sr, "installed_models", return_value=None), \
                     patch.object(launcher, "ollama_app_path", return_value=None):
                    s = client.get("/setup/status").json()
                    self.assertEqual((s["ollama"], s["ready"]), ("missing", False))
                with patch.object(sr, "installed_models", return_value=set(names[:2])):
                    self.assertFalse(client.get("/setup/status").json()["ready"])  # reader still wanted
                    client.post("/setup/skip-reader", json={"skip": True})
                    s = client.get("/setup/status").json()
                    self.assertTrue(s["ready"] and s["skip_reader"])
                with patch.object(sr, "installed_models", return_value={sr._bare(n) for n in names}):
                    client.post("/setup/skip-reader", json={"skip": False})
                    self.assertTrue(client.get("/setup/status").json()["ready"])
                self.assertEqual(client.post("/setup/pull", json={"name": "not-a-model"}).status_code, 404)
                self.assertIn("Welcome to Innerbloom", client.get("/setup").text)

    def test_data_dir_is_outside_the_app(self):
        from desktop import launcher
        self.assertEqual(launcher.data_dir().name, "Innerbloom")
        self.assertNotIn(str(ROOT), str(launcher.data_dir()))

    def test_export_writes_the_file_itself(self):
        """Over an existing backup too; and nothing when the person cancels."""
        import types
        from unittest.mock import patch
        import app as backend
        from desktop import setup_routes as sr
        with tempfile.TemporaryDirectory() as d:
            backup = Path(d) / "my journal.md"
            backup.write_text("OLD BACKUP", encoding="utf-8")
            for picked, saved in ((str(backup), str(backup)), ((str(backup),), str(backup)), (None, None)):
                window = types.SimpleNamespace(create_file_dialog=lambda *a, picked=picked, **k: picked)
                fake = types.SimpleNamespace(windows=[window], SAVE_DIALOG=30)
                with patch.dict(sys.modules, {"webview": fake}), \
                     patch.object(backend, "export_markdown", return_value="# Journal, café"):
                    self.assertEqual(sr.export_to_file(), {"saved": saved})
            self.assertEqual(backup.read_text(encoding="utf-8"), "# Journal, café")

    def test_only_the_desktop_window_exports_that_way(self):
        import os
        from unittest.mock import patch
        import app as backend
        tag = b'<meta name="innerbloom-desktop"'
        with patch.dict(os.environ, {"INNERBLOOM_DESKTOP": "1"}):
            self.assertIn(tag, backend.journal_workspace().body)
        with patch.dict(os.environ):
            os.environ.pop("INNERBLOOM_DESKTOP", None)
            self.assertNotIn(tag, backend.journal_workspace().body)

    def test_backend_uses_the_user_folder(self):
        """setup_routes imports app.py, which fixes its data folder on import, so the
        launcher must set the folder before that import or the journal lands in the app."""
        import inspect
        import os
        import subprocess
        from desktop import launcher
        main = inspect.getsource(launcher.main)
        self.assertLess(main.index("use_user_data_folder()"), main.index("setup_routes"))
        with tempfile.TemporaryDirectory() as home:
            env = {k: v for k, v in os.environ.items() if k != "INNERBLOOM_DATA_DIR"}
            env.update(HOME=home, APPDATA=home, XDG_DATA_HOME=home)
            code = ("import desktop.launcher as l; l.use_user_data_folder(); "
                    "from desktop.setup_routes import ready; import app; "
                    "print(app.DATA_DIR == str(l.data_dir()), app.DATA_DIR.startswith(%r))" % home)
            out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                                 text=True, timeout=120)
            self.assertEqual(out.stdout.split()[-2:], ["True", "True"], out.stderr[-500:])
