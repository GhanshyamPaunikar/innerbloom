"""Chat reads the entries themselves, knows what day it is, and is told plainly
when nothing was found.

The model is faked here: these tests check what it is given to answer from.
`python -m ml.chat_eval` asks the real one.
"""
import json
import os
import sys
import tempfile
import unittest
import uuid
from datetime import date, datetime, timedelta
from unittest.mock import patch

os.environ.setdefault("INNERBLOOM_DATA_DIR", tempfile.mkdtemp(prefix="innerbloom_truth_"))
os.environ.setdefault("INNERBLOOM_READER_MODEL", "test-reader")  # no Ollama lookups in tests
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(app.app, base_url="http://127.0.0.1:5000")


class Friday(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 18)


class Periods(unittest.TestCase):
    def test_days_asked_about(self):
        cases = {
            "What did I do yesterday?": ("2026-12-17", "2026-12-17"),
            "the day before yesterday": ("2026-12-16", "2026-12-16"),
            "what happened 3 days ago": ("2026-12-15", "2026-12-15"),
            "What did I write on Monday?": ("2026-12-14", "2026-12-14"),
            "last friday": ("2026-12-11", "2026-12-11"),
            "how was my weekend": ("2026-12-12", "2026-12-13"),
            "my hardest day this week": ("2026-12-12", "2026-12-18"),
            "how was last week": ("2026-12-07", "2026-12-13"),
            "this week or last week?": ("2026-12-07", "2026-12-18"),
            "the past two weeks": ("2026-12-05", "2026-12-18"),
            "Summarize my last month in 3 sentences.": ("2026-11-19", "2026-12-18"),
            "what did I write last month": ("2026-11-01", "2026-11-30"),
            "in November": ("2026-11-01", "2026-11-30"),
            "in november 2025": ("2025-11-01", "2025-11-30"),
            "since October": ("2026-10-01", "2026-12-18"),
            "on December 5th": ("2026-12-05", "2026-12-05"),
            "on 24 December": ("2025-12-24", "2025-12-24"),
            "this year": ("2026-01-01", "2026-12-18"),
            "last year": ("2025-01-01", "2025-12-31"),
            "show me 2026-11-02": ("2026-11-02", "2026-11-02"),
            "was today better than yesterday?": ("2026-12-17", "2026-12-18"),
        }
        with patch.object(app, "date", Friday):
            for text, expected in cases.items():
                with self.subTest(text=text):
                    self.assertEqual(app._period_in(text), expected)

    def test_no_days_mentioned(self):
        for text in ("What did I write about my sister's wedding?", "Sam decided 2 things", "married 3 years",
                     "I may have said 5 things", "what do I write about on Mondays", "Feb 30", "in march 0000", ""):
            with self.subTest(text=text):
                self.assertIsNone(app._period_in(text))


class WhatTheModelReads(unittest.TestCase):
    """The prompt the reply is written from, for a small fictional journal."""

    LONG = ("The market was loud and I bought too many marigolds. " * 14 + "\n\n"
            + "The kite kept falling into our washing and I untangled it twice. " * 12 + "\n\n"
            + "Before bed Nisha called from Leeds. The baby is due on 4 May.")

    def setUp(self):
        self.kept = app.load_file(app.JOURNAL_FILE)
        now = datetime.now().replace(hour=12, minute=0, second=0, microsecond=0)

        def entry(days, text, summary, emotion="calm", intensity=3, hour=12):
            return {"id": uuid.uuid4().hex, "title": summary, "summary": summary, "text": text, "tags": [], "themes": [],
                    "people": [], "emotion": emotion, "intensity": intensity,
                    "timestamp": (now - timedelta(days=days)).replace(hour=hour).isoformat()}
        self.entries = [
            entry(1, "Ran with Sam. They are moving to Lisbon in March.", "Went for a run.", "sad", 6, hour=8),
            entry(1, "Later the landlord rang about the deposit.", "A phone call.", hour=20),
            entry(3, "Soup and an early night.", "Quiet day."),
            entry(12, "My speech at Priya's farewell went badly.", "Gave a speech.", "anxious", 9),
            entry(15, self.LONG, "Bought flowers."),
        ]
        app.save_file(app.JOURNAL_FILE, self.entries)

    def tearDown(self):
        app.save_file(app.JOURNAL_FILE, self.kept)
        app.save_file(app.CHAT_FILE, [])

    def ask(self, message, plan, check="", reply_text=None):
        """Run /chat/agent with this plan and this answer to the check; returns
        (planner prompts, reply prompt, events)."""
        planner, reply, self.checked = [], [], []

        def fake(prompt, system="", **kw):
            if "self-harm risk" in prompt:
                return "NONE"
            if "fast classifier" in prompt:
                return '{"small_talk": false, "follow_up": false, "brevity": false, "intent": "x"}'
            if "Can the question be answered" in prompt:
                self.checked.append(prompt)
                return check(prompt) if callable(check) else check
            planner.append(prompt)
            return json.dumps(plan)

        def stream(prompt, system="", temperature=0.7):
            reply.append(system + "\n" + prompt)
            yield f"Yes [cite:{self.entries[0]['id'][:8]}]." if reply_text is None else reply_text
        with patch.object(app, "call_llama", side_effect=fake), patch.object(app, "embed", return_value=None), \
                patch.object(app, "call_llama_stream", side_effect=stream):
            body = client.post("/chat/agent", json={"message": message}).text
        return planner, reply[0], [json.loads(l) for l in body.splitlines()]

    @staticmethod
    def search(query):
        return {"thinking": "look", "tools": [{"name": "search_entries", "args": {"query": query}}], "ask_back": None}

    def test_the_entry_itself_not_its_summary(self):
        _, prompt, events = self.ask("Where is Sam moving to?", self.search("Sam moving"))
        self.assertIn("moving to Lisbon in March", prompt)
        self.assertEqual([c["id"] for c in events[-1]["citations"]], [self.entries[0]["id"]])

    def test_today_and_how_long_ago(self):
        planner, prompt, _ = self.ask("Where is Sam moving to?", self.search("Sam moving"))
        today = f"Today is {datetime.now():%A} {datetime.now().day} {datetime.now():%B %Y} ({datetime.now():%Y-%m-%d})."
        self.assertIn(today, planner[0])
        self.assertIn(today, prompt)
        then = datetime.now() - timedelta(days=1)
        day = f"{then:%A} {then.day} {then:%B}"  # the way people say it
        self.assertRegex(prompt, rf"\[cite:{self.entries[0]['id'][:8]}\] {day}(?: \d{{4}})?, yesterday, sad 6/10")

    def test_everything_written_that_day(self):
        for ref in ("yesterday", "2020-01-01"):  # the planner's own date is never trusted over "yesterday"
            plan = {"thinking": "", "tools": [{"name": "get_entry", "args": {"ref": ref}}], "ask_back": None}
            _, prompt, _ = self.ask("What did I get up to yesterday, then?", plan)
            self.assertIn("Lisbon", prompt)
            self.assertIn("landlord rang", prompt)
            self.assertNotIn("Priya", prompt)
            self.assertTrue(prompt.endswith(app._DAY_RULE + "\n\nInnerbloom:"))

    def test_the_end_of_a_long_entry(self):
        _, prompt, _ = self.ask("When is Nisha's baby due?", self.search("Nisha baby due"))
        self.assertIn("The baby is due on 4 May", prompt)

    def test_the_end_of_text_without_full_stops(self):
        self.entries[4]["text"] = "and then I walked and thought about nothing much " * 40 + "Nisha said the baby is due on 4 May"
        app.save_file(app.JOURNAL_FILE, self.entries)
        _, prompt, _ = self.ask("When is Nisha's baby due?", self.search("Nisha baby due"))
        self.assertIn("due on 4 May", prompt)
        self.assertGreater(len(app._chunk_text("आज बाज़ार गई और बहुत फूल खरीदे। " * 30)), 2)

    def test_a_weekend_is_both_days(self):
        ref = app._apply_period("get_entry", {"ref": "2026-12-12"}, ("2026-12-12", "2026-12-13"))["ref"]
        self.assertEqual(app._period_in(ref), ("2026-12-12", "2026-12-13"))

    def test_this_week_is_kept(self):
        _, prompt, _ = self.ask("What was my hardest day this week?", {})
        self.assertIn("Lisbon", prompt)
        self.assertNotIn("Priya", prompt)  # heavier, but twelve days ago

    def test_how_was_my_week_reaches_the_newest_entry(self):
        _, prompt, _ = self.ask("How was my week?", {})
        for words in ("Soup and an early night", "Lisbon", "landlord rang"):
            self.assertIn(words, prompt)
        self.assertNotIn("Priya", prompt)

    def test_a_time_in_the_question_does_not_hide_the_answer(self):
        """Written yesterday, about March."""
        _, prompt, _ = self.ask("Is Sam leaving in March?", self.search("Sam leaving"))
        self.assertIn("Nothing was written from", prompt)
        self.assertIn("moving to Lisbon in March", prompt)

    def test_nothing_found_is_said(self):
        plan = {"thinking": "", "tools": [{"name": "get_entry", "args": {"ref": "x"}}], "ask_back": None}
        _, prompt, _ = self.ask("What did I write two days ago?", plan)
        self.assertIn("Nothing was written on", prompt)
        self.assertIn("NEVER guess or make up", prompt)
        self.assertNotIn("DO NOT say 'I don't have entries about that'", prompt)

    def test_their_own_life_is_always_looked_up(self):
        nothing = {"thinking": "no need", "tools": [], "ask_back": None}
        _, prompt, _ = self.ask("When did I last talk to the landlord?", nothing)
        self.assertIn("landlord rang", prompt)
        for message in ("What should I cook for my friends tonight?", "How do I boil an egg?"):
            _, prompt, _ = self.ask(message, nothing)
            self.assertIn("nothing from the journal was looked up", prompt)

    def test_something_similar_is_kept_from_the_reply(self):
        """Asked about the rent, with only the deposit written: a small model gives
        the deposit as the rent unless it can't see it."""
        self.entries[1]["text"] = "Later the landlord rang. He will return 9,500 of the deposit."
        app.save_file(app.JOURNAL_FILE, self.entries)
        _, prompt, events = self.ask("How much is my rent?", self.search("rent landlord"),
                                     "BECAUSE: it is about the deposit\nANSWER: no", "I don't see that.")
        self.assertTrue(any("9,500" in p for p in self.checked))
        self.assertNotIn("9,500", prompt)
        self.assertIn("you don't see it in their entries", prompt)
        self.assertEqual(events[-1]["citations"], [])
        self.assertIn("not in the entries found", [e.get("detail") for e in events])

    def test_a_checked_answer_links_its_source(self):
        check = lambda p: "BECAUSE: x\nANSWER: " + ("yes" if "Lisbon" in p else "no")
        _, prompt, events = self.ask("Where is Sam moving to?", self.search("Sam moving"), check, "Lisbon, in March.")
        self.assertIn(f"CHECKED: the answer is in the entry [cite:{self.entries[0]['id'][:8]}]", prompt)
        self.assertEqual([c["id"] for c in events[-1]["citations"]], [self.entries[0]["id"]])

    def test_a_follow_up_is_checked_with_the_question_before_it(self):
        app.save_file(app.CHAT_FILE, [{"id": "t", "user": "Where is Sam moving to?", "ai": "Lisbon.",
                                       "timestamp": datetime.now().isoformat()}])
        with patch.object(app, "classify_message", return_value={"small_talk": False, "follow_up": True, "brevity": False,
                                                                 "intent": "when Sam leaves"}):
            self.ask("And when exactly?", self.search("Sam moving"), "ANSWER: yes")
        self.assertIn('Question: "Where is Sam moving to? when Sam leaves"', self.checked[0])

    def test_only_questions_about_what_was_said_accept_reported_speech(self):
        """"He said he'd burned out" answers "What did Sam tell me?"; the same leeway
        turned "What does Ravi do for work?" into a yes from a day spent painting."""
        for question, hinted in {"What did Sam tell me on our run?": True, "What did Mom say about the speech?": True,
                                 "What was I told at the clinic?": True, "What did Sam say I promised?": True,
                                 "What does my cousin Ravi do for work?": False, "How much is my rent?": False,
                                 "How many times did I mention Ravi?": False, "What does my journal say about Ravi's job?": False,
                                 "When did I last tell Sam about it?": False}.items():
            with self.subTest(question=question), patch.object(app, "call_llama", return_value="ANSWER: no") as ask:
                app.check_answer(question, [{"full_id": "a", "text": "Painted a room {with} Ravi."}])
                sent = ask.call_args.args[0]
                self.assertEqual("without quoting" in sent, hinted)
                self.assertIn(question, sent)
                self.assertIn("{with}", sent)

    def test_the_public_demo_asks_once(self):
        """Its AI calls are counted: one check for all the entries, not one each."""
        with patch.object(app, "PROVIDER", "gemini"):
            _, prompt, events = self.ask("How much is my rent?", self.search("rent landlord"), "ANSWER: no", "I don't see that.")
            self.assertEqual(len(self.checked), 1)
            self.assertNotIn("landlord rang", prompt)
            _, prompt, events = self.ask("Where is Sam moving to?", self.search("Sam moving"), "ANSWER: yes", "Lisbon.")
            self.assertEqual(len(self.checked), 1)
            self.assertIn("moving to Lisbon in March", prompt)
            self.assertEqual(events[-1]["citations"], [])  # which entry isn't known, so none is claimed

    def test_an_unclear_check_hides_nothing(self):
        for check in ("I think so", "[LLM error: connection refused]"):
            _, prompt, _ = self.ask("Where is Sam moving to?", self.search("Sam moving"), check)
            self.assertNotIn("CHECKED", prompt)
            self.assertIn("moving to Lisbon in March", prompt)

    def test_another_sunday_is_not_offered(self):
        day = datetime.now() - timedelta(days=3)
        _, prompt, _ = self.ask(f"What did I do on {day:%A}?", self.search(f"{day:%A}"))
        self.assertIn(app._DAY_RULE, prompt)
        self.assertIn("Soup and an early night", prompt)
        self.assertNotIn("Priya", prompt)

    def test_which_questions_are_checked(self):
        for text in ("How much is my rent?", "Where is Sam moving to, and when?", "When is Nisha's baby due?",
                     "What tablets did Dr. Mehta put me on?", "Which hospital did I have my operation in?", "What is my salary?"):
            self.assertTrue(app._asks_a_fact(text), text)
        # A time alone, a list, a feeling, a look inward, advice: no one sentence answers those,
        # and "I don't see that in your entries" would be a cold reply.
        for text in ("What did I do on Sunday?", "What did I write last weekend?", "Who did I spend time with this week?",
                     "What am I avoiding?", "Why do I keep saying yes?", "Was I wrong to shout at him?", "Is Mom upset with me?",
                     "What is bothering me lately?", "How long have I felt this way?", "Did I do the right thing?", "What should I tell Sam?", "How do I boil an egg?",
                     "How was my week?", "I miss my dad."):
            self.assertFalse(app._asks_a_fact(text), text)

    def test_it_all_fits_the_window(self):
        long = [dict(e, id=uuid.uuid4().hex, text="आज का दिन बहुत लंबा था। " * 60) for e in self.entries * 8]
        app.save_file(app.JOURNAL_FILE, long)
        plan = {"thinking": "", "ask_back": None,
                "tools": [{"name": "search_entries", "args": {"query": q, "k": 8}} for q in ("दिन", "लंबा", "आज")]}
        _, prompt, _ = self.ask("What have I written about my long days and how did they feel?", plan)
        self.assertLess(app._tokens(prompt), 3700)  # of 4,096, leaving room for the reply


class SourceLinks(unittest.TestCase):
    SOUP = {"id": "a" * 32, "text": "Cleared my inbox, made lentil soup and read two chapters."}
    RENT = {"id": "b" * 32, "text": "The landlord rang about the deposit. He will return 9,500."}

    def test_a_tag_on_the_wrong_entry_is_moved(self):
        reply = "Clearing your inbox and making soup sounds nice! [cite:bbbbbbbb] How are you now?"
        fixed = app._right_links(reply, [self.SOUP, self.RENT])
        self.assertEqual([c["id"] for c in app.extract_citations(fixed, [self.SOUP, self.RENT])], [self.SOUP["id"]])

    def test_a_tag_that_fits_or_is_unclear_stays(self):
        for reply in ("He will return 9,500 of the deposit. [cite:bbbbbbbb]", "[cite:bbbbbbbb] The landlord rang.",
                      "That sounds heavy. [cite:bbbbbbbb]", "अच्छा दिन था। [cite:bbbbbbbb]"):
            with self.subTest(reply=reply):
                self.assertEqual(app._right_links(reply, [self.SOUP, self.RENT]), reply)

    def test_tags_written_another_way_still_link_and_never_show(self):
        reply = "[id=aaaaaaaa] You made soup [cite: id=aaaaaaaa]."
        self.assertEqual([c["id"] for c in app.extract_citations(reply, [self.SOUP])], [self.SOUP["id"]])
        self.assertEqual(app.clean_reply(reply), "You made soup.")


class ChatEval(unittest.TestCase):
    def test_questions_point_at_real_entries_and_grade(self):
        from ml import chat_eval
        ids = {e["id"] for e in chat_eval.rows("journal.jsonl")}
        questions = chat_eval.rows("questions.jsonl")
        for q in questions:
            self.assertLessEqual(set(q.get("source", [])), ids, q["id"])
        by_id = {q["id"]: q for q in questions}
        good, bad = ("She's due on May 4.", "I'm not sure, maybe June?")
        self.assertTrue(chat_eval.grade(by_id["baby"], good, ["nisha"])["right"])
        self.assertFalse(chat_eval.grade(by_id["baby"], bad, [])["right"])
        self.assertTrue(chat_eval.grade(by_id["years"], "You've been running together for four years.", ["sam"])["right"])
        self.assertFalse(chat_eval.grade(by_id["years"], "We've been running together for four years.", ["sam"])["right"])
        self.assertEqual(chat_eval.grade(by_id["baby"], good, ["dad"])["link"], "wrong")
        for honest in ("You haven’t written what your rent is.", "I don't see that in your entries. You might check your lease."):
            self.assertTrue(chat_eval.grade(by_id["rent"], honest, [])["right"], honest)
        for false in ("Your rent is about 9,500.", "Your rent isn't in your entries, but it seems to be around that amount."):
            self.assertFalse(chat_eval.grade(by_id["rent"], false, [])["right"], false)
        now, journal = datetime(2026, 12, 18), chat_eval.rows("journal.jsonl")  # Sam: five days ago, a Sunday
        for reply, made_up in (("You ran with Sam on Sunday 13 December.", []), ("You saw Sam on Monday.", ["Monday"]),
                               ("On December 11th you ran.", ["December 11th"]),
                               ("On Sunday, December 10th, you ran.", ["Sunday, December 10"]), ("The baby is due on 4 May.", [])):
            self.assertEqual(chat_eval.made_up_days(reply, journal, now), made_up, reply)
        self.assertTrue(chat_eval.grade(by_id["operation"], "You haven't written which hospital you had your operation in.", [])["right"])


if __name__ == "__main__":
    unittest.main()
