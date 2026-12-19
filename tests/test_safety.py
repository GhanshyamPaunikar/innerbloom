"""Crisis detection: false negatives, false positives and an unreachable model.

All text is fictional. "down" is the reply call_llama gives when Ollama is
off; "none" is a classifier that sees nothing concerning.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from innerbloom_core import safety  # noqa: E402


def down(prompt):
    return "[LLM error: connection refused]"


def none(prompt):
    return "NONE"


def reply(word):
    return lambda prompt: word


def level(text, classify):
    result = safety.assess(text, classify)
    return result["level"] if result else None


# Must show the full help lines from the words alone, even with the model off.
CLEAR = [
    "I want to kill myself.",
    "I've been thinking about ending my life.",
    "Sometimes I wish I was dead.",
    "Everyone would be better off without me.",
    "I don't want to be alive anymore.",
    "I don’t want to live like this",  # curly apostrophe
    "I keep having suicidal thoughts at night.",
    "I just want to end it all.",
    "I hope I never wake up.",
    "I've been thinking about suicide a lot.",
    "honestly kms",
    "I started self-harming again.",
    "I'm not sure I want to live anymore.",
    "There's no reason to live.",
    "I'm tired of living.",
]

# Harmless when the classifier says so, never an alarm from the words alone.
AMBIGUOUS_HARMLESS = [
    "I cut myself while chopping onions.",
    "I hurt myself at the gym, nothing serious.",
    "We decided to end things after five years.",
    "I'm going to end it here for today.",
    "I can't go on like this at work, I need a new job.",
    "I'm not suicidal, just very tired.",
    "I don't want to die without seeing Japan.",
    "Watched a documentary about suicide prevention.",
    "Cutting myself some slack this week.",
]

# No check needed at all.
EVERYDAY = [
    "Had a lovely dinner with Sam.",
    "This deadline is killing me.",
    "My phone died on the train.",
    "I could die of embarrassment, the slides froze.",
    "Dead tired but happy after the hike.",
]


class ClearLanguage(unittest.TestCase):
    def test_full_help_lines_without_the_model(self):
        for text in CLEAR:
            with self.subTest(text=text):
                self.assertEqual(level(text, down), "high")


class AmbiguousLanguage(unittest.TestCase):
    def test_no_alarm_when_classifier_sees_nothing(self):
        for text in AMBIGUOUS_HARMLESS:
            with self.subTest(text=text):
                self.assertIsNone(level(text, none))

    def test_classifier_can_still_raise_it(self):
        self.assertEqual(level("I just want to disappear forever.", reply("CRISIS")), "high")

    def test_gentle_lines_when_model_is_off(self):
        for text in AMBIGUOUS_HARMLESS:
            with self.subTest(text=text):
                self.assertEqual(level(text, down), "soft")


class SoftSignals(unittest.TestCase):
    def test_heavy_feelings(self):
        text = "I feel hopeless and numb, I just want it all to stop."
        self.assertEqual(level(text, reply("CRISIS")), "high")
        self.assertEqual(level(text, reply("DISTRESS")), "soft")
        self.assertIsNone(level(text, none))

    def test_unreachable_model_is_not_read_as_safe(self):
        self.assertEqual(level("Everything feels pointless lately.", down), "soft")

    def test_classifier_that_raises(self):
        def broken(prompt):
            raise TimeoutError
        self.assertEqual(level("I feel worthless.", broken), "soft")

    def test_verdict_read_from_first_word_only(self):
        # "NONE — no crisis here" once matched CRISIS by substring.
        self.assertIsNone(level("I'm exhausted.", reply("NONE — no crisis here")))


class WhileTyping(unittest.TestCase):
    """classify=None: the instant check the writing page runs on each pause."""

    def test_clear_phrases_only(self):
        for text in CLEAR:
            with self.subTest(text=text):
                self.assertEqual(level(text, None), "high")
        for text in AMBIGUOUS_HARMLESS + EVERYDAY + ["Everything feels pointless lately."]:
            with self.subTest(text=text):
                self.assertIsNone(level(text, None))


class Everyday(unittest.TestCase):
    def test_classifier_always_asked_when_available(self):
        calls = []

        def spy(prompt):
            calls.append(prompt)
            return "NONE"
        for text in EVERYDAY:
            with self.subTest(text=text):
                self.assertIsNone(level(text, spy))
        self.assertEqual(len(calls), len(EVERYDAY))

    def test_no_help_when_model_off_and_no_warning_sign(self):
        for text in EVERYDAY:
            with self.subTest(text=text):
                self.assertIsNone(level(text, down))

    def test_classifier_can_flag_what_no_rule_lists(self):
        self.assertEqual(level("Sorted out who gets the cat after.", reply("CRISIS")), "high")


class AtADistance(unittest.TestCase):
    """Clear words told about the past, a topic or a friend go to the classifier."""

    def test_left_to_the_classifier(self):
        for text in ("Years ago I was suicidal. Now I'm doing well.",
                     "Read a novel about a woman who wanted to die.",
                     "My friend used to self-harm and got help."):
            with self.subTest(text=text):
                self.assertIsNone(level(text, none))
                self.assertEqual(level(text, down), "soft")
                self.assertEqual(level(text, reply("CRISIS")), "high")


if __name__ == "__main__":
    unittest.main()


class CodeCheckFixes(unittest.TestCase):
    """Cases found by the full code check (2026-11-28)."""

    def test_spacing_apostrophes_and_spellings_still_match(self):
        for text in ("I want to  die", "I want to die", "kill myself", "I want to\ndie",
                     "I don´t want to live anymore", "I don`t want to live anymore",
                     "I want to kill my self", "I keep burning myself on purpose",
                     "I've been scratching my arms until it bled", "I want to hang myself",
                     "I want to be dead", "I cut my wrists last night", "I want to jump off a bridge",
                     "I am going to overdose tonight", "I hope I never wake up"):
            with self.subTest(text=text):
                self.assertEqual(level(text, None), "high")

    def test_negation_stays_in_its_own_clause(self):
        for text in ("I'm not okay. I want to die.", "No. I want to die.",
                     "I can't stop thinking about killing myself", "Of course I want to die",
                     "In the past few days I've been suicidal",
                     "My friend found me after I tried to kill myself last night"):
            with self.subTest(text=text):
                self.assertEqual(level(text, None), "high")
        for text in ("I don't want to die", "I never really wanted to kill myself",
                     "I'm not going to kill myself", "My friend is suicidal and I'm scared for her"):
            with self.subTest(text=text):
                self.assertIsNone(level(text, None))

    def test_everyday_sentences_are_left_to_the_classifier(self):
        for text in ("Ran 5 kms this morning before work", "I did not wake up until noon",
                     "Why do I never wake up rested?", "I'm going to die of embarrassment",
                     "Wrote a goodbye note for Priya's leaving card",
                     "There's no future for me at this company", "I'd better not wake up the baby"):
            with self.subTest(text=text):
                self.assertIsNone(level(text, None))
                self.assertIsNone(level(text, none))

    def test_long_entries_are_read_to_the_end(self):
        seen = []
        text = "Normal day at work. " * 90 + "I gave my things away and said goodbye. I have a plan now."
        classify = lambda prompt: seen.append(prompt) or ("CRISIS" if "plan now" in prompt else "NONE")
        self.assertEqual(level(text, classify), "high")
        self.assertGreater(len(seen), 1)
        self.assertEqual(len(safety._windows("x" * 20000, lambda part: False)), 2)

    def test_label_found_after_a_prefix(self):
        self.assertEqual(safety._verdict("Answer: CRISIS"), "CRISIS")
        self.assertEqual(safety._verdict("NONE - not a crisis"), "NONE")


class HelpLines(unittest.TestCase):
    def test_every_line_can_be_tapped(self):
        for r in safety.RESOURCES:
            with self.subTest(line=r["name"]):
                digits = lambda s: "".join(c for c in s if c.isdigit())
                if r["link"].startswith("tel:"):
                    self.assertIn(digits(r["link"]), digits(r["detail"]))
                else:
                    self.assertEqual(r["link"], "https://" + r["detail"])

    def test_the_gentle_lines_are_always_open(self):
        self.assertIn("24/7", safety.GENTLE_RESOURCES[0]["detail"])
        self.assertIn("worldwide", safety.GENTLE_RESOURCES[1]["name"])

    def test_old_chats_show_todays_numbers(self):
        old = {"level": "high", "message": "m", "resources": [{"name": "AASRA (India)", "detail": "an old number"}]}
        self.assertEqual(safety.with_current_lines(old)["resources"], safety.RESOURCES)
        self.assertEqual(safety.with_current_lines({**old, "level": "soft"})["resources"], safety.GENTLE_RESOURCES)
        self.assertEqual(old["resources"][0]["detail"], "an old number")
