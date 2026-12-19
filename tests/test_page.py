"""The page's own script: words typed while an entry is saving, one copy per
save, and help lines that come only from innerbloom_core/safety.py.

Runs the real saveEntry() from assets/app.js in Node.js, with the rest of the
page faked; skipped where Node.js isn't installed.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / "assets" / "app.js").read_text(encoding="utf-8")

PAGE = """
const els = {}; const $ = id => els[id] ||= {value: "", innerHTML: "", disabled: false, textContent: ""};
const entryText = $("entry-text"), entryTitle = $("entry-title");
const toasts = [], sent = [], store = {};
const toast = m => toasts.push(m);
const localStorage = {setItem: (k, v) => store[k] = v, removeItem: k => delete store[k]};
const document = {dispatchEvent() {}}; class Event {}
const ANNIV_CACHE_KEY = "a";
let crisisShown = false, listening = false, recognition = null, finish, fail;
const api = (path, o) => { sent.push(JSON.parse(o.body)); return new Promise((ok, no) => { finish = ok; fail = no; }); };
const showSavedSafety = () => {}, followSafetyCheck = () => {}, updateWordCount = () => {}, updateStreak = () => {};
const loadPrompt = () => {}, loadAnniversary = () => {};
const clearSavedDraft = () => { delete store.draft; $("entry-intensity").value = ""; };
const persistDraft = () => { store.draft = entryText.value; };
"""


def function(name: str) -> str:
    """The source of one top-level function in app.js."""
    start = re.search(rf"^(?:async )?function {name}\(", APP_JS, re.M).start()
    return APP_JS[start:APP_JS.index("\n}\n", start) + 3]


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class Saving(unittest.TestCase):
    def run_page(self, steps: str) -> dict:
        script = (PAGE + function("leftAfterSave") + "let saving = false;\n" + function("saveEntry")
                  + "(async () => {" + steps
                  + "\nconsole.log(JSON.stringify({box: entryText.value, title: entryTitle.value, "
                    "rating: $('entry-intensity').value, draft: store.draft ?? null, sent, toasts}));})();")
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_words_typed_meanwhile_stay(self):
        r = self.run_page("""
            entryText.value = "First thought. "; entryTitle.value = "Morning"; $("entry-intensity").value = "4";
            const done = saveEntry(); entryText.value += "A second one."; finish({entry: {emotion: "calm"}}); await done;""")
        self.assertEqual(r["sent"], [{"text": "First thought.", "title": "Morning", "mood": 4}])
        self.assertEqual((r["box"], r["draft"]), ("A second one.", "A second one."))
        self.assertEqual((r["title"], r["rating"]), ("", ""))

    def test_the_box_is_cleared_when_nothing_was_added(self):
        r = self.run_page("""entryText.value = "Done."; const done = saveEntry(); finish({entry: {}}); await done;""")
        self.assertEqual((r["box"], r["draft"]), ("", None))

    def test_a_changed_beginning_is_never_thrown_away(self):
        r = self.run_page("""
            entryText.value = "Frist thought."; const done = saveEntry();
            entryText.value = "First thought, and more."; finish({entry: {}}); await done;""")
        self.assertEqual(r["box"], "First thought, and more.")

    def test_pressing_save_again_makes_no_second_copy(self):
        r = self.run_page("""
            entryText.value = "Once."; const done = saveEntry(); await saveEntry(); await saveEntry();
            finish({entry: {}}); await done;""")
        self.assertEqual(len(r["sent"]), 1)
        self.assertTrue(any("Still saving" in t for t in r["toasts"]))

    def test_a_failed_save_keeps_the_text_and_can_be_tried_again(self):
        r = self.run_page("""
            entryText.value = "Keep me."; let done = saveEntry(); fail(new Error("500")); await done;
            done = saveEntry(); finish({entry: {}}); await done;""")
        self.assertEqual((len(r["sent"]), r["box"]), (2, ""))


class HelpLinesOnThePage(unittest.TestCase):
    def test_the_page_has_no_numbers_of_its_own(self):
        """Two lists drifted apart once, and the pop-up showed old numbers."""
        page = (ROOT / "index.html").read_text(encoding="utf-8") + APP_JS
        self.assertNotRegex(page, r"tel:\+?\d")
        self.assertIn('id="crisis-lines"', page)


if __name__ == "__main__":
    unittest.main()
