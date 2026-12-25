"""The page's own script: words typed while an entry is saving, one copy per
save, and help lines that come only from innerbloom_core/safety.py.

Runs the real saveEntry() from assets/app.js in Node.js, with the rest of the
page faked; skipped where Node.js isn't installed.
"""
import json
import os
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


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class Charts(unittest.TestCase):
    """The Insights charts: the 7-day line, the small stat pictures and the feelings ring."""

    def run_js(self, names, body: str, zone: str = ""):
        fakes = ("const els = {}; const $ = id => els[id] ||= {innerHTML: ''};"
                 "const emotionColor = e => '#' + e.length + '00';"
                 "const escapeHtml = s => (s || '').replace(/[&<>\"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','\"':'&quot;',\"'\":'&#39;'}[c]));\n")
        script = fakes + "".join(function(n) for n in names) + f"console.log(JSON.stringify((() => {{{body}}})()));"
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60,
                             env={**os.environ, **({"TZ": zone} if zone else {})})
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_a_day_is_the_same_day_everywhere(self):
        """"2026-12-01" used to show as Nov 30 in America, in Insights, People and the Memory map."""
        names = ["localDay", "fmtDateShort", "fmtMonthYear", "fmtNoteDate"]
        js = """const days = f => ["2026-12-01", "2026-12-01T00:30:00", "2026-12-01T23:30:00"].map(f);
                return [...days(fmtDateShort), ...days(fmtMonthYear), ...days(fmtNoteDate), fmtNoteDate("")];"""
        for zone in ("America/Los_Angeles", "America/New_York", "Europe/London", "Asia/Kolkata", "Pacific/Auckland"):
            with self.subTest(zone=zone):
                shown = self.run_js(names, js, zone)
                self.assertEqual(shown[:3], [shown[1]] * 3)          # the date alone, and the same day with a time
                self.assertRegex(shown[0], r"\b1\b")
                self.assertEqual(shown[3:6], [shown[4]] * 3)
                self.assertRegex(shown[3], "Dec")
                self.assertEqual(shown[6:9], [shown[7]] * 3)
                self.assertEqual(shown[9], "")

    def test_the_line_starts_when_there_are_seven_days_to_average(self):
        days = [4, None, 6, None, None, None, None, None, 8, None]
        r = self.run_js(["rhythmAverage"], f"return rhythmAverage({json.dumps([{'avg_intensity': d} for d in days])});")
        self.assertEqual(r[:6], [None] * 6)          # six days or fewer are not a 7-day average
        self.assertEqual(r[6:], [5, 6, 7, 8])        # days without writing are left out, and old days leave the window
        r = self.run_js(["rhythmAverage"], "return rhythmAverage(Array.from({length: 9}, () => ({avg_intensity: null})));")
        self.assertEqual(r, [None] * 9)              # no line where nothing was written

    def test_stat_pictures(self):
        r = self.run_js(["statSpark", "streakDots"], """
            const daily = Array.from({length: 40}, (_, i) => ({count: i % 3 === 0 ? 0 : i % 5, words: i === 39 ? 200 : i === 38 ? 100 : 0}));
            return {spark: statSpark(daily), words: statSpark(daily, "words"), dots: streakDots(daily), none: statSpark([]) + streakDots([])};""")
        self.assertEqual(r["spark"].count("<rect"), 30)             # the last 30 days
        self.assertNotIn("NaN", r["spark"] + r["words"])
        self.assertEqual(r["spark"].count('class="empty"'), 14)     # days with nothing written look empty
        heights = [float(h) for h in re.findall(r' height="([\d.]+)"', r["words"])]
        self.assertEqual(heights[-2:], [12, 24])                    # twice the words, twice the height
        self.assertEqual(r["dots"].count("<i "), 14)
        self.assertEqual(r["none"], "")

    def test_a_tie_has_no_winner(self):
        """"Top emotion: anxious" is wrong when proud and grateful are just as common."""
        names = ["topFeelings", "topFeelingCard"]
        for emotions, card in {
            (("calm", 10), ("happy", 5), ("sad", 5)): ["calm", "10 entries · 50% of your feelings"],
            (("calm", 10), ("reflective", 10), ("sad", 5)): ["A mix", "calm and reflective, 10 entries each"],
            (("anxious", 4), ("proud", 4), ("grateful", 4), ("sad", 1)): ["A mix", "3 feelings tie at 4 entries each"],
            (("calm", 1),): ["calm", "1 entry · 100% of your feelings"],
            (): ["—", "0 entries"],
        }.items():
            with self.subTest(emotions=emotions):
                self.assertEqual(self.run_js(names, f"return topFeelingCard({json.dumps(emotions)});"), card)
        ring = 'renderEmotionBars([["anxious", 4], ["proud", 4], ["sad", 1]]); return $("emotion-bars").innerHTML;'
        r = self.run_js(["topFeelings", "renderEmotionBars"], ring)
        self.assertIn("<strong>3</strong><span>feelings</span>", r)
        self.assertNotIn("anxious is the most common", r)

    def test_the_feelings_ring_adds_up_and_escapes_names(self):
        r = self.run_js(["topFeelings", "renderEmotionBars"], """
            renderEmotionBars([["<b>calm</b>", 10], ["<b>odd</b>", 6], ["hopeful", 4]]); return $("emotion-bars").innerHTML;""")
        arcs = [float(a) + float(b) for a, b in re.findall(r'stroke-dasharray="([\d.]+) ([\d.]+)"', r)]
        self.assertEqual(len(arcs), 3)
        for total in arcs:
            self.assertAlmostEqual(total, 100, places=1)              # each arc and its gap make one full turn
        self.assertIn("&lt;b&gt;odd&lt;/b&gt;", r)
        self.assertNotRegex(r, "<b>(?:odd|calm)")
        self.assertIn("50<small>%</small>", r)                       # calm: 10 of 20

    def test_no_month_goes_missing_from_the_year(self):
        """Whatever day it is: every month named once, in order, inside the chart."""
        r = self.run_js(["yearMonths"], """
            const bad = [], iso = d => d.toISOString().slice(0, 10);
            for (let t = Date.UTC(2026, 0, 1); t < Date.UTC(2029, 0, 1); t += 864e5) {
                const days = Array.from({length: 366}, (_, i) => ({date: iso(new Date(t - (365 - i) * 864e5))}));
                const lead = (new Date(days[0].date + "T12:00:00Z").getUTCDay() + 6) % 7, weeks = Math.ceil((366 + lead) / 7);
                const all = [...new Set(days.map(d => d.date.slice(0, 7)))], got = yearMonths(days, lead);
                const skipped = all.filter(m => !got.some(g => g.month === m));
                const fits = got.every((g, i) => g.span >= 1 && g.start >= 0 && g.start + g.span <= weeks && (!i || g.start >= got[i - 1].start + got[i - 1].span));
                if (!fits || got.length < 12 || skipped.some(m => m !== all[0])) bad.push([days.at(-1).date, skipped, got]);
            }
            return bad.slice(0, 3);""")
        self.assertEqual(r, [])


@unittest.skipUnless(shutil.which("node"), "needs Node.js")
class Motion(unittest.TestCase):
    """assets/motion.js, run whole with one number on a faked page."""

    def count(self, written: str, frames: str, reduce: bool = False) -> dict:
        script = """
            const node = {data: WRITTEN, isConnected: true}, seen = [], frames = [], timers = []; let clock = 0;
            const host = {id: "stat-grid", nodeType: 1, get textContent() { return node.data; }, style: {setProperty() {}, removeProperty() {}},
                          classList: {add() {}, remove() {}}, matches: () => true, querySelectorAll: () => []};
            const document = {body: {}, addEventListener() {}, querySelectorAll: () => [host],
                              createTreeWalker: () => ({n: 0, nextNode() { return this.n++ ? null : node; }})};
            const NodeFilter = {SHOW_TEXT: 4}, matchMedia = () => ({matches: REDUCE}), performance = {now: () => clock};
            const requestAnimationFrame = f => frames.push(f), setTimeout = (f, ms) => timers.push([ms, f]);
            class MutationObserver { observe() {} }
            MOTION
            seen.push(node.data);
            FRAMES
            timers.forEach(([, f]) => f());
            console.log(JSON.stringify({first: seen[0], seen, last: node.data}));"""
        script = (script.replace("WRITTEN", json.dumps(written)).replace("REDUCE", json.dumps(reduce))
                  .replace("FRAMES", frames).replace("MOTION", (ROOT / "assets" / "motion.js").read_text(encoding="utf-8")))
        out = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_a_number_is_never_left_half_counted(self):
        """A window that isn't on screen gets no animation frames: the numbers stayed at 0."""
        for written in ("2,352", "40", "6.0 ", "03", "2.352", "12 days"):
            with self.subTest(written=written):
                self.assertEqual(self.count(written, "")["last"], written)      # no frame ever came
        run = "while (frames.length && seen.length < 200) { clock += 100; frames.shift()(clock); seen.push(node.data); }"
        r = self.count("2,352", run)
        self.assertEqual((r["first"], r["seen"][-1], r["last"]), ("0", "2,352", "2,352"))
        self.assertGreater(len(set(r["seen"])), 5)                              # it does count
        self.assertEqual(self.count("2,352", "", reduce=True)["first"], "2,352")  # and with reduced motion it doesn't
