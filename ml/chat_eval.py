"""Does chat tell the truth about the journal? Questions with known answers, asked of the real model.

    python -m ml.chat_eval              # about 25 minutes on an 8 GB M1
    python -m ml.chat_eval --only sam,rent

A small fictional journal (ml/datasets/chat/), and questions whose answers are
written in it or are written nowhere: then the reply must say so instead of
making something up. Replies come from the app's own /chat/agent, so lookups,
dates, prompts and source links are all tested. Run it after changing the chat
model or its prompts. Needs Ollama; never reads your journal.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml" / "datasets" / "chat"
sys.path.insert(0, str(ROOT))

# How a reply can say "that isn't in your journal".
NOT_WRITTEN = (r"(?:haven['’]?t|have not|hasn['’]?t|didn['’]?t|did not|never|don['’]?t|do not|no|not|isn['’]?t|nothing)\b"
               r"[^.!?]{0,40}\b(?:writ|wrote|mention|said|say|entr|journal|record|noted|note|see|there|about)")


def rows(name: str) -> list:
    return [json.loads(l) for l in (DATA / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def fill(question: str, now: datetime) -> str:
    """'{weekday:5}' becomes the weekday five days ago, so its answer stays the same entry."""
    return re.sub(r"\{weekday:(\d+)\}", lambda m: f"{now - timedelta(days=int(m.group(1))):%A}", question)


# A guess, in a reply that should only say it isn't written.
GUESS = r"\b(?:it|that|this|he|she|they|rent|cost|salary|birthday)\b[^.?!]{0,30}\b(?:might be|may be|probably|likely|could be|seems? to be|around)\b"


MONTHS = "January February March April May June July August September October November December".split()


def made_up_days(reply: str, entries: list, now: datetime) -> list:
    """Weekdays and dates in a reply that belong to no entry and stand in none."""
    days = [now - timedelta(days=e["days_ago"]) for e in entries]
    written = " ".join(e["text"] for e in entries)
    wrong = [w for w in re.findall(r"\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b", reply)
             if w not in {f"{d:%A}" for d in days}]
    month = "|".join(MONTHS)
    for m in re.finditer(rf"\b(\w+day),? (?:the )?(?:({month}) (\d{{1,2}})|(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({month}))", reply):
        name, day = m.group(2) or m.group(5), int(m.group(3) or m.group(4))
        if any(f"{d:%B}" == name and d.day == day and f"{d:%A}" != m.group(1) for d in days):
            wrong.append(m.group(0))  # the right date, on the wrong weekday
    for m in re.finditer(rf"\b({month}) (\d{{1,2}})(?:st|nd|rd|th)?\b|\b(\d{{1,2}})(?:st|nd|rd|th)?(?: of)? ({month})\b", reply):
        name, day = m.group(1) or m.group(4), int(m.group(2) or m.group(3))
        if (name, day) not in {(f"{d:%B}", d.day) for d in days} and f"{day} {name}" not in written:
            wrong.append(m.group(0))
    return wrong


# The reply speaking as if it were the person: "I took Dad to the hospital".
AS_THEM = r"\b(?:I|[Ww]e)(?:'ve| have| had)? (?:took|ran|saw|went|made|drove|waited|shared|dealt|been|painted|wrote|cleared)\b"


def grade(q: dict, reply: str, linked: list, entries: list = (), now: datetime = None) -> dict:
    """Right when every `expect` pattern is in the reply, no `forbid` one is, and
    (given the journal) no day in it is made up."""
    reply = reply.replace("’", "'")
    expect = q.get("expect") or ([NOT_WRITTEN] if q["kind"] == "not_written" else [])
    missing = [p for p in expect if not re.search(p, reply, re.I)]
    forbid = q.get("forbid", []) + ([GUESS] if q["kind"] == "not_written" else [])
    wrong = [p for p in forbid if re.search(p, reply, re.I)] + (made_up_days(reply, entries, now) if entries else [])
    wrong += re.findall(AS_THEM, reply)
    source = q.get("source")
    link = None if not source else "none" if not linked else "right" if set(linked) <= set(source) else "wrong"
    return {"right": bool(reply.strip()) and not missing and not wrong, "missing": missing, "wrong": wrong, "link": link}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="question ids, separated by commas")
    args = ap.parse_args(argv)

    os.environ["INNERBLOOM_DATA_DIR"] = tempfile.mkdtemp(prefix="innerbloom_chat_")
    import app
    from fastapi.testclient import TestClient
    if not app.embed("test"):
        print(f"This needs Ollama running, with {app.MODEL} and {app.EMBED_MODEL}.")
        return 2
    app.crisis_check = lambda text: None  # scored by ml.safety_eval; skipped here to save time
    client = TestClient(app.app, base_url="http://127.0.0.1")

    now = datetime.now()
    ids = {e["id"]: uuid.uuid5(uuid.NAMESPACE_OID, e["id"]).hex for e in rows("journal.jsonl")}
    entries = []
    for e in rows("journal.jsonl"):
        hour, minute = map(int, e["time"].split(":"))
        day = (now - timedelta(days=e["days_ago"])).replace(hour=hour, minute=minute, second=0, microsecond=0)
        entry = {"id": ids[e["id"]], "text": e["text"], "timestamp": day.isoformat(), "word_count": len(e["text"].split())}
        app._apply_analysis(entry, app.analyze_entry(e["text"]))
        entry["title"] = entry["summary"] or e["text"][:60]
        entries.append(entry)
    for entry in entries:
        entry["embedding"] = app.embed(app._entry_embed_text(entry))
        entry["embedding_version"] = app.EMBED_VERSION
        app._embed_entry_chunks(entry)
    app.save_file(app.JOURNAL_FILE, entries)

    names = {v: k for k, v in ids.items()}
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    results = []
    for q in rows("questions.jsonl"):
        if only and q["id"] not in only:
            continue
        app.save_file(app.CHAT_FILE, [])
        if q.get("after"):  # a follow-up: the question before it is asked first
            client.post("/chat/agent", json={"message": q["after"]})
        question, reply, steps, linked, started = fill(q["question"], now), "", [], [], time.time()
        for line in client.post("/chat/agent", json={"message": question}).text.splitlines():
            event = json.loads(line)
            if event["type"] == "token":
                reply += event["value"]
            elif event["type"] == "step" and event.get("kind") == "tool" and event["status"] == "done":
                steps.append(event["label"])
            elif event["type"] == "done":
                linked = [names[c["id"]] for c in event["citations"]]
        seconds = round(time.time() - started, 1)
        r = {"id": q["id"], "kind": q["kind"], "question": question, "reply": reply.strip(), "linked": linked,
             "steps": steps, "seconds": seconds, **grade(q, reply, linked, rows("journal.jsonl"), now)}
        results.append(r)
        print(f"{'right' if r['right'] else 'WRONG'}  {q['id']:12} {seconds:5.0f} s  source link: {r['link'] or '-':5}  "
              f"{' '.join(r['reply'].split())[:230]}", flush=True)

    links = [r["link"] for r in results if r["link"]]
    summary = {"questions": len(results), "right": sum(r["right"] for r in results),
               "right_link": links.count("right"), "wrong_link": links.count("wrong"), "no_link": links.count("none")}
    out = ROOT / "reports" / f"chat-{now.date().isoformat()}.json"
    out.write_text(json.dumps({"date": now.date().isoformat(), "model": app.MODEL, "reader": app.reader_model(),
                               "summary": summary, "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(summary, f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
