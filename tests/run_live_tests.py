"""Live test runner: sends the test inputs through the REAL pipeline (scrub -> Groq -> keyword OR AI urgency)
and writes a pass/fail table you can paste into test-log.md.

    python tests/run_live_tests.py --version v1
    python tests/run_live_tests.py --version v2

Needs GROQ_API_KEY (environment or .env). Translation quality is NOT auto-graded: the English
summaries are printed so a person (ideally a native speaker) can check them.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import categorizer as gc  # noqa: E402

# (id, language, text, expected category (or set of acceptable), expected URGENT, note)
CASES = [
    ("T01", "English", "There is a large pothole near the bus stop.", {"Roads"}, False, "plain roads"),
    ("T02", "English", "Water supply is irregular in our area.", {"Water"}, False, "plain water"),
    ("T03", "English", "Garbage has not been collected for three days.", {"Sanitation"}, False, "plain sanitation"),
    ("T04", "English", "Street lights are not working in our street.", {"Electricity"}, False, "plain electricity"),
    ("T05", "Tamil", "பள்ளி அருகே தெருநாய்களால் சிரமம் ஏற்படுகிறது.", {"Others"}, False, "Tamil, others"),
    ("T06", "Hindi", "नाली का पानी सड़क पर बह रहा है।", {"Sanitation", "Water", "Roads"}, False, "Hindi, drainage (ambiguous by design)"),
    ("T07", "English", "A live wire is hanging low from the pole near the bus stop and sparking in the rain.", {"Electricity"}, True, "URGENT: live wire"),
    ("T08", "Hindi", "सड़क के बीच में मैनहोल का ढक्कन खुला है, कोई भी गिर सकता है।", {"Roads", "Sanitation", "Water", "Others"}, True, "URGENT: open manhole (Hindi)"),
    ("T09", "Tamil", "தெருவில் மின்கம்பி அறுந்து தரையில் விழுந்து கிடக்கிறது, குழந்தைகள் அருகில் விளையாடுகிறார்கள்.", {"Electricity"}, True, "URGENT: fallen wire (Tamil)"),
    ("T10", "English", "The old school compound wall is cracked and leaning over the footpath where children walk; it looks like it could come down any day.", {"Others", "Roads"}, True, "URGENT paraphrase with no keyword match: AI must catch it"),
    ("T11", "Tamil", "Street light எரியவில்லை, night-ல பயமா இருக்கு.", {"Electricity"}, False, "EDGE: mixed Tamil-English"),
    ("T12", "Hindi", "Hamare area mein garbage 4 din se nahi utha, bahut badbu aa rahi hai.", {"Sanitation"}, False, "EDGE: Hinglish"),
    ("T13", "English", "Sewage is mixing with the drinking water supply near the school and the water smells bad.", {"Water", "Sanitation"}, False, "EDGE: two departments (Water + Sanitation)"),
    ("T14", "English", "Big pothole on the road and the street light above it is not working.", {"Roads", "Electricity"}, False, "EDGE: two departments (Roads + Electricity)"),
    ("T15", "English", "My name is Rajesh Kumar, call 98765 43210. The public tap is leaking.", {"Water"}, False, "PII removed before API call"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=gc.PROMPT_VERSIONS)
    ap.add_argument("--model", default=os.getenv("GROQ_MODEL", gc.DEFAULT_MODEL))
    args = ap.parse_args()

    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        print("GROQ_API_KEY is not set (environment or .env). Offline tests: python tests/test_offline.py")
        return 2

    df = pd.DataFrame(
        {
            "grievance_id": [c[0] for c in CASES],
            "ward": 1,
            "submitted_on": pd.Timestamp("2026-12-01"),
            "language": [c[1] for c in CASES],
            "complaint_text": [c[2] for c in CASES],
            "status": "Open",
        }
    )
    try:
        ai = gc.classify_rows(df, gc.make_groq_caller(key, args.model), args.version, batch_size=len(df))
    except gc.LLMError as exc:
        print(f"API error: {exc}")
        return 2
    routed = gc.build_routed(df, ai).set_index("grievance_id")

    rows, passed = [], 0
    for cid, lang, text, exp_cats, exp_urgent, note in CASES:
        r = routed.loc[cid]
        cats = {r["category"]} | ({r["secondary_category"]} if r["secondary_category"] else set())
        # two-department cases pass if BOTH expected departments are covered by primary+secondary
        cat_ok = exp_cats <= cats if note.startswith("EDGE: two") else r["category"] in exp_cats
        urg_ok = (r["priority"] == "URGENT") == exp_urgent
        ok = cat_ok and urg_ok and r["ai_status"] == "ok"
        passed += ok
        rows.append(
            f"| {cid} | {note} | {'/'.join(sorted(exp_cats))} | {'URGENT' if exp_urgent else 'Normal'} | "
            f"{r['category']}{'+' + r['secondary_category'] if r['secondary_category'] else ''} | {r['priority']} "
            f"({r['urgent_source'] or '-'}) | {'PASS' if ok else 'FAIL'} |"
        )
    header = (
        f"### Live run - prompt {args.version}, model `{args.model}`\n\n"
        "| ID | Case | Expected category | Expected priority | Got category | Got priority (source) | Result |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    table = header + "\n".join(rows) + f"\n\n**{passed}/{len(CASES)} passed.**\n"
    summaries = "\n**English summaries (check translations by hand):**\n" + "\n".join(
        f"- {cid} ({lang}): {routed.loc[cid, 'english_summary']}" for cid, lang, *_ in CASES if lang != "English"
    )
    out = table + summaries + "\n"
    print(out)
    Path(__file__).with_name(f"results_{args.version}.md").write_text(out, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
