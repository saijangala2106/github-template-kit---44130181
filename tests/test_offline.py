"""Offline tests: no API key, no network. Run with:  python tests/test_offline.py  (or pytest)."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import categorizer as gc  # noqa: E402


def sample() -> pd.DataFrame:
    res = gc.validate_dataframe(pd.read_csv(gc.SAMPLE_CSV, encoding="utf-8-sig"))
    assert res.error is None, res.error
    return res.df


# ---------------- URGENT keyword check
URGENT_POSITIVE = [
    ("en live wire", "A live wire is hanging low near the bus stop."),
    ("en open manhole", "Open manhole without cover on the school road."),
    ("en manhole cover missing", "The manhole cover is missing near the market."),
    ("en electric shock", "My child got an electric shock from the street pole."),
    ("en sparking", "The transformer is sparking and smoking."),
    ("en about to fall", "The old wall is about to fall on the footpath."),
    ("ta fallen wire", "தெருவில் மின்கம்பி அறுந்து தரையில் விழுந்து கிடக்கிறது."),
    ("ta manhole", "பள்ளி அருகே மேன்ஹோல் மூடி திறந்த நிலையில் உள்ளது."),
    ("ta danger to life", "இந்த இடத்தில் உயிருக்கு ஆபத்து உள்ளது."),
    ("hi manhole", "सड़क के बीच में मैनहोल का ढक्कन खुला है।"),
    ("hi current", "बिजली के खंभे में करंट आ रहा है।"),
    ("hi exposed wires", "गली में खुले तार लटक रहे हैं।"),
    ("hinglish spark", "Transformer ke paas spark aur dhuan nikal raha hai."),
]
URGENT_NEGATIVE = [
    ("en garbage", "Garbage has not been collected for three days."),
    ("en street lights", "Street lights are not working in our street."),
    ("en pothole", "There is a large pothole near the bus stop."),
    ("ta garbage", "கடந்த மூன்று நாட்களாக குப்பைகள் அகற்றப்படவில்லை."),
    ("hi water", "सार्वजनिक नल से लगातार पानी रिस रहा है।"),
]


def test_keyword_urgent_positive():
    for name, text in URGENT_POSITIVE:
        assert gc.keyword_urgent(text), f"should be URGENT: {name}"


def test_keyword_urgent_negative():
    for name, text in URGENT_NEGATIVE:
        assert not gc.keyword_urgent(text), f"should NOT be URGENT: {name}"


# ---------------- privacy
def test_scrub_pii():
    s = gc.scrub_pii("My name is Rajesh Kumar, please call 98765 43210. The tap is leaking.")
    assert "Rajesh" not in s and "98765" not in s and "tap is leaking" in s
    s = gc.scrub_pii("Mr. Anand here (90000 00001). Garbage not collected.")
    assert "Anand" not in s and "90000" not in s
    s = gc.scrub_pii("Mail me at a.b@example.com or +91 9876543210")
    assert "example.com" not in s and "9876543210" not in s
    s = gc.scrub_pii("மேன்ஹோல் மூடி திறந்த நிலையில் உள்ளது")
    assert s == "மேன்ஹோல் மூடி திறந்த நிலையில் உள்ளது"  # no false positives on plain Tamil
    s = gc.scrub_pii("Complaint ID GRV0123 dated 2026-12-12 in ward 14")
    assert "GRV0123" in s and "2026-12-12" in s  # IDs and dates survive


# ---------------- validation
def test_validation_errors():
    assert gc.validate_dataframe(pd.DataFrame()).error  # empty file
    assert "missing" in gc.validate_dataframe(pd.DataFrame({"a": [1]})).error.lower()
    header_only = pd.DataFrame(columns=gc.REQUIRED_COLUMNS)
    assert "no data rows" in gc.validate_dataframe(header_only).error
    bom = pd.read_csv(gc.SAMPLE_CSV, encoding="utf-8")  # BOM-less read still validates
    assert gc.validate_dataframe(bom).error is None


def test_sample_csv_meets_brief():
    df = sample()
    assert len(df) >= 150
    assert set(df["language"]) == {"English", "Tamil", "Hindi"}
    assert set(df["status"]) == {"Open", "Closed"}
    assert df["grievance_id"].is_unique


# ---------------- AI output parsing / classification with a fake LLM
def fake_llm_factory(mode: str):
    def call(messages, json_mode=True):
        payload = json.loads(messages[-1]["content"])
        if mode == "api_error":
            raise gc.LLMError("rate limited")
        if mode == "fatal":
            raise gc.LLMError("bad key", fatal=True)
        if mode == "garbage":
            return "not json at all"
        results = []
        for p in payload:
            results.append(
                {
                    "id": p["id"],
                    "category": "Roads" if mode == "ok" else "Space Travel",
                    "secondary_category": "Electricity",
                    "urgent": p["id"].endswith("1"),
                    "english_summary": "summary",
                }
            )
        return "```json\n" + json.dumps({"results": results}) + "\n```"

    return call


def test_parse_ai_json():
    assert gc.parse_ai_json('{"results": [{"id": "a"}]}') == [{"id": "a"}]
    assert gc.parse_ai_json('```json\n[{"id": "a"}]\n```') == [{"id": "a"}]
    for bad in ["nope", '{"x": 1}', "42"]:
        try:
            gc.parse_ai_json(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {bad!r}")


def test_classify_rows_happy_and_failure_paths():
    df = sample().head(30)
    ok = gc.classify_rows(df, fake_llm_factory("ok"), "v1", batch_size=10)
    assert (ok["ai_status"] == "ok").all() and (ok["category"] == "Roads").all()
    assert (ok["secondary_category"] == "Electricity").all()

    invalid_cat = gc.classify_rows(df, fake_llm_factory("bad_category"), "v1", batch_size=10)
    assert invalid_cat["ai_status"].str.startswith("invalid_output").all()
    assert (invalid_cat["category"] == "Others").all()

    garbage = gc.classify_rows(df, fake_llm_factory("garbage"), "v1", batch_size=10)
    assert garbage["ai_status"].str.startswith("invalid_output").all()

    err = gc.classify_rows(df, fake_llm_factory("api_error"), "v1", batch_size=10)
    assert err["ai_status"].str.startswith("api_error").all()

    fatal = gc.classify_rows(df, fake_llm_factory("fatal"), "v1", batch_size=10)
    assert fatal["ai_status"].str.contains("bad key").all()


def test_only_scrubbed_minimal_fields_are_sent():
    sent = []

    def spy(messages, json_mode=True):
        sent.append(messages[-1]["content"])
        return json.dumps({"results": []})

    df = sample()
    df = df[df["grievance_id"].isin(["GRV0149", "GRV0150"])]
    gc.classify_rows(df, spy, "v1", batch_size=10)
    payload = " ".join(sent)
    assert "98765" not in payload and "Rajesh" not in payload and "Anand" not in payload
    items = json.loads(sent[0])
    assert set(items[0]) == {"id", "language", "text"}  # no ward, date, status


def test_urgent_is_keyword_OR_ai():
    df = sample()
    df = df[df["grievance_id"].isin(["GRV0121", "GRV0129", "GRV0146"])].reset_index(drop=True)
    ai = pd.DataFrame(
        {
            "category": ["Electricity", "Electricity", "Roads"],
            "secondary_category": [None, None, "Electricity"],
            "ai_urgent": [False, False, True],  # AI misses the live wire; AI flags the pothole
            "english_summary": ["x", "y", "z"],
            "ai_status": "ok",
        }
    )
    routed = gc.build_routed(df, ai).set_index("grievance_id")
    assert routed.loc["GRV0121", "priority"] == "URGENT"  # keyword only
    assert routed.loc["GRV0121", "urgent_source"] == "keyword"
    assert routed.loc["GRV0146", "priority"] == "URGENT"  # AI only
    assert routed.loc["GRV0146", "urgent_source"] == "AI"
    assert routed.loc["GRV0129", "priority"] == "Normal"
    assert routed.loc["GRV0121", "department"] == gc.DEPARTMENTS["Electricity"]
    assert routed.loc["GRV0146", "also_notify"] == gc.DEPARTMENTS["Electricity"]
    first = gc.build_routed(df, ai).iloc[0]
    assert first["priority"] == "URGENT"  # urgent rows sort first


# ---------------- pandas analytics
def test_pandas_numbers_add_up():
    df = sample()
    ai = gc.classify_rows(df, fake_llm_factory("ok"), "v1", batch_size=20)
    routed = gc.build_routed(df, ai)
    assert gc.complaints_per_ward(routed)["complaints"].sum() == len(df)
    assert gc.ward_category_matrix(routed).to_numpy().sum() == len(df)
    assert gc.complaints_per_category(routed)["complaints"].sum() == len(df)

    as_of = date(2026, 12, 14)
    t = gc.ageing_table(routed, as_of)
    n_open = int((df["status"] == "Open").sum())
    assert int(t["open_total"].sum()) == n_open
    assert int(t[gc.AGEING_BUCKETS].to_numpy().sum()) == n_open

    facts = gc.hotspot_facts(routed, gc.default_week_end(routed), as_of)
    this_w, _, _, _ = gc.week_window(routed, gc.default_week_end(routed))
    assert facts["complaints_this_week"] == len(this_w)
    assert sum(facts["by_category_this_week"].values()) == len(this_w)
    assert "Key figures" in gc.facts_markdown(facts)


def test_report_uses_llm_for_narrative_only():
    df = sample()
    ai = gc.classify_rows(df, fake_llm_factory("ok"), "v1", batch_size=20)
    routed = gc.build_routed(df, ai)
    facts = gc.hotspot_facts(routed, gc.default_week_end(routed), date(2026, 12, 14))
    seen = {}

    def llm(messages, json_mode=True):
        seen["payload"] = messages[-1]["content"]
        seen["json_mode"] = json_mode
        return "## Summary\nok"

    assert gc.generate_report(llm, facts).startswith("## Summary")
    assert seen["json_mode"] is False
    assert len(seen["payload"]) < 6000  # compact aggregates, never the whole CSV


def run_all():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if run_all() else 0)
