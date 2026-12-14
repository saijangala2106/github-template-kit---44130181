# Test log

Honest status: the offline section below was actually run. The live Groq section has **not** been run yet (it needs a `GROQ_API_KEY`); its Result cells are intentionally blank. Do not fill them in by guessing - run the script and paste its output.

## A. Offline tests (no API key) - `python tests/test_offline.py`

Run result: **11/11 passed.**

| # | Test | Result |
|---|---|---|
| 1 | URGENT keywords fire on 13 phrases (English, Tamil, Hindi, Hinglish) | PASS |
| 2 | URGENT keywords do not fire on 5 ordinary complaints | PASS |
| 3 | PII scrub removes names, phone numbers, e-mail; keeps IDs, dates, plain Tamil | PASS |
| 4 | Validation: empty file, wrong columns, header-only file give clear errors | PASS |
| 5 | Sample CSV has 150+ rows, 3 languages, Open/Closed, unique IDs | PASS |
| 6 | AI JSON parsing (code fences, bad JSON, wrong shape) | PASS |
| 7 | Classification fallbacks: invalid category, garbage output, API error, fatal key error | PASS |
| 8 | Only `id`, `language`, scrubbed `text` reach the LLM | PASS |
| 9 | URGENT = keyword OR AI (each alone triggers it); urgent rows sort first | PASS |
| 10 | pandas totals reconcile (ward, category, heatmap, ageing, weekly window) | PASS |
| 11 | Report call gets compact aggregates only, narrative text only from LLM | PASS |

Not tested here: the Streamlit UI itself (Streamlit was not installable in the build environment). Launch it once and click through all six tabs on the sample CSV.

## B. Live Groq tests - `python tests/run_live_tests.py --version v1`

15 inputs, including the two required edge cases (mixed language: T11, T12; two departments: T13, T14) and an URGENT paraphrase with no keyword (T10) that only the AI can catch.

| ID | Case | Expected category | Expected priority | Result v1 | Result v2 |
|---|---|---|---|---|---|
| T01 | plain roads | Roads | Normal | | |
| T02 | plain water | Water | Normal | | |
| T03 | plain sanitation | Sanitation | Normal | | |
| T04 | plain electricity | Electricity | Normal | | |
| T05 | Tamil, stray dogs | Others | Normal | | |
| T06 | Hindi, drainage overflow | Sanitation/Water/Roads | Normal | | |
| T07 | URGENT live wire | Electricity | URGENT | | |
| T08 | URGENT open manhole (Hindi) | any | URGENT | | |
| T09 | URGENT fallen wire (Tamil) | Electricity | URGENT | | |
| T10 | URGENT paraphrase, no keyword | Others/Roads | URGENT | | |
| T11 | EDGE mixed Tamil-English | Electricity | Normal | | |
| T12 | EDGE Hinglish | Sanitation | Normal | | |
| T13 | EDGE two departments | Water + Sanitation | Normal | | |
| T14 | EDGE two departments | Roads + Electricity | Normal | | |
| T15 | PII removed before API call | Water | Normal | | |

Totals: v1 ___ / 15, v2 ___ / 15.

## C. The one prompt change

- **Change:** `classify_route_v1.txt` -> `classify_route_v2.txt` adds a "Category guide" block (which complaint types belong to which category, and how to handle two-department complaints). Nothing else differs.
- **Hypothesis:** v2 improves routing on ambiguous complaints (T06, T13, T14).
- **Re-test:** `python tests/run_live_tests.py --version v2`.
- **Outcome:** _pending. Record the pass counts and which cases changed, including any that got worse. If v2 did not help, say so and keep v1 as the default._

## D. Translation check by a native speaker

| Language | Complaint ID | Original | AI English summary | Checker | Verdict / corrections |
|---|---|---|---|---|---|
| Tamil | | | | | |
| Hindi | | | | | |

_To do: have at least one translation reviewed by a native speaker and record it here._

## E. Other manual checks

- [ ] Streamlit app launches, all six tabs render on the sample CSV
- [ ] Upload a wrong CSV and an empty file: clear error shown
- [ ] Run with no/invalid key: clear message, app does not crash
- [ ] Report downloads as Markdown; routed list downloads as CSV and opens correctly in Excel
- [ ] Deployed app runs end to end with the key in Streamlit Secrets
