"""Core logic for the Public Grievance Categorizer.

This module deliberately does NOT import Streamlit, so everything here can be
unit-tested offline (see tests/test_offline.py).

Division of labour (per the assignment brief):
  * pandas  -> every count, total, average, filter and ageing figure
  * Groq LLM -> category, secondary category, AI urgent flag, English summary,
                and the narrative text of the weekly hotspot report
  * Python  -> keyword URGENT check, PII scrubbing, department routing
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

ROOT = Path(__file__).parent
PROMPT_DIR = ROOT / "prompts"
SAMPLE_CSV = ROOT / "data" / "grievances.csv"

DEFAULT_MODEL = "llama-3.3-70b-versatile"
PROMPT_VERSIONS = ["v1", "v2"]

REQUIRED_COLUMNS = [
    "grievance_id",
    "ward",
    "submitted_on",
    "language",
    "complaint_text",
    "status",
]

CATEGORIES = ["Water", "Roads", "Sanitation", "Electricity", "Others"]

# Routing is done in Python, not by the LLM, so it is deterministic and easy
# to change. Adjust the department names to match your municipality.
DEPARTMENTS = {
    "Water": "Water Supply Department",
    "Roads": "Roads & Highways Department",
    "Sanitation": "Solid Waste & Sanitation Department",
    "Electricity": "Electricity Department",
    "Others": "Ward Office - General Administration",
}

AGEING_BUCKETS = ["0-7 days", "8-30 days", "31-90 days", "90+ days"]


# --------------------------------------------------------------------------
# 1. CSV validation
# --------------------------------------------------------------------------
@dataclass
class ValidationResult:
    df: Optional[pd.DataFrame]
    error: Optional[str]
    warnings: list


def validate_dataframe(raw: Optional[pd.DataFrame]) -> ValidationResult:
    """Validate and normalise an uploaded grievances table.

    Returns a ValidationResult: on failure `error` holds a clear message for
    the UI and `df` is None.
    """
    warnings: list = []
    if raw is None or raw.shape[1] == 0:
        return ValidationResult(None, "The file is empty - no columns were found.", warnings)

    df = raw.copy()
    # Strip BOMs/whitespace and lower-case headers so "﻿grievance_id " still matches.
    df.columns = [str(c).replace("﻿", "").strip().lower() for c in df.columns]

    if len(df) == 0:
        return ValidationResult(
            None, "The file has a header row but no data rows. Please upload a CSV with complaints.", warnings
        )

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return ValidationResult(
            None,
            "Wrong file: missing required column(s): "
            + ", ".join(f"`{c}`" for c in missing)
            + ". Expected columns: "
            + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
            + ".",
            warnings,
        )

    df = df[REQUIRED_COLUMNS].copy()
    df["grievance_id"] = df["grievance_id"].astype(str).str.strip()
    df["complaint_text"] = df["complaint_text"].fillna("").astype(str).str.strip()
    df["language"] = df["language"].fillna("Unknown").astype(str).str.strip().str.title()
    df["status"] = df["status"].fillna("").astype(str).str.strip().str.title()

    n0 = len(df)
    df["ward"] = pd.to_numeric(df["ward"], errors="coerce")
    df["submitted_on"] = pd.to_datetime(df["submitted_on"], errors="coerce")
    bad = df["ward"].isna() | df["submitted_on"].isna() | (df["complaint_text"] == "")
    if bad.any():
        warnings.append(
            f"Dropped {int(bad.sum())} row(s) with a missing/invalid ward, date or complaint text."
        )
        df = df[~bad].copy()
    if df.empty:
        return ValidationResult(None, "No usable rows remain after validation.", warnings)

    df["ward"] = df["ward"].astype(int)

    dup = df["grievance_id"].duplicated(keep="first")
    if dup.any():
        warnings.append(f"Dropped {int(dup.sum())} row(s) with a duplicate grievance_id.")
        df = df[~dup].copy()

    odd_status = ~df["status"].isin(["Open", "Closed"])
    if odd_status.any():
        warnings.append(
            f"{int(odd_status.sum())} row(s) have a status other than Open/Closed; "
            "they are kept but treated as not open."
        )
    if n0 < 150:
        warnings.append(f"Only {n0} rows loaded - the assignment brief asks for at least 150 in the sample CSV.")

    return ValidationResult(df.reset_index(drop=True), None, warnings)


# --------------------------------------------------------------------------
# 2. Privacy: remove names and phone numbers before any API call
# --------------------------------------------------------------------------
_PHONE_PATTERNS = [
    re.compile(r"(?<!\d)(?:\+\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)"),  # 98765 43210 / +91 9876543210
    re.compile(r"(?<!\d)\d{3}[\s-]\d{3}[\s-]\d{4}(?!\d)"),  # 987-654-3210
    re.compile(r"(?<!\d)0\d{2,4}[\s-]?\d{6,8}(?!\d)"),  # 044-12345678 landline
]
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_NAME_PATTERNS = [
    # "my name is Rajesh Kumar", "this is Priya", "I am Ravi"
    re.compile(r"\b(?i:my name is|this is|i am|i'm|name\s*:)\s+(?:(?:Mr|Mrs|Ms|Smt|Shri|Dr|Thiru|Tmt)\.?\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}"),
    # "Mr. Anand", "Smt Lakshmi Devi"
    re.compile(r"\b(?:Mr|Mrs|Ms|Smt|Shri|Dr|Thiru|Tmt)\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?"),
    # Hindi / Hinglish / Tamil self-introductions
    re.compile(r"मेरा नाम\s+\S+(?:\s+\S+)?\s+है"),
    re.compile(r"(?i:mera naam)\s+\w+(?:\s+\w+)?\s+(?i:hai)"),
    re.compile(r"என் பெயர்\s+\S+"),
]


def scrub_pii(text: str) -> str:
    """Best-effort removal of phone numbers, e-mails and self-declared names.

    This is a regex safety net, not a guarantee - see README "Responsible AI".
    """
    out = unicodedata.normalize("NFC", str(text))
    out = _EMAIL.sub("[EMAIL]", out)
    for pat in _PHONE_PATTERNS:
        out = pat.sub("[PHONE]", out)
    for pat in _NAME_PATTERNS:
        out = pat.sub("[NAME]", out)
    return out


# --------------------------------------------------------------------------
# 3. Keyword URGENT check (English / Tamil / Hindi / Hinglish)
# --------------------------------------------------------------------------
_URGENT_PATTERNS = [
    # ---- English
    r"live\s*wires?",
    r"(?:open|uncovered|missing|without|no)\b[^.]{0,40}manhole",
    r"manhole\b[^.]{0,40}(?:open|uncovered|missing|without|no cover|broken)",
    r"electric(?:al)?\s+shock",
    r"electrocut",
    r"(?:exposed|bare|hanging|dangling)\s+(?:electric\s+)?(?:wires?|cables?)",
    r"(?:fallen|broken|snapped)\s+(?:electric\s+)?(?:wires?|cables?)",
    r"spark(?:s|ing)?",
    r"short[\s-]?circuit",
    r"gas\s+leak",
    r"(?:about|going)\s+to\s+(?:fall|collapse)",
    r"may\s+(?:fall|collapse)",
    r"(?:building|wall|roof|bridge)\s+collaps",
    r"(?:danger|risk|threat)\s+to\s+(?:life|lives)",
    r"life[\s-]?threatening",
    r"drown",
    r"caught\s+fire|on\s+fire|fire\s+broke",
    r"open\s+(?:pit|borewell|well)\b",
    # ---- Tamil
    r"மின்\s?கம்பி[^.]{0,20}அறுந்",
    r"மேன்\s?ஹோல்",
    r"மின்\s?அதிர்ச்சி|மின்சாரம்\s+தாக்க",
    r"உயிருக்கு\s+(?:ஆபத்து|அச்சுறுத்தல்)|உயிர்\s+ஆபத்து",
    r"தீப்பொறி|தீப்பிடி",
    r"மூடி(?:யில்லாத|இல்லாத)",
    # ---- Hindi
    r"मैन\s?होल",
    r"(?:खुले|नंगे)\s+तार",
    r"बिजली\s+का\s+तार[^।]{0,25}(?:टूट|गिर|लटक)",
    r"करंट",
    r"जान\s+(?:का|को)\s+खतरा|जानलेवा",
    r"चिंगारी",
    r"आग\s+लग",
    r"गिरने\s+वाला\s+है|गिर\s+सकता",
    r"गैस\s+(?:रिसाव|लीक)",
    # ---- Hinglish (romanised Hindi)
    r"khatarnak|jaan\s+ka\s+khatra|current\s+lag|khula\s+manhole|khule\s+taar|chingari",
]
_URGENT_RE = [re.compile(p, re.IGNORECASE) for p in _URGENT_PATTERNS]


def keyword_urgent(text: str) -> list:
    """Return the distinct phrases that triggered the URGENT keyword check ([] if none)."""
    t = unicodedata.normalize("NFC", str(text))
    hits: list = []
    for rx in _URGENT_RE:
        m = rx.search(t)
        if m:
            phrase = re.sub(r"\s+", " ", m.group(0)).strip()
            if phrase.lower() not in [h.lower() for h in hits]:
                hits.append(phrase)
    return hits


# --------------------------------------------------------------------------
# 4. Prompts + Groq
# --------------------------------------------------------------------------
def load_prompt(name: str, version: Optional[str] = None) -> str:
    fname = f"{name}_{version}.txt" if version else f"{name}.txt"
    return (PROMPT_DIR / fname).read_text(encoding="utf-8").strip()


class LLMError(Exception):
    """Raised by the LLM caller. `fatal` means retrying other batches is pointless."""

    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


def make_groq_caller(api_key: str, model: str = DEFAULT_MODEL) -> Callable[[list], str]:
    """Build `call(messages) -> str` that talks to the Groq API (the only LLM used)."""
    try:
        from groq import Groq
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise LLMError("The `groq` package is not installed. Run `pip install -r requirements.txt`.", True) from exc

    client = Groq(api_key=api_key)

    def call(messages: list, json_mode: bool = True) -> str:
        kwargs = dict(model=model, messages=messages, temperature=0)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as exc:  # map Groq SDK errors to friendly messages
            name = type(exc).__name__
            if name == "AuthenticationError":
                raise LLMError("Groq rejected the API key (401). Check GROQ_API_KEY.", True) from exc
            if name == "PermissionDeniedError":
                raise LLMError("Groq denied access to this model or key (403).", True) from exc
            if name == "NotFoundError":
                raise LLMError(f"Model `{model}` was not found on Groq. Check the model name.", True) from exc
            if name == "RateLimitError":
                raise LLMError("Groq rate limit reached (429). Wait a minute and try again.") from exc
            if name in ("APIConnectionError", "APITimeoutError"):
                raise LLMError("Could not reach the Groq API. Check your internet connection.") from exc
            raise LLMError(f"Groq API error ({name}): {exc}") from exc
        content = resp.choices[0].message.content if resp.choices else None
        if not content or not content.strip():
            raise LLMError("Groq returned an empty response.")
        return content

    return call


def parse_ai_json(raw: str) -> list:
    """Parse the model's JSON into a list of dicts. Raises ValueError on bad output."""
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"AI output was not valid JSON ({exc.msg}).") from exc
    if isinstance(data, dict):
        data = data.get("results", data.get("items"))
    if not isinstance(data, list):
        raise ValueError("AI output JSON did not contain a `results` list.")
    return [d for d in data if isinstance(d, dict)]


def _match_category(value) -> Optional[str]:
    if not isinstance(value, str):
        return None
    for c in CATEGORIES:
        if value.strip().lower() == c.lower():
            return c
    return None


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "urgent", "1"}
    return bool(value) if isinstance(value, (int, float)) else False


def normalise_result(item: dict, language: str) -> Optional[dict]:
    """Validate one AI result. Returns None if it is unusable."""
    cat = _match_category(item.get("category"))
    if cat is None:
        return None
    sec = _match_category(item.get("secondary_category"))
    if sec == cat:
        sec = None
    summary = item.get("english_summary")
    summary = summary.strip() if isinstance(summary, str) else ""
    if language.lower() != "english" and not summary:
        return None  # a non-English complaint must come back with an English summary
    return {
        "category": cat,
        "secondary_category": sec,
        "ai_urgent": _to_bool(item.get("urgent")),
        "english_summary": summary,
    }


def classify_rows(
    df: pd.DataFrame,
    call_llm: Callable[..., str],
    prompt_version: str = "v1",
    batch_size: int = 15,
    progress: Optional[Callable[[float], None]] = None,
) -> pd.DataFrame:
    """Classify, translate and flag every row. Only id + language + scrubbed text are sent.

    Returns a DataFrame indexed like `df` with columns:
    category, secondary_category, ai_urgent, english_summary, ai_status
    """
    system_prompt = load_prompt("classify_route", prompt_version)
    out = pd.DataFrame(
        {
            "category": "Others",
            "secondary_category": None,
            "ai_urgent": False,
            "english_summary": "",
            "ai_status": "not run",
        },
        index=df.index,
    )
    rows = list(df[["grievance_id", "language", "complaint_text"]].itertuples(index=True, name=None))
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    fatal_msg: Optional[str] = None

    for b_idx, batch in enumerate(batches):
        if fatal_msg:
            for idx, *_ in batch:
                out.at[idx, "ai_status"] = f"api_error: {fatal_msg}"
        else:
            payload = [
                {"id": gid, "language": lang, "text": scrub_pii(text)} for _, gid, lang, text in batch
            ]
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            parsed, err = None, None
            for attempt in range(2):  # one retry for bad JSON / transient errors
                try:
                    parsed = parse_ai_json(call_llm(messages))
                    err = None
                    break
                except LLMError as exc:
                    err = f"api_error: {exc}"
                    if exc.fatal:
                        fatal_msg = str(exc)
                        break
                except ValueError as exc:
                    err = f"invalid_output: {exc}"
            if parsed is None:
                for idx, *_ in batch:
                    out.at[idx, "ai_status"] = err or "api_error: unknown"
            else:
                by_id = {str(p.get("id")): p for p in parsed}
                for idx, gid, lang, _ in batch:
                    norm = normalise_result(by_id[gid], lang) if gid in by_id else None
                    if norm is None:
                        out.at[idx, "ai_status"] = "invalid_output: missing or malformed result for this complaint"
                        continue
                    out.at[idx, "category"] = norm["category"]
                    out.at[idx, "secondary_category"] = norm["secondary_category"]
                    out.at[idx, "ai_urgent"] = norm["ai_urgent"]
                    out.at[idx, "english_summary"] = norm["english_summary"]
                    out.at[idx, "ai_status"] = "ok"
        if progress:
            progress((b_idx + 1) / len(batches))
    return out


def add_keyword_urgency(df: pd.DataFrame) -> pd.DataFrame:
    """Add keyword-check columns (works with no API key at all)."""
    out = df.copy()
    hits = out["complaint_text"].map(keyword_urgent)
    out["urgent_keywords"] = hits.map(lambda h: ", ".join(h))
    out["keyword_urgent"] = hits.map(bool)
    return out


def build_routed(df: pd.DataFrame, ai: pd.DataFrame) -> pd.DataFrame:
    """Merge AI output with the Python keyword check: either one triggers URGENT."""
    out = add_keyword_urgency(df).join(ai)
    out["priority"] = (out["keyword_urgent"] | out["ai_urgent"].astype(bool)).map(
        {True: "URGENT", False: "Normal"}
    )
    out["department"] = out["category"].map(DEPARTMENTS)
    out["also_notify"] = out["secondary_category"].map(lambda c: DEPARTMENTS.get(c, "") if c else "")
    out["urgent_source"] = [
        ("keyword + AI" if k and a else "keyword" if k else "AI" if a else "")
        for k, a in zip(out["keyword_urgent"], out["ai_urgent"].astype(bool))
    ]
    out["_rank"] = (out["priority"] != "URGENT").astype(int)  # URGENT first, then oldest first
    return out.sort_values(["_rank", "submitted_on"]).drop(columns="_rank")


# --------------------------------------------------------------------------
# 5. pandas analytics (all numbers come from here, never from the LLM)
# --------------------------------------------------------------------------
def complaints_per_ward(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("ward").size().rename("complaints").reset_index().sort_values(["complaints", "ward"], ascending=[False, True])
    )


def complaints_per_category(df: pd.DataFrame) -> pd.DataFrame:
    s = df["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    return s.rename("complaints").rename_axis("category").reset_index()


def ward_category_matrix(df: pd.DataFrame) -> pd.DataFrame:
    m = pd.crosstab(df["ward"], df["category"]).reindex(columns=CATEGORIES, fill_value=0)
    m.index.name = "ward"
    return m


def open_cases_with_age(df: pd.DataFrame, as_of: date) -> pd.DataFrame:
    open_df = df[df["status"] == "Open"].copy()
    open_df["age_days"] = (pd.Timestamp(as_of) - open_df["submitted_on"]).dt.days.clip(lower=0)
    open_df["age_bucket"] = pd.cut(
        open_df["age_days"], bins=[-1, 7, 30, 90, float("inf")], labels=AGEING_BUCKETS
    ).astype(str)
    return open_df


def ageing_table(df: pd.DataFrame, as_of: date) -> pd.DataFrame:
    """Open-case ageing by category: bucket counts + mean and max age in days."""
    o = open_cases_with_age(df, as_of)
    if o.empty:
        return pd.DataFrame(columns=["category", *AGEING_BUCKETS, "open_total", "avg_age_days", "max_age_days"])
    counts = pd.crosstab(o["category"], o["age_bucket"]).reindex(columns=AGEING_BUCKETS, fill_value=0)
    stats = o.groupby("category")["age_days"].agg(open_total="size", avg_age_days="mean", max_age_days="max")
    t = counts.join(stats)
    t["avg_age_days"] = t["avg_age_days"].round(1)
    return t.reindex([c for c in CATEGORIES if c in t.index]).reset_index()


def week_window(df: pd.DataFrame, week_end: date):
    """(this_week, previous_week) frames for the 7 days ending on `week_end` (inclusive)."""
    end = pd.Timestamp(week_end)
    start = end - pd.Timedelta(days=6)
    prev_start = start - pd.Timedelta(days=7)
    this_w = df[(df["submitted_on"] >= start) & (df["submitted_on"] <= end)]
    prev_w = df[(df["submitted_on"] >= prev_start) & (df["submitted_on"] < start)]
    return this_w, prev_w, start.date(), end.date()


def hotspot_facts(routed: pd.DataFrame, week_end: date, as_of: date) -> dict:
    """Compact, pandas-computed facts handed to the LLM for the weekly report."""
    this_w, prev_w, start, end = week_window(routed, week_end)
    by_cat = this_w["category"].value_counts().reindex(CATEGORIES, fill_value=0)
    prev_cat = prev_w["category"].value_counts().reindex(CATEGORIES, fill_value=0)

    top_wards = []
    if not this_w.empty:
        ward_counts = this_w.groupby("ward").size().sort_values(ascending=False)
        for ward, n in ward_counts.head(5).items():
            sub = this_w[this_w["ward"] == ward]
            top_wards.append(
                {
                    "ward": int(ward),
                    "complaints": int(n),
                    "top_category": sub["category"].value_counts().idxmax(),
                    "urgent": int((sub["priority"] == "URGENT").sum()),
                }
            )

    # All-time ward x category hotspots (cells with the highest counts) for context
    cells = routed.groupby(["ward", "category"]).size().sort_values(ascending=False).head(5)
    overall_hotspots = [
        {"ward": int(w), "category": c, "complaints": int(n)} for (w, c), n in cells.items()
    ]

    open_aged = open_cases_with_age(routed, as_of)
    urgent_week = this_w[this_w["priority"] == "URGENT"].sort_values("submitted_on")
    urgent_items = [
        {
            "id": r.grievance_id,
            "ward": int(r.ward),
            "category": r.category,
            "status": r.status,
            "summary": (r.english_summary or scrub_pii(r.complaint_text))[:160],
        }
        for r in urgent_week.head(8).itertuples()
    ]
    return {
        "week_start": str(start),
        "week_end": str(end),
        "as_of_date_for_ageing": str(as_of),
        "complaints_this_week": int(len(this_w)),
        "complaints_previous_week": int(len(prev_w)),
        "by_category_this_week": {c: int(by_cat[c]) for c in CATEGORIES},
        "by_category_previous_week": {c: int(prev_cat[c]) for c in CATEGORIES},
        "top_wards_this_week": top_wards,
        "top_ward_category_hotspots_all_time": overall_hotspots,
        "urgent_this_week": int(len(urgent_week)),
        "urgent_items": urgent_items,
        "open_cases_total": int(len(open_aged)),
        "open_cases_over_30_days": int((open_aged["age_days"] > 30).sum()),
        "open_cases_over_90_days": int((open_aged["age_days"] > 90).sum()),
    }


def facts_markdown(facts: dict) -> str:
    """Deterministic, pandas-derived fact tables appended to the report (no LLM involved)."""
    lines = [
        f"## Key figures (computed with pandas)",
        f"- Week: {facts['week_start']} to {facts['week_end']}",
        f"- Complaints this week: **{facts['complaints_this_week']}** (previous week: {facts['complaints_previous_week']})",
        f"- URGENT this week: **{facts['urgent_this_week']}**",
        f"- Open cases: {facts['open_cases_total']} "
        f"({facts['open_cases_over_30_days']} older than 30 days, {facts['open_cases_over_90_days']} older than 90 days, "
        f"as of {facts['as_of_date_for_ageing']})",
        "",
        "| Category | This week | Previous week |",
        "|---|---:|---:|",
    ]
    for c in CATEGORIES:
        lines.append(f"| {c} | {facts['by_category_this_week'][c]} | {facts['by_category_previous_week'][c]} |")
    if facts["top_wards_this_week"]:
        lines += ["", "| Ward | Complaints | Top category | URGENT |", "|---:|---:|---|---:|"]
        for w in facts["top_wards_this_week"]:
            lines.append(f"| {w['ward']} | {w['complaints']} | {w['top_category']} | {w['urgent']} |")
    return "\n".join(lines)


def generate_report(call_llm: Callable[..., str], facts: dict) -> str:
    """Ask the LLM for the narrative only; the numbers are supplied by pandas."""
    messages = [
        {"role": "system", "content": load_prompt("hotspot_report")},
        {"role": "user", "content": json.dumps(facts, ensure_ascii=False)},
    ]
    text = call_llm(messages, json_mode=False)
    return text.strip()


def default_week_end(df: pd.DataFrame) -> date:
    return df["submitted_on"].max().date()


def today() -> date:
    return date.today()


__all__ = [n for n in dir() if not n.startswith("_")]
# timedelta imported for callers that build date ranges
_ = timedelta
