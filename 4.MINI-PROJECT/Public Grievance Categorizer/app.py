"""Public Grievance Categorizer - Streamlit UI.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os
from datetime import date

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import categorizer as gc

load_dotenv()

st.set_page_config(page_title="Public Grievance Categorizer", page_icon="🏛️", layout="wide")


# ---------------------------------------------------------------- helpers
def get_api_key() -> str | None:
    """GROQ_API_KEY from Streamlit secrets first, then the environment / .env. Never hard-coded."""
    try:
        key = st.secrets.get("GROQ_API_KEY")  # raises if no secrets file exists
    except Exception:
        key = None
    return key or os.getenv("GROQ_API_KEY") or None


def read_csv_file(file_or_path) -> tuple[pd.DataFrame | None, str | None]:
    try:
        return pd.read_csv(file_or_path, encoding="utf-8-sig"), None
    except pd.errors.EmptyDataError:
        return None, "The file is empty. Please upload a CSV with a header row and complaints."
    except UnicodeDecodeError:
        return None, "Could not read the file as UTF-8 text. Save the CSV as UTF-8 and try again."
    except pd.errors.ParserError as exc:
        return None, f"The file is not a valid CSV: {exc}"
    except Exception as exc:  # noqa: BLE001
        return None, f"Could not read the file: {exc}"


def df_signature(df: pd.DataFrame, *extra: str) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    for e in extra:
        h.update(e.encode())
    return h.hexdigest()


def style_urgent(df: pd.DataFrame):
    def row_style(row):
        color = "background-color: #fde2e2" if row.get("priority") == "URGENT" else ""
        return [color] * len(row)

    return df.style.apply(row_style, axis=1)


# ---------------------------------------------------------------- sidebar
st.title("🏛️ Public Grievance Categorizer")
st.caption("Categorise citizen complaints, route them to the right department and spot ward hotspots.")

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Groq model", value=os.getenv("GROQ_MODEL", gc.DEFAULT_MODEL))
    prompt_version = st.selectbox(
        "Classification prompt version",
        gc.PROMPT_VERSIONS,
        index=gc.PROMPT_VERSIONS.index(os.getenv("PROMPT_VERSION", "v1"))
        if os.getenv("PROMPT_VERSION", "v1") in gc.PROMPT_VERSIONS
        else 0,
        help="v1 = baseline prompt, v2 = v1 + a category guide. See prompts/ and test-log.md.",
    )
    batch_size = st.slider("Complaints per API call", 5, 30, 15)
    as_of = st.date_input("Ageing 'as of' date", value=gc.today(), help="Open-case age = this date minus submission date.")
    st.divider()
    if get_api_key():
        st.success("GROQ_API_KEY found")
    else:
        st.warning("No GROQ_API_KEY found. Add it to Streamlit secrets or a local .env file. Upload, validation, keyword URGENT check and pandas stats still work.")

# ---------------------------------------------------------------- upload
uploaded = st.file_uploader("Upload grievances CSV", type=["csv"])
use_sample = st.checkbox("Use the bundled sample CSV (data/grievances.csv)", value=uploaded is None)

raw, read_err = None, None
if uploaded is not None:
    raw, read_err = read_csv_file(uploaded)
elif use_sample:
    raw, read_err = read_csv_file(gc.SAMPLE_CSV)
else:
    st.info("Upload a CSV, or tick the sample option, to begin.")
    st.stop()

if read_err:
    st.error(read_err)
    st.stop()

result = gc.validate_dataframe(raw)
if result.error:
    st.error(result.error)
    st.stop()
for w in result.warnings:
    st.warning(w)

df = result.df
df = gc.add_keyword_urgency(df)

tab_data, tab_classify, tab_heat, tab_age, tab_routed, tab_report = st.tabs(
    ["1. Data", "2. Classify & route", "3. Ward × category heatmap", "4. Ageing", "5. Routed complaints", "6. Weekly hotspot report"]
)

# ---------------------------------------------------------------- 1. data
with tab_data:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Complaints", len(df))
    c2.metric("Wards", df["ward"].nunique())
    c3.metric("Open", int((df["status"] == "Open").sum()))
    c4.metric("Keyword-URGENT", int(df["keyword_urgent"].sum()))
    st.subheader("Preview")
    st.dataframe(df[gc.REQUIRED_COLUMNS], use_container_width=True, hide_index=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Complaints per ward")
        st.dataframe(gc.complaints_per_ward(df), use_container_width=True, hide_index=True, height=300)
    with right:
        st.subheader("By language")
        st.dataframe(
            df["language"].value_counts().rename("complaints").rename_axis("language").reset_index(),
            use_container_width=True,
            hide_index=True,
        )

# ---------------------------------------------------------------- 2. classify
sig = df_signature(df[gc.REQUIRED_COLUMNS], model, prompt_version)
if st.session_state.get("sig") != sig:
    st.session_state["sig"] = sig
    st.session_state.pop("ai", None)
    st.session_state.pop("report", None)

with tab_classify:
    st.write(
        "Each complaint is cleaned of names and phone numbers, then sent to Groq (`"
        + model
        + "`) in small batches. Only the id, language and complaint text are sent. "
        "A complaint is **URGENT** if the Python keyword check *or* the AI flags danger to life."
    )
    api_key = get_api_key()
    if st.button("Classify with Groq", type="primary", disabled=not api_key):
        try:
            caller = gc.make_groq_caller(api_key, model)
            bar = st.progress(0.0, text="Classifying…")
            ai = gc.classify_rows(df, caller, prompt_version, batch_size, lambda p: bar.progress(p, text="Classifying…"))
            bar.empty()
            st.session_state["ai"] = ai
        except gc.LLMError as exc:
            st.error(str(exc))
        except FileNotFoundError as exc:
            st.error(f"Prompt file missing: {exc}")
    if not api_key:
        st.info("Add GROQ_API_KEY to enable classification.")

    ai = st.session_state.get("ai")
    if ai is not None:
        n_ok = int((ai["ai_status"] == "ok").sum())
        n_bad = len(ai) - n_ok
        if n_ok == 0:
            first = ai["ai_status"].iloc[0]
            st.error(f"Classification failed for all {len(ai)} complaints. {first}")
        elif n_bad:
            st.warning(
                f"{n_bad} of {len(ai)} complaints could not be classified (shown as 'Others' and flagged in "
                "`ai_status`). Keyword URGENT detection still applied to every complaint."
            )
        else:
            st.success(f"Classified all {len(ai)} complaints.")

routed = gc.build_routed(df, ai) if st.session_state.get("ai") is not None else None


def need_classification():
    st.info("Run **Classify with Groq** in tab 2 first.")


# ---------------------------------------------------------------- 3. heatmap
with tab_heat:
    if routed is None:
        need_classification()
    else:
        scope = st.radio("Include", ["All complaints", "Open only"], horizontal=True)
        hm_df = routed if scope == "All complaints" else routed[routed["status"] == "Open"]
        matrix = gc.ward_category_matrix(hm_df)
        if matrix.empty:
            st.info("No complaints to show.")
        else:
            try:
                import plotly.express as px

                m = matrix.copy()
                m.index = [f"Ward {w}" for w in m.index]
                fig = px.imshow(
                    m,
                    aspect="auto",
                    color_continuous_scale="YlOrRd",
                    labels=dict(x="Category", y="Ward", color="Complaints"),
                    text_auto=True,
                )
                fig.update_yaxes(type="category")
                fig.update_layout(height=max(400, 22 * len(m) + 120))
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                st.warning("plotly is not installed, showing a table instead.")
                st.dataframe(matrix, use_container_width=True)
            st.subheader("Complaints per category")
            st.dataframe(gc.complaints_per_category(hm_df), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------- 4. ageing
with tab_age:
    if routed is None:
        need_classification()
    else:
        st.write(f"Open cases, age measured to **{as_of}**.")
        table = gc.ageing_table(routed, as_of)
        if table.empty:
            st.info("There are no open cases.")
        else:
            st.dataframe(table, use_container_width=True, hide_index=True)
            st.subheader("Oldest open cases")
            oldest = gc.open_cases_with_age(routed, as_of).sort_values("age_days", ascending=False).head(15)
            st.dataframe(
                oldest[["grievance_id", "ward", "category", "priority", "submitted_on", "age_days", "english_summary"]],
                use_container_width=True,
                hide_index=True,
            )

# ---------------------------------------------------------------- 5. routed list
with tab_routed:
    if routed is None:
        need_classification()
    else:
        f1, f2, f3, f4 = st.columns(4)
        only_urgent = f1.checkbox("URGENT only")
        cats = f2.multiselect("Category", gc.CATEGORIES)
        wards = f3.multiselect("Ward", sorted(routed["ward"].unique()))
        stat = f4.multiselect("Status", ["Open", "Closed"])
        view = routed
        if only_urgent:
            view = view[view["priority"] == "URGENT"]
        if cats:
            view = view[view["category"].isin(cats)]
        if wards:
            view = view[view["ward"].isin(wards)]
        if stat:
            view = view[view["status"].isin(stat)]
        st.caption(f"{len(view)} complaint(s) shown · {int((routed['priority'] == 'URGENT').sum())} URGENT overall")
        cols = [
            "priority", "grievance_id", "ward", "submitted_on", "status", "language", "category",
            "department", "also_notify", "urgent_source", "urgent_keywords", "english_summary", "complaint_text", "ai_status",
        ]
        st.dataframe(style_urgent(view[cols]), use_container_width=True, hide_index=True)
        st.download_button(
            "Download routed complaints (CSV)",
            view[cols].to_csv(index=False).encode("utf-8-sig"),
            file_name="routed_complaints.csv",
            mime="text/csv",
        )

# ---------------------------------------------------------------- 6. report
with tab_report:
    if routed is None:
        need_classification()
    else:
        week_end = st.date_input("Week ending", value=gc.default_week_end(routed), key="week_end")
        facts = gc.hotspot_facts(routed, week_end, as_of)
        st.markdown(gc.facts_markdown(facts))
        api_key = get_api_key()
        if st.button("Write weekly hotspot report", type="primary", disabled=not api_key):
            try:
                caller = gc.make_groq_caller(api_key, model)
                with st.spinner("Writing report…"):
                    narrative = gc.generate_report(caller, facts)
                if not narrative:
                    st.error("The AI returned an empty report. Try again.")
                else:
                    st.session_state["report"] = (
                        f"# Weekly Hotspot Report ({facts['week_start']} to {facts['week_end']})\n\n"
                        f"{narrative}\n\n---\n\n{gc.facts_markdown(facts)}\n"
                    )
            except gc.LLMError as exc:
                st.error(str(exc))
        report = st.session_state.get("report")
        if report:
            st.divider()
            st.markdown(report)
            st.download_button("Download report (Markdown)", report.encode("utf-8"), file_name="weekly_hotspot_report.md", mime="text/markdown")
