"""WritePrint AI | Professional dual-model Streamlit interface.

Drop this and writeprint_analysis.py into the existing training package root.
The saved models, dataset, training scripts, and reports stay unchanged.
"""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from writeprint_analysis import (
    MAX_FILE_BYTES,
    MAX_TEXT_CHARS,
    analyze_text,
    extract_file_text,
    load_models,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_PATH = ROOT / "output" / "reports" / "training_results.json"

st.set_page_config(
    page_title="WritePrint AI | Writing Intelligence",
    page_icon="🖋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {background:linear-gradient(135deg,#0b1020 0%,#10182b 48%,#0b1020 100%);}
    .block-container {padding-top:2rem;max-width:1470px;padding-bottom:4rem;}
    [data-testid="stSidebar"] {background:#0d1526;border-right:1px solid #263247;}
    h1,h2,h3 {letter-spacing:-.025em;}
    .topline {color:#9eb9ff;letter-spacing:.19em;font-size:.75rem;font-weight:800;text-transform:uppercase;margin-bottom:.45rem;}
    .hero-title {font-size:clamp(2.1rem,4.3vw,3.7rem);font-weight:850;line-height:1.08;letter-spacing:-.05em;
       margin:0 0 .75rem 0;background:linear-gradient(90deg,#f5f8ff 10%,#a7baff 65%,#6bd9dd 100%);
       -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;}
    .hero-subtitle {color:#b1bed3;font-size:1rem;line-height:1.7;max-width:790px;}
    .feature-row {display:flex;flex-wrap:wrap;gap:.6rem;margin:1rem 0 1.4rem;}
    .feature {border:1px solid #34415e;background:#17223a;border-radius:999px;padding:.4rem .8rem;font-size:.76rem;
        color:#b8caed;font-weight:650;}
    .section-kicker {color:#99aacc;font-size:.76rem;letter-spacing:.14em;text-transform:uppercase;font-weight:800;
        margin:1.1rem 0 .3rem;}
    .subtext {color:#aebcd2;font-size:.93rem;line-height:1.55;}
    .prediction-box {border:1px solid #365374;border-radius:18px;padding:1.3rem 1.45rem;
        background:linear-gradient(135deg,#1d2b48,#131e34);margin:.65rem 0;}
    .prediction-label {font-size:.72rem;font-weight:800;color:#9caed1;letter-spacing:.13em;text-transform:uppercase;}
    .prediction-value {font-size:2.05rem;font-weight:850;letter-spacing:-.035em;margin:.35rem 0 .5rem;}
    .prediction-ai {color:#ff9b97;}.prediction-human {color:#75e4c0;}
    .tiny-notice {color:#aabbd1;font-size:.82rem;line-height:1.55;}
    .author-row {display:flex;align-items:center;justify-content:space-between;gap:12px;
        border-bottom:1px solid #27344c;padding:.83rem .3rem;}
    .author-rank {font-size:.8rem;color:#96a4c7;font-weight:750;margin-right:.7rem;}
    .author-name {color:#e7ecfb;font-weight:680;}
    .author-score {font-variant-numeric:tabular-nums;font-weight:780;}
    .signed-positive {color:#6cdfb6;}.signed-negative {color:#ff9994;}
    .side-panel {padding:.7rem .15rem;}
    .muted-callout {padding:.8rem 1rem;border-left:3px solid #798ed6;background:#14213a;
        color:#b9c9e4;border-radius:4px 10px 10px 4px;font-size:.83rem;line-height:1.6;}
    .sep {height:1px;background:#26364f;margin:1.3rem 0;}
    .footer-note {color:#8595b6;font-size:.79rem;line-height:1.65;}
    div[data-testid="stMetric"] {background:#141f35;border:1px solid #2b3a57;border-radius:14px;
        padding:12px 15px;}
    div[data-testid="stMetricLabel"] {color:#abbbd5;}
    div[data-testid="stMetricValue"] {font-size:1.5rem;}
    div.stButton > button[kind="primary"] {border-radius:10px;font-weight:800;}
    [data-testid="stFileUploader"] {border-radius:14px;}
    </style>
    """,
    unsafe_allow_html=True,
)


def _safe(value: object) -> str:
    return html.escape(str(value), quote=True)


def _read_metrics():
    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return report.get("tasks", {})
    except (FileNotFoundError, ValueError, OSError):
        return {}


def _score_plot(rows: list[dict], limit: int) -> go.Figure:
    chosen = rows[:limit][::-1]
    scores = [float(item["score"]) for item in chosen]
    colors = ["#52c9aa" if s >= 0 else "#f07d85" for s in scores]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=scores,
        y=[str(item["author"]) for item in chosen],
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        customdata=[[str(item["rank"]), item["sign"]] for item in chosen],
        hovertemplate="<b>%{y}</b><br>Score: %{x:+.4f}<br>Sign: %{customdata[1]}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dot", line_width=1.3, line_color="#94a3b8")
    fig.update_layout(
        height=max(350, 24 * limit + 110),
        margin=dict(l=8, r=8, t=8, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c6d2e6", size=12),
        xaxis=dict(title="Signed SVM decision margin", showgrid=True,
                   gridcolor="rgba(145,162,191,.15)", zeroline=False),
        yaxis=dict(showgrid=False, automargin=True),
        bargap=0.32,
        showlegend=False,
    )
    return fig


def _terms_plot(terms: list[dict]) -> go.Figure:
    terms = terms[:8][::-1]
    fig = go.Figure(go.Bar(
        x=[entry["count"] for entry in terms],
        y=[entry["term"] for entry in terms],
        orientation="h", marker_color="#8aa6ff",
        hovertemplate="%{y}: %{x} occurrences<extra></extra>",
    ))
    fig.update_layout(
        height=300, margin=dict(l=0, r=4, t=7, b=28),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b4c4dc", size=11),
        xaxis=dict(title="Occurrences", gridcolor="rgba(145,162,191,.15)"),
        yaxis=dict(showgrid=False, automargin=True), bargap=.4,
    )
    return fig


@st.cache_resource(show_spinner=False)
def _get_models(model_directory: str, ai_mtime: float, author_mtime: float):
    # Mtimes invalidate the cache if a locally trained file is replaced.
    return load_models(Path(model_directory))


def _show_results(result: dict, tasks: dict) -> None:
    detected = result["detector"]["label"]
    authors = result["authors"]["rankings"]
    stats = result["statistics"]

    st.divider()
    st.markdown("<div class='section-kicker'>ANALYSIS COMPLETE</div>", unsafe_allow_html=True)
    st.markdown("## Writing intelligence report")
    main, side = st.columns([1.75, 1], gap="large")

    with main:
        st.markdown("### 01 / AI or Human Detection")
        color = "prediction-ai" if detected == "AI" else "prediction-human"
        shown = "AI-like writing" if detected == "AI" else "Human-like writing"
        st.markdown(
            f"<div class='prediction-box'><div class='prediction-label'>MODEL CLASSIFICATION</div>"
            f"<div class='prediction-value {color}'>{shown}</div>"
            "<div class='tiny-notice'>This is a classification estimate, not proof of who wrote the text.</div></div>",
            unsafe_allow_html=True,
        )
        margins = result["detector"]["margins"]
        if margins:
            sign_direction = max(margins, key=lambda key: margins[key])
            st.caption(
                f"Binary classifier margin: {margins[sign_direction]:+.4f} toward {sign_direction}. "
                "A signed model score is **not** a confidence percentage."
            )
        else:
            st.caption("No comparable signed decision margin is available for this model.")

        st.markdown("### 02 / Known-Author Matches")
        if detected == "AI":
            st.info(
                "The detector labeled this text AI-like. The author rankings below are **style resemblance references only**; "
                "they do not imply a Reuters journalist wrote the text.",
                icon="ℹ️",
            )
        else:
            st.caption("Ranked across the known human authors in Reuters C50; new or unknown authors are not identified.")
        st.markdown("<div class='section-kicker'>TOP 3 AUTHOR MATCHES</div>", unsafe_allow_html=True)
        for item in authors[:3]:
            score = float(item["score"])
            tone = "signed-positive" if score >= 0 else "signed-negative"
            st.markdown(
                "<div class='author-row'>"
                f"<div><span class='author-rank'>#{item['rank']}</span>"
                f"<span class='author-name'>{_safe(item['author'])}</span></div>"
                f"<span class='author-score {tone}'>{score:+.4f}</span></div>",
                unsafe_allow_html=True,
            )
        st.caption("Rank order is based on raw classifier decision scores, not calibrated probabilities.")

        st.markdown("### 03 / Author Decision-Score Explorer")
        st.markdown("<div class='subtext'>Green bars indicate positive one-vs-rest margins; coral bars indicate "
                    "negative margins. Negative does not mean poor writing, and even the top-ranked author may have a negative margin.</div>",
                    unsafe_allow_html=True)
        count = st.select_slider("Authors shown in graph", options=[10, 20, 50], value=10, key="author_chart_count")
        st.plotly_chart(_score_plot(authors, count), use_container_width=True, config={"displayModeBar":False})
        with st.expander("View decision scores for every known author (all 50)"):
            frame = pd.DataFrame(authors)
            st.dataframe(
                frame.rename(columns={"rank":"Rank", "author":"Author", "score":"Decision margin", "sign":"Sign"}),
                use_container_width=True, hide_index=True,
            )

    with side:
        st.markdown("### 04 / Writing Statistics")
        st.markdown("<div class='subtext'>Descriptive text metrics, calculated directly from the submitted content.</div>",
                    unsafe_allow_html=True)
        s1,s2 = st.columns(2)
        with s1:
            st.metric("Words", f"{stats['word_count']:,}")
            st.metric("Sentences", f"{stats['sentence_count']:,}")
            st.metric("Unique words", f"{stats['unique_word_count']:,}")
        with s2:
            st.metric("Characters", f"{stats['character_count']:,}")
            st.metric("Avg. sentence", f"{stats['average_sentence_length']:.1f} words")
            st.metric("Avg. word", f"{stats['average_word_length']:.1f} letters")
        st.metric("Vocabulary diversity", f"{stats['vocabulary_diversity'] * 100:.1f}%")
        st.caption(f"Estimated reading time: ~{stats['estimated_reading_minutes']} minute(s) at 200 words/minute.")
        st.markdown("#### Frequently Used Terms")
        if stats["common_terms"]:
            st.plotly_chart(_terms_plot(stats["common_terms"]), use_container_width=True,
                            config={"displayModeBar":False})
        else:
            st.caption("No repeated content terms available.")

        if tasks:
            st.markdown("#### Saved Test-Set Results")
            det = tasks.get("ai_detector", {}).get("holdout_test_metrics", {})
            aut = tasks.get("author_identifier", {}).get("holdout_test_metrics", {})
            if det:
                st.metric("AI detector test accuracy", f"{det['accuracy'] * 100:.1f}%")
            if aut:
                st.metric("Author model test accuracy", f"{aut['accuracy'] * 100:.1f}%")
            st.caption("These reflect the original test partitions, not performance verified for this input's genre.")

    st.divider()
    st.markdown("### Interpretation & limitations")
    for note in result["notes"]:
        st.caption("• " + note)
    export = json.dumps(result, indent=2, ensure_ascii=False).encode("utf-8")
    st.download_button(
        "⬇ Download analysis report (JSON)", data=export,
        file_name="writeprint_analysis_report.json", mime="application/json",
        use_container_width=False,
        help="Contains predictions and statistics, but not the submitted text.",
    )


with st.sidebar:
    st.markdown("### 🖋️ WritePrint AI")
    st.caption("WRITING INTELLIGENCE WORKSPACE")
    st.divider()
    st.markdown("**What this application does**")
    st.markdown("• AI-like vs human-like detection  \n• 50-author ranking  \n• Signed decision-score visualization  \n• Writing statistics")
    st.divider()
    tasks = _read_metrics()
    if tasks:
        st.caption("LOCAL MODEL STATUS")
        st.success("Both model reports detected")
    else:
        st.caption("Model evaluation report not found. Predictions will still work when model files exist.")
    st.divider()
    st.markdown("**Input options**")
    st.caption("Paste English writing or upload one TXT, MD, DOCX or text-based PDF file (maximum 5 MB).")
    st.caption("No external API calls are required for inference.")
    st.divider()
    st.markdown("**Important**")
    st.caption("This research prototype is not an authorship-verification service or a reliable plagiarism/AI-misconduct judge.")

st.markdown("<div class='topline'>NLP • MACHINE LEARNING • WRITING ANALYTICS</div>", unsafe_allow_html=True)
st.markdown("<div class='hero-title'>Writing intelligence, clearly explained.</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='hero-subtitle'>One input. Two machine-learning models. Explore whether your text looks "
    "AI-written or human-written, discover its closest known-author matches, and review its writing patterns.</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='feature-row'><span class='feature'>AI / Human detection</span>"
    "<span class='feature'>50 known authors</span><span class='feature'>Signed score explorer</span>"
    "<span class='feature'>Writing statistics</span></div>", unsafe_allow_html=True,
)

st.markdown("### Submit a writing sample")
st.caption("Select **one input method**. The submitted content will be used for both predictions and writing statistics.")
input_options = ["Paste text", "Upload a file"]
if hasattr(st, "segmented_control"):
    method = st.segmented_control("Input method", input_options, default="Paste text", key="input_method")
else:
    method = st.radio("Input method", input_options, horizontal=True, key="input_method")

input_text = None
if method == "Paste text":
    input_text = st.text_area(
        "Your text", key="paste_text", height=235,
        max_chars=MAX_TEXT_CHARS,
        placeholder="Paste a paragraph, article or original writing sample here...",
        help="One English text sample per analysis.",
    )
    st.caption(f"{len(input_text or ''):,} / {MAX_TEXT_CHARS:,} characters")
else:
    uploaded_file = st.file_uploader(
        "Upload one document", type=["txt", "md", "pdf", "docx"],
        accept_multiple_files=False, key="document_upload",
        help="TXT/MD (UTF-8), selectable-text PDF, or DOCX. Maximum file size: 5 MB.",
    )
    if uploaded_file is not None:
        try:
            if uploaded_file.size > MAX_FILE_BYTES:
                raise ValueError("The uploaded document exceeds 5 MB.")
            input_text = extract_file_text(uploaded_file.name, uploaded_file.getvalue())
            st.success(f"Document ready: {uploaded_file.name} · {len(input_text.split()):,} words extracted")
        except (ValueError, RuntimeError) as exc:
            st.error(str(exc))
            input_text = None

text_signature = None
if input_text is not None:
    text_signature = hashlib.sha256((method + "\0" + input_text).encode("utf-8")).hexdigest()

analyze_disabled = not bool(input_text and input_text.strip())
if st.button("Analyze writing", type="primary", disabled=analyze_disabled, use_container_width=True):
    try:
        model_paths = [MODEL_DIR / "ai_detector.joblib", MODEL_DIR / "author_identifier.joblib"]
        missing = [str(p.name) for p in model_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing trained model files: " + ", ".join(missing) +
                                    ". Copy your saved .joblib files into the project's models/ folder.")
        with st.spinner("Analyzing writing style and matching known authors..."):
            detector, author_model = _get_models(
                str(MODEL_DIR), model_paths[0].stat().st_mtime, model_paths[1].stat().st_mtime
            )
            result = analyze_text(input_text, detector, author_model)
            st.session_state["analysis_result"] = result
            st.session_state["analysis_signature"] = text_signature
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Analysis could not be completed: {exc}")
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("analysis_signature", None)

saved_result = st.session_state.get("analysis_result")
if saved_result is not None and st.session_state.get("analysis_signature") == text_signature:
    _show_results(saved_result, tasks)
elif saved_result is not None:
    st.info("Input changed. Select **Analyze writing** again to generate a new report.")
else:
    st.markdown("<div class='sep'></div>", unsafe_allow_html=True)
    st.markdown("<div class='muted-callout'>Your complete result will show the AI/human classification, "
                "all known-author scores with positive/negative margins, and writing statistics side by side. "
                "No prediction is shown until you submit text.</div>", unsafe_allow_html=True)

st.markdown("<div class='sep'></div>", unsafe_allow_html=True)
st.markdown(
    "<div class='footer-note'>WritePrint AI • Local ML inference • For educational analysis only. "
    "A model prediction is not conclusive evidence of AI use or human authorship.</div>", unsafe_allow_html=True,
)
