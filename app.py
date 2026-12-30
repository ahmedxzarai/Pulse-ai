"""Pulse AI v2 — transparent sentiment intelligence dashboard.

Runs entirely locally / on Streamlit Community Cloud with no API key,
no model download and no network calls from the analysis engine.
Every score shown here can be traced to the evidence words listed
beside it.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pulse.batch import analyse_batch
from pulse.engine import MAX_TEXT_CHARS, SentimentEngine
from pulse.sample_data import SAMPLE_SINGLE, SAMPLE_TEXTS
from pulse.security import (
    MAX_FILE_BYTES,
    MAX_ROWS,
    InputRejected,
    parse_csv,
    rows_to_csv_bytes,
)

INK, IVORY, PAPER = "#15120F", "#F3EEE4", "#FBF8F1"
ORANGE, TEAL, MUTED = "#E4572E", "#0E7C7B", "#8A8175"
LABEL_COLOURS = {"POSITIVE": TEAL, "NEUTRAL": MUTED, "NEGATIVE": ORANGE}

st.set_page_config(page_title="Pulse AI — Sentiment, explained",
                   page_icon="◉", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown(
    f"""
    <style>
      .stApp {{ background: {IVORY}; color: {INK}; }}
      .block-container {{ max-width: 1180px; padding-top: 2.2rem;
                          padding-bottom: 3rem; }}
      h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
      .pulse-hero {{ text-align: center; padding: 1.6rem 1rem 0.4rem; }}
      .pulse-eyebrow {{ text-transform: uppercase; letter-spacing: 0.32em;
                        font-size: 0.72rem; color: {ORANGE};
                        font-weight: 700; }}
      .pulse-title {{ font-size: 3.1rem; font-weight: 800; line-height: 1.05;
                      margin: 0.35rem 0 0.5rem; }}
      .pulse-sub {{ color: #4A4238; font-size: 1.05rem; max-width: 680px;
                    margin: 0 auto; line-height: 1.55; }}
      .pulse-rule {{ width: 64px; height: 3px; background: {ORANGE};
                     margin: 1.15rem auto 0; border-radius: 2px; }}
      .kpi-row {{ display: flex; gap: 0.9rem; flex-wrap: wrap;
                  margin: 1.1rem 0 0.4rem; }}
      .kpi {{ flex: 1 1 150px; background: {PAPER};
              border: 1px solid #E3DACA; border-radius: 14px;
              padding: 1.05rem 0.8rem 0.95rem; text-align: center; }}
      .kpi .value {{ font-size: 1.9rem; font-weight: 800; line-height: 1.1; }}
      .kpi .label {{ text-transform: uppercase; letter-spacing: 0.14em;
                     font-size: 0.66rem; color: {MUTED}; font-weight: 700;
                     margin-top: 0.3rem; }}
      .panel {{ background: {PAPER}; border: 1px solid #E3DACA;
                border-radius: 14px; padding: 1.1rem 1.25rem;
                margin: 0.9rem 0; }}
      .panel h3 {{ margin-top: 0; font-size: 1.02rem; }}
      .verdict {{ text-align: center; padding: 1.3rem 1rem 1.1rem; }}
      .verdict .word {{ font-size: 2.3rem; font-weight: 800;
                        letter-spacing: 0.04em; }}
      .verdict .note {{ color: #4A4238; margin-top: 0.35rem; }}
      .chip {{ display: inline-block; border: 1px solid #D8CDB8;
               border-radius: 999px; padding: 0.16rem 0.65rem;
               font-size: 0.78rem; margin: 0.15rem 0.2rem 0.15rem 0;
               background: {IVORY}; }}
      .signature {{ text-align: center; color: {MUTED}; font-size: 0.85rem;
                    margin-top: 2.6rem; letter-spacing: 0.04em; }}
      div[data-testid="stTabs"] button {{ font-size: 1rem; font-weight: 600; }}
      .stButton button, .stDownloadButton button {{
          border-radius: 10px; font-weight: 700; }}
      @media (max-width: 640px) {{
        .pulse-title {{ font-size: 2.15rem; }}
        .kpi .value {{ font-size: 1.45rem; }}
        .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine() -> SentimentEngine:
    return SentimentEngine()


engine = load_engine()


def kpi_row(items: list[tuple[str, str, str]]) -> None:
    """Centred KPI cards: (value, label, colour)."""
    cards = "".join(
        f'<div class="kpi"><div class="value" style="color:{colour}">'
        f"{value}</div>"
        f'<div class="label">{label}</div></div>'
        for value, label, colour in items)
    st.markdown(f'<div class="kpi-row">{cards}</div>', unsafe_allow_html=True)


def chart_layout(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=34, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=12),
        title=dict(font=dict(size=14, color=INK)),
    )
    return fig


# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="pulse-hero">
      <div class="pulse-eyebrow">Pulse AI · v2</div>
      <div class="pulse-title">Sentiment, explained.</div>
      <div class="pulse-sub">A transparent local engine that reads negation,
      contrast and emphasis — then shows you the exact words behind every
      score. No model download. No API key. Nothing leaves this page.</div>
      <div class="pulse-rule"></div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_method = st.tabs(
    ["Single analysis", "Batch analysis", "Methodology & scope"])

# ---------------------------------------------------------------------------
# Single analysis
# ---------------------------------------------------------------------------
with tab_single:
    if "single_text" not in st.session_state:
        st.session_state.single_text = SAMPLE_SINGLE
    text = st.text_area(
        "Text to analyse", key="single_text", height=130,
        max_chars=MAX_TEXT_CHARS,
        help=f"Up to {MAX_TEXT_CHARS:,} characters. Analysis runs locally.")
    col_run, col_sample = st.columns([1, 1])
    run = col_run.button("Analyse", type="primary", use_container_width=True)
    if col_sample.button("Restore the sample text", use_container_width=True):
        st.session_state.single_text = SAMPLE_SINGLE
        st.rerun()

    if run or text.strip():
        result = engine.analyze(text)
        colour = LABEL_COLOURS[result.label]
        st.markdown(
            f'<div class="panel verdict"><div class="word" '
            f'style="color:{colour}">{result.label.title()}</div>'
            f'<div class="note">Compound score {result.compound:+.2f} on a '
            f"−1 to +1 scale · confidence {result.confidence:.0%} · "
            f"{len(result.evidence)} evidence word(s) in "
            f"{result.word_count} words</div></div>",
            unsafe_allow_html=True)
        kpi_row([
            (f"{result.compound:+.2f}", "Compound", colour),
            (f"{result.confidence:.0%}", "Confidence", INK),
            (f"{result.uncertainty:.0%}", "Uncertainty", MUTED),
            (f"+{result.positive_mass:.1f}", "Positive mass", TEAL),
            (f"−{result.negative_mass:.1f}", "Negative mass", ORANGE),
        ])
        if result.flags:
            chips = "".join(
                f'<span class="chip">{flag.replace("_", " ")}</span>'
                for flag in result.flags)
            st.markdown(f'<div class="panel"><h3>Reading notes</h3>{chips}'
                        "</div>", unsafe_allow_html=True)

        left, right = st.columns(2)
        with left:
            st.markdown('<div class="panel"><h3>Why — the deciding words</h3>',
                        unsafe_allow_html=True)
            if result.drivers:
                drivers = pd.DataFrame([{
                    "Word": d.text,
                    "Contribution": round(d.contribution, 2),
                    "How it was read": ", ".join(d.modifiers) or "as written",
                } for d in result.drivers[:10]])
                st.dataframe(drivers, hide_index=True,
                             use_container_width=True)
            else:
                st.write("No sentiment-bearing words were found. The text "
                         "reads as factual, so the verdict is neutral with "
                         "low confidence — by design, not by default.")
            st.markdown("</div>", unsafe_allow_html=True)

            if len(result.sentences) > 1:
                fig = go.Figure(go.Scatter(
                    x=[s.index + 1 for s in result.sentences],
                    y=[s.compound for s in result.sentences],
                    mode="lines+markers",
                    line=dict(color=INK, width=2.5),
                    marker=dict(size=10, color=[
                        LABEL_COLOURS[s.label] for s in result.sentences]),
                    hovertext=[s.text for s in result.sentences],
                    hoverinfo="text+y"))
                fig.add_hline(y=0, line_color=MUTED, line_dash="dot")
                fig.update_layout(title="Sentence-by-sentence trajectory",
                                  xaxis_title="Sentence",
                                  yaxis=dict(range=[-1, 1], title="Compound"))
                st.plotly_chart(chart_layout(fig, 300),
                                use_container_width=True)

        with right:
            if result.aspects:
                aspects = sorted(result.aspects, key=lambda a: a.compound)
                fig = go.Figure(go.Bar(
                    x=[a.compound for a in aspects],
                    y=[a.aspect.title() for a in aspects],
                    orientation="h",
                    marker_color=[LABEL_COLOURS[a.label] for a in aspects],
                    hovertext=[f"{a.mentions} mention(s): "
                               f"{', '.join(a.keywords)}" for a in aspects],
                    hoverinfo="text+x"))
                fig.add_vline(x=0, line_color=MUTED, line_dash="dot")
                fig.update_layout(
                    title="Sentiment by aspect (proximity attribution)",
                    xaxis=dict(range=[-1, 1], title="Compound"))
                st.plotly_chart(chart_layout(fig, 300),
                                use_container_width=True)
            if result.emotions:
                fig = go.Figure(go.Bar(
                    x=[name.title() for name in result.emotions],
                    y=[share * 100 for share in result.emotions.values()],
                    marker_color=TEAL))
                fig.update_layout(
                    title="Emotion cues — heuristic signal only",
                    yaxis_title="Share of cues (%)")
                st.plotly_chart(chart_layout(fig, 280),
                                use_container_width=True)

# ---------------------------------------------------------------------------
# Batch analysis
# ---------------------------------------------------------------------------
with tab_batch:
    st.markdown(
        f"Upload a CSV (max {MAX_FILE_BYTES // 1_048_576} MB, "
        f"{MAX_ROWS:,} rows analysed) or explore the built-in sample. "
        "Files are parsed in memory, never stored, and the export is "
        "protected against spreadsheet formula injection.")
    source = st.radio("Data source", ["Built-in sample", "Upload a CSV"],
                      horizontal=True)
    texts: list[str] | None = None
    original_rows: list[dict] | None = None
    text_column = "text"

    if source == "Built-in sample":
        texts = SAMPLE_TEXTS
        original_rows = [{"text": t} for t in SAMPLE_TEXTS]
    else:
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"])
        if uploaded is not None:
            try:
                columns, rows, notices = parse_csv(uploaded.getvalue())
            except InputRejected as exc:
                st.error(str(exc))
            else:
                for notice in notices:
                    st.info(notice)
                text_column = st.selectbox(
                    "Column containing the text", columns)
                texts = [row.get(text_column, "") for row in rows]
                original_rows = rows

    if texts:
        results, summary = analyse_batch(engine, texts)
        shares = summary["label_shares"]
        kpi_row([
            (f"{summary['count']}", "Texts analysed", INK),
            (f"{shares['POSITIVE']:.0%}", "Positive", TEAL),
            (f"{shares['NEUTRAL']:.0%}", "Neutral", MUTED),
            (f"{shares['NEGATIVE']:.0%}", "Negative", ORANGE),
            (f"{summary['mean_compound']:+.2f}", "Mean compound", INK),
            (f"{summary['mean_confidence']:.0%}", "Mean confidence", INK),
        ])

        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Pie(
                labels=[label.title() for label in summary["label_counts"]],
                values=list(summary["label_counts"].values()), hole=0.58,
                marker=dict(colors=[LABEL_COLOURS[label]
                                    for label in summary["label_counts"]]),
                textinfo="label+percent"))
            fig.update_layout(title="Verdict distribution",
                              showlegend=False)
            st.plotly_chart(chart_layout(fig, 330), use_container_width=True)

            hist = summary["histogram"]
            fig = go.Figure(go.Bar(
                x=[(h["bin_start"] + h["bin_end"]) / 2 for h in hist],
                y=[h["count"] for h in hist],
                marker_color=[ORANGE if (h["bin_start"] + h["bin_end"]) / 2
                              < -0.08 else
                              TEAL if (h["bin_start"] + h["bin_end"]) / 2
                              > 0.08 else MUTED for h in hist],
                width=0.18))
            fig.update_layout(title="Compound score distribution",
                              xaxis_title="Compound (−1 to +1)",
                              yaxis_title="Texts")
            st.plotly_chart(chart_layout(fig, 300), use_container_width=True)

        with right:
            if summary["aspects"]:
                aspects = sorted(summary["aspects"],
                                 key=lambda a: a["mean_compound"])
                fig = go.Figure(go.Bar(
                    x=[a["mean_compound"] for a in aspects],
                    y=[a["aspect"].title() for a in aspects],
                    orientation="h",
                    marker_color=[TEAL if a["mean_compound"] > 0.08 else
                                  ORANGE if a["mean_compound"] < -0.08
                                  else MUTED for a in aspects],
                    hovertext=[f"{a['mentions']} mention(s) across "
                               f"{a['texts']} text(s)" for a in aspects],
                    hoverinfo="text+x"))
                fig.add_vline(x=0, line_color=MUTED, line_dash="dot")
                fig.update_layout(title="Mean sentiment by aspect",
                                  xaxis=dict(range=[-1, 1],
                                             title="Mean compound"))
                st.plotly_chart(chart_layout(fig, 330),
                                use_container_width=True)

            st.markdown('<div class="panel"><h3>Reading the batch</h3>',
                        unsafe_allow_html=True)
            st.write(
                f"Median compound {summary['median_compound']:+.2f} · "
                f"{summary['uncertain_share']:.0%} of texts are low-"
                f"confidence · {summary['mixed_share']:.0%} carry mixed "
                f"signals · {summary['no_evidence_share']:.0%} contain no "
                "sentiment evidence at all.")
            if summary["drift"]:
                drift = summary["drift"]
                st.write(
                    f"First half vs second half of the input order: mean "
                    f"compound {drift['first_half_mean']:+.2f} → "
                    f"{drift['second_half_mean']:+.2f} "
                    f"(Δ {drift['mean_delta']:+.2f}). This drift view is "
                    "meaningful when rows are chronological.")
            if summary["emotions_heuristic"]:
                cues = " · ".join(
                    f"{name} {share:.0%}" for name, share in
                    summary["emotions_heuristic"].items())
                st.write(f"Emotion cues (heuristic): {cues}.")
            st.markdown("</div>", unsafe_allow_html=True)

        if summary["aspects"]:
            st.markdown("#### Aspect table")
            st.dataframe(pd.DataFrame([{
                "Aspect": a["aspect"].title(), "Mentions": a["mentions"],
                "Texts": a["texts"],
                "Mean compound": a["mean_compound"],
            } for a in summary["aspects"]]),
                hide_index=True, use_container_width=True)

        if summary["top_drivers"]:
            st.markdown("#### Words that moved this batch most")
            st.dataframe(pd.DataFrame([{
                "Word": d["word"], "Occurrences": d["occurrences"],
                "Total contribution": d["total"],
                "Direction": d["direction"],
            } for d in summary["top_drivers"]]),
                hide_index=True, use_container_width=True)

        st.markdown("#### Per-text results")
        table = pd.DataFrame([{
            "Text": (r.text[:140] + "…") if len(r.text) > 140 else r.text,
            "Verdict": r.label.title(),
            "Compound": round(r.compound, 3),
            "Confidence": round(r.confidence, 3),
            "Notes": ", ".join(f.replace("_", " ") for f in r.flags),
        } for r in results])
        st.dataframe(table, hide_index=True, use_container_width=True)

        export_rows = []
        for original, r in zip(original_rows or [], results):
            row = dict(original)
            row.update({
                "pulse_label": r.label,
                "pulse_compound": f"{r.compound:.4f}",
                "pulse_confidence": f"{r.confidence:.4f}",
                "pulse_flags": ";".join(r.flags),
            })
            export_rows.append(row)
        export_columns = list(export_rows[0].keys()) if export_rows else []
        st.download_button(
            "Download results CSV (formula-injection safe)",
            data=rows_to_csv_bytes(export_columns, export_rows),
            file_name="pulse_ai_results.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Methodology
# ---------------------------------------------------------------------------
with tab_method:
    st.markdown(
        """
        <div class="panel">
        <h3>How the engine reads</h3>
        <p>Pulse AI v2 is a transparent lexicon engine — every word that
        moves a score is listed beside it. It applies, in order:
        multi-word phrases (<em>never again</em>, <em>waste of money</em>),
        negation scope (<em>not bad</em> reads positive, but milder than
        <em>good</em>), intensifiers and diminishers (<em>absolutely
        excellent</em> vs <em>slightly disappointing</em>), capitalisation
        and exclamation emphasis, and contrast clauses — in
        <em>“great food, but the service was slow”</em> the clause after
        <em>but</em> carries the verdict.</p>
        <p>Contributions sum to a raw score, squashed into a compound in
        (−1, +1). Confidence rises with the strength and agreement of the
        evidence and falls when positive and negative signals compete;
        a factual text with no sentiment words is reported as neutral
        with deliberately low confidence. Aspect scores attribute nearby
        sentiment to what it is about — service, price, quality, speed,
        design, support and more — by proximity within the same sentence.
        Emotion cues are a labelled heuristic, not a measurement.</p>
        </div>
        <div class="panel">
        <h3>Scope, stated plainly</h3>
        <p>English customer-feedback-style text is the home ground.
        Idioms, deep sarcasm and domain slang are where a lexicon engine
        earns its uncertainty flags rather than false confidence — the
        repository benchmark measures exactly that, category by category,
        on synthetic data whose labels are known by construction.
        The engine is deterministic: same text, same result, on any
        machine, with no network, no API key and no stored data.</p>
        </div>
        """,
        unsafe_allow_html=True)

st.markdown('<div class="signature">the art of looking twice</div>',
            unsafe_allow_html=True)
