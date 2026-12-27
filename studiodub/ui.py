
# ---------------------------------------------------------------------------
# Namespace bridge.  This app used to live in one notebook.  The code below is
# unchanged and still uses the names that the earlier files defined, so we copy
# those names into this module first.
# ---------------------------------------------------------------------------
import studiodub.config as _prev_config
import studiodub.envsetup as _prev_envsetup
import studiodub.utils as _prev_utils
import studiodub.engine as _prev_engine
globals().update({_k: _v for _k, _v in vars(_prev_config).items() if not _k.startswith('__')})
globals().update({_k: _v for _k, _v in vars(_prev_envsetup).items() if not _k.startswith('__')})
globals().update({_k: _v for _k, _v in vars(_prev_utils).items() if not _k.startswith('__')})
globals().update({_k: _v for _k, _v in vars(_prev_engine).items() if not _k.startswith('__')})

# @title 🎛️ Cell 5: Launch AI Dub Studio Pro v3 (Multi-Page UI · Exact 4-Color Minimalist Theme)
import os
import json
import html
import time
import random
import inspect
import pandas as pd
import gradio as gr

# ============================================================
# EXACT 4-COLOR MINIMALIST DARK THEME (ZINC / CYAN / EMERALD / CORAL)
# ============================================================
CUSTOM_CSS = """
:root {
    --bg: #09090B;
    --bg2: #0F0F13;
    --surface: #121218;
    --card: #16161C;
    --card-hover: #1D1D25;
    --border: #26262E;
    --border-soft: rgba(255, 255, 255, 0.06);
    --cyan: #06B6D4;
    --cyan-soft: rgba(6, 182, 212, 0.14);
    --cyan-dark: #0891B2;
    --emerald: #10B981;
    --amber: #F59E0B;
    --coral: #EF4444;
    --txt: #F4F4F5;
    --txt2: #A1A1AA;
    --muted: #71717A;
    --radius: 14px;
}

* { box-sizing: border-box !important; }

html, body {
    background: var(--bg) !important;
    color: var(--txt) !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow-x: hidden !important;
    -webkit-font-smoothing: antialiased !important;
}

.gradio-container {
    background: radial-gradient(circle at top center, rgba(6, 182, 212, 0.06), transparent 42%), var(--bg) !important;
    color: var(--txt) !important;
    width: 100% !important;
    max-width: 1220px !important;
    margin: 0 auto !important;
    padding: clamp(8px, 1.8vw, 18px) clamp(10px, 2.2vw, 22px) 32px !important;
    font-size: 13.5px !important;
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif !important;
}

/* Global Top Bar — clean sticky glass look */
.topbar-wrap {
    background: rgba(18, 18, 24, 0.92) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    padding: 10px 14px !important;
    margin-bottom: 14px !important;
    align-items: center !important;
    gap: 10px !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28) !important;
}

.brand-title {
    font-size: clamp(14px, 1.8vw, 16px);
    font-weight: 700;
    color: var(--txt);
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 8px;
    white-space: nowrap;
}

.brand-dot {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: var(--cyan-soft);
    border: 1px solid rgba(6, 182, 212, 0.38);
    color: var(--cyan);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    flex-shrink: 0;
}

.hw-pill-ok, .hw-pill-warn, .hw-pill-bad {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
    letter-spacing: 0.01em;
}
.hw-pill-ok {
    background: rgba(16, 185, 129, 0.13);
    border: 1px solid rgba(16, 185, 129, 0.36);
    color: var(--emerald);
}
.hw-pill-warn {
    background: rgba(245, 158, 11, 0.13);
    border: 1px solid rgba(245, 158, 11, 0.38);
    color: var(--amber);
}
.hw-pill-bad {
    background: rgba(239, 68, 68, 0.13);
    border: 1px solid rgba(239, 68, 68, 0.38);
    color: var(--coral);
}

/* Minimalist Cards */
.studio-card {
    background: var(--card) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: clamp(12px, 2vw, 18px) !important;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.2) !important;
    min-width: 0 !important;
}

.hero-box {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.09) 0%, rgba(22, 22, 28, 0.96) 58%, rgba(16, 185, 129, 0.06) 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: clamp(16px, 3vw, 28px);
    margin-bottom: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
}
.hero-box h1 {
    margin: 0 0 6px 0;
    font-size: clamp(19px, 2.8vw, 25px);
    font-weight: 800;
    color: var(--txt);
    letter-spacing: -0.025em;
    line-height: 1.2;
}
.hero-box p {
    margin: 0;
    color: var(--txt2);
    font-size: clamp(12.5px, 1.5vw, 13.5px);
    line-height: 1.5;
}

.stat-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 12px;
}
.stat-pill {
    background: rgba(15, 15, 19, 0.85);
    border: 1px solid var(--border);
    color: var(--txt2);
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 500;
}
.stat-pill-cyan {
    border-color: rgba(6, 182, 212, 0.38);
    color: var(--cyan);
    background: rgba(6, 182, 212, 0.08);
}

/* Transcript Review Cards */
.review-list {
    max-height: 460px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 10px;
    padding-right: 4px;
}
.seg-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    transition: border-color 0.15s ease, background 0.15s ease;
}
.seg-card:hover {
    border-color: rgba(6, 182, 212, 0.42);
    background: var(--card-hover);
}
.seg-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    font-size: 11.5px;
    color: var(--muted);
    margin-bottom: 6px;
}
.seg-src { color: var(--txt2); font-size: 13px; margin-bottom: 5px; line-height: 1.45; word-break: break-word; }
.seg-tr  { color: var(--txt); font-size: 14px; font-weight: 600; margin-bottom: 2px; line-height: 1.45; word-break: break-word; }

.model-badge {
    display: inline-block;
    background: rgba(6, 182, 212, 0.12);
    border: 1px solid rgba(6, 182, 212, 0.3);
    color: var(--cyan);
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 10.5px;
    font-weight: 600;
}

.timeline-shell {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 12px 14px;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
}

/* Smooth scrollable dataframes on small screens */
.gradio-container table {
    font-size: 12.5px !important;
}
.gradio-container .table-wrap,
.gradio-container .dataframe {
    overflow-x: auto !important;
    -webkit-overflow-scrolling: touch !important;
}

/* Buttons — clean crisp minimalist feel with touch-friendly height */
button {
    border-radius: 10px !important;
    transition: all 0.14s ease !important;
    min-height: 38px !important;
}
button.primary {
    background: linear-gradient(135deg, var(--cyan), #22D3EE) !important;
    color: #09090B !important;
    border: none !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 16px rgba(6, 182, 212, 0.25) !important;
}
button.primary:hover {
    background: linear-gradient(135deg, var(--cyan-dark), var(--cyan)) !important;
    color: #FFFFFF !important;
    transform: translateY(-1px) !important;
}
button.secondary {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    color: var(--txt) !important;
}
button.secondary:hover {
    border-color: rgba(6, 182, 212, 0.45) !important;
    background: var(--card-hover) !important;
}

/* Dropdown text padding so chevron arrow NEVER overlaps text */
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap,
.gradio-container .gr-dropdown input {
    min-width: 0 !important;
}
.gradio-container .secondary-wrap input,
.gradio-container input[role="listbox"] {
    padding-right: 32px !important;
    text-overflow: ellipsis !important;
    overflow: hidden !important;
    white-space: nowrap !important;
}

/* Remove ugly horizontal scrollbar under sliders & clean export file display */
.gradio-container .range_slider,
.gradio-container [data-testid="slider"],
.gradio-container .tab-like-container {
    overflow-x: hidden !important;
}
.gradio-container .file-preview td.filename,
.gradio-container .file-preview .filename {
    max-width: 190px !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    white-space: nowrap !important;
    word-break: normal !important;
}
.gradio-container .file-preview {
    overflow-x: hidden !important;
}
.back-btn {
    max-width: 140px !important;
    flex: 0 0 auto !important;
}

/* Responsive Flex Rows & Inputs */
.gradio-container .form,
.gradio-container .row,
.gradio-container .column {
    min-width: 0 !important;
}
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
    border-radius: 10px !important;
}
.gradio-container .accordion {
    border-radius: 12px !important;
    border-color: var(--border) !important;
    background: var(--surface) !important;
}
.gradio-container .prose {
    overflow-wrap: anywhere !important;
    word-break: break-word !important;
}

/* Tablet Layout (<= 900px) */
@media (max-width: 900px) {
    .topbar-wrap {
        flex-direction: column !important;
        align-items: stretch !important;
        gap: 8px !important;
    }
    .topbar-wrap > div {
        width: 100% !important;
        min-width: 0 !important;
        flex: 1 1 100% !important;
    }
    .topbar-wrap .hw-pill-ok,
    .topbar-wrap .hw-pill-warn,
    .topbar-wrap .hw-pill-bad {
        font-size: 10.5px !important;
    }
}

/* Mobile Layout (<= 640px) */
@media (max-width: 640px) {
    .gradio-container {
        padding: 8px 8px 28px !important;
        font-size: 13px !important;
    }
    .hero-box {
        padding: 15px 14px !important;
        border-radius: 13px !important;
    }
    .hero-box h1 {
        font-size: 18px !important;
    }
    .studio-card {
        padding: 12px !important;
        border-radius: 12px !important;
    }
    /* Stack side-by-side columns neatly on phones */
    .gradio-container .row,
    .resume-row {
        flex-direction: column !important;
        gap: 8px !important;
    }
    .back-btn {
        max-width: 100% !important;
        width: 100% !important;
    }
    .gradio-container .row > * {
        width: 100% !important;
        min-width: 0 !important;
        flex: 1 1 auto !important;
    }
    /* Keep compact 3-button nav row horizontal on mobile */
    .nav-btn-row {
        flex-direction: row !important;
        flex-wrap: nowrap !important;
        gap: 6px !important;
    }
    .nav-btn-row > button {
        flex: 1 1 0 !important;
        font-size: 12px !important;
        padding: 6px 8px !important;
        min-width: 0 !important;
    }
    /* Keep tiny nudge buttons horizontal on mobile */
    .nudge-row {
        flex-direction: row !important;
        flex-wrap: wrap !important;
        gap: 5px !important;
    }
    .nudge-row > button {
        flex: 1 1 18% !important;
        min-width: 54px !important;
        font-size: 11.5px !important;
        padding: 5px 6px !important;
    }
    .top-badges-div {
        justify-content: flex-start !important;
    }
    button {
        min-height: 42px !important;
        font-size: 13px !important;
    }
    .review-list {
        max-height: 360px !important;
    }
    .seg-card {
        padding: 10px 11px !important;
    }
    .timeline-shell {
        padding: 10px !important;
    }
}


/* === CapCut / Premiere-style Interactive NLE Timeline === */
.nle-video-wrap {
    max-width: 960px;
    margin: 0 auto 10px auto !important;
    background: #09090B;
    border: 1px solid #27272C;
    border-radius: 12px;
    overflow: hidden;
}
#nle-preview-video video {
    max-height: 360px !important;
    width: 100% !important;
    background: #000 !important;
    object-fit: contain !important;
}
.nle-toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 8px;
    margin-bottom: 8px;
    border-bottom: 1px solid #27272C;
    font-size: 12px;
    color: #D4D4D8;
}
.nle-toolbar-group {
    display: flex;
    align-items: center;
    gap: 6px;
}
.nle-zbtn {
    background: #27272C;
    color: #F4F4F5;
    border: 1px solid #3F3F46;
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    user-select: none;
}
.nle-zbtn:hover { background: #3F3F46; border-color: #06B6D4; }
.nle-zslider {
    width: 100px;
    accent-color: #06B6D4;
    cursor: pointer;
}
.nle-timecode {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
    color: #22D3EE;
    background: #09090B;
    border: 1px solid #27272C;
    border-radius: 6px;
    padding: 2px 8px;
}
.nle-scroll {
    position: relative;
    overflow-x: auto;
    overflow-y: hidden;
    padding-bottom: 6px;
    -webkit-overflow-scrolling: touch;
}
.nle-stage {
    position: relative;
    min-width: 100%;
    user-select: none;
    touch-action: pan-y;
}
.nle-ruler {
    position: relative;
    height: 24px;
    background: #121216;
    border: 1px solid #27272C;
    border-bottom: none;
    border-radius: 8px 8px 0 0;
    cursor: pointer;
}
.nle-tick {
    position: absolute;
    bottom: 0;
    width: 1px;
    background: #52525B;
    pointer-events: none;
}
.nle-tick-lbl {
    position: absolute;
    top: 2px;
    left: 3px;
    font-size: 9px;
    color: #A1A1AA;
    font-family: ui-monospace, monospace;
    white-space: nowrap;
    pointer-events: none;
}
.nle-track-row {
    position: relative;
    display: flex;
    align-items: center;
    border: 1px solid #27272C;
    background: #18181C;
}
.nle-track-row.vid-row {
    height: 28px;
    border-bottom: none;
    background: repeating-linear-gradient(90deg, #1E1E24 0px, #1E1E24 58px, #27272F 58px, #27272F 60px);
}
.nle-track-row.aud-row {
    height: 46px;
    border-radius: 0 0 8px 8px;
}
.nle-track-tag {
    position: sticky;
    left: 0;
    z-index: 4;
    background: rgba(9, 9, 11, 0.85);
    color: #A1A1AA;
    font-size: 9px;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 4px;
    margin-left: 4px;
    pointer-events: none;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.nle-clip {
    position: absolute;
    top: 6px;
    height: 32px;
    border-radius: 6px;
    color: #09090B;
    font-size: 10px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 0 4px;
    overflow: hidden;
    white-space: nowrap;
    text-overflow: ellipsis;
    cursor: grab;
    box-sizing: border-box;
    touch-action: none;
    transition: box-shadow 0.12s;
    z-index: 2;
}
.nle-clip:hover { box-shadow: 0 0 0 2px #22D3EE; z-index: 3; }
.nle-clip.dragging { cursor: grabbing; opacity: 0.9; box-shadow: 0 4px 16px rgba(6, 182, 212, 0.45); z-index: 5; }
.nle-playhead {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 2px;
    background: #F43F5E;
    z-index: 6;
    pointer-events: none;
}
.nle-playhead::before {
    content: "";
    position: absolute;
    top: 0;
    left: -5px;
    border-left: 6px solid transparent;
    border-right: 6px solid transparent;
    border-top: 8px solid #F43F5E;
}
@media (max-width: 640px) {
    #nle-preview-video video { max-height: 220px !important; }
    .nle-zslider { width: 72px; }
}

"""

TABLE_HEADERS = ["ID", "Start (s)", "End (s)", "Original Source", "Translated Text", "Emotion Tag", "Speed", "Seed", "Model"]
HEALTH_HEADERS = ["Rank", "Model ID", "Status", "OK", "Fail", "Avg Speed", "Last Note"]
PROJECTS_HEADERS = ["File", "Project Name", "Lines", "Languages", "Engine", "Updated"]


def _gpu_badge_html() -> str:
    if CUDA_SELF_TEST_OK:
        return f'<span class="hw-pill-ok">● GPU: {html.escape(GPU_SUMMARY_TEXT)}</span>'
    return f'<span class="hw-pill-bad">● {html.escape(GPU_SUMMARY_TEXT)}</span>'


def _segments_to_df(segments: list) -> pd.DataFrame:
    rows = []
    for s in segments or []:
        rows.append([
            int(s["id"]),
            round(float(s["start"]), 2),
            round(float(s["end"]), 2),
            s.get("bangla", ""),
            s.get("translated", ""),
            s.get("emotion", VOXCPM2_OFFICIAL_EMOTIONS[0]),
            round(float(s.get("speed", 1.0)), 2),
            int(s.get("seed", 42)),
            s.get("generated_by_model") or s.get("verified_by_model") or "—",
        ])
    return pd.DataFrame(rows, columns=TABLE_HEADERS)


def _sync_df_into_segments(table_data, segments: list) -> list:
    if table_data is None:
        return segments
    rows = table_data.values.tolist() if isinstance(table_data, pd.DataFrame) else (table_data["data"] if isinstance(table_data, dict) and "data" in table_data else list(table_data))
    if not rows:
        return segments
    by_id = {int(s["id"]): dict(s) for s in segments}
    updated = []
    for idx, r in enumerate(rows, start=1):
        if not r or len(r) < 5:
            continue
        cid = int(float(r[0])) if str(r[0]).strip() else idx
        seg = by_id.get(cid, {"id": cid, "version": 1, "clip_path": "", "dub_duration": 0.0})
        seg["id"] = cid
        seg["start"] = round(max(0.0, float(r[1])), 3)
        seg["end"] = round(max(seg["start"] + 0.25, float(r[2])), 3)
        seg["duration"] = round(seg["end"] - seg["start"], 2)
        seg["bangla"] = str(r[3] or "").strip()
        seg["translated"] = str(r[4] or "").strip()
        seg["emotion"] = str(r[5] if len(r) > 5 and r[5] else VOXCPM2_OFFICIAL_EMOTIONS[0]).strip()
        seg["speed"] = float(r[6]) if len(r) > 6 and str(r[6]).strip() else 1.0
        seg["seed"] = int(float(r[7])) if len(r) > 7 and str(r[7]).strip() else 42
        updated.append(seg)
    updated.sort(key=lambda x: x["start"])
    return updated


def _render_review_cards_html(segments: list) -> str:
    if not segments:
        return '<div class="seg-card" style="text-align:center;color:#71717A;">No transcript segments yet. Start a project first!</div>'
    cards = []
    for s in segments:
        cid = int(s["id"])
        st, en = float(s["start"]), float(s["end"])
        src = html.escape(str(s.get("bangla", "")))
        tr = html.escape(str(s.get("translated", "") or "(not translated yet)"))
        model_lbl = html.escape(str(s.get("generated_by_model") or s.get("verified_by_model") or "whisper"))
        ver_lbl = f" · verified: {html.escape(str(s['verified_by_model']))}" if s.get("verified_by_model") and s.get("verified_by_model") != s.get("generated_by_model") else ""
        cards.append(
            f'<div class="seg-card">'
            f'<div class="seg-head"><span>#{cid} · {st:.2f}s → {en:.2f}s ({max(0.2, en-st):.1f}s)</span>'
            f'<span><span class="model-badge">Model: {model_lbl}{ver_lbl}</span></span></div>'
            f'<div class="seg-src">{src}</div>'
            f'<div class="seg-tr">{tr}</div>'
            f'</div>'
        )
    return f'<div class="review-list">{"".join(cards)}</div>'


def _render_timeline_html(segments: list, active_id: int, total_dur: float) -> str:
    if not segments:
        return '<div class="timeline-shell" style="color:#71717A;">Timeline empty. Dub a video to inspect &amp; drag clips here.</div>'
    dur = max(float(total_dur or 0.0), max(float(s["end"]) for s in segments) + 1.0, 1.0)
    base_pps = max(12.0, min(60.0, 920.0 / dur))
    track_w = max(720, int(dur * base_pps))
    bars = []
    for s in segments:
        cid = int(s["id"])
        st = max(0.0, float(s["start"]))
        dd = float(s.get("dub_duration", 0.0)) or max(0.3, float(s["end"]) - st)
        left = int(st * base_pps)
        width = max(18, int(dd * base_pps))
        has_clip = bool(s.get("clip_path") and os.path.exists(s.get("clip_path", "")))
        bg = "#06B6D4" if cid == int(active_id) else ("#10B981" if has_clip else "#52525B")
        border = "2px solid #F4F4F5" if cid == int(active_id) else "1px solid #27272C"
        label = html.escape(f"#{cid} {(s.get('translated') or s.get('bangla') or '')[:14]}")
        title = html.escape(f"#{cid} {st:.2f}s ({dd:.2f}s) — Click to seek, drag to move: {s.get('translated','')[:80]}")
        bars.append(
            f'<div class="nle-clip" data-id="{cid}" data-start="{st:.2f}" data-dur="{dd:.2f}" title="{title}" '
            f'style="left:{left}px;width:{width}px;background:{bg};border:{border};">{label}</div>'
        )
    return (
        f'<div class="timeline-shell">'
        f'<div class="nle-toolbar">'
        f'<div class="nle-toolbar-group">'
        f'<button type="button" class="nle-zbtn" onclick="window.__nleZoomBy(-25)">− Zoom</button>'
        f'<input id="nle-zoom-slider" class="nle-zslider" type="range" min="50" max="500" step="10" value="100" oninput="window.__nleSetZoom(this.value)"/>'
        f'<button type="button" class="nle-zbtn" onclick="window.__nleZoomBy(25)">+ Zoom</button>'
        f'<button type="button" class="nle-zbtn" onclick="window.__nleFit()">Fit</button>'
        f'<span id="nle-zoom-lbl" style="color:#A1A1AA;min-width:36px;">100%</span>'
        f'</div>'
        f'<div class="nle-toolbar-group">'
        f'<span id="nle-sel-lbl" style="color:#D4D4D8;">Selected #{int(active_id)} · Drag clips or click ruler</span>'
        f'<span id="nle-timecode" class="nle-timecode">00:00.0 / {int(dur//60):02d}:{dur%60:04.1f}</span>'
        f'</div>'
        f'</div>'
        f'<div class="nle-scroll">'
        f'<div class="nle-stage" data-dur="{dur:.2f}" data-base-pps="{base_pps:.4f}" data-pps="{base_pps:.4f}" style="width:{track_w}px;">'
        f'<div class="nle-playhead" style="left:0px;"></div>'
        f'<div class="nle-ruler"></div>'
        f'<div class="nle-track-row vid-row"><span class="nle-track-tag">🎬 Video</span></div>'
        f'<div class="nle-track-row aud-row"><span class="nle-track-tag">🎙️ Dub</span>{"".join(bars)}</div>'
        f'</div></div></div>'
    )



def _clip_choices(segments: list) -> list:
    return [f"#{int(s['id'])} [{float(s['start']):.2f}s] {(s.get('translated') or s.get('bangla') or '')[:42]}" for s in (segments or [])]


def _parse_clip_id(choice: str, segments: list) -> int:
    if choice and str(choice).startswith("#"):
        try:
            return int(str(choice).split()[0][1:])
        except Exception:
            pass
    return int(segments[0]["id"]) if segments else 1


def _projects_df() -> pd.DataFrame:
    rows = [[p["file"], p["name"], p["lines"], p["langs"], p["engine"], p["updated_at"]] for p in list_saved_projects()]
    return pd.DataFrame(rows, columns=PROJECTS_HEADERS)


def _resolve_voice_selection(tts_engine: str, voice_actor: str, uploaded_ref: str, source_wav: str, studio_clean: bool):
    """Returns (ref_wav_path, design_prompt, base_seed, edge_short_name, status_note)."""
    if "Edge TTS" in (tts_engine or ""):
        sn = (voice_actor or "en-US-AndrewMultilingualNeural").split()[0].strip()
        return "", "", 42, sn, f"Edge TTS Actor: `{sn}`"
    va = voice_actor or ""
    if uploaded_ref and os.path.exists(uploaded_ref):
        return uploaded_ref, "", random.randint(100, 99999), "", "Using custom uploaded reference audio"
    if va.startswith("Saved Profile:"):
        pname = va.replace("Saved Profile:", "", 1).strip()
        prof = resolve_voice_profile(pname)
        if prof:
            if prof.get("mode") == "clone" and prof.get("wav_path"):
                return prof["wav_path"], "", int(prof.get("base_seed", 42)), "", f"Loaded cloned voice `{pname}`"
            return "", prof.get("design_prompt", ""), int(prof.get("base_seed", 42)), "", f"Loaded AI preset `{pname}`"
    if va.startswith("AI Preset:"):
        pkey = va.replace("AI Preset:", "", 1).strip()
        preset = VOXCPM2_BUILTIN_PRESETS.get(pkey)
        if preset:
            return "", preset["prompt"], int(preset["seed"]), "", f"AI Voice Preset `{pkey}` (no ref audio needed)"
    if va.startswith("Random AI Voice"):
        seed = random.randint(1000, 999999)
        return "", "a clear, natural, confident studio speaker with warm engaging tone", seed, "", f"Random AI Voice (seed `{seed}`)"
    # Default: clone cleanest 11s from uploaded video
    if source_wav and os.path.exists(source_wav):
        auto_ref = os.path.join(PROJECT_DIR, "auto_extracted_ref_clean.wav")
        out_p, note = auto_extract_best_voice_sample(source_wav, auto_ref, apply_studio_polish=studio_clean)
        return out_p, "", 42, "", note
    return "", "a clear, natural, confident studio speaker", 42, "", "Fallback AI Voice (no video audio)"


def _model_priority_choices() -> list:
    return [f"{i+1}. {m}" for i, m in enumerate(GEMINI_MGR.get_priority_list_for_ui())]


# ============================================================
# BUILD GRADIO MULTI-PAGE APPLICATION
# ============================================================
_blocks_sig = inspect.signature(gr.Blocks.__init__)
_blocks_kw = {"title": "AI Dub Studio Pro v3"}
_studio_theme = gr.themes.Base(
    primary_hue="cyan",
    neutral_hue="zinc",
    radius_size="md",
)
if "theme" in _blocks_sig.parameters:
    _blocks_kw["theme"] = _studio_theme
_VIEWPORT_HEAD = '<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0, viewport-fit=cover">'
_VIEWPORT_HEAD += r'''
<script>
(function(){
  if (window.__studioNLEInit) return;
  window.__studioNLEInit = true;
  window.__nleZoom = window.__nleZoom || 100;

  function fmt(sec){
    sec = Math.max(0, Number(sec) || 0);
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, '0');
    return String(m).padStart(2, '0') + ':' + s;
  }

  function getVideo(){
    return document.querySelector('#nle-preview-video video');
  }

  function setReactInput(el, val){
    if (!el) return;
    const proto = window.HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    if (desc && desc.set) desc.set.call(el, String(val));
    else el.value = String(val);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function syncGradioClip(cid, startSec, commitMove){
    const idInp = document.querySelector('#nle-ed-clip-id input');
    const stInp = document.querySelector('#nle-ed-start-num input');
    if (idInp) setReactInput(idInp, Math.round(cid));
    if (stInp) setReactInput(stInp, Number(startSec).toFixed(2));
    if (commitMove){
      const mvBtn = document.querySelector('#nle-btn-apply-pos');
      if (mvBtn) setTimeout(() => mvBtn.click(), 60);
    }
  }

  function updatePlayhead(sec){
    const tl = document.querySelector('.nle-stage');
    const ph = document.querySelector('.nle-playhead');
    const tc = document.querySelector('#nle-timecode');
    if (!tl) return;
    const dur = parseFloat(tl.dataset.dur || '1') || 1;
    const pps = parseFloat(tl.dataset.pps || '20') || 20;
    const clamped = Math.max(0, Math.min(dur, sec));
    if (ph) ph.style.left = (clamped * pps) + 'px';
    if (tc) tc.textContent = fmt(clamped) + ' / ' + fmt(dur);
  }

  function applyZoom(pct){
    pct = Math.max(50, Math.min(500, Math.round(Number(pct) || 100)));
    window.__nleZoom = pct;
    const tl = document.querySelector('.nle-stage');
    if (!tl) return;
    const dur = parseFloat(tl.dataset.dur || '1') || 1;
    const basePps = parseFloat(tl.dataset.basePps || '20') || 20;
    const pps = basePps * (pct / 100);
    tl.dataset.pps = pps.toFixed(4);
    const w = Math.max(720, Math.round(dur * pps));
    tl.style.width = w + 'px';

    tl.querySelectorAll('.nle-clip').forEach(el => {
      const st = parseFloat(el.dataset.start || '0') || 0;
      const dd = parseFloat(el.dataset.dur || '0.5') || 0.5;
      el.style.left = Math.round(st * pps) + 'px';
      el.style.width = Math.max(18, Math.round(dd * pps)) + 'px';
    });

    const ruler = tl.querySelector('.nle-ruler');
    if (ruler){
      const step = pps >= 55 ? 1 : (pps >= 28 ? 2 : (pps >= 12 ? 5 : 10));
      let html = '';
      for (let t = 0; t <= Math.ceil(dur); t += step){
        const x = Math.round(t * pps);
        html += '<div class="nle-tick" style="left:' + x + 'px;height:' + (t % (step * 2) === 0 ? 12 : 7) + 'px;"></div>';
        html += '<div class="nle-tick-lbl" style="left:' + (x + 3) + 'px;">' + fmt(t).replace('.0','') + '</div>';
      }
      ruler.innerHTML = html;
    }

    const lbl = document.querySelector('#nle-zoom-lbl');
    if (lbl) lbl.textContent = pct + '%';
    const sl = document.querySelector('#nle-zoom-slider');
    if (sl && String(sl.value) !== String(pct)) sl.value = String(pct);

    const v = getVideo();
    updatePlayhead(v ? v.currentTime : 0);
  }

  window.__nleZoomBy = function(delta){ applyZoom((window.__nleZoom || 100) + delta); };
  window.__nleSetZoom = function(val){ applyZoom(val); };
  window.__nleFit = function(){
    const sc = document.querySelector('.nle-scroll');
    const tl = document.querySelector('.nle-stage');
    if (!sc || !tl) return applyZoom(100);
    const dur = parseFloat(tl.dataset.dur || '1') || 1;
    const basePps = parseFloat(tl.dataset.basePps || '20') || 20;
    const targetPps = Math.max(4, (sc.clientWidth - 20) / Math.max(1, dur));
    applyZoom((targetPps / basePps) * 100);
  };

  function bindTimeline(){
    const tl = document.querySelector('.nle-stage');
    if (!tl || tl.dataset.bound === '1') return;
    tl.dataset.bound = '1';
    applyZoom(window.__nleZoom || 100);

    const ruler = tl.querySelector('.nle-ruler');
    if (ruler){
      ruler.addEventListener('pointerdown', (e) => {
        const rect = tl.getBoundingClientRect();
        const pps = parseFloat(tl.dataset.pps || '20') || 20;
        const sec = Math.max(0, (e.clientX - rect.left) / pps);
        const v = getVideo();
        if (v) v.currentTime = sec;
        updatePlayhead(sec);
      });
    }

    tl.querySelectorAll('.nle-clip').forEach(clip => {
      let dragging = false;
      let moved = false;
      let startX = 0;
      let origStart = 0;

      clip.addEventListener('pointerdown', (e) => {
        e.stopPropagation();
        dragging = true;
        moved = false;
        startX = e.clientX;
        origStart = parseFloat(clip.dataset.start || '0') || 0;
        clip.classList.add('dragging');
        clip.setPointerCapture(e.pointerId);
      });

      clip.addEventListener('pointermove', (e) => {
        if (!dragging) return;
        const dx = e.clientX - startX;
        if (Math.abs(dx) > 3) moved = true;
        const pps = parseFloat(tl.dataset.pps || '20') || 20;
        const newStart = Math.max(0, origStart + dx / pps);
        clip.style.left = Math.round(newStart * pps) + 'px';
        clip.dataset.pendingStart = newStart.toFixed(2);
        const info = document.querySelector('#nle-sel-lbl');
        if (info) info.textContent = 'Clip #' + clip.dataset.id + ' -> ' + newStart.toFixed(2) + 's';
        const v = getVideo();
        if (v) v.currentTime = newStart;
        updatePlayhead(newStart);
      });

      clip.addEventListener('pointerup', (e) => {
        if (!dragging) return;
        dragging = false;
        clip.classList.remove('dragging');
        const cid = parseInt(clip.dataset.id || '1', 10);
        const finalStart = moved ? parseFloat(clip.dataset.pendingStart || origStart) : origStart;
        clip.dataset.start = finalStart.toFixed(2);
        tl.querySelectorAll('.nle-clip').forEach(c => {
          c.style.border = c === clip ? '2px solid #F4F4F5' : '1px solid #27272C';
        });
        const v = getVideo();
        if (v) { v.currentTime = finalStart; }
        updatePlayhead(finalStart);
        const info = document.querySelector('#nle-sel-lbl');
        if (info) info.textContent = 'Selected #' + cid + ' @ ' + finalStart.toFixed(2) + 's';
        syncGradioClip(cid, finalStart, moved);
      });
    });
  }

  function bindVideo(){
    const v = getVideo();
    if (!v || v.dataset.nleBound === '1') return;
    v.dataset.nleBound = '1';
    v.addEventListener('timeupdate', () => updatePlayhead(v.currentTime));
  }

  setInterval(() => {
    bindTimeline();
    bindVideo();
  }, 500);
})();
</script>

'''

if "css" in _blocks_sig.parameters:
    _blocks_kw["css"] = CUSTOM_CSS
if "head" in _blocks_sig.parameters:
    _blocks_kw["head"] = _VIEWPORT_HEAD

with gr.Blocks(**_blocks_kw) as demo:
    # Shared Project States
    st_segments = gr.State([])
    st_source_media = gr.State("")
    st_source_wav = gr.State("")
    st_media_meta = gr.State({"has_video": False, "duration": 0.0})
    st_project_name = gr.State("")
    st_active_ref_wav = gr.State("")
    st_active_design_prompt = gr.State("")
    st_active_seed = gr.State(42)
    st_active_edge_voice = gr.State("en-US-AndrewMultilingualNeural")

    # ==========================================================
    # GLOBAL TOP BAR (Matches AI Dub Studio Pro GlobalTopBar)
    # ==========================================================
    with gr.Row(elem_classes=["topbar-wrap"]):
        with gr.Column(scale=4, min_width=220):
            gr.HTML('<div class="brand-title"><span class="brand-dot">🎬</span> AI Dub Studio Pro <span style="font-size:11px;color:#71717A;font-weight:500;">Kaggle v3</span></div>')
        with gr.Column(scale=5, min_width=240):
            with gr.Row(elem_classes=["nav-btn-row"]):
                nav_home = gr.Button("🏠 Dub Studio", size="sm")
                nav_voicelab = gr.Button("🎭 Voice Lab", size="sm")
                nav_settings = gr.Button("⚙️ Settings", size="sm")
        with gr.Column(scale=3, min_width=180):
            top_status_html = gr.HTML(f'<div class="top-badges-div" style="text-align:right;padding-top:4px;display:flex;gap:6px;justify-content:flex-end;flex-wrap:wrap;">{get_prefetch_badge_html()}{_gpu_badge_html()}</div>')

    # ==========================================================
    # PAGE 1: HOME DASHBOARD (CLEAN — NO DUPLICATE NAV BUTTONS)
    # ==========================================================
    with gr.Group(visible=True) as page_home:
        gr.HTML(
            f'<div class="hero-box"><div>'
            f'<h1>Start a Synchronized AI Dubbing Project</h1>'
            f'<p>Whisper Large-v3 + Gemini Keyframe Verify · Dual-GPU VoxCPM2 &amp; Edge TTS · Save as ZIP</p>'
            f'<div class="stat-row">'
            f'<span class="stat-pill stat-pill-cyan">Saved Voices: {len(list_saved_voice_profiles())}</span>'
            f'<span class="stat-pill">Live Verified Gemini Models: {len(GEMINI_MGR.working_models)}</span>'
            f'<span class="stat-pill">Lossless MP4 + Numbered MP3 ZIP</span>'
            f'</div></div></div>'
        )
        btn_start_new_project = gr.Button("➕ Start Dubbing Project", variant="primary", size="lg")

        with gr.Group(elem_classes=["studio-card"]):
            gr.Markdown("#### 📁 Recent Projects")
            projects_table = gr.Dataframe(value=_projects_df(), headers=PROJECTS_HEADERS, interactive=False)
            with gr.Row(elem_classes=["resume-row"]):
                resume_proj_dd = gr.Dropdown(
                    label="Select Project to Resume",
                    choices=[p["file"] for p in list_saved_projects()],
                    scale=3,
                    min_width=180,
                )
                btn_resume_proj = gr.Button("▶ Resume Project", variant="secondary", scale=1, min_width=140)
            home_status = gr.Markdown("")

    # ==========================================================
    # PAGE 2: CREATE PROJECT & MEDIA SETUP (CLEAN + COLLAPSIBLE ADVANCED)
    # ==========================================================
    with gr.Group(visible=False) as page_create:
        with gr.Row():
            btn_back_from_create = gr.Button("← Home", size="sm", scale=0, min_width=105, elem_classes=["back-btn"])
            gr.Markdown("### 🎬 New Dubbing Project")

        with gr.Row():
            with gr.Column(scale=1, elem_classes=["studio-card"]):
                media_in = gr.File(
                    label="1. Upload Video or Audio (.mp4, .mov, .mkv, .mp3, .wav)",
                    file_types=[".mp4", ".mov", ".mkv", ".webm", ".mp3", ".wav", ".m4a"],
                )
                proj_name_in = gr.Textbox(
                    label="2. Project Name (auto-generated if blank)",
                    placeholder="e.g. AI_Tools_Tutorial_EN",
                )
                with gr.Row():
                    src_lang_dd = gr.Dropdown(
                        label="Source Language",
                        choices=SOURCE_LANGUAGES,
                        value=SETTINGS_MGR.get("default_source_lang", "Bengali (Bangla)"),
                    )
                    tgt_lang_dd = gr.Dropdown(
                        label="Target Language",
                        choices=TARGET_LANGUAGES,
                        value=SETTINGS_MGR.get("default_target_lang", "English"),
                    )

            with gr.Column(scale=1, elem_classes=["studio-card"]):
                tts_engine_dd = gr.Dropdown(
                    label="3. TTS Voice Engine",
                    choices=[
                        "VoxCPM2 (Dual T4 GPU — Clone / AI Design)",
                        "Edge TTS (Official Cloud Voices — Fast Zero-GPU)",
                    ],
                    value="VoxCPM2 (Dual T4 GPU — Clone / AI Design)",
                )
                _initial_voices = get_voice_actor_choices("VoxCPM2 (Dual T4 GPU — Clone / AI Design)", SETTINGS_MGR.get("default_target_lang", "English"))
                voice_actor_dd = gr.Dropdown(
                    label="4. Dubbing Voice Actor",
                    choices=_initial_voices,
                    value=_initial_voices[0] if _initial_voices else None,
                )
                asr_mode_dd = gr.Dropdown(
                    label="5. Speech Detection Engine (runs on your Kaggle GPU — no API limit)",
                    choices=[
                        "Bangla Whisper Medium (local T4) + Gemini Verify — Default",
                        "Whisper large-v3 (local T4) + Gemini Verify",
                        "Whisper large-v3 only (local, zero API)",
                        "Groq Whisper large-v3 (cloud, 10 requests/min limit)",
                        "Gemini Direct Audio (30s chunks)",
                    ],
                    value="Bangla Whisper Medium (local T4) + Gemini Verify — Default",
                )

        with gr.Accordion("⚙️ Advanced Options (Custom Vocabulary, Reference Audio, Style)", open=False):
            with gr.Row():
                custom_vocab_in = gr.Textbox(
                    label="Custom Vocabulary / Tool & Website Names",
                    value=SETTINGS_MGR.get("default_custom_vocab", ""),
                    lines=2,
                )
                custom_ref_upload = gr.Audio(
                    label="Optional Custom Reference Voice Clip (overrides dropdown)",
                    type="filepath",
                )
            with gr.Row():
                style_dd = gr.Dropdown(
                    label="Delivery Style",
                    choices=[
                        "YouTube Pro — Confident & Natural",
                        "Tech Tutorial — Clear & Authoritative",
                        "Storytelling — Warm & Engaging",
                        "Podcast — Relaxed & Conversational",
                    ],
                    value=SETTINGS_MGR.get("default_style", "YouTube Pro — Confident & Natural"),
                )
                pause_review_chk = gr.Checkbox(
                    label="Pause at Transcript Review before generating dubbed voices",
                    value=bool(SETTINGS_MGR.get("pause_to_review", True)),
                )

        btn_start_dubbing = gr.Button("🚀 Start Dubbing Pipeline", variant="primary", size="lg")
        create_status = gr.Markdown("Upload your video or audio above, then click **Start Dubbing Pipeline**. Progress updates live right here.")

    # ==========================================================
    # PAGE 3: TRANSCRIPT REVIEW (WITH PER-LINE MODEL BADGES)
    # ==========================================================
    with gr.Group(visible=False) as page_review:
        with gr.Row():
            btn_back_to_create = gr.Button("← Setup", size="sm", scale=0, min_width=105, elem_classes=["back-btn"])
            gr.Markdown("### 📝 Transcript & Translation Review")

        review_status = gr.Markdown("")
        review_cards_html = gr.HTML(_render_review_cards_html([]))

        with gr.Accordion("✏️ Edit Lines Manually (Source / Translated / Emotion / Speed)", open=False):
            review_table = gr.Dataframe(
                value=_segments_to_df([]),
                headers=TABLE_HEADERS,
                interactive=True,
                wrap=True,
            )
            btn_apply_review_edits = gr.Button("Apply Table Edits", variant="secondary")

        with gr.Row():
            btn_generate_all_voices = gr.Button("🎙️ Generate All Dubbed Voices", variant="primary", size="lg")
        gen_status = gr.Markdown("Click the button above. The progress bar for every clip shows right here.")

        with gr.Group(elem_classes=["studio-card"]):
            gr.Markdown("### 📤 Export & Download")
            bg_vol_sl = gr.Slider(label="Original Background Audio (%)", minimum=0, maximum=40, step=1, value=float(SETTINGS_MGR.get("bg_volume_pct", 0.0)))
            autofit_chk = gr.Checkbox(label="Smart Gap-Stealing + Pitch-Safe Fit", value=True)
            lufs_chk = gr.Checkbox(label="Broadcast Normalize (-14 LUFS)", value=bool(SETTINGS_MGR.get("normalize_lufs", True)))
            with gr.Row():
                btn_render_exports = gr.Button("🎬 Render Final Video", variant="primary")
                btn_export_zip = gr.Button("🗜️ Save as ZIP Bundle", variant="secondary")
            export_status = gr.Markdown("")
            out_mp4_file = gr.File(label="Lossless MP4")
            out_wav_file = gr.File(label="Master 48kHz WAV")
            out_mp3_file = gr.File(label="Master 320k MP3")
            out_srt_file = gr.File(label="Synced Subtitles (.srt)")
            out_zip_file = gr.File(label="ZIP Bundle (Video + Numbered MP3s + Timeline JSON)")


    # ==========================================================
    # PAGE 5: VOICE LAB (CLONE + RANDOM/DESIGN + KAGGLE BACKUP)
    # ==========================================================
    with gr.Group(visible=False) as page_voicelab:
        gr.Markdown("### 🎭 Voice Lab — Clone, Design & Save Reusable Voice Actors")
        with gr.Tabs():
            with gr.Tab("🎤 Clone"):
                with gr.Row():
                    vl_clone_audio = gr.Audio(label="Upload Clean 8–15s Speech Sample", type="filepath")
                    vl_clone_name = gr.Textbox(label="Voice Actor Name", placeholder="My_Main_Voice")
                vl_clone_preview_txt = gr.Textbox(label="Preview Text", value="Hello! Welcome to AI Dub Studio Pro. This voice was cloned clearly on GPU.")
                with gr.Row():
                    btn_vl_clone_test = gr.Button("▶ Test Preview on GPU")
                    btn_vl_clone_save = gr.Button("💾 Save Cloned Voice", variant="primary")
                vl_clone_out_audio = gr.Audio(label="Preview Output", type="filepath")
                vl_clone_pack = gr.File(label="Download .voicepack.zip")
                vl_clone_status = gr.Markdown("")

            with gr.Tab("✨ Design / Random"):
                vl_design_prompt = gr.Textbox(
                    label="Describe Your Voice Actor",
                    value="a young adult male tech creator with a clear, confident, friendly voice and crisp articulation",
                    lines=2,
                )
                with gr.Row():
                    vl_design_seed = gr.Number(label="Voice Seed", value=1024, precision=0)
                    btn_vl_rand_seed = gr.Button("🎲 Random Voice Seed")
                    vl_design_name = gr.Textbox(label="Preset Name", placeholder="Custom_Studio_Host")
                vl_design_preview_txt = gr.Textbox(label="Preview Text", value="Hey everyone! Today we are exploring a fast, high-quality AI dubbing workflow.")
                with gr.Row():
                    btn_vl_design_test = gr.Button("▶ Test Preview on GPU")
                    btn_vl_design_save = gr.Button("💾 Save Designed Voice", variant="primary")
                vl_design_out_audio = gr.Audio(label="Preview Output", type="filepath")
                vl_design_pack = gr.File(label="Download .voicepack.zip")
                vl_design_status = gr.Markdown("")

            with gr.Tab("💾 Backup & Library"):
                gr.Markdown(
                    "**How Kaggle Persistence Works:** Clicking Kaggle's **Save Version → Save & Run All** does **not** keep voices made inside the live Gradio window. "
                    "Use **Backup All Voices ZIP** below, upload it once as a **private Kaggle Dataset**, and attach it to this notebook — v3 loads it automatically every time!"
                )
                vl_saved_dd = gr.Dropdown(label="Saved Voices", choices=list_saved_voice_profiles())
                with gr.Row():
                    btn_vl_refresh = gr.Button("🔄 Refresh Library")
                    btn_vl_delete = gr.Button("🗑️ Delete Selected")
                    btn_vl_backup_all = gr.Button("📦 Download All Voices Backup ZIP", variant="primary")
                vl_backup_zip_out = gr.File(label="All Voices Backup ZIP")
                vl_import_zip_in = gr.File(label="📥 Import .voicepack.zip or Backup ZIP", file_types=[".zip"])
                vl_lib_status = gr.Markdown("")

    # ==========================================================
    # PAGE 6: SETTINGS (INSTANT AUTO-SAVE — ZERO SAVE/CANCEL BUTTONS)
    # ==========================================================
    with gr.Group(visible=False) as page_settings:
        gr.Markdown("### ⚙️ Settings — Changes Auto-Save Instantly")
        with gr.Group(elem_classes=["studio-card"]):
            set_gemini_key = gr.Textbox(
                label="Gemini API Key (Auto-Saved)",
                type="password",
                value=SETTINGS_MGR.get("gemini_api_key", ""),
                placeholder="Paste your Gemini API key (or set GEMINI_API_KEY in Kaggle Secrets)",
            )
            with gr.Row():
                set_groq_key = gr.Textbox(
                    label="Groq API Key — Whisper Cloud API (Auto-Saved)",
                    type="password",
                    value=SETTINGS_MGR.get("groq_api_key", ""),
                    placeholder="Optional: gsk_...",
                    scale=4,
                )
                btn_test_groq = gr.Button("🧪 Test Groq", variant="secondary", scale=1)
            set_autosave_note = gr.Markdown("✅ All changes auto-save immediately.")
            groq_status_md = gr.Markdown("")

        with gr.Group(elem_classes=["studio-card"]):
            with gr.Row():
                gr.Markdown("#### 🤖 Working Gemini Models (Auto-Ranked Green First)")
                btn_test_models = gr.Button("🧪 Test Working Models", variant="primary")
            model_status_md = gr.Markdown(GEMINI_MGR.last_status_md)
            health_table = gr.Dataframe(
                value=GEMINI_MGR.get_health_table_rows(),
                headers=HEALTH_HEADERS,
                interactive=False,
            )
            with gr.Accordion("Advanced: Reorder Active Model Priority (Auto-Saved)", open=False):
                adv_model_dd = gr.Dropdown(
                    label="Select Model to Move",
                    choices=_model_priority_choices(),
                    value=_model_priority_choices()[0] if _model_priority_choices() else None,
                )
                with gr.Row():
                    btn_move_up = gr.Button("↑ Move Up (Higher Priority)")
                    btn_move_down = gr.Button("↓ Move Down (Lower Priority)")
                adv_order_md = gr.Markdown("Current Order: " + " → ".join(GEMINI_MGR.get_priority_list_for_ui()))

        with gr.Group(elem_classes=["studio-card"]):
            gr.Markdown("#### 🛠️ Pipeline Defaults (Auto-Saved)")
            with gr.Row():
                set_whisper_dd = gr.Dropdown(label="Default Whisper Model (heavy only — light model removed)", choices=["large-v3"], value="large-v3")
                set_chunk_sl = gr.Slider(label="Gemini Verify Chunk (sec)", minimum=15, maximum=45, step=5, value=int(SETTINGS_MGR.get("verify_chunk_sec", 25)))
                set_kf_sl = gr.Slider(label="Video Keyframes per Chunk", minimum=0, maximum=4, step=1, value=int(SETTINGS_MGR.get("keyframe_count", 2)))
            with gr.Row():
                set_clean_chk = gr.Checkbox(label="Studio Clean & Fade Reference Voice (Prevents Chirps)", value=bool(SETTINGS_MGR.get("studio_clean_ref", True)))
                set_pro_boost_chk = gr.Checkbox(label="Natural Pro Delivery Style Boost", value=bool(SETTINGS_MGR.get("pro_delivery_boost", True)))
                set_failover_chk = gr.Checkbox(label="Auto-Failover Across Working Models", value=bool(SETTINGS_MGR.get("auto_failover", True)))

    # ==========================================================
    # NAVIGATION HELPERS
    # ==========================================================
    _all_pages = [page_home, page_create, page_review, page_voicelab, page_settings]
    _page_names = ["home", "create", "review", "voicelab", "settings"]

    def _show_page(target: str):
        return [gr.update(visible=(name == target)) for name in _page_names]

    def _top_badges():
        return f'<div class="top-badges-div" style="text-align:right;padding-top:4px;display:flex;gap:6px;justify-content:flex-end;flex-wrap:wrap;">{get_prefetch_badge_html()}{_gpu_badge_html()}</div>'

    def _open_create(eng, lang):
        ch = get_voice_actor_choices(eng, lang)
        return (*_show_page("create"), gr.update(choices=ch, value=ch[0] if ch else None), _top_badges())

    nav_home.click(lambda: (*_show_page("home"), _projects_df(), gr.update(choices=[p["file"] for p in list_saved_projects()]), _top_badges()), outputs=[*_all_pages, projects_table, resume_proj_dd, top_status_html])
    nav_voicelab.click(lambda: (*_show_page("voicelab"), gr.update(choices=list_saved_voice_profiles()), _top_badges()), outputs=[*_all_pages, vl_saved_dd, top_status_html])
    nav_settings.click(lambda: (*_show_page("settings"), GEMINI_MGR.get_health_table_rows(), _top_badges()), outputs=[*_all_pages, health_table, top_status_html])
    btn_start_new_project.click(_open_create, inputs=[tts_engine_dd, tgt_lang_dd], outputs=[*_all_pages, voice_actor_dd, top_status_html])
    btn_back_from_create.click(lambda: (*_show_page("home"), _top_badges()), outputs=[*_all_pages, top_status_html])
    btn_back_to_create.click(lambda: (*_show_page("create"), _top_badges()), outputs=[*_all_pages, top_status_html])

    # Dynamic Voice Actor dropdown refresh (auto-fetches Edge TTS actors OR VoxCPM2 presets + Voice Lab!)
    def _refresh_voices(tts_eng, tgt_lang):
        choices = get_voice_actor_choices(tts_eng, tgt_lang)
        return gr.update(choices=choices, value=choices[0] if choices else None)

    tts_engine_dd.change(_refresh_voices, inputs=[tts_engine_dd, tgt_lang_dd], outputs=[voice_actor_dd])
    tgt_lang_dd.change(_refresh_voices, inputs=[tts_engine_dd, tgt_lang_dd], outputs=[voice_actor_dd])

    # Auto-save Settings bindings (zero Save/Cancel buttons!)
    def _auto_save_key(which, val):
        val = (val or "").strip()
        SETTINGS_MGR.set(which, val)
        if which == "gemini_api_key":
            GEMINI_MGR.api_key = val
            GEMINI_MGR.client = None
        return f"✅ Auto-saved at `{time.strftime('%H:%M:%S')}`"

    set_gemini_key.change(lambda v: _auto_save_key("gemini_api_key", v), inputs=[set_gemini_key], outputs=[set_autosave_note])
    set_groq_key.change(lambda v: _auto_save_key("groq_api_key", v), inputs=[set_groq_key], outputs=[set_autosave_note])
    set_whisper_dd.change(lambda v: (SETTINGS_MGR.set("whisper_model", v), "✅ Auto-saved default Whisper model.")[1], inputs=[set_whisper_dd], outputs=[set_autosave_note])
    set_chunk_sl.change(lambda v: (SETTINGS_MGR.set("verify_chunk_sec", int(v)), "✅ Auto-saved chunk length.")[1], inputs=[set_chunk_sl], outputs=[set_autosave_note])
    set_kf_sl.change(lambda v: (SETTINGS_MGR.set("keyframe_count", int(v)), "✅ Auto-saved keyframe count.")[1], inputs=[set_kf_sl], outputs=[set_autosave_note])
    set_clean_chk.change(lambda v: (SETTINGS_MGR.set("studio_clean_ref", bool(v)), "✅ Auto-saved voice cleanup preference.")[1], inputs=[set_clean_chk], outputs=[set_autosave_note])
    set_pro_boost_chk.change(lambda v: (SETTINGS_MGR.set("pro_delivery_boost", bool(v)), "✅ Auto-saved pro style boost.")[1], inputs=[set_pro_boost_chk], outputs=[set_autosave_note])
    set_failover_chk.change(lambda v: (SETTINGS_MGR.set("auto_failover", bool(v)), "✅ Auto-saved auto-failover.")[1], inputs=[set_failover_chk], outputs=[set_autosave_note])

    def _on_test_models(key, progress=gr.Progress()):
        res = GEMINI_MGR.scan_working_models(key, progress_cb=lambda p, d: progress(p, desc=d))
        ch = _model_priority_choices()
        return res["status_md"], res["rows"], gr.update(choices=ch, value=ch[0] if ch else None), "Current Order: " + " → ".join(GEMINI_MGR.get_priority_list_for_ui())

    btn_test_models.click(_on_test_models, inputs=[set_gemini_key], outputs=[model_status_md, health_table, adv_model_dd, adv_order_md])
    btn_test_groq.click(lambda k: test_groq_api_key(k)[1], inputs=[set_groq_key], outputs=[groq_status_md])

    def _move_prio(sel, direction):
        if not sel:
            return gr.update(), "Current Order: " + " → ".join(GEMINI_MGR.get_priority_list_for_ui()), GEMINI_MGR.get_health_table_rows()
        mid = sel.split(". ", 1)[-1].strip()
        new_order = GEMINI_MGR.move_model_priority(mid, direction)
        ch = [f"{i+1}. {m}" for i, m in enumerate(new_order)]
        new_sel = next((c for c in ch if c.endswith(f". {mid}")), ch[0] if ch else None)
        return gr.update(choices=ch, value=new_sel), "✅ Auto-saved Order: " + " → ".join(new_order), GEMINI_MGR.get_health_table_rows()

    btn_move_up.click(lambda s: _move_prio(s, -1), inputs=[adv_model_dd], outputs=[adv_model_dd, adv_order_md, health_table])
    btn_move_down.click(lambda s: _move_prio(s, +1), inputs=[adv_model_dd], outputs=[adv_model_dd, adv_order_md, health_table])

    # ==========================================================
    # RESUME PROJECT FROM HOME
    # ==========================================================
    def _handle_resume(fname):
        if not fname:
            return (*_show_page("home"), [], "", "", {"has_video": False, "duration": 0.0}, "", _render_review_cards_html([]), _segments_to_df([]), "Select a project first.", _top_badges())
        data = load_project_snapshot(fname)
        if not data:
            return (*_show_page("home"), [], "", "", {"has_video": False, "duration": 0.0}, "", _render_review_cards_html([]), _segments_to_df([]), "Project file missing.", _top_badges())
        segs = data.get("segments", [])
        meta = data.get("media_meta", {"has_video": False, "duration": 0.0})
        return (
            *_show_page("review"),
            segs, data.get("source_media", ""), data.get("source_wav", ""), meta, data.get("name", ""),
            _render_review_cards_html(segs), _segments_to_df(segs),
            f"✅ Resumed **{data.get('name', fname)}** ({len(segs)} lines). Use the buttons below.",
            _top_badges(),
        )

    btn_resume_proj.click(
        _handle_resume,
        inputs=[resume_proj_dd],
        outputs=[*_all_pages, st_segments, st_source_media, st_source_wav, st_media_meta, st_project_name, review_cards_html, review_table, home_status, top_status_html],
    )

    # ==========================================================
    # START DUBBING PIPELINE (EXTRACT -> ASR -> VERIFY -> TRANSLATE -> OPTIONAL DUB)
    # ==========================================================
    def _handle_start_dubbing(
        p_name, media_file, src_lang, tgt_lang, asr_mode, vocab_txt,
        tts_eng, voice_actor, custom_ref, style_preset, pause_review,
        progress=gr.Progress(),
    ):
        def _stay_update(status_md: str):
            return (
                *_show_page("create"),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(),
                _top_badges(), status_md,
            )

        if not media_file:
            yield _stay_update("⚠️ **Please upload a video or audio file first.**")
            return

        proj_title = (p_name or "").strip() or f"Project_{time.strftime('%Y%m%d_%H%M')}"
        media_path = media_file if isinstance(media_file, str) else media_file.name
        vocab_list = [v.strip() for v in (vocab_txt or "").split(",") if v.strip()]
        studio_clean = bool(SETTINGS_MGR.get("studio_clean_ref", True))
        pro_boost = bool(SETTINGS_MGR.get("pro_delivery_boost", True))
        auto_fo = bool(SETTINGS_MGR.get("auto_failover", True))
        chunk_s = int(SETTINGS_MGR.get("verify_chunk_sec", 25))
        kf_n = int(SETTINGS_MGR.get("keyframe_count", 2))

        try:
            yield _stay_update("⏳ **[1/5]** Extracting 48kHz audio from your media...")
            progress(0.06, desc="Extracting 48kHz audio...")
            wav_path, meta = extract_source_audio(media_path)

            yield _stay_update(f"⏳ **[2/5]** Audio ready (`{meta['duration']:.1f}s`). Preparing voice actor...")
            progress(0.14, desc="Preparing selected voice actor...")
            ref_w, design_p, base_seed, edge_v, v_note = _resolve_voice_selection(tts_eng, voice_actor, custom_ref, wav_path, studio_clean)

            # Layer 1 ASR
            notes = [f"🎤 **Voice:** {v_note}"]
            def _gemini_fix_names(tag: str):
                """Layer 2 + 3: Gemini audio + keyframe check of the transcript."""
                if not SETTINGS_MGR.get("gemini_api_key"):
                    notes.append("ℹ️ Add Gemini API key in Settings to enable Keyframe Brand Verification.")
                    return segs
                yield_msg = _stay_update(f"⏳ **[3/5]** {tag} done (`{len(segs)} lines`). Checking tool/brand names with **Gemini + keyframes**...")
                yield yield_msg
                try:
                    segs2, v_msg = GEMINI_MGR.verify_segments_with_audio_and_keyframes(
                        segs, wav_path, media_path, src_lang, vocab_list,
                        chunk_sec=chunk_s, keyframe_count=kf_n, timeout_sec=45.0,
                        progress_cb=lambda p, d: progress(0.45 + 0.25 * p, desc=d),
                    )
                    notes.append(v_msg)
                    return segs2
                except Exception as ve:
                    notes.append(f"⚠️ Gemini verify skipped ({str(ve)[:90]}) — kept the local transcript.")
                    return segs

            if asr_mode.startswith("Bangla Whisper"):
                # DEFAULT: fine-tuned Bangla Whisper medium on the local T4. No API limit.
                yield _stay_update("⏳ **[3/5]** Bangla Whisper medium is listening on the local GPU (first run downloads ~1.5 GB)...")
                progress(0.22, desc="Bangla fine-tuned Whisper medium on the local GPU...")
                segs, w_msg = transcribe_bangla_first(wav_path, source_lang=src_lang, custom_vocab=vocab_list)
                notes.append(w_msg)
                yield _stay_update(f"⏳ **[3/5]** Bangla model done (`{len(segs)} lines`)...")
                segs = yield from _gemini_fix_names("Bangla model")
            elif "only" in asr_mode.lower():
                yield _stay_update("⏳ **[3/5]** Running local **faster-whisper `large-v3`** (zero API)...")
                progress(0.25, desc="Running local faster-whisper large-v3...")
                segs, w_msg = transcribe_offline_whisper(wav_path, model_size="large-v3", source_lang=src_lang, custom_vocab=vocab_list)
                notes.append(w_msg)
            elif asr_mode.startswith("Whisper large-v3"):
                yield _stay_update("⏳ **[3/5]** Running local **faster-whisper `large-v3`**...")
                progress(0.22, desc="Running local faster-whisper large-v3...")
                segs, w_msg = transcribe_offline_whisper(wav_path, model_size="large-v3", source_lang=src_lang, custom_vocab=vocab_list)
                notes.append(w_msg)
                segs = yield from _gemini_fix_names("Whisper")
            elif "Groq" in asr_mode:
                segs = None
                _groq_key = (SETTINGS_MGR.get("groq_api_key", "") or DEFAULT_GROQ_API_KEY or "").strip()
                if _groq_key:
                    yield _stay_update("⏳ **[3/5]** Running **Groq Whisper (`whisper-large-v3`)**...")
                    progress(0.25, desc="Calling Groq Whisper...")
                    try:
                        segs, g_msg = transcribe_groq_whisper_backup(wav_path, src_lang, vocab_list, _groq_key)
                        notes.append(g_msg)
                    except Exception as ge:
                        notes.append(f"⚠️ Groq failed (`{str(ge)[:110]}`) → falling back to local Whisper **large-v3**.")
                        segs = None
                else:
                    notes.append("⚠️ No Groq key found → using local Whisper **large-v3**.")

                # AUTOMATIC FALLBACK: any Groq problem (key, quota, network) goes local, heavy model.
                if not segs:
                    yield _stay_update("⏳ **[3/5]** Local **faster-whisper `large-v3`** is taking over...")
                    progress(0.30, desc="Running local faster-whisper large-v3 (fallback)...")
                    segs, w_msg = transcribe_offline_whisper(wav_path, model_size="large-v3", source_lang=src_lang, custom_vocab=vocab_list)
                    notes.append(w_msg)
                if SETTINGS_MGR.get("gemini_api_key"):
                    yield _stay_update(f"⏳ **[3/5]** Groq done (`{len(segs)} lines`). Fixing spellings & tool names with **Gemini + keyframes**...")
                    try:
                        segs, v_msg = GEMINI_MGR.verify_segments_with_audio_and_keyframes(
                            segs, wav_path, media_path, src_lang, vocab_list,
                            chunk_sec=chunk_s, keyframe_count=kf_n, timeout_sec=45.0,
                            progress_cb=lambda p, d: progress(0.45 + 0.25 * p, desc=d),
                        )
                        notes.append(v_msg)
                    except Exception as ve:
                        notes.append(f"⚠️ Gemini verify skipped ({str(ve)[:90]}) — kept Groq transcript.")
            else:
                yield _stay_update("⏳ **[3/5]** Transcribing with **Gemini Direct Audio (30s chunks)**...")
                segs, d_msg = GEMINI_MGR.transcribe_direct_gemini(
                    wav_path, src_lang, vocab_list, chunk_sec=30,
                    progress_cb=lambda p, d: progress(0.22 + 0.45 * p, desc=d),
                )
                notes.append(d_msg)

            for s in segs:
                s["seed"] = int(base_seed)

            # Translate (skip API call when source and target language are the same!)
            src_base = (src_lang or "").split("(")[0].strip().lower()
            tgt_base = (tgt_lang or "").split("(")[0].strip().lower()
            if src_base and src_base == tgt_base:
                for s in segs:
                    s["translated"] = s.get("bangla", "")
                notes.append(f"ℹ️ Source & Target are both **{tgt_lang}** — kept cleaned transcript as dubbing script.")
            elif SETTINGS_MGR.get("gemini_api_key"):
                yield _stay_update(f"⏳ **[4/5]** Translating **{len(segs)} lines** to **{tgt_lang}**...")
                progress(0.72, desc=f"Translating {len(segs)} lines to {tgt_lang}...")
                segs, t_msg = GEMINI_MGR.translate_segments_auto(
                    segs, source_lang=src_lang, target_lang=tgt_lang, style_preset=style_preset,
                    auto_failover=auto_fo, timeout_sec=45.0, custom_vocab=vocab_list,
                    progress_cb=lambda p, d: progress(0.72 + 0.14 * p, desc=d),
                )
                notes.append(t_msg)
            else:
                for s in segs:
                    if not s.get("translated"):
                        s["translated"] = s.get("bangla", "")
                notes.append("ℹ️ Add Gemini API key in Settings to enable automatic translation.")

            save_project_snapshot(proj_title, media_path, wav_path, meta, segs, src_lang, tgt_lang, tts_eng, voice_actor)
            choices = _clip_choices(segs)

            if pause_review:
                yield (
                    *_show_page("review"),
                    segs, media_path, wav_path, meta, proj_title, ref_w, design_p, base_seed, edge_v,
                    "\n\n".join(notes), _render_review_cards_html(segs), _segments_to_df(segs),
                    _top_badges(), f"✅ Ready! Review the {len(segs)} lines, then click **Generate All Dubbed Voices**.",
                )
                return

            # Auto-dub immediately when Pause-to-Review is unchecked
            yield _stay_update(f"⏳ **[5/5]** Generating dubbed voices for **{len(segs)} clips** via **{tts_eng.split('(')[0].strip()}**...")
            if "Edge TTS" in tts_eng:
                segs, dub_msg = dub_all_clips_edge_tts(segs, edge_v, progress_cb=lambda p, d: progress(0.86 + 0.13 * p, desc=d))
            else:
                segs, dub_msg = dub_all_clips_voxcpm(
                    segs, ref_wav_path=ref_w, design_prompt=design_p,
                    use_controllable=True, pro_delivery_boost=pro_boost,
                    studio_clean_ref=studio_clean, base_seed=base_seed,
                    use_dual_gpu=True, progress_cb=lambda p, d: progress(0.86 + 0.13 * p, desc=d),
                )
            notes.append(dub_msg)
            save_project_snapshot(proj_title, media_path, wav_path, meta, segs, src_lang, tgt_lang, tts_eng, voice_actor)
            yield (
                *_show_page("review"),
                segs, media_path, wav_path, meta, proj_title, ref_w, design_p, base_seed, edge_v,
                "\n\n".join(notes), _render_review_cards_html(segs), _segments_to_df(segs),
                _top_badges(), "✅ Dubbing finished! Click **Render Final Video** below.",
            )
        except Exception as e:
            yield _stay_update(f"❌ **Pipeline Error:** `{str(e)[:260]}`")

    btn_start_dubbing.click(
        _handle_start_dubbing,
        inputs=[
            proj_name_in, media_in, src_lang_dd, tgt_lang_dd, asr_mode_dd, custom_vocab_in,
            tts_engine_dd, voice_actor_dd, custom_ref_upload, style_dd, pause_review_chk,
        ],
        outputs=[
            *_all_pages, st_segments, st_source_media, st_source_wav, st_media_meta, st_project_name,
            st_active_ref_wav, st_active_design_prompt, st_active_seed, st_active_edge_voice,
            review_status, review_cards_html, review_table, top_status_html, create_status,
        ],
    )

    # Apply edits inside Review Table
    def _apply_review_table(tbl, segs):
        upd = _sync_df_into_segments(tbl, segs)
        return upd, _render_review_cards_html(upd), f"✅ Applied edits for **{len(upd)} lines**."

    btn_apply_review_edits.click(_apply_review_table, inputs=[review_table, st_segments], outputs=[st_segments, review_cards_html, review_status])

    # Generate All Dubbed Voices — progress shows right under the button
    def _handle_generate_all(segs, tts_eng, ref_w, design_p, base_seed, edge_v, src_media, src_wav, meta, p_name, src_l, tgt_l, voice_a, progress=gr.Progress()):
        import threading
        if not segs:
            raise gr.Error("No segments to dub!")
        total = len(segs)
        box = {"msg": f"⏳ **Starting** — generating {total} dubbed clips...", "done": False, "out": None, "err": None}

        def _cb(p, d):
            try:
                pct = max(0, min(100, int(float(p) * 100)))
            except Exception:
                pct = 0
            box["msg"] = f"⏳ **{pct}%** · {d}  ·  clip progress for **{total}** lines"
            try:
                progress(float(p), desc=str(d))
            except Exception:
                pass

        def _work():
            try:
                if "Edge TTS" in (tts_eng or ""):
                    s2, m2 = dub_all_clips_edge_tts(segs, edge_v, progress_cb=_cb)
                else:
                    s2, m2 = dub_all_clips_voxcpm(
                        segs, ref_wav_path=ref_w, design_prompt=design_p,
                        use_controllable=True, pro_delivery_boost=bool(SETTINGS_MGR.get("pro_delivery_boost", True)),
                        studio_clean_ref=bool(SETTINGS_MGR.get("studio_clean_ref", True)),
                        base_seed=int(base_seed), use_dual_gpu=True,
                        progress_cb=_cb,
                    )
                box["out"] = (s2, m2)
            except Exception as e:
                box["err"] = str(e)
            finally:
                box["done"] = True

        threading.Thread(target=_work, daemon=True).start()
        while not box["done"]:
            yield gr.update(), box["msg"], _top_badges()
            time.sleep(1.0)
        if box["err"]:
            yield gr.update(), f"❌ **Voice generation failed:** `{box['err'][:240]}`", _top_badges()
            return
        segs, msg = box["out"]
        save_project_snapshot(p_name, src_media, src_wav, meta, segs, src_l, tgt_l, tts_eng, voice_a)
        yield segs, f"✅ {msg}\n\n**Next:** set the export options below and click **Render Final Video**, then **Save as ZIP Bundle**.", _top_badges()

    btn_generate_all_voices.click(
        _handle_generate_all,
        inputs=[st_segments, tts_engine_dd, st_active_ref_wav, st_active_design_prompt, st_active_seed, st_active_edge_voice, st_source_media, st_source_wav, st_media_meta, st_project_name, src_lang_dd, tgt_lang_dd, voice_actor_dd],
        outputs=[st_segments, gen_status, top_status_html],
    )


    # Render Final Exports & Save as ZIP
    def _do_render(src_media, src_wav, meta, segs, bg_v, autofit, norm_l, tgt_lang, progress=gr.Progress()):
        if not segs:
            raise gr.Error("Nothing to export yet!")

        def _render_once():
            progress(0.25, desc="Mixing master timeline with smart gap-stealing...")
            return render_final_exports(src_media, src_wav, meta, segs, bg_volume_pct=bg_v, auto_fit_overlap=autofit, normalize_lufs=norm_l)

        res = _render_once()
        msg = "✅ Exported **Lossless MP4**, **48kHz WAV**, **320k MP3**, and **SRT**!"

        # ======================================================
        # FINAL DOUBLE CHECK — Whisper listens, Gemini reviews, one repair pass
        # ======================================================
        checks = []
        try:
            progress(0.80, desc="Final check 1/2: listening to the dubbed mix with Whisper large-v3...")
            audit = audit_final_render(res["wav"], segs, target_lang=tgt_lang)
            checks.append("#### 🔍 Final check 1/2 — local Whisper large-v3 listens to the mix")
            checks.append(audit["md"])

            fixes = {int(f.get("id", 0) or 0): float(f.get("new_start", 0.0)) for f in (audit.get("fixes") or [])}
            if fixes:
                changed = 0
                for s in segs:
                    sid = int(s.get("id", 0) or 0)
                    if sid in fixes and abs(float(fixes[sid]) - float(s.get("start", 0.0))) > 0.05:
                        s["start"] = round(fixes[sid], 3)
                        changed += 1
                if changed:
                    progress(0.90, desc=f"Moving {changed} shifted line(s) and rendering again...")
                    res = _render_once()
                    audit = audit_final_render(res["wav"], segs, target_lang=tgt_lang)
                    checks.append(f"↪ Repaired **{changed}** shifted line(s), rendered again, then listened again.")
                    checks.append("#### 🔍 Final check 2/2 — Whisper re-check after repair")
                    checks.append(audit["md"])
            else:
                checks.append("✅ No timing repair was needed.")

            if (SETTINGS_MGR.get("gemini_api_key") or GEMINI_MGR.api_key) and audit.get("items"):
                progress(0.96, desc="Gemini final review of the timing report...")
                _ok_g, g_md = GEMINI_MGR.review_dub_timing(audit.get("items") or [], target_lang=tgt_lang)
                checks.append("#### 🧠 Gemini final review")
                checks.append(g_md)
        except Exception as _ce:
            checks.append(f"⚠️ Final check could not finish: `{str(_ce)[:160]}`")

        # SPEED FIX: also put the files in a flat folder under /kaggle/working.
        # The notebook Output tab then serves them at full Kaggle speed, not through the slow share link.
        try:
            _dl_dir = "/kaggle/working/StudioDub_Downloads" if os.path.exists("/kaggle/working") else os.path.join(WORK_DIR, "downloads")
            os.makedirs(_dl_dir, exist_ok=True)
            for _k in ("mp4", "wav", "mp3", "srt"):
                _p = res.get(_k)
                if _p and os.path.exists(_p):
                    shutil.copy2(_p, os.path.join(_dl_dir, os.path.basename(_p)))
            msg += (f"\n\n\u26a1 **Fast download:** open the notebook **Output** tab and open `StudioDub_Downloads/`. "
                    "Downloading there is much faster than on this page.")
        except Exception as _cperr:
            msg += f"\n\n⚠️ Could not copy to the Output folder: {str(_cperr)[:90]}"

        msg += "\n\n" + "\n".join(checks)
        return msg, res["mp4"], res["wav"], res["mp3"], res["srt"], segs

    btn_render_exports.click(
        _do_render,
        inputs=[st_source_media, st_source_wav, st_media_meta, st_segments, bg_vol_sl, autofit_chk, lufs_chk, tgt_lang_dd],
        outputs=[export_status, out_mp4_file, out_wav_file, out_mp3_file, out_srt_file, st_segments],
    )

    def _do_zip(src_media, segs, p_name, progress=gr.Progress()):
        if not segs:
            raise gr.Error("Nothing to zip yet!")
        progress(0.25, desc="Packaging original video + numbered dialogue MP3s into ZIP...")
        zp = export_bundle_as_zip(src_media, segs, p_name)
        try:
            _dl_dir = "/kaggle/working/StudioDub_Downloads" if os.path.exists("/kaggle/working") else os.path.join(WORK_DIR, "downloads")
            os.makedirs(_dl_dir, exist_ok=True)
            shutil.copy2(zp, os.path.join(_dl_dir, os.path.basename(zp)))
        except Exception:
            pass
        return (
            f"✅ **ZIP ready!** `{os.path.getsize(zp)/(1024*1024):.1f} MB` — original video + "
            "`1. <dialogue>.mp3, 2. <dialogue>.mp3 ...` + `project_state.json` (start/end times, text, clip names). "
            "Import this ZIP into your own editing software. It is also in the notebook **Output** tab under `StudioDub_Downloads/`.",
            zp,
        )

    btn_export_zip.click(_do_zip, inputs=[st_source_media, st_segments, st_project_name], outputs=[export_status, out_zip_file])

    # ==========================================================
    # VOICE LAB HANDLERS
    # ==========================================================
    def _vl_save_clone(audio_p, name):
        if not audio_p:
            return None, gr.update(), "⚠️ Upload a speech sample first."
        try:
            sn, zp = save_voice_profile(name, mode="clone", ref_wav_path=audio_p)
            return zp, gr.update(choices=list_saved_voice_profiles(), value=sn), f"✅ Saved cloned voice **`{sn}`**!"
        except Exception as e:
            return None, gr.update(), f"❌ Save failed: {str(e)[:120]}"

    def _vl_save_design(prompt, seed, name):
        try:
            sn, zp = save_voice_profile(name, mode="design", design_prompt=prompt, base_seed=int(seed))
            return zp, gr.update(choices=list_saved_voice_profiles(), value=sn), f"✅ Saved AI Voice Preset **`{sn}`**!"
        except Exception as e:
            return None, gr.update(), f"❌ Save failed: {str(e)[:120]}"

    def _vl_delete(name):
        if not name:
            return gr.update(), "⚠️ Select a saved voice first."
        delete_voice_profile(name)
        return gr.update(choices=list_saved_voice_profiles()), f"🗑️ Deleted `{name}`."

    def _vl_backup_all():
        z = export_all_voices_backup_zip()
        if not z:
            return None, "⚠️ No saved voices yet."
        return z, "✅ Backup ZIP ready! Upload it once as a **private Kaggle Dataset** and attach it to this notebook."

    def _vl_import_zip(file_obj):
        if not file_obj:
            return gr.update(), ""
        fpath = file_obj if isinstance(file_obj, str) else file_obj.name
        try:
            imp, msg = import_voice_profile_zip(fpath)
            return gr.update(choices=list_saved_voice_profiles(), value=imp[0]), msg
        except Exception as e:
            return gr.update(), f"❌ Import failed: {str(e)[:140]}"

    btn_vl_clone_test.click(lambda a, t: generate_voice_lab_preview(t, "clone", "", a, 42), inputs=[vl_clone_audio, vl_clone_preview_txt], outputs=[vl_clone_out_audio, vl_clone_status])
    btn_vl_clone_save.click(_vl_save_clone, inputs=[vl_clone_audio, vl_clone_name], outputs=[vl_clone_pack, vl_saved_dd, vl_clone_status])

    btn_vl_rand_seed.click(lambda: random.randint(1000, 999999), outputs=[vl_design_seed])
    btn_vl_design_test.click(lambda p, s, t: generate_voice_lab_preview(t, "design", p, "", int(s)), inputs=[vl_design_prompt, vl_design_seed, vl_design_preview_txt], outputs=[vl_design_out_audio, vl_design_status])
    btn_vl_design_save.click(_vl_save_design, inputs=[vl_design_prompt, vl_design_seed, vl_design_name], outputs=[vl_design_pack, vl_saved_dd, vl_design_status])

    btn_vl_refresh.click(lambda: gr.update(choices=list_saved_voice_profiles()), outputs=[vl_saved_dd])
    btn_vl_delete.click(_vl_delete, inputs=[vl_saved_dd], outputs=[vl_saved_dd, vl_lib_status])
    btn_vl_backup_all.click(_vl_backup_all, outputs=[vl_backup_zip_out, vl_lib_status])
    vl_import_zip_in.change(_vl_import_zip, inputs=[vl_import_zip_in], outputs=[vl_saved_dd, vl_lib_status])

# Launch (Gradio 4/5/6 safe + allowed_paths prevents local audio playback errors!)
# Clean up any previous Gradio server on re-run to avoid leaking CPU/GPU RAM
try:
    gr.close_all()
except Exception:
    pass

_NLE_JS_FN = r"""() => {
(function(){
  if (window.__studioNLEInit) return;
  window.__studioNLEInit = true;
  window.__nleZoom = window.__nleZoom || 100;

  function fmt(sec){
    sec = Math.max(0, Number(sec) || 0);
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, '0');
    return String(m).padStart(2, '0') + ':' + s;
  }

  function getVideo(){
    return document.querySelector('#nle-preview-video video');
  }

  function setReactInput(el, val){
    if (!el) return;
    const proto = window.HTMLInputElement.prototype;
    const desc = Object.getOwnPropertyDescriptor(proto, 'value');
    if (desc && desc.set) desc.set.call(el, String(val));
    else el.value = String(val);
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function syncGradioClip(cid, startSec, commitMove){
    const idInp = document.querySelector('#nle-ed-clip-id input');
    const stInp = document.querySelector('#nle-ed-start-num input');
    if (idInp) setReactInput(idInp, Math.round(cid));
    if (stInp) setReactInput(stInp, Number(startSec).toFixed(2));
    if (commitMove){
      const mvBtn = document.querySelector('#nle-btn-apply-pos');
      if (mvBtn) setTimeout(() => mvBtn.click(), 60);
    }
  }

  function updatePlayhead(sec){
    const tl = document.querySelector('.nle-stage');
    const ph = document.querySelector('.nle-playhead');
    const tc = document.querySelector('#nle-timecode');
    if (!tl) return;
    const dur = parseFloat(tl.dataset.dur || '1') || 1;
    const pps = parseFloat(tl.dataset.pps || '20') || 20;
    const clamped = Math.max(0, Math.min(dur, sec));
    if (ph) ph.style.left = (clamped * pps) + 'px';
    if (tc) tc.textContent = fmt(clamped) + ' / ' + fmt(dur);
  }

  function applyZoom(pct){
    pct = Math.max(50, Math.min(500, Math.round(Number(pct) || 100)));
    window.__nleZoom = pct;
    const tl = document.querySelector('.nle-stage');
    if (!tl) return;
    const dur = parseFloat(tl.dataset.dur || '1') || 1;
    const basePps = parseFloat(tl.dataset.basePps || '20') || 20;
    const pps = basePps * (pct / 100);
    tl.dataset.pps = pps.toFixed(4);
    const w = Math.max(720, Math.round(dur * pps));
    tl.style.width = w + 'px';

    tl.querySelectorAll('.nle-clip').forEach(el => {
      const st = parseFloat(el.dataset.start || '0') || 0;
      const dd = parseFloat(el.dataset.dur || '0.5') || 0.5;
      el.style.left = Math.round(st * pps) + 'px';
      el.style.width = Math.max(18, Math.round(dd * pps)) + 'px';
    });

    const ruler = tl.querySelector('.nle-ruler');
    if (ruler){
      const step = pps >= 55 ? 1 : (pps >= 28 ? 2 : (pps >= 12 ? 5 : 10));
      let html = '';
      for (let t = 0; t <= Math.ceil(dur); t += step){
        const x = Math.round(t * pps);
        html += '<div class="nle-tick" style="left:' + x + 'px;height:' + (t % (step * 2) === 0 ? 12 : 7) + 'px;"></div>';
        html += '<div class="nle-tick-lbl" style="left:' + (x + 3) + 'px;">' + fmt(t).replace('.0','') + '</div>';
      }
      ruler.innerHTML = html;
    }

    const lbl = document.querySelector('#nle-zoom-lbl');
    if (lbl) lbl.textContent = pct + '%';
    const sl = document.querySelector('#nle-zoom-slider');
    if (sl && String(sl.value) !== String(pct)) sl.value = String(pct);

    const v = getVideo();
    updatePlayhead(v ? v.currentTime : 0);
  }

  window.__nleZoomBy = function(delta){ applyZoom((window.__nleZoom || 100) + delta); };
  window.__nleSetZoom = function(val){ applyZoom(val); };
  window.__nleFit = function(){
    const sc = document.querySelector('.nle-scroll');
    const tl = document.querySelector('.nle-stage');
    if (!sc || !tl) return applyZoom(100);
    const dur = parseFloat(tl.dataset.dur || '1') || 1;
    const basePps = parseFloat(tl.dataset.basePps || '20') || 20;
    const targetPps = Math.max(4, (sc.clientWidth - 20) / Math.max(1, dur));
    applyZoom((targetPps / basePps) * 100);
  };

  function bindTimeline(){
    const tl = document.querySelector('.nle-stage');
    if (!tl || tl.dataset.bound === '1') return;
    tl.dataset.bound = '1';
    applyZoom(window.__nleZoom || 100);

    const ruler = tl.querySelector('.nle-ruler');
    if (ruler){
      ruler.addEventListener('pointerdown', (e) => {
        const rect = tl.getBoundingClientRect();
        const pps = parseFloat(tl.dataset.pps || '20') || 20;
        const sec = Math.max(0, (e.clientX - rect.left) / pps);
        const v = getVideo();
        if (v) v.currentTime = sec;
        updatePlayhead(sec);
      });
    }

    tl.querySelectorAll('.nle-clip').forEach(clip => {
      let dragging = false;
      let moved = false;
      let startX = 0;
      let origStart = 0;

      clip.addEventListener('pointerdown', (e) => {
        e.stopPropagation();
        dragging = true;
        moved = false;
        startX = e.clientX;
        origStart = parseFloat(clip.dataset.start || '0') || 0;
        clip.classList.add('dragging');
        clip.setPointerCapture(e.pointerId);
      });

      clip.addEventListener('pointermove', (e) => {
        if (!dragging) return;
        const dx = e.clientX - startX;
        if (Math.abs(dx) > 3) moved = true;
        const pps = parseFloat(tl.dataset.pps || '20') || 20;
        const newStart = Math.max(0, origStart + dx / pps);
        clip.style.left = Math.round(newStart * pps) + 'px';
        clip.dataset.pendingStart = newStart.toFixed(2);
        const info = document.querySelector('#nle-sel-lbl');
        if (info) info.textContent = 'Clip #' + clip.dataset.id + ' -> ' + newStart.toFixed(2) + 's';
        const v = getVideo();
        if (v) v.currentTime = newStart;
        updatePlayhead(newStart);
      });

      clip.addEventListener('pointerup', (e) => {
        if (!dragging) return;
        dragging = false;
        clip.classList.remove('dragging');
        const cid = parseInt(clip.dataset.id || '1', 10);
        const finalStart = moved ? parseFloat(clip.dataset.pendingStart || origStart) : origStart;
        clip.dataset.start = finalStart.toFixed(2);
        tl.querySelectorAll('.nle-clip').forEach(c => {
          c.style.border = c === clip ? '2px solid #F4F4F5' : '1px solid #27272C';
        });
        const v = getVideo();
        if (v) { v.currentTime = finalStart; }
        updatePlayhead(finalStart);
        const info = document.querySelector('#nle-sel-lbl');
        if (info) info.textContent = 'Selected #' + cid + ' @ ' + finalStart.toFixed(2) + 's';
        syncGradioClip(cid, finalStart, moved);
      });
    });
  }

  function bindVideo(){
    const v = getVideo();
    if (!v || v.dataset.nleBound === '1') return;
    v.dataset.nleBound = '1';
    v.addEventListener('timeupdate', () => updatePlayhead(v.currentTime));
  }

  setInterval(() => {
    bindTimeline();
    bindVideo();
  }, 500);
})();
}"""
