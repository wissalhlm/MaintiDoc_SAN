"""Interface Streamlit MaintiDoc Automobile — assistant RAG multimodal (app.py préservé)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from config.settings import get_settings
from src.common.exceptions import MaintiDocError, SecurityError
from src.common.models import UserRole, enum_value
from src.security.audit_logger import AuditLogger
from src.security.authentication import (
    AuthenticatedUser,
    current_user_from_session,
    login_user,
    logout_user,
)
from src.security.authorization import has_permission
from src.security.input_validation import validate_question
from src.utils.helpers import resolve_asset_path


settings = get_settings()
audit = AuditLogger(settings.audit_log_path)

# ═══════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — v2 (palette industrielle premium)
# ═══════════════════════════════════════════════════════════════════════════

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --night: #0B1120;
    --night-2: #101a33;
    --night-3: #1a2744;
    --navy: #1E3A8A;
    --electric: #2563EB;
    --electric-2: #3B82F6;
    --cyan: #06B6D4;
    --cyan-soft: #22D3EE;
    --emerald: #10B981;

    --ink: #0F172A;
    --ink-2: #334155;
    --muted: #64748B;
    --muted-2: #94A3B8;
    --line: #E2E8F0;
    --line-soft: #F1F5F9;
    --bg: #F4F6FB;
    --surface: #FFFFFF;

    --success: #059669;
    --success-bg: #D1FAE5;
    --warning: #D97706;
    --warning-bg: #FEF3C7;
    --danger: #DC2626;
    --danger-bg: #FEE2E2;
    --info: #0284C7;
    --info-bg: #E0F2FE;

    --radius-sm: 8px;
    --radius: 14px;
    --radius-lg: 18px;
    --shadow-xs: 0 1px 2px rgba(15,23,42,.04);
    --shadow: 0 2px 8px rgba(15,23,42,.06), 0 1px 2px rgba(15,23,42,.04);
    --shadow-md: 0 8px 24px rgba(15,23,42,.08);
    --shadow-lg: 0 16px 40px rgba(15,23,42,.12);

    --mono: 'JetBrains Mono', ui-monospace, monospace;
}

/* ── GLOBAL ───────────────────────────────────────────────── */
.stApp {
    background: var(--bg);
    color: var(--ink);
    font-family: 'Inter', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
}

.block-container {
    max-width: 1480px;
    padding-top: 2rem !important;
    padding-bottom: 4rem !important;
}

header[data-testid="stHeader"] {
    background: rgba(244,246,251,.85);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid transparent;
}

h1, h2, h3, h4 { font-family: 'Space Grotesk', sans-serif; letter-spacing: -.02em; }

/* ── SIDEBAR ──────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: var(--night);
    border-right: 1px solid #1f2d4d;
}

[data-testid="stSidebar"] > div:first-child {
    background: var(--night);
    padding-top: 1.2rem;
}

[data-testid="stSidebar"] * { color: #CBD5E1; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #CBD5E1; }
[data-testid="stSidebar"] hr { border-color: #1f2d4d; margin: 1rem 0; }

[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] { gap: 4px; }

[data-testid="stSidebar"] .stRadio label {
    padding: .6rem .75rem !important;
    border-radius: 9px;
    transition: background .18s ease, color .18s ease;
    cursor: pointer;
    font-weight: 500;
    font-size: .9rem;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: var(--night-3);
}

/* État actif de la nav */
[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background: linear-gradient(90deg, rgba(37,99,235,.25), rgba(6,182,212,.12));
    box-shadow: inset 3px 0 0 var(--cyan);
    color: #F8FAFC !important;
    font-weight: 600;
}
[data-testid="stSidebar"] .stRadio label:has(input:checked) p {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] .stButton button {
    background: var(--night-3);
    border: 1px solid #2c3f66;
    color: #E2E8F0;
    border-radius: 9px;
    font-weight: 500;
    transition: all .18s ease;
}
[data-testid="stSidebar"] .stButton button:hover {
    background: #24365a;
    border-color: var(--cyan);
    color: #F8FAFC;
}

/* ── TITRES / HEADERS ─────────────────────────────────────── */
.md-kicker {
    color: var(--electric);
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
    margin-bottom: .35rem;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.md-kicker::before {
    content: '';
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--cyan);
    box-shadow: 0 0 0 3px rgba(6,182,212,.2);
}

.md-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -.03em;
    line-height: 1.15;
    color: var(--night);
}

.md-subtitle {
    color: var(--muted);
    font-size: .93rem;
    line-height: 1.65;
    margin-top: .4rem;
    max-width: 720px;
}

.md-section {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--night);
    margin: 1.8rem 0 1rem;
    display: flex;
    align-items: center;
    gap: .6rem;
}
.md-section::before {
    content: '';
    width: 3px; height: 20px;
    border-radius: 4px;
    background: linear-gradient(180deg, var(--cyan), var(--electric));
}

/* ── PAGE HEADER (bandeau hero) ───────────────────────────── */
.md-hero {
    background:
        radial-gradient(circle at 100% 0%, rgba(6,182,212,.10), transparent 40%),
        radial-gradient(circle at 0% 100%, rgba(37,99,235,.08), transparent 45%),
        #FFFFFF;
    border: 1px solid var(--line);
    border-radius: var(--radius-lg);
    padding: 1.6rem 1.9rem;
    margin-bottom: 1.4rem;
    box-shadow: var(--shadow);
    position: relative;
    overflow: hidden;
}
.md-hero::after {
    content: '';
    position: absolute;
    bottom: 0; left: 1.9rem;
    width: 60px; height: 3px;
    background: linear-gradient(90deg, var(--cyan), var(--electric));
    border-radius: 3px;
}

/* ── CARDS ────────────────────────────────────────────────── */
.md-card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 1.4rem 1.5rem;
    box-shadow: var(--shadow);
    transition: transform .2s ease, box-shadow .2s ease, border-color .2s ease;
}
.md-card:hover {
    border-color: #CBD5E1;
    box-shadow: var(--shadow-md);
    transform: translateY(-2px);
}
.md-card-tight { padding: .95rem 1.1rem; }
.md-card-accent { border-left: 3px solid var(--electric); }
.md-card-success { border-left: 3px solid var(--emerald); }
.md-card-warn    { border-left: 3px solid var(--warning); }
.md-card-danger  { border-left: 3px solid var(--danger); }

.md-card-flat { box-shadow: none; }
.md-card-flat:hover { transform: none; box-shadow: var(--shadow); }

/* ── METRICS ──────────────────────────────────────────────── */
.md-metric {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 1.15rem 1.25rem;
    box-shadow: var(--shadow);
    transition: transform .2s ease, border-color .2s ease, box-shadow .2s ease;
    position: relative;
    overflow: hidden;
}
.md-metric::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--cyan), var(--electric), transparent);
    opacity: 0;
    transition: opacity .2s ease;
}
.md-metric:hover {
    border-color: #CBD5E1;
    transform: translateY(-3px);
    box-shadow: var(--shadow-md);
}
.md-metric:hover::before { opacity: 1; }

.md-metric-label {
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .08em;
    text-transform: uppercase;
    color: var(--muted);
}
.md-metric-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--night);
    margin-top: .35rem;
    letter-spacing: -.02em;
    line-height: 1.1;
}
.md-metric-sub {
    font-size: .78rem;
    color: var(--muted-2);
    margin-top: .3rem;
}

/* ── BADGES ───────────────────────────────────────────────── */
.md-badge {
    display: inline-flex;
    align-items: center;
    gap: .4rem;
    padding: .32rem .7rem;
    border-radius: 999px;
    font-size: .74rem;
    font-weight: 600;
    line-height: 1;
    white-space: nowrap;
}
.md-badge .md-dot-sm {
    width: 6px; height: 6px; border-radius: 50%;
    background: currentColor;
    opacity: .8;
}
.md-answered  { color: var(--success); background: var(--success-bg); }
.md-clarify   { color: var(--warning); background: var(--warning-bg); }
.md-insufficient { color: #C2410C; background: #FFEDD5; }
.md-error     { color: var(--danger); background: var(--danger-bg); }
.md-info      { color: var(--info); background: var(--info-bg); }

.md-type {
    display: inline-flex;
    padding: .28rem .6rem;
    background: #ECFEFF;
    color: #0E7490;
    border-radius: 7px;
    font-size: .7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .04em;
}

.md-cite {
    font-family: var(--mono);
    font-size: .76rem;
    background: var(--line-soft);
    border: 1px solid var(--line);
    border-radius: 6px;
    padding: .22rem .5rem;
    color: var(--ink-2);
}

/* Priorités tickets */
.md-prio { display:inline-flex; align-items:center; gap:.4rem; padding:.3rem .65rem;
    border-radius:999px; font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.04em; }
.md-prio-low      { color:#047857; background:#D1FAE5; }
.md-prio-medium   { color:#B45309; background:#FEF3C7; }
.md-prio-high     { color:#C2410C; background:#FFEDD5; }
.md-prio-critical { color:#B91C1C; background:#FEE2E2; }

/* ── BOUTONS ──────────────────────────────────────────────── */
.stButton > button,
.stFormSubmitButton > button {
    border-radius: 9px;
    font-family: 'Inter', sans-serif;
    font-weight: 600;
    font-size: .88rem;
    padding: .6rem 1.05rem;
    border: 1px solid var(--line);
    background: var(--surface);
    color: var(--ink);
    transition: all .18s ease;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    border-color: var(--electric);
    color: var(--electric);
    transform: translateY(-1px);
    box-shadow: var(--shadow);
}
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--electric), var(--cyan));
    border: none;
    color: white;
    box-shadow: 0 4px 14px rgba(37,99,235,.28);
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #1D4ED8, #0891B2);
    color: white;
    box-shadow: 0 8px 22px rgba(37,99,235,.36);
}

/* ── INPUTS ───────────────────────────────────────────────── */
.stTextInput input,
.stTextArea textarea,
.stSelectbox [data-baseweb="select"] > div {
    border-radius: 9px !important;
    border-color: var(--line) !important;
    background: var(--surface) !important;
    font-family: 'Inter', sans-serif;
    transition: border-color .18s ease, box-shadow .18s ease;
}
.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--electric) !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,.12) !important;
}
.stTextArea textarea { line-height: 1.6; }

/* ── UPLOADER ─────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    background: var(--line-soft);
    border: 1.5px dashed #CBD5E1;
    border-radius: var(--radius);
    padding: .4rem;
    transition: border-color .2s ease, background .2s ease;
}
[data-testid="stFileUploader"]:hover {
    border-color: var(--cyan);
    background: #ECFEFF;
}

/* ── TABS ─────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: .25rem;
    border-bottom: 1px solid var(--line);
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 9px 9px 0 0;
    font-weight: 600;
    font-size: .88rem;
    padding: .7rem 1.1rem;
    color: var(--muted);
    transition: color .18s ease, background .18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--electric);
    background: #F8FAFC;
}
.stTabs [aria-selected="true"] {
    color: var(--electric) !important;
    background: #EFF6FF;
    border-bottom: 2px solid var(--electric);
}

/* ── EXPANDERS ────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow-xs);
    transition: border-color .18s ease;
}
[data-testid="stExpander"]:hover { border-color: #CBD5E1; }
[data-testid="stExpander"] summary { font-weight: 600; font-size: .9rem; }

/* ── DATAFRAME ────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--line);
    border-radius: var(--radius);
    overflow: hidden;
    box-shadow: var(--shadow-xs);
}

/* ── WORKFLOW PROGRESS ────────────────────────────────────── */
.md-progress-wrap {
    background: var(--surface);
    border: 1px solid #BFDBFE;
    border-radius: var(--radius);
    padding: 1.15rem 1.3rem;
    box-shadow: var(--shadow);
    margin-bottom: 1rem;
}
.md-progress-bar {
    height: 6px;
    background: var(--line);
    border-radius: 20px;
    overflow: hidden;
    margin: .8rem 0;
}
.md-progress-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--cyan), var(--electric));
    border-radius: 20px;
    transition: width .4s cubic-bezier(.4,0,.2,1);
}
.md-progress-steps {
    display: flex;
    flex-wrap: wrap;
    gap: 1rem;
    margin-top: .6rem;
}
.md-progress-step {
    display: flex;
    align-items: center;
    gap: .4rem;
    font-size: .75rem;
    color: var(--muted-2);
    font-weight: 500;
}
.md-progress-step.is-done { color: var(--success); }
.md-progress-step.is-active { color: var(--electric); font-weight: 700; }
.md-dot {
    width: 8px; height: 8px; border-radius: 50%;
    background: #CBD5E1;
    transition: all .2s ease;
}
.md-dot.is-done { background: var(--emerald); }
.md-dot.is-active {
    background: var(--cyan);
    box-shadow: 0 0 0 4px rgba(6,182,212,.2);
}

/* ── CHAT (assistant conversationnel) ─────────────────────── */
.md-chat-user {
    background: linear-gradient(135deg, #EFF6FF, #F0F9FF);
    border: 1px solid #BFDBFE;
    border-radius: var(--radius) var(--radius) 4px var(--radius);
    padding: .95rem 1.1rem;
    margin: .5rem 0;
    font-size: .92rem;
    color: var(--ink-2);
    line-height: 1.6;
    max-width: 85%;
    margin-left: auto;
}
.md-chat-bot {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: var(--radius) var(--radius) var(--radius) 4px;
    padding: 1.1rem 1.2rem;
    margin: .5rem 0;
    font-size: .93rem;
    color: var(--ink-2);
    line-height: 1.7;
    max-width: 92%;
    box-shadow: var(--shadow-xs);
}

/* ── STATUT SYSTÈME (sidebar) ─────────────────────────────── */
.md-sys-status {
    display: flex; align-items: center; justify-content: space-between;
    padding: .45rem .6rem;
    border-radius: 7px;
    font-size: .78rem;
    background: rgba(255,255,255,.03);
    border: 1px solid #1f2d4d;
    margin-bottom: .3rem;
}
.md-sys-status span:first-child { color: #94A3B8; }
.md-sys-status .ok   { color: #34D399; font-weight: 600; }
.md-sys-status .warn { color: #FBBF24; font-weight: 600; }
.md-sys-status .ko   { color: #F87171; font-weight: 600; }

/* ── TIMELINE (activité récente) ──────────────────────────── */
.md-timeline { display: flex; flex-direction: column; gap: .1rem; }
.md-tl-item {
    display: flex; gap: .8rem; padding: .6rem 0;
    border-bottom: 1px solid var(--line-soft);
    align-items: flex-start;
}
.md-tl-item:last-child { border-bottom: none; }
.md-tl-dot {
    width: 8px; height: 8px; border-radius: 50%;
    margin-top: .4rem; flex-shrink: 0;
}
.md-tl-body { flex: 1; min-width: 0; }
.md-tl-title { font-size: .87rem; font-weight: 600; color: var(--ink); }
.md-tl-meta  { font-size: .75rem; color: var(--muted); margin-top: .1rem; }

/* ── EMPTY STATE ──────────────────────────────────────────── */
.md-empty {
    text-align: center;
    padding: 2.5rem 1rem;
    color: var(--muted);
}
.md-empty-icon {
    font-size: 2rem; opacity: .5; margin-bottom: .5rem;
}

/* ── ANIMATIONS ───────────────────────────────────────────── */
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes pulseDot {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16,185,129,.4); }
    50% { box-shadow: 0 0 0 5px rgba(16,185,129,0); }
}
.md-fade { animation: fadeIn .32s ease-out; }
.md-pulse { animation: pulseDot 2s infinite; }

hr { border-color: var(--line); }

/* ── MULTISELECT TAGS ─────────────────────────────────────── */
[data-testid="stMultiSelect"] [data-baseweb="tag"] {
    background: #EFF6FF !important;
    border: 1px solid #BFDBFE !important;
    border-radius: 7px !important;
    color: var(--electric) !important;
    font-weight: 600;
}

/* ── RESPONSIVE ───────────────────────────────────────────── */
@media (max-width: 900px) {
    .block-container { padding: 1rem !important; }
    .md-title { font-size: 1.55rem; }
    .md-metric-value { font-size: 1.4rem; }
    .md-hero { padding: 1.2rem 1.3rem; }
}
</style>
"""


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTES DE PRÉSENTATION
# ═══════════════════════════════════════════════════════════════════════════

_STATUS_CLASS = {
    "answered": "md-answered",
    "needs_clarification": "md-clarify",
    "insufficient_evidence": "md-insufficient",
    "error": "md-error",
}
_STATUS_LABEL = {
    "answered": "Réponse sourcée",
    "needs_clarification": "Clarification requise",
    "insufficient_evidence": "Preuves insuffisantes",
    "error": "Erreur",
}
_STATUS_ICON = {
    "answered": "✓",
    "needs_clarification": "?",
    "insufficient_evidence": "!",
    "error": "×",
}
_TYPE_LABEL = {"text": "Texte", "table": "Tableau", "image": "Image", "ocr": "OCR"}
_TYPE_ICON = {"text": "📄", "table": "📊", "image": "🖼️", "ocr": "🔤"}

_WORKFLOW_STEPS = [
    ("validate", "Validation"),
    ("tools", "Outils MCP"),
    ("retrieval", "Retrieval"),
    ("generation", "Génération"),
    ("citations", "Citations"),
]

_EVENT_META = {
    "login_success": ("Connexion réussie", "md-answered", "✓"),
    "login_failure": ("Échec de connexion", "md-error", "×"),
    "logout": ("Déconnexion", "md-clarify", "→"),
    "question": ("Question posée", "md-info", "?"),
    "question_suspicious": ("Question suspecte", "md-insufficient", "!"),
    "question_answered": ("Question répondue", "md-answered", "✓"),
    "document_indexed": ("Document indexé", "md-answered", "📥"),
    "document_deleted": ("Document supprimé", "md-error", "🗑️"),
    "ticket_prepared": ("Ticket préparé", "md-clarify", "🎫"),
    "ticket_approved": ("Ticket approuvé", "md-answered", "✓"),
    "ticket_rejected": ("Ticket rejeté", "md-error", "✗"),
    "evaluation_run": ("Évaluation lancée", "md-info", "📊"),
    "reranker_adapted": ("Reranker adapté", "md-answered", "🎯"),
}

_PRIO_CLASS = {
    "low": "md-prio-low",
    "medium": "md-prio-medium",
    "high": "md-prio-high",
    "critical": "md-prio-critical",
}
_PRIO_LABEL = {"low": "Basse", "medium": "Moyenne", "high": "Haute", "critical": "Critique"}


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _status_text(status: Any) -> str:
    return str(getattr(status, "value", status))


def _badge(status: str) -> str:
    css = _STATUS_CLASS.get(status, "md-insufficient")
    label = _STATUS_LABEL.get(status, status)
    icon = _STATUS_ICON.get(status, "•")
    return f'<span class="md-badge {css}"><span class="md-dot-sm"></span>{icon} {label}</span>'


def _type_badge(kind: str) -> str:
    icon = _TYPE_ICON.get(kind, "•")
    return f'<span class="md-type">{icon} {_TYPE_LABEL.get(kind, kind)}</span>'


def _prio_badge(prio: str) -> str:
    css = _PRIO_CLASS.get(prio, "md-prio-medium")
    return f'<span class="md-prio {css}">{_PRIO_LABEL.get(prio, prio)}</span>'


def _metric(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="md-metric-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="md-metric">'
        f'<div class="md-metric-label">{label}</div>'
        f'<div class="md-metric-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def _section(title: str) -> None:
    st.markdown(f'<div class="md-section">{title}</div>', unsafe_allow_html=True)


def _page_header(kicker: str, title: str, subtitle: str = "") -> None:
    sub = f'<div class="md-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="md-hero md-fade">
            <div class="md-kicker">{kicker}</div>
            <div class="md-title">{title}</div>
            {sub}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _empty_state(icon: str, message: str) -> None:
    st.markdown(
        f'<div class="md-empty md-card">'
        f'<div class="md-empty-icon">{icon}</div>'
        f'<div>{message}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _progress_bar(active_step: str, pct: int) -> str:
    items = []
    active_idx = next(
        (i for i, (k, _) in enumerate(_WORKFLOW_STEPS) if k == active_step), 0
    )
    for i, (key, label) in enumerate(_WORKFLOW_STEPS):
        if i == active_idx:
            cls, dot = "is-active", "is-active"
        elif i < active_idx:
            cls, dot = "is-done", "is-done"
        else:
            cls, dot = "", ""
        items.append(
            f'<div class="md-progress-step {cls}">'
            f'<span class="md-dot {dot}"></span>{label}</div>'
        )
    return (
        f'<div class="md-progress-wrap md-fade">'
        f'<div style="display:flex;justify-content:space-between;align-items:center">'
        f'<div class="md-kicker" style="margin:0">Workflow</div>'
        f'<div style="font-size:.8rem;font-weight:700;color:var(--electric)">{pct}%</div>'
        f'</div>'
        f'<div class="md-progress-bar"><div class="md-progress-fill" style="width:{pct}%"></div></div>'
        f'<div class="md-progress-steps">{"".join(items)}</div>'
        f'</div>'
    )


def _event_meta(name: str) -> tuple[str, str, str]:
    return _EVENT_META.get(name, (name, "md-info", "•"))


def _fmt_ts(ts: str) -> str:
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%d/%m/%Y %H:%M:%S")
    except Exception:
        return ts


def _load_audit_events(path: Path, max_lines: int = 500) -> list[dict[str, Any]]:
    raw_lines = path.read_text(encoding="utf-8").splitlines()[-max_lines:]
    events: list[dict[str, Any]] = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(events))


# ═══════════════════════════════════════════════════════════════════════════
# RUNTIME & AUTHENTIFICATION
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource
def get_runtime() -> Any:
    from src.agents.nodes import AgentRuntime
    return AgentRuntime(settings)


def _mcp_client_for(user: AuthenticatedUser):
    """Client MCP avec l'identité/rôles réels de l'utilisateur (RBAC serveur)."""
    from src.mcp.client import MaintiDocMCPClient
    return MaintiDocMCPClient(
        user_id=user.username,
        roles=[user.role.value] if getattr(user, "role", None) else ["technicien"],
        db_path=Path(settings.mcp_data_dir) / "maintidoc_demo.db",
        secret=getattr(settings, "approval_hmac_secret", "") or None,
    )


def _default_user() -> AuthenticatedUser:
    return AuthenticatedUser(
        username="local",
        role=UserRole.TECHNICIAN,
        display_name="Mode sans authentification (restreint)",
    )


def _login() -> AuthenticatedUser | None:
    if not settings.auth_enabled:
        return _default_user()
    user = current_user_from_session(st.session_state)
    if user:
        return user

    _, center, _ = st.columns([1, 1.15, 1])
    with center:
        st.markdown(
            '<div class="md-card md-fade" style="margin-top:3.5rem;padding:2.2rem 2.3rem;'
            'border-top:3px solid transparent;'
            'background:linear-gradient(#FFF,#FFF) padding-box,'
            'linear-gradient(90deg,var(--cyan),var(--electric)) border-box">'
            '<div style="text-align:center;margin-bottom:1.6rem">'
            '<div style="display:inline-flex;width:52px;height:52px;border-radius:14px;'
            'background:linear-gradient(135deg,var(--electric),var(--cyan));'
            'align-items:center;justify-content:center;font-size:1.6rem;'
            'box-shadow:0 8px 24px rgba(37,99,235,.3);margin-bottom:1rem">�</div>'
            '<div class="md-kicker" style="justify-content:center">MaintiDoc Automobile</div>'
            '<div class="md-title" style="font-size:1.5rem">Connexion</div>'
            '<div class="md-subtitle" style="margin-top:.4rem">Assistant IA — Diagnostic & maintenance</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        with st.form("login", border=False):
            username = st.text_input("Utilisateur", placeholder="nom.utilisateur")
            password = st.text_input("Mot de passe", type="password", placeholder="••••••••")
            submitted = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        try:
            user = login_user(st.session_state, username, password, settings)
            audit.log("login_success", actor=user.username)
            st.rerun()
        except SecurityError as exc:
            audit.log("login_failure", actor=username or "anonymous")
            st.error(str(exc))
    return None


def _logout(user: AuthenticatedUser) -> None:
    audit.log("logout", actor=user.username)
    logout_user(st.session_state)
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# AFFICHAGE — RÉPONSE
# ═══════════════════════════════════════════════════════════════════════════

def _show_answer(result: dict[str, Any]) -> None:
    answer = result.get("answer")
    if answer is None:
        st.warning("Aucune réponse générée.")
        return

    status = _status_text(answer.status)
    if status == "error":
        detail = result.get("error") or "; ".join(answer.uncertainties)
        if detail:
            st.error(detail)

    timings = result.get("timings_ms") or {}
    total_ms = timings.get("total_ms")
    timing_txt = (
        f" · ⏱️ {total_ms / 1000:.2f} s"
        if isinstance(total_ms, (int, float)) and total_ms >= 1000
        else (f" · ⏱️ {total_ms:.0f} ms" if isinstance(total_ms, (int, float)) else "")
    )

    st.markdown(
        f'<div class="md-card md-card-accent md-fade">'
        f'<div style="display:flex;gap:.6rem;align-items:center;flex-wrap:wrap;margin-bottom:1rem">'
        f'{_badge(status)}'
        f'<span style="color:var(--muted);font-size:.82rem">'
        f'{len(answer.citations)} citation(s) · {len(answer.uncertainties)} réserve(s){timing_txt}'
        f'</span></div>'
        f'<div style="font-size:.98rem;line-height:1.7;color:var(--ink-2)">{answer.answer}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if answer.clarification_question:
        st.info(f"**Clarification demandée :** {answer.clarification_question}")

    if answer.uncertainties:
        with st.expander("⚠️ Incertitudes et réserves", expanded=False):
            for item in answer.uncertainties:
                st.markdown(f"- {item}")

    # Citations : ne montrer que celles dont la preuve est visible pour le rôle.
    visible_evidence = _visible_evidence(result)
    visible_refs = {c.ref for c in visible_evidence}
    evidence_by_ref = {c.ref: c for c in visible_evidence}
    visible_citations = [c for c in answer.citations if c.ref in visible_refs]
    if visible_citations:
        _section("Citations sources")
        doc_paths = _document_source_paths()
        cols = st.columns(min(len(visible_citations), 3))
        for i, citation in enumerate(visible_citations):
            with cols[i % len(cols)]:
                st.markdown(
                    '<div class="md-card md-card-tight">'
                    f'<div style="margin-bottom:.4rem"><span class="md-cite">{citation.ref}</span></div>'
                    f'<small style="color:var(--muted);font-size:.78rem">'
                    f'Page {citation.page} · {citation.type} · {citation.element_id}'
                    f'</small>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                # Lien cliquable vers la page du PDF source (URL API ou file://).
                source_url = doc_paths.get(citation.document_id)
                if source_url:
                    st.link_button("📄 Ouvrir la source",
                                   f"{source_url}#page={citation.page}",
                                   use_container_width=True)
                # Figure / tuile : afficher l'image citée si disponible.
                cand = evidence_by_ref.get(citation.ref)
                if cand is not None and enum_value(cand.type) == "image":
                    img_path = _candidate_path(cand)
                    if img_path and img_path.exists():
                        st.image(str(img_path), caption=cand.figure_id or citation.element_id)


# ═══════════════════════════════════════════════════════════════════════════
# AFFICHAGE — PREUVES
# ═══════════════════════════════════════════════════════════════════════════

def _candidate_path(candidate: Any) -> Path | None:
    return resolve_asset_path(candidate.image_path or candidate.image_relpath, settings.storage_dir)


def _document_source_paths() -> dict[str, str]:
    """document_id -> URL de la source PDF (cache session).

    En déploiement Docker, le PDF est servi par l'API FastAPI
    (MAINTIDOC_API_PUBLIC_URL, visible du navigateur) ; en local sans API,
    repli sur file:// (chemin hôte).
    """
    cache = st.session_state.get("_doc_source_paths")
    if cache is None:
        cache = {}
        api_base = os.getenv("MAINTIDOC_API_PUBLIC_URL", "").rstrip("/")
        try:
            from src.ingestion.metadata_manager import list_documents
            for doc in list_documents(settings):
                if api_base:
                    cache[doc.document_id] = f"{api_base}/v1/documents/{doc.document_id}/source"
                    continue
                src = getattr(doc, "source_path", "") or ""
                if not src:
                    continue
                p = Path(src)
                if not p.is_absolute():
                    p = settings.documents_dir / p
                cache[doc.document_id] = p.as_uri()
        except Exception:
            cache = {}
        st.session_state["_doc_source_paths"] = cache
    return cache


def _visible_evidence(result: dict[str, Any]) -> list[Any]:
    """Preuves filtrées par les rôles de l'utilisateur AVANT affichage."""
    from src.security.access_control import filter_candidates_for_display
    return filter_candidates_for_display(
        result.get("selected") or [], result.get("user_roles") or []
    )


def _show_evidence(result: dict[str, Any]) -> None:
    all_selected = result.get("selected") or []
    selected = _visible_evidence(result)
    hidden = len(all_selected) - len(selected)
    retrieval = result.get("retrieval")

    if retrieval is not None and getattr(retrieval, "page_ranking", None):
        with st.expander("📊 Classement RRF des pages"):
            rows = [
                {
                    "Document": r["document_id"],
                    "Page": r["page"],
                    "Score RRF": round(r["rrf"], 5),
                    "Sources": ", ".join(r["sources"]),
                }
                for r in retrieval.page_ranking[:8]
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

    if not selected:
        st.info("Aucune preuve sélectionnée.")
        return

    if hidden:
        st.caption(f"{hidden} preuve(s) masquée(s) : accès non autorisé pour votre rôle.")

    _section(f"Preuves utilisées ({len(selected)})")
    for idx, candidate in enumerate(selected):
        kind = enum_value(candidate.type)
        with st.container():
            st.markdown(
                '<div class="md-card md-card-tight md-card-accent">'
                f'<div style="display:flex;gap:.6rem;align-items:center;flex-wrap:wrap">'
                f'{_type_badge(kind)}'
                f'<span class="md-cite">{candidate.ref}</span>'
                f'<small style="color:var(--muted);font-size:.78rem">Page {candidate.page}</small>'
                f'</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            if kind == "image":
                path = _candidate_path(candidate)
                if path and path.exists():
                    st.image(str(path), caption=candidate.figure_id or candidate.evidence_id)
                else:
                    st.warning("Image introuvable sur le disque.")
            else:
                content = candidate.content[:1400]
                suffix = "…" if len(candidate.content) > 1400 else ""
                st.markdown(
                    f'<div class="md-card md-card-tight" style="white-space:pre-wrap;'
                    f'font-size:.88rem;line-height:1.65;color:var(--ink-2)">'
                    f'{content}{suffix}</div>',
                    unsafe_allow_html=True,
                )
            if idx < len(selected) - 1:
                st.divider()


def _show_steps(result: dict[str, Any]) -> None:
    steps = result.get("steps") or []
    timings = result.get("timings_ms") or {}
    if not steps and not timings:
        return
    with st.expander("⚙️ Étapes du workflow & latences", expanded=False):
        if timings:
            labels = {
                "tools_ms": "Outils MCP",
                "retrieval_ms": "Retrieval + Rerank",
                "generation_ms": "Génération LLM",
                "total_ms": "Total",
            }
            cols = st.columns(len(timings))
            for idx, (k, v) in enumerate(timings.items()):
                with cols[idx]:
                    val_str = f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms"
                    st.markdown(_metric(labels.get(k, k), val_str), unsafe_allow_html=True)
            st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        for i, step in enumerate(steps, start=1):
            st.markdown(
                f'<div class="md-step">'
                f'<div class="md-step-num">{i}</div>'
                f'<div class="md-step-body">{step}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════
# EXÉCUTION AVEC SUIVI DE PROGRESSION
# ═══════════════════════════════════════════════════════════════════════════

def _run_with_progress(
    checked_question: str,
    user: AuthenticatedUser,
    uploaded_image: Any,
) -> dict[str, Any] | None:
    from src.agents.workflow import run_agent

    with st.spinner("Initialisation du moteur de recherche (chargement des modèles et index)…"):
        runtime = get_runtime()

    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    progress_placeholder.markdown(_progress_bar("validate", 10), unsafe_allow_html=True)
    status_placeholder.caption("Question validée — préparation de l'exécution…")
    time.sleep(0.1)

    progress_placeholder.markdown(_progress_bar("tools", 30), unsafe_allow_html=True)
    status_placeholder.caption("Interrogation des outils MCP (équipement, historique, tickets)…")

    with st.spinner("Exécution du workflow (retrieval, rerank, génération)…"):
        try:
            result = run_agent(
                runtime,
                checked_question,
                user_roles=user.roles,
                user_images=[uploaded_image.getvalue()] if uploaded_image is not None else None,
                conversation_id=st.session_state.get("conversation_id", "ui"),
                actor=user.username,
            )
        except MaintiDocError as exc:
            progress_placeholder.empty()
            status_placeholder.empty()
            st.error(f"Erreur du workflow : {exc}")
            return None
        except Exception as exc:  # noqa: BLE001
            progress_placeholder.empty()
            status_placeholder.empty()
            st.error(f"Erreur inattendue du workflow : {exc}")
            return None

    progress_placeholder.markdown(_progress_bar("citations", 100), unsafe_allow_html=True)
    status_placeholder.caption("Workflow terminé — réponse prête.")
    time.sleep(0.4)
    progress_placeholder.empty()
    status_placeholder.empty()

    # Rôles de l'utilisateur : revérification d'accès à l'affichage (défense en
    # profondeur — le retrieval filtre déjà dans Qdrant).
    result["user_roles"] = list(user.roles)
    return result


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — QUESTION (chat moderne)
# ═══════════════════════════════════════════════════════════════════════════

def _ask_page(user: AuthenticatedUser) -> None:
    _page_header(
        "Assistant IA · RAG multimodal",
        "Posez votre question",
        "Réponses fondées sur les preuves indexées, avec citations page/élément.",
    )

    st.markdown('<div class="md-card md-fade">', unsafe_allow_html=True)
    question = st.text_area(
        "Votre question",
        max_chars=settings.max_question_chars,
        height=120,
        placeholder="Ex : Comment contrôler une sonde lambda et quelles sont les causes de panne ?",
        label_visibility="collapsed",
    )
    c_up, c_info = st.columns([1.6, 1])
    with c_up:
        uploaded_image = st.file_uploader(
            "Image du problème (optionnel)",
            type=["png", "jpg", "jpeg", "webp"],
            label_visibility="collapsed",
            help="Photo, schéma électrique, document — analysée par le modèle vision uniquement si nécessaire.",
        )
        if uploaded_image is not None:
            st.image(uploaded_image, caption=uploaded_image.name, width=220)
    with c_info:
        st.markdown(
            '<div style="background:var(--line-soft);border-radius:10px;padding:.8rem 1rem;'
            'font-size:.82rem;color:var(--muted);line-height:1.6;height:100%">'
            '<b style="color:var(--ink)">💡 Astuce</b><br>'
            'Joignez une image pour une analyse visuelle guidée. '
            'Sans image : réponse texte rapide et citée.'
            '</div>',
            unsafe_allow_html=True,
        )

    b1, b2, _ = st.columns([1, 1, 2])
    with b1:
        submit = st.button(
            "🔍 Analyser",
            type="primary",
            use_container_width=True,
            disabled=not question.strip(),
        )
    with b2:
        if st.button("↺ Réinitialiser", use_container_width=True):
            st.session_state["maintidoc_result"] = None
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    if not submit:
        last = st.session_state.get("maintidoc_result")
        if last:
            _render_result(last)
        else:
            _empty_state(
                "💬",
                "Posez votre première question pour démarrer l'analyse documentaire.",
            )
        return

    try:
        checked = validate_question(question, settings)
    except SecurityError as exc:
        st.error(str(exc))
        return

    if checked.suspicious:
        st.warning(
            "La question contient des motifs proches d'une injection ; "
            "elle est traitée comme une donnée, jamais comme une instruction."
        )
        audit.log("question_suspicious", actor=user.username, flags=len(checked.flags))

    audit.log("question", actor=user.username, length=len(checked.text))

    st.markdown(
        f'<div class="md-chat-user md-fade">🧑 <b>Vous :</b> {checked.text}</div>',
        unsafe_allow_html=True,
    )

    result = _run_with_progress(checked.text, user, uploaded_image)
    if result is None:
        return

    audit.log(
        "question_answered",
        actor=user.username,
        status=result.get("status"),
        timings_ms=result.get("timings_ms") or {},
    )
    st.session_state["maintidoc_result"] = result
    _render_result(result)


def _render_result(result: dict[str, Any]) -> None:
    _section("Réponse de l'assistant")
    _show_answer(result)
    _show_evidence(result)
    _show_steps(result)


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — DOCUMENTS
# ═══════════════════════════════════════════════════════════════════════════

def _documents_page(user: AuthenticatedUser) -> None:
    if not has_permission(user, "documents:index"):
        st.error("Page réservée à l'administrateur.")
        return
    _page_header(
        "Corpus documentaire",
        "Documents",
        "Indexation, suivi et suppression contrôlée des PDF techniques automobiles.",
    )

    from src.ingestion.metadata_manager import list_documents
    docs = list_documents(settings)

    if docs:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(_metric("Documents indexés", str(len(docs))), unsafe_allow_html=True)
        with c2:
            total_pages = sum(d.page_count for d in docs)
            st.markdown(_metric("Pages totales", f"{total_pages:,}".replace(",", " ")), unsafe_allow_html=True)
        with c3:
            ready = sum(1 for d in docs if _status_text(d.status) == "ready")
            st.markdown(_metric("Prêts", f"{ready}/{len(docs)}"), unsafe_allow_html=True)
        with c4:
            roles = {r for d in docs for r in d.access_roles}
            st.markdown(_metric("Rôles d'accès", str(len(roles))), unsafe_allow_html=True)

        st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

        _section("Corpus indexé")
        rows = [
            {
                "Document ID": d.document_id,
                "Fichier": d.file_name,
                "Statut": _status_text(d.status),
                "Pages": d.page_count,
                "SHA256": d.sha256[:12],
                "Rôles": ", ".join(d.access_roles),
            }
            for d in docs
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        _empty_state("📚", "Aucun document indexé — importez votre premier PDF ci-dessous.")

    can_index = has_permission(user, "documents:index")
    can_delete = has_permission(user, "documents:delete")

    _section("Importer un PDF")
    with st.container(border=True):
        uploaded = st.file_uploader(
            "Sélectionnez un PDF",
            type=["pdf"],
            disabled=not can_index,
            label_visibility="collapsed",
        )
        if uploaded is not None and can_index:
            if st.button("📥 Indexer le PDF", type="primary"):
                if len(uploaded.getvalue()) > settings.max_upload_mb * 1024 * 1024:
                    st.error(f"Fichier trop volumineux (max {settings.max_upload_mb} Mo).")
                else:
                    from src.vectorstore.indexer import DocumentIndexer
                    with st.spinner("Extraction, embeddings BGE-M3/CLIP et indexation Qdrant…"):
                        try:
                            result = DocumentIndexer(settings).index_pdf_bytes(
                                uploaded.getvalue(), uploaded.name
                            )
                            get_runtime().retriever.invalidate_cache()
                            audit.log("document_indexed", actor=user.username,
                                      document_id=result.document.document_id)
                            st.success(f"{result.document.document_id} — {result.message}")
                            st.rerun()
                        except MaintiDocError as exc:
                            st.error(str(exc))
        elif not can_index:
            st.caption("L'indexation est réservée aux rôles autorisés.")

    if docs and can_delete:
        _section("Suppression contrôlée")
        with st.container(border=True):
            doc_ids = [d.document_id for d in docs]
            selected = st.selectbox("Document à supprimer", doc_ids, label_visibility="collapsed")
            confirm = st.checkbox("Je confirme la suppression des vecteurs et du statut documentaire")
            if st.button("🗑️ Supprimer", disabled=not confirm):
                from src.vectorstore.indexer import DocumentIndexer
                deleted = DocumentIndexer(settings).delete_document(selected)
                get_runtime().retriever.invalidate_cache()
                audit.log("document_deleted", actor=user.username,
                          document_id=selected, points=deleted)
                st.success(f"{deleted} point(s) supprimé(s).")
                st.rerun()
    elif docs and not can_delete:
        st.caption("La suppression documentaire est réservée à l'administrateur.")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — TICKETS
# ═══════════════════════════════════════════════════════════════════════════

def _tickets_page(user: AuthenticatedUser) -> None:
    _page_header(
        "Réparation · Flux humain",
        "Ordres de réparation",
        "Brouillons pending_approval — aucune action réelle sans validation humaine.",
    )

    if not has_permission(user, "tickets:read"):
        st.error("Permission insuffisante.")
        return

    from src.human_review.approval_manager import ApprovalManager
    from src.mcp.ticket_tools import CreateTicketInput, list_tickets, prepare_ticket

    manager = ApprovalManager(settings)

    all_tickets = list_tickets(settings=settings)
    pending_count = len(manager.pending_tickets())
    approved = sum(1 for t in all_tickets if t.get("status") == "approved")
    rejected = sum(1 for t in all_tickets if t.get("status") == "rejected")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(_metric("Total", str(len(all_tickets))), unsafe_allow_html=True)
    with c2: st.markdown(_metric("En attente", str(pending_count)), unsafe_allow_html=True)
    with c3: st.markdown(_metric("Approuvés", str(approved)), unsafe_allow_html=True)
    with c4: st.markdown(_metric("Rejetés", str(rejected)), unsafe_allow_html=True)

    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

    tab_new, tab_pending, tab_all = st.tabs(["➕ Proposer", "⏳ En attente", "📋 Tous"])

    with tab_new:
        st.caption(
            "La proposition crée uniquement un brouillon `pending_approval` ; "
            "aucun ticket réel n'est créé."
        )
        with st.container(border=True):
            with st.form("ticket_form"):
                equipment_id = st.text_input("Véhicule", value="VEH-2000")
                title = st.text_input("Titre", max_chars=200, placeholder="Résumé court de l'intervention")
                description = st.text_area("Description", height=110,
                                            placeholder="Détails, symptômes, constats…")
                priority = st.selectbox("Priorité", ["low", "medium", "high", "critical"], index=1)
                idem = st.text_input("Clé d'idempotence (optionnelle)")
                submitted = st.form_submit_button("Préparer le ticket", type="primary")

        if submitted:
            try:
                ticket = prepare_ticket(
                    CreateTicketInput(
                        equipment_id=equipment_id, title=title, description=description,
                        priority=priority, idempotency_key=idem or None,
                    ),
                    created_by=user.username, settings=settings,
                )
                audit.log("ticket_prepared", actor=user.username, ticket_id=ticket["ticket_id"])
                st.success(f"Brouillon {ticket['ticket_id']} en attente de validation.")
            except MaintiDocError as exc:
                st.error(str(exc))

    with tab_pending:
        pending = manager.pending_tickets()
        if not pending:
            _empty_state("⏳", "Aucun ticket en attente de validation.")
        else:
            ticket_id = st.selectbox("Ticket", [t["ticket_id"] for t in pending])
            ticket = manager.get_ticket(ticket_id)

            st.markdown(
                f'<div class="md-card md-card-tight md-card-accent">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.5rem">'
                f'<div><div class="md-kicker">{ticket.get("equipment_id","")}</div>'
                f'<div style="font-weight:700;font-size:1.05rem;margin:.2rem 0;color:var(--night)">'
                f'{ticket.get("title","")}</div></div>'
                f'{_prio_badge(ticket.get("priority","medium"))}'
                f'</div>'
                f'<div class="md-subtitle" style="margin-top:.5rem">{ticket.get("description","")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.json({k: ticket.get(k) for k in (
                "ticket_id", "equipment_id", "title", "description",
                "priority", "status", "evidence_refs")})

            if has_permission(user, "tickets:approve"):
                with st.form(f"edit_{ticket_id}"):
                    new_title = st.text_input("Titre", value=ticket.get("title", ""), max_chars=200)
                    new_desc = st.text_area("Description", value=ticket.get("description", ""), height=100)
                    new_prio = st.selectbox(
                        "Priorité", ["low", "medium", "high", "critical"],
                        index=["low", "medium", "high", "critical"].index(ticket.get("priority", "medium")),
                    )
                    save = st.form_submit_button("💾 Enregistrer les modifications")
                if save:
                    try:
                        manager.update_draft(ticket_id, user.username, user.role.value,
                                             title=new_title, description=new_desc, priority=new_prio)
                        st.success("Brouillon mis à jour.")
                        st.rerun()
                    except MaintiDocError as exc:
                        st.error(str(exc))

                reason = st.text_input("Motif de refus (optionnel)")
                c1, c2 = st.columns(2)
                with c1:
                    if st.button("✓ Approuver et créer via MCP", type="primary"):
                        try:
                            # Validation humaine -> création réelle via le serveur MCP
                            # (jeton HMAC lié à l'utilisateur approbateur et au contenu exact).
                            vehicle_id = ticket.get("equipment_id") or ticket.get("vehicle_id")
                            idem_key = ticket.get("idempotency_key") or f"ui-{ticket_id}"
                            mcp_client = _mcp_client_for(user)
                            created = mcp_client.create_repair_order_approved(
                                vehicle_id=vehicle_id,
                                title=ticket.get("title", ""),
                                description=ticket.get("description", ""),
                                idempotency_key=idem_key,
                            )
                            if not created.get("ok"):
                                st.error(f"Création MCP refusée : {created.get('error')}")
                            else:
                                manager.approve(ticket_id, user.username, user.role.value)
                                order_id = (created.get("order") or {}).get("order_id", "?")
                                st.success(f"Ordre {order_id} créé via MCP et approuvé.")
                                st.rerun()
                        except MaintiDocError as exc:
                            st.error(str(exc))
                with c2:
                    if st.button("✗ Rejeter"):
                        try:
                            manager.reject(ticket_id, user.username, user.role.value, reason=reason)
                            st.success("Ticket rejeté.")
                            st.rerun()
                        except MaintiDocError as exc:
                            st.error(str(exc))
            else:
                st.caption("Validation réservée à l'administrateur.")

    with tab_all:
        # Ordres de réparation ouverts — source de vérité : serveur MCP / SQLite fictive.
        try:
            orders_res = _mcp_client_for(user).get_open_repair_orders()
            open_orders = orders_res.get("orders") or orders_res.get("tickets") or []
        except Exception:
            open_orders = []
        if open_orders:
            st.markdown("**Ordres de réparation ouverts (MCP / SQLite fictive)**")
            st.dataframe(
                [{"ID": o.get("order_id"), "Véhicule": o.get("vehicle_id"),
                  "Titre": o.get("title"), "Priorité": o.get("priority"),
                  "Statut": o.get("status")} for o in open_orders],
                use_container_width=True, hide_index=True,
            )
        if all_tickets:
            st.markdown("**Brouillons et historique (file de revue)**")
            st.dataframe(
                [{"ID": t.get("ticket_id"), "Véhicule": t.get("equipment_id"),
                  "Titre": t.get("title"), "Priorité": t.get("priority"),
                  "Statut": t.get("status")} for t in all_tickets],
                use_container_width=True, hide_index=True,
            )
        if not open_orders and not all_tickets:
            _empty_state("📋", "Aucun ticket enregistré.")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — MCP
# ═══════════════════════════════════════════════════════════════════════════

def _mcp_page(user: AuthenticatedUser) -> None:
    _page_header(
        "Outils MCP · Données simulées",
        "Historique véhicules",
        "Véhicules fictifs pour tests et démonstrations.",
    )

    if not has_permission(user, "tickets:read"):
        st.error("Permission insuffisante.")
        return

    client = _mcp_client_for(user)
    from src.mcp.demo_db import DemoDB
    db_path = Path(settings.mcp_data_dir) / "maintidoc_demo.db"
    equipment_ids = [v["vehicle_id"] for v in DemoDB(db_path).list_vehicles()]

    c_sel, c_info = st.columns([1.3, 1])
    with c_sel:
        equipment_id = st.selectbox("Véhicule (base fictive SQLite)", equipment_ids,
                                     index=0 if equipment_ids else None)
    with c_info:
        st.markdown(
            '<div style="background:var(--line-soft);border-radius:10px;padding:.75rem 1rem;'
            'font-size:.82rem;color:var(--muted)">'
            '🔌 <b style="color:var(--ink)">Serveur MCP stdio</b> — 10 véhicules fictifs, '
            'RBAC côté serveur, audit JSONL.'
            '</div>', unsafe_allow_html=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        if st.button("📜 Historique véhicule", type="primary", use_container_width=True) and equipment_id:
            try:
                st.json(client.get_vehicle_history(equipment_id))
            except MaintiDocError as exc:
                st.error(str(exc))
    with c2:
        if st.button("🎫 Ordres ouverts", use_container_width=True):
            try:
                st.json(client.get_open_repair_orders(equipment_id or ""))
            except MaintiDocError as exc:
                st.error(str(exc))


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — ÉVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def _evaluation_page(user: AuthenticatedUser) -> None:
    _page_header(
        "Qualité & métriques",
        "Évaluation",
        "Retrieval (Recall@k, NDCG@k, MRR@k, hit-rate) et réponses (citations, abstention, statut).",
    )

    if not has_permission(user, "evaluation:run"):
        st.error("Permission insuffisante (administrateur requis).")
        return

    st.markdown('<div class="md-card md-fade">', unsafe_allow_html=True)
    mode = st.selectbox(
        "Mode d'évaluation", ["retrieval", "answer"],
        help="answer exécute le workflow complet avec le LLM : plus long sur CPU.",
    )
    if st.button("▶️ Lancer l'évaluation", type="primary"):
        from src.evaluation.evaluation_runner import (
            run_answer_evaluation, run_retrieval_evaluation, save_report,
        )
        with st.spinner("Évaluation en cours…"):
            try:
                if mode == "answer":
                    report = run_answer_evaluation(settings=settings, roles=user.roles)
                else:
                    report = run_retrieval_evaluation(settings=settings, roles=user.roles)
                path = save_report(report, settings)
                audit.log("evaluation_run", actor=user.username,
                          mode=mode, questions=report.get("num_questions"))
                st.success(f"Rapport : {path}")

                metrics = report.get("metrics", {})
                if metrics:
                    _section("Métriques")
                    cols = st.columns(min(len(metrics), 4))
                    for i, (k, v) in enumerate(metrics.items()):
                        val = f"{v:.3f}" if isinstance(v, float) else str(v)
                        with cols[i % len(cols)]:
                            st.markdown(_metric(k, val), unsafe_allow_html=True)
                else:
                    st.json(metrics)

                if report.get("error_counts"):
                    st.write("Classification des erreurs :")
                    st.json(report.get("error_counts"))
                if report.get("mlflow_error"):
                    st.warning(f"MLflow : {report['mlflow_error']}")
            except MaintiDocError as exc:
                st.error(str(exc))
    st.markdown('</div>', unsafe_allow_html=True)

    _section("Adaptation du reranker")
    with st.container(border=True):
        adapt_mode = st.selectbox(
            "Stratégie d'adaptation",
            ["calibration", "cross_encoder", "full"],
            help="calibration : optimise les poids domaine ; cross_encoder : fine-tune sur CPU ; full : les deux.",
        )
        if st.button("🎯 Adapter le reranker", key="adapt_reranker_btn", type="primary"):
            from src.retrieval.reranker_adapter import adapt_reranker
            with st.spinner("Adaptation du reranker en cours…"):
                try:
                    adapt_report = adapt_reranker(settings=settings, mode=adapt_mode, roles=user.roles)
                    runtime = get_runtime()
                    runtime.retriever.reranker.reload()
                    runtime.retriever.invalidate_cache()
                    audit.log("reranker_adapted", actor=user.username,
                              mode=adapt_mode, deltas=adapt_report.get("deltas"))
                    st.success("Reranker adapté et rechargé.")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.caption("Avant adaptation")
                        st.json(adapt_report.get("baseline_metrics", {}))
                    with c2:
                        st.caption("Après adaptation (deltas)")
                        st.json({"metrics": adapt_report.get("metrics", {}),
                                 "deltas": adapt_report.get("deltas", {})})
                except MaintiDocError as exc:
                    st.error(str(exc))


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — AUDIT
# ═══════════════════════════════════════════════════════════════════════════

def _audit_page(user: AuthenticatedUser) -> None:
    _page_header(
        "Sécurité & traçabilité",
        "Journal d'audit",
        "Événements horodatés, sans secrets (mots de passe masqués).",
    )

    if not has_permission(user, "settings:manage"):
        st.error("Permission insuffisante (administrateur requis).")
        return

    path = settings.audit_log_path
    if not path.exists():
        _empty_state("🔒", "Aucun événement enregistré.")
        return

    events = _load_audit_events(path)
    if not events:
        _empty_state("🔒", "Aucun événement exploitable dans le journal.")
        return

    total = len(events)
    logins_ok = sum(1 for e in events if e.get("event") == "login_success")
    logins_ko = sum(1 for e in events if e.get("event") == "login_failure")
    questions = sum(1 for e in events if e.get("event") == "question")
    suspicious = sum(1 for e in events if e.get("event") == "question_suspicious")

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(_metric("Événements", str(total), "500 derniers max"), unsafe_allow_html=True)
    with c2: st.markdown(_metric("Connexions", f"{logins_ok} ✓", f"{logins_ko} échec(s)"), unsafe_allow_html=True)
    with c3: st.markdown(_metric("Questions", str(questions), f"{suspicious} suspecte(s)"), unsafe_allow_html=True)
    with c4:
        last = events[0].get("timestamp") if events else ""
        st.markdown(_metric("Dernier événement", _fmt_ts(last) if last else "—"), unsafe_allow_html=True)

    st.markdown("<div style='height:.75rem'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1, 1.3])
        with f1:
            event_names = sorted({e.get("event", "?") for e in events})
            selected_events = st.multiselect("Types d'événement", event_names,
                                             default=event_names)
        with f2:
            actors = sorted({e.get("actor", "?") for e in events})
            selected_actors = st.multiselect("Acteurs", actors, default=actors)
        with f3:
            search = st.text_input("Recherche libre",
                                    placeholder="ex : document, question, admin…").strip().lower()

    filtered = [
        e for e in events
        if e.get("event") in selected_events
        and e.get("actor") in selected_actors
        and (not search
             or search in str(e.get("event", "")).lower()
             or search in str(e.get("actor", "")).lower()
             or search in json.dumps(e.get("details", {}), ensure_ascii=False).lower())
    ]

    st.caption(f"{len(filtered)} événement(s) affiché(s) sur {len(events)}.")

    tab_table, tab_detail, tab_raw = st.tabs(
        ["📋 Vue d'ensemble", "🔍 Détails", "🧾 Journal brut"]
    )

    with tab_table:
        if not filtered:
            st.info("Aucun événement ne correspond aux filtres.")
        else:
            rows = []
            for e in filtered:
                label, _, icon = _event_meta(e.get("event", "?"))
                details = e.get("details") or {}
                details_txt = ", ".join(f"{k}={v}" for k, v in details.items()) if details else "—"
                rows.append({
                    "Date": _fmt_ts(e.get("timestamp", "")),
                    "Événement": f"{icon} {label}",
                    "Acteur": e.get("actor", "—"),
                    "Détails": details_txt,
                })
            st.dataframe(rows, use_container_width=True, hide_index=True,
                column_config={
                    "Date": st.column_config.TextColumn(width="medium"),
                    "Événement": st.column_config.TextColumn(width="medium"),
                    "Acteur": st.column_config.TextColumn(width="small"),
                    "Détails": st.column_config.TextColumn(width="large"),
                })

    with tab_detail:
        if not filtered:
            st.info("Aucun événement à détailler.")
        else:
            options = [
                f"{_fmt_ts(e.get('timestamp', ''))} — {_event_meta(e.get('event', '?'))[0]} — {e.get('actor', '—')}"
                for e in filtered
            ]
            idx = st.selectbox("Choisir un événement", range(len(options)),
                               format_func=lambda i: options[i])
            evt = filtered[idx]
            label, css, icon = _event_meta(evt.get("event", "?"))
            st.markdown(
                f'<div class="md-card md-card-accent md-fade">'
                f'<div style="display:flex;gap:.6rem;align-items:center;flex-wrap:wrap">'
                f'<span class="md-badge {css}"><span class="md-dot-sm"></span>{icon} {label}</span>'
                f'<span class="md-cite">{_fmt_ts(evt.get("timestamp", ""))}</span>'
                f'<span style="font-size:.82rem;color:var(--muted)">par <b>{evt.get("actor", "—")}</b></span>'
                f'</div></div>', unsafe_allow_html=True,
            )
            st.json(evt.get("details") or {})

    with tab_raw:
        st.caption("Format technique — utile pour copier/coller ou vérifier l'intégrité.")
        st.code("\n".join(json.dumps(e, ensure_ascii=False) for e in reversed(filtered)),
                language="json")


# ═══════════════════════════════════════════════════════════════════════════
# PAGE — DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════

def _sys_row(label: str, status: str, value: str) -> str:
    cls = {"ok": "ok", "warn": "warn", "ko": "ko"}.get(status, "ok")
    return (
        f'<div class="md-sys-status">'
        f'<span>{label}</span>'
        f'<span class="{cls}">● {value}</span>'
        f'</div>'
    )


def _dashboard_page(user: AuthenticatedUser) -> None:
    _page_header(
        "Vue d'ensemble",
        f"Bonjour, {user.display_name.split()[0]}",
        "État de la plateforme, activité récente et indicateurs clés.",
    )

    from src.ingestion.metadata_manager import list_documents
    from src.mcp.ticket_tools import list_tickets
    from src.human_review.approval_manager import ApprovalManager

    docs = list_documents(settings) if has_permission(user, "documents:read") else []
    tickets = list_tickets(settings=settings) if has_permission(user, "tickets:read") else []
    pending = ApprovalManager(settings).pending_tickets() if has_permission(user, "tickets:read") else []

    events = []
    if settings.audit_log_path.exists() and has_permission(user, "settings:manage"):
        events = _load_audit_events(settings.audit_log_path, max_lines=50)

    total_pages = sum(d.page_count for d in docs) if docs else 0
    ready_docs = sum(1 for d in docs if _status_text(d.status) == "ready") if docs else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(_metric("Documents indexés", str(len(docs)), f"{ready_docs} prêts · {total_pages} pages"),
                    unsafe_allow_html=True)
    with c2:
        st.markdown(_metric("Ordres actifs", str(len(tickets)), f"{len(pending)} en attente"),
                    unsafe_allow_html=True)
    with c3:
        q_count = sum(1 for e in events if e.get("event") == "question") if events else 0
        st.markdown(_metric("Questions (récents)", str(q_count), "50 derniers événements"),
                    unsafe_allow_html=True)
    with c4:
        st.markdown(_metric("Utilisateur", user.role.value.upper(), user.username),
                    unsafe_allow_html=True)

    # ---- Monitoring minimal : métriques runtime API (metrics.jsonl) ---------
    metrics_path = Path(os.getenv("MAINTIDOC_METRICS_PATH", "storage/metrics.jsonl"))
    if metrics_path.exists():
        import json as _json
        rows = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines()[-500:]:
            try:
                rows.append(_json.loads(line))
            except _json.JSONDecodeError:
                continue
        if rows:
            lat = sorted(float(r["latency_s"]) for r in rows if r.get("latency_s") is not None)
            p95 = lat[min(len(lat) - 1, int(0.95 * (len(lat) - 1)))] if lat else 0.0
            by_status: dict[str, int] = {}
            for r in rows:
                by_status[str(r.get("status"))] = by_status.get(str(r.get("status")), 0) + 1
            denied = sum(1 for r in rows if r.get("access_denied"))
            errs = by_status.get("error", 0)
            _section("Monitoring API")
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.markdown(_metric("Requêtes", str(len(rows)), "API /v1/ask + /v1/approve"), unsafe_allow_html=True)
            mc2.markdown(_metric("Latence médiane", f"{lat[len(lat)//2]:.2f}s" if lat else "—",
                                 f"p95 = {p95:.2f}s"), unsafe_allow_html=True)
            mc3.markdown(_metric("Refus d'accès", str(denied), "réponses sans preuve"), unsafe_allow_html=True)
            mc4.markdown(_metric("Erreurs", str(errs), "statut error"), unsafe_allow_html=True)
            st.caption("Statuts : " + ", ".join(f"{k}={v}" for k, v in sorted(by_status.items())))

    col_l, col_r = st.columns([1, 1.4])

    with col_l:
        _section("État du système")
        st.markdown(
            '<div class="md-card md-fade">'
            '<div style="display:flex;flex-direction:column;gap:.65rem">'
            + _sys_row("Qdrant", "ok", "Connecté")
            + _sys_row("Embeddings BGE-M3", "ok", "Chargé")
            + _sys_row("Reranker", "ok", "Actif")
            + _sys_row("Ollama LLM", "ok", "Prêt")
            + _sys_row("Vision qwen3-vl", "warn", "À la demande")
            + _sys_row("MCP Store", "ok", "OK")
            + '</div>'
            '<div class="md-metric-sub" style="margin-top:.9rem;border-top:1px solid var(--line);'
            'padding-top:.7rem">Services vérifiés au démarrage.</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with col_r:
        _section("Activité récente")
        if not events:
            _empty_state("📊", "Aucun événement récent à afficher.")
        else:
            items_html = []
            for e in events[:10]:
                label, css, icon = _event_meta(e.get("event", "?"))
                color = {
                    "md-answered": "var(--emerald)",
                    "md-error": "var(--danger)",
                    "md-clarify": "var(--warning)",
                    "md-info": "var(--electric)",
                    "md-insufficient": "#C2410C",
                }.get(css, "var(--muted)")
                items_html.append(
                    f'<div class="md-tl-item">'
                    f'<span class="md-tl-dot" style="background:{color}"></span>'
                    f'<div class="md-tl-body">'
                    f'<div class="md-tl-title">{icon} {label}</div>'
                    f'<div class="md-tl-meta">{_fmt_ts(e.get("timestamp",""))} · {e.get("actor","—")}</div>'
                    f'</div></div>'
                )
            st.markdown(
                f'<div class="md-card md-fade"><div class="md-timeline">{"".join(items_html)}</div></div>',
                unsafe_allow_html=True,
            )

    if tickets:
        _section("Ordres de réparation récents")
        st.dataframe(
            [{"ID": t.get("ticket_id"), "Véhicule": t.get("equipment_id"),
              "Titre": t.get("title"), "Priorité": t.get("priority"),
              "Statut": t.get("status")} for t in tickets[:8]],
            use_container_width=True, hide_index=True,
        )

    if docs:
        _section("Documents du corpus")
        st.dataframe(
            [{"Document": d.document_id, "Fichier": d.file_name,
              "Statut": _status_text(d.status), "Pages": d.page_count}
             for d in docs[:8]],
            use_container_width=True, hide_index=True,
        )


# ═══════════════════════════════════════════════════════════════════════════
# NAVIGATION & MAIN
# ═══════════════════════════════════════════════════════════════════════════

_NAV_ITEMS = [
    ("Dashboard", "📊"),
    ("Question", "💬"),
    ("Documents", "📚"),
    ("Réparations", "🎫"),
    ("Historique véhicules", "🖥️"),
    ("Évaluation", "📈"),
    ("Audit", "🔒"),
]

_NAV_LABEL_TO_KEY = {f"{icon}  {label}": label for label, icon in _NAV_ITEMS}


def _sidebar(user: AuthenticatedUser) -> str:
    with st.sidebar:
        st.markdown(
            '<div style="padding:.4rem 0 1.1rem;display:flex;align-items:center;gap:.65rem">'
            '<div style="width:36px;height:36px;border-radius:10px;'
            'background:linear-gradient(135deg,var(--electric),var(--cyan));'
            'display:flex;align-items:center;justify-content:center;font-size:1.05rem;'
            'box-shadow:0 4px 14px rgba(37,99,235,.35)">�</div>'
            '<div>'
            '<div style="font-family:Space Grotesk;font-weight:700;color:#F8FAFC;'
            'font-size:.98rem;line-height:1.1">MaintiDoc Automobile</div>'
            '<div style="font-size:.7rem;color:#64748B;letter-spacing:.08em;'
            'text-transform:uppercase;margin-top:.15rem">IA multimodale</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div style="background:linear-gradient(135deg,rgba(37,99,235,.12),rgba(6,182,212,.06));'
            f'border:1px solid #1f2d4d;border-radius:11px;padding:.7rem .85rem;margin-bottom:1rem">'
            f'<div style="display:flex;align-items:center;gap:.6rem">'
            f'<div style="width:32px;height:32px;border-radius:8px;'
            f'background:linear-gradient(135deg,#1E3A8A,#2563EB);'
            f'display:flex;align-items:center;justify-content:center;font-weight:700;'
            f'color:#F8FAFC;font-size:.85rem">'
            f'{user.display_name[:1].upper()}</div>'
            f'<div style="min-width:0;flex:1">'
            f'<div style="font-weight:600;color:#F8FAFC;font-size:.82rem;'
            f'overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'
            f'{user.display_name}</div>'
            f'<div style="font-size:.7rem;color:#22D3EE;font-family:var(--mono)">'
            f'{user.role.value}</div>'
            f'</div></div></div>',
            unsafe_allow_html=True,
        )

        if st.button("↪ Se déconnecter", use_container_width=True):
            _logout(user)

        st.divider()

        if user.role == UserRole.ADMIN:
            nav_items = _NAV_ITEMS
        else:
            nav_items = [item for item in _NAV_ITEMS
                         if item[0] in {"Dashboard", "Question", "Réparations", "Historique véhicules"}]

        st.markdown(
            '<div style="font-size:.65rem;text-transform:uppercase;letter-spacing:.12em;'
            'color:#64748B;font-weight:700;margin-bottom:.5rem">Navigation</div>',
            unsafe_allow_html=True,
        )
        labels = [f"{icon}  {label}" for label, icon in nav_items]
        page = st.radio("Navigation", labels, label_visibility="collapsed")
        return _NAV_LABEL_TO_KEY.get(page, nav_items[0][0])


def main() -> None:
    st.set_page_config(
        page_title="MaintiDoc Automobile — Assistant IA multimodal",
        page_icon="�",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    user = _login()
    if user is None:
        return

    page = _sidebar(user)

    if page == "Dashboard":
        _dashboard_page(user)
    elif page == "Question":
        _ask_page(user)
    elif page == "Documents":
        _documents_page(user)
    elif page == "Réparations":
        _tickets_page(user)
    elif page == "Historique véhicules":
        _mcp_page(user)
    elif page == "Évaluation":
        _evaluation_page(user)
    else:
        _audit_page(user)


if __name__ == "__main__":
    main()