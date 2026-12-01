"""Shared UI tokens for the Workspace and Run Trace views.

The type scale and the light/dark colours live in `.streamlit/config.toml` ([theme],
[theme.light], [theme.dark]). This module holds what the theme cannot express: the fixed
status palette, status icons, small HTML helpers and a minimal CSS layer.

Rules:
- Text never gets a fixed colour (Streamlit follows the browser's light/dark theme);
  secondary text is dimmed with opacity (`DIM`).
- Status colours are fixed and always paired with an icon + label.
- No global button override: hierarchy comes from `type="primary"|"secondary"|"tertiary"`.
"""
from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import streamlit as st

# Status palette (fixed, never reused for series); always paired with an icon + label.
GOOD, WARN, CRIT, INFO, MUTED = "#0ca30c", "#fab219", "#d03b3b", "#2a78d6", "#9a9a96"
INK = "#6b6b68"     # neutral MARK colour (badges, ticks): mid-grey, visible on light and dark
DIM = "opacity:0.72"

# Streamlit material icons (font-backed, so they render where emoji fonts are missing).
STATUS_ICON = {"completed": ":green[:material/check_circle:]", "failed": ":red[:material/cancel:]",
               "running": ":blue[:material/pending:]", "pending": ":gray[:material/schedule:]",
               "bypassed": ":gray[:material/redo:]", "cancelled": ":gray[:material/block:]"}


def badge(text: str, color: str) -> str:
    return (f"<span style='display:inline-block;padding:2px 10px;margin-right:6px;border-radius:3px;"
            f"font-size:0.78rem;font-weight:600;letter-spacing:0.03em;color:#fff;background:{color}'>"
            f"{html.escape(text)}</span>")


def chip(text: str) -> str:
    """Neutral outlined pill for read-only settings (theme-safe: border + inherited text)."""
    return (f"<span style='display:inline-block;padding:1px 9px;margin:0 6px 4px 0;border-radius:999px;"
            f"font-size:0.75rem;border:1px solid {INK};{DIM}'>{html.escape(text)}</span>")


def project_status(p: Dict[str, Any]) -> Tuple[str, str, str]:
    """(material icon markdown, label, colour) for a project row from GET /projects."""
    # Same precedence as the old archive: a run with a report counts as completed even if a
    # follow-up-lane task failed (/projects' has_failed_tasks counts those too).
    if p.get("is_running"):
        return ":blue[:material/pending:]", "running", INFO
    if p.get("has_report") and p.get("has_dashboard"):
        return ":green[:material/check_circle:]", "completed", GOOD
    if p.get("has_failed_tasks"):
        return ":red[:material/cancel:]", "failed", CRIT
    return ":gray[:material/radio_button_unchecked:]", "draft", MUTED


def _parse(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        d = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    # The backend stamps naive local time (datetime.now()); read it as local.
    return d if d.tzinfo else d.astimezone()


def rel_time(ts: Optional[str]) -> str:
    """'3m', '5h', '2d', or a date for anything older than two weeks."""
    d = _parse(ts)
    if not d:
        return ""
    s = (datetime.now(timezone.utc) - d).total_seconds()
    if s < 60:
        return "now"
    if s < 3600:
        return f"{int(s // 60)}m"
    if s < 86400:
        return f"{int(s // 3600)}h"
    if s < 14 * 86400:
        return f"{int(s // 86400)}d"
    return d.strftime("%b %d")


def elapsed(start: Optional[str], end: Optional[str] = None) -> str:
    a, b = _parse(start), _parse(end) or datetime.now(timezone.utc)
    if not a:
        return "–"
    s = max(0, int((b - a).total_seconds()))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60:02d}s"
    return f"{s // 3600}h {(s % 3600) // 60:02d}m"


_CSS = """
<style>
/* Tighter vertical rhythm than Streamlit's default for a dense workspace. */
.block-container { padding-top: 2.6rem !important; padding-bottom: 2rem !important; }
[data-testid="stSidebarContent"] [data-testid="stVerticalBlock"] { gap: 0.45rem; }

/* Sidebar project rows: tertiary buttons rendered as one-line, left-aligned list rows. */
[data-testid="stSidebar"] [class*="st-key-load_"] button {
    justify-content: flex-start; text-align: left; width: 100%;
    padding: 0.1rem 0.25rem; min-height: 0; font-weight: 500;
}
[data-testid="stSidebar"] [class*="st-key-load_"] button > div,
[data-testid="stSidebar"] [class*="st-key-load_"] button p {
    text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 100%;
}
[data-testid="stSidebar"] [class*="st-key-projrow"] { padding: 0.25rem 0.35rem 0.35rem; border-radius: 0.4rem; }
[data-testid="stSidebar"] [class*="st-key-projrow"] [data-testid="stVerticalBlock"] { gap: 0.1rem; }
[data-testid="stSidebar"] [class*="st-key-projrow_active_"] { background: rgba(42,120,214,0.14); }

/* Compact ⋮ buttons so a project row is one text line high. */
[data-testid="stSidebar"] [class*="st-key-menu_"] button { min-height: 0; padding: 0.1rem 0.3rem; }
[data-testid="stSidebar"] [class*="st-key-projrow"] [data-testid="stHorizontalBlock"] { min-height: 0; }

/* Run-option toggles: same baseline. */
[class*="st-key-run_opts"] [data-testid="stCheckbox"] { margin: 0; }

/* ⋮ menus: an icon only, without the popover's dropdown chevron. */
[class*="st-key-menu_"] [data-testid="stPopoverButton"] > div > :last-child:not(:first-child),
[class*="st-key-session_more"] [data-testid="stPopoverButton"] > div > :last-child:not(:first-child) {
    display: none;
}

/* Small meta lines (IDs, timestamps, models). */
.gads-meta { font-size: 0.78rem; opacity: 0.72; line-height: 1.35; }
.gads-meta code { font-size: 0.74rem; }
.gads-obj { font-size: 0.78rem; opacity: 0.6; font-style: italic; line-height: 1.3;
            overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.gads-brand { font-weight: 700; letter-spacing: 0.04em; font-size: 1.05rem; line-height: 1.2; }
.gads-brand-sub { font-size: 0.75rem; opacity: 0.6; line-height: 1.3; margin-bottom: 0.6rem; }
.gads-section { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
                opacity: 0.6; margin-top: 0.4rem; }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)
