"""Tableau de bord Streamlit inspiré d'une console de supervision industrielle moderne."""

from __future__ import annotations

import html
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from src.dashboard.api_client import MaintenanceAPIClient

PRIMARY_BLUE = "#C6923A"
PRIMARY_DARK = "#162A22"
GREEN_OK = "#26734D"
AMBER_WARN = "#C6923A"
RED_CRIT = "#DC2626"

SEVERITY_COLORS: Dict[str, str] = {
    "NORMAL": GREEN_OK,
    "SURVEILLANCE": AMBER_WARN,
    "CRITIQUE": RED_CRIT,
}

PRESET_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "nominal": {
        "machine_id": "M-101",
        "machine_type": "M",
        "air_temperature": 298.5,
        "process_temperature": 309.0,
        "rotational_speed": 1520,
        "torque": 40.0,
        "tool_wear": 45,
    },
    "critical_hdf_osf": {
        "machine_id": "M-204",
        "machine_type": "L",
        "air_temperature": 303.0,
        "process_temperature": 311.0,
        "rotational_speed": 1300,
        "torque": 62.0,
        "tool_wear": 195,
    },
    "critical_twf": {
        "machine_id": "M-309",
        "machine_type": "H",
        "air_temperature": 299.0,
        "process_temperature": 309.5,
        "rotational_speed": 1500,
        "torque": 38.0,
        "tool_wear": 225,
    },
}

SVG_LOGO = """
<svg width="44" height="44" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="28" height="28" rx="6" fill="#162A22"/>
  <path d="M7 19L11.5 9L15 15.5L18 11.5L21 19" stroke="#C6923A" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

SVG_TEMP = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z"/>
</svg>
"""

SVG_GAUGE = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M12 14l4-4"/>
  <path d="M3.34 19a10 10 0 1 1 17.32 0"/>
</svg>
"""

SVG_WAVE = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
</svg>
"""

SVG_TOOL = """
<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="CURRENT" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
  <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>
</svg>
"""

APP_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;600;700&display=swap');

    section[data-testid="stSidebar"] {
        position: fixed !important;
        top: 0 !important;
        left: 0 !important;
        bottom: 0 !important;
        width: 216px !important;
        min-width: 216px !important;
        height: 100vh !important;
        overflow-y: auto !important;
        z-index: 1000 !important;
        background: #162A22 !important;
        color: #F4F1EA;
        border-right: 1px solid #294638 !important;
    }
    [data-testid="stSidebar"] > div:first-child {
        width: 216px !important;
        min-width: 216px !important;
        height: 100vh !important;
        overflow-y: auto !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 100vh !important;
        background: transparent !important;
    }
    [data-testid="stSidebarHeader"] { display: none !important; }
    [data-testid="stSidebarContent"] {
        padding: 1.2rem 0.55rem 0.7rem !important;
        background: transparent !important;
    }
    [data-testid="stSidebarContent"] > div[data-testid="stVerticalBlock"] {
        display: flex !important;
        flex: 1 1 auto !important;
        flex-direction: column !important;
        min-height: calc(100vh - 1.25rem) !important;
        gap: 0.3rem !important;
    }
    [data-testid="stAppViewContainer"] {
        margin-left: 216px !important;
        width: calc(100% - 216px) !important;
    }
    [data-testid="collapsedControl"] { display: none !important; }
    header[data-testid="stHeader"] {
        background: transparent;
    }
    html, body, .stApp, button, input, select, textarea, code {
        font-family: 'Roboto', Arial, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }
    .stApp {
        background-color: #F4F1EA;
        color: #13231C;
    }
    .block-container {
        padding: 1.1rem 1.5rem 2.5rem;
        max-width: 1500px;
    }

    /* Barre supérieure type hub industriel */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(.topbar-brand) {
        background: linear-gradient(110deg, #FFFFFF 0%, #F7F5EF 100%);
        border: 1px solid #DEDCCF;
        border-radius: 15px;
        padding: 0.35rem 0.65rem;
        box-shadow: 0 5px 18px rgba(22, 42, 34, 0.08);
    }
    .topbar-brand {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .topbar-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #13231C;
        margin: 0;
        line-height: 1.2;
        letter-spacing: -0.025em;
    }
    .topbar-sub {
        font-size: 0.88rem;
        color: #52645A;
        margin: 0.18rem 0 0;
        letter-spacing: 0.01em;
    }
    .status-wrap {
        display: flex;
        justify-content: flex-end;
        align-items: center;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.6rem 1rem;
        border-radius: 999px;
        border: 1px solid #E2DFD3;
        background-color: #F7F5EF;
        font-size: 0.84rem;
        color: #33493C;
        font-weight: 500;
        white-space: nowrap;
    }
    .dot-ok {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #26734D;
        display: inline-block;
    }
    .dot-err {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #DC2626;
        display: inline-block;
    }

    /* Onglets pill bleu comme le menu actif du modèle */
    [data-baseweb="tab-list"] {
        display: flex;
        width: fit-content;
        gap: 0.35rem;
        background-color: #FFFFFF;
        padding: 0.32rem;
        border-radius: 8px;
        border: 1px solid #E2DFD3;
        margin-top: 0.3rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 1px 3px rgba(22, 42, 34, 0.04);
    }
    [data-baseweb="tab"] {
        font-size: 0.78rem;
        font-weight: 500;
        color: #3D5045;
        padding: 0.45rem 1.15rem;
        border-radius: 6px !important;
        background-color: transparent !important;
        border: none !important;
    }
    [data-baseweb="tab"]:hover {
        color: #13231C;
    }
    [data-baseweb="tab"][aria-selected="true"] {
        background-color: #C6923A !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }
    [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Cartes KPI et conteneurs */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2DFD3;
        border-top: 3px solid #162A22;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 6px rgba(22, 42, 34, 0.03);
    }
    .st-key-overview-kpis [data-testid="stColumn"]:nth-child(even) [data-testid="stMetric"] {
        border-top-color: #C6923A;
    }
    .st-key-overview-kpis [data-testid="stTooltipIcon"],
    .st-key-overview-kpis [data-testid="stMetric"] svg {
        display: none !important;
    }
    [data-testid="stMetricLabel"] {
        color: #52645A;
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    [data-testid="stMetricValue"] {
        color: #13231C;
        font-size: 1.35rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
    }
    [data-testid="stForm"],
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2DFD3;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(22, 42, 34, 0.04);
    }

    /* Cartes capteurs verticales (style gauche de la capture) */
    .sensor-card {
        background-color: #FFFFFF;
        border: 1px solid #E2DFD3;
        border-radius: 9px;
        padding: 0.95rem 0.75rem;
        margin-bottom: 0.75rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(22, 42, 34, 0.03);
    }
    .sensor-card-warn {
        background-color: #FFFDF7;
        border: 1.5px solid #C6923A;
    }
    .sensor-card-crit {
        background-color: #FEF2F2;
        border: 1.5px solid #DC2626;
    }
    .sensor-badge {
        font-size: 0.72rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
        color: #3D5045;
    }
    .sensor-badge-warn {
        color: #856404;
    }
    .sensor-badge-crit {
        color: #B91C1C;
    }
    .sensor-icon {
        margin: 0.25rem 0 0.35rem 0;
    }
    .sensor-val {
        font-size: 1.16rem;
        font-weight: 700;
        color: #13231C;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .sensor-label {
        font-size: 0.7rem;
        color: #52645A;
        margin-top: 0.15rem;
    }

    /* Carte Predictive Maintenance Insight */
    .insight-card {
        background-color: #FFFFFF;
        border: 1px solid #E2DFD3;
        border-radius: 9px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(22, 42, 34, 0.04);
    }
    .insight-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #13231C;
        margin: 0 0 0.75rem 0;
    }
    .insight-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.65rem 1rem;
        margin-bottom: 0.9rem;
    }
    .insight-meta-label {
        font-size: 0.74rem;
        color: #52645A;
        margin-bottom: 0.1rem;
    }
    .insight-meta-val {
        font-size: 0.9rem;
        font-weight: 600;
        color: #13231C;
    }
    .insight-warn-box {
        border-top: 1px solid #ECE9DF;
        padding-top: 0.75rem;
        font-size: 0.84rem;
        color: #33493C;
        line-height: 1.45;
    }
    .diagnostic-factors {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
        gap: 0.45rem;
        margin: 0.2rem 0 0.75rem;
    }
    .factor-chip {
        background: #F7F5EF;
        border: 1px solid #E2DFD3;
        border-radius: 7px;
        padding: 0.45rem 0.55rem;
        min-width: 0;
    }
    .factor-label {
        display: block;
        color: #52645A;
        font-size: 0.68rem;
        line-height: 1.25;
    }
    .factor-value {
        display: block;
        color: #13231C;
        font-size: 0.79rem;
        font-weight: 600;
        margin-top: 0.12rem;
        overflow-wrap: anywhere;
    }
    .factor-modes {
        grid-column: 1 / -1;
        color: #3D5045;
        font-size: 0.74rem;
        line-height: 1.4;
        padding: 0.1rem 0.15rem;
    }
    .failure-analysis {
        background: #FFFFFF;
        border: 1px solid #E2DFD3;
        border-radius: 9px;
        margin: 0.35rem 0 0.75rem;
        padding: 0.8rem;
    }
    .failure-analysis-title {
        color: #13231C;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }
    .failure-alert {
        border-left: 3px solid #26734D;
        border-radius: 6px;
        display: flex;
        flex-direction: column;
        gap: 0.12rem;
        margin-bottom: 0.55rem;
        padding: 0.48rem 0.6rem;
        background: #D4EDDA;
        color: #155724;
        font-size: 0.7rem;
        line-height: 1.4;
    }
    .failure-alert.warn {
        border-left-color: #C6923A;
        background: #FFF3CD;
        color: #856404;
    }
    .failure-alert.critical {
        border-left-color: #DC2626;
        background: #FEF2F2;
        color: #991B1B;
    }
    .failure-alert span {
        color: #3D5045;
        font-size: 0.68rem;
    }
    .failure-mode-list {
        display: flex;
        flex-direction: column;
        gap: 0.32rem;
    }
    .failure-mode-row {
        align-items: flex-start;
        background: #FFFFFF;
        border: 1px solid #ECE9DF;
        border-radius: 6px;
        display: flex;
        gap: 0.45rem;
        padding: 0.42rem;
    }
    .failure-mode-code {
        align-items: center;
        background: #E5EEE2;
        border-radius: 5px;
        color: #155724;
        display: inline-flex;
        flex: 0 0 2.3rem;
        font-size: 0.64rem;
        font-weight: 700;
        justify-content: center;
        min-height: 1.35rem;
    }
    .failure-mode-copy {
        display: flex;
        flex: 1;
        flex-direction: column;
        gap: 0.12rem;
        min-width: 0;
    }
    .failure-mode-copy strong {
        color: #24392C;
        font-size: 0.68rem;
        line-height: 1.35;
    }
    .failure-mode-copy span {
        color: #52645A;
        font-size: 0.65rem;
        line-height: 1.4;
    }
    .failure-mode-status {
        border-radius: 999px;
        flex: 0 0 auto;
        font-size: 0.57rem;
        font-weight: 700;
        padding: 0.15rem 0.35rem;
    }
    .failure-mode-status.normal { background: #D4EDDA; color: #155724; }
    .failure-mode-status.warn { background: #FFF3CD; color: #856404; }
    .failure-mode-status.critical { background: #FEE2E2; color: #991B1B; }
    .failure-analysis-empty {
        color: #52645A;
        font-size: 0.68rem;
        line-height: 1.4;
        padding: 0.35rem 0.1rem;
    }
    .failure-factor-list {
        border-top: 1px solid #ECE9DF;
        margin-top: 0.55rem;
        padding-top: 0.45rem;
    }
    .failure-factor-heading {
        color: #52645A;
        font-size: 0.63rem;
        font-weight: 700;
        margin-bottom: 0.22rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .failure-factor-row {
        align-items: center;
        border-bottom: 1px solid #ECE9DF;
        color: #3D5045;
        display: grid;
        font-size: 0.65rem;
        gap: 0.35rem;
        grid-template-columns: minmax(90px, 1fr) auto 8px;
        min-height: 1.55rem;
    }
    .failure-factor-row:last-child { border-bottom: 0; }
    .failure-factor-row strong { color: #13231C; font-size: 0.66rem; font-weight: 600; }
    .failure-factor-row i {
        background: #26734D;
        border-radius: 50%;
        height: 7px;
        width: 7px;
    }
    .failure-factor-row i.warn { background: #C6923A; }
    .failure-factor-row i.critical { background: #DC2626; }

    /* Carte AI Assistant (style fenêtre droite de la capture) */
    .assistant-shell {
        background-color: #FFFFFF;
        border: 1px solid #E2DFD3;
        border-radius: 9px;
        overflow: hidden;
        box-shadow: 0 2px 10px rgba(22, 42, 34, 0.05);
        margin-bottom: 0.8rem;
    }
    .assistant-head {
        background-color: #FFFFFF;
        color: #13231C;
        padding: 0.65rem 1rem;
        border-bottom: 3px solid #C6923A;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .assistant-head-left {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .assistant-avatar {
        width: 24px;
        height: 24px;
        border-radius: 50%;
        background-color: #C6923A;
        color: #13231C;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.7rem;
        font-weight: 700;
    }
    .assistant-source {
        font-size: 0.73rem;
        color: #52645A;
    }
    .assistant-body {
        padding: 1rem 1.15rem;
        color: #24392C;
        font-size: 0.78rem;
        line-height: 1.5;
    }
    @media (max-width: 900px) {
        [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
            width: 190px !important;
            min-width: 190px !important;
        }
        [data-testid="stSidebar"] > div:first-child { min-height: 100vh !important; }
        [data-testid="stSidebarContent"] { padding: 1.2rem 0.45rem 0.7rem !important; }
        [data-testid="stSidebarContent"] > div[data-testid="stVerticalBlock"] {
            min-height: calc(100vh - 1.25rem) !important;
        }
        [data-testid="stAppViewContainer"] {
            margin-left: 190px !important;
            width: calc(100% - 190px) !important;
        }
        .block-container { padding: 1rem 0.75rem 2rem; }
        [data-baseweb="tab-list"] { width: 100%; overflow-x: auto; }
        [data-baseweb="tab"] { padding: 0.45rem 0.7rem; white-space: nowrap; }
        .topbar-title { font-size: 1.25rem; }
        .topbar-sub { font-size: 0.76rem; }
        .topbar-brand { gap: 0.7rem; }
    }
    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        display: none !important;
    }
    .st-key-dashboard-nav {
        width: 100%;
        min-height: calc(100vh - 1.25rem);
        position: relative;
        display: flex;
        flex-direction: column;
        padding: 0.1rem 0;
    }
    .st-key-dashboard-nav [data-testid="stVerticalBlock"] {
        display: flex;
        flex: 1;
        flex-direction: column;
        min-height: calc(100vh - 1.25rem);
        gap: 0.3rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.3rem !important;
    }
    .st-key-dashboard-nav [data-testid="stElementContainer"] {
        width: 100%;
        margin: 0 !important;
        padding: 0 !important;
    }
    .st-key-dashboard-nav [data-testid="stElementContainer"]:has(.nav-footer) {
        margin-top: auto !important;
    }
    section[data-testid="stSidebar"] .nav-brand {
        display: flex;
        flex-direction: row;
        align-items: center;
        gap: 0.65rem;
        padding: 0.2rem 0.15rem 1.5rem;
        margin: 0;
    }
    section[data-testid="stSidebar"] .nav-brand-icon {
        width: 38px;
        height: 38px;
        flex: 0 0 38px;
        background: #1F382E;
        border-radius: 9px;
    }
    section[data-testid="stSidebar"] .nav-brand-icon svg {
        display: block;
        width: 38px !important;
        height: 38px !important;
    }
    section[data-testid="stSidebar"] .nav-brand-icon svg rect {
        fill: #1F382E;
    }
    section[data-testid="stSidebar"] .nav-brand-icon svg path {
        stroke: #C6923A;
    }
    section[data-testid="stSidebar"] .nav-brand-name {
        color: #FFFFFF;
        font-size: 0.85rem;
        line-height: 1.25;
        font-weight: 700;
        white-space: nowrap;
        letter-spacing: -0.025em;
    }
    .nav-brand-copy {
        min-width: 0;
        flex: 1 1 auto;
    }
    section[data-testid="stSidebar"] .nav-brand-sub {
        color: #9DB0A8;
        font-size: 0.65rem;
        margin-top: 0.15rem;
    }
    .st-key-dashboard-nav [data-testid="stButton"] > button {
        box-sizing: border-box;
        display: flex !important;
        width: 100%;
        min-height: 2.15rem;
        justify-content: flex-start;
        text-align: left;
        padding: 0.35rem 0.55rem;
        margin: 0 !important;
        border: 1px solid transparent;
        border-radius: 8px;
        color: #E1E9DE;
        background: transparent;
        box-shadow: none;
        font-size: 0.69rem;
        font-weight: 500;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .st-key-dashboard-nav [data-testid="stButton"] > button p {
        width: 100%;
        margin: 0 !important;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        font-size: inherit;
        line-height: 1.1;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] {
        width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button {
        box-sizing: border-box !important;
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        width: 100% !important;
        min-height: 2.35rem !important;
        margin: 0 !important;
        padding: 0.45rem 0.65rem !important;
        text-align: left !important;
        white-space: nowrap !important;
        font-size: 0.78rem !important;
        color: #E1E9DE !important;
        background-color: transparent;
        border-color: transparent;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button > div {
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button p {
        width: 100%;
        margin: 0 !important;
        text-align: left !important;
        white-space: nowrap !important;
        color: inherit !important;
    }
    .st-key-dashboard-nav [data-testid="stButton"] > button:hover {
        color: #F4F1EA;
        background: #284538;
        border-color: #365343;
    }
    .st-key-dashboard-nav [data-testid="stButton"] > button[kind="primary"] {
        color: #13231C;
        background: #C6923A;
        border-color: #C6923A;
        box-shadow: none;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {
        position: relative;
        color: #13231C !important;
        background: #C6923A !important;
        border-color: #C6923A !important;
        box-shadow: none !important;
    }
    [data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]::before {
        content: "";
        position: absolute;
        left: 0;
        top: 0.35rem;
        bottom: 0.35rem;
        width: 3px;
        border-radius: 0 3px 3px 0;
        background: #162A22;
    }
    .nav-footer {
        color: #E1E9DE;
        background: #223B30;
        border-radius: 8px;
        font-size: 0.67rem;
        line-height: 1.45;
        position: fixed;
        left: 0.8rem;
        bottom: 0.8rem;
        width: 180px;
        margin-top: auto !important;
        padding: 0.55rem;
    }
    .page-heading {
        margin: 0.15rem 0 1rem;
    }
    .page-heading-title {
        color: #13231C;
        font-size: 1.15rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.3;
    }
    .page-heading-subtitle {
        color: #52645A;
        font-size: 0.78rem;
        margin-top: 0.2rem;
    }
    .assistant-steps {
        margin: 0.6rem 0 0 0;
        padding-left: 1.15rem;
    }
    .assistant-steps li {
        margin-bottom: 0.3rem;
    }

    .summary-header {
        font-size: 0.9rem;
        font-weight: 600;
        color: #13231C;
        margin: 0.25rem 0 0.75rem 0;
    }

    /* Boutons */
    .stButton > button,
    .stFormSubmitButton > button {
        font-size: 0.84rem;
        font-weight: 500;
        border-radius: 8px;
        border: 1px solid #D5D2C4;
        background-color: #FFFFFF;
        color: #13231C;
        padding: 0.44rem 0.9rem;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #F7F5EF;
        border-color: #87968A;
        color: #13231C;
    }
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"] {
        background-color: #C6923A;
        border-color: #C6923A;
        color: #13231C;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover {
        background-color: #B6822D;
        border-color: #B6822D;
        color: #13231C;
    }
    /* Champs et en-têtes de tableaux clairs. */
    [data-testid="stMain"] [data-baseweb="input"],
    [data-testid="stMain"] [data-baseweb="textarea"],
    [data-testid="stMain"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-color: #D5D2C4 !important;
        color: #13231C !important;
    }
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] select,
    [data-testid="stMain"] [data-baseweb="select"] span {
        color: #13231C !important;
    }
    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea,
    [data-testid="stMain"] select,
    [data-testid="stDataFrame"] thead,
    [data-testid="stDataFrame"] th,
    [data-testid="stDataFrame"] [role="columnheader"] {
        background-color: #FFFFFF !important;
        color: #13231C !important;
    }
    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] [role="option"] {
        background-color: #FFFFFF !important;
        color: #13231C !important;
    }
</style>
"""


def _resolve_api_url() -> str:
    """Retourne l'URL du backend FastAPI depuis l'environnement ou par défaut."""
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip() or "http://127.0.0.1:8000"


def _init_form_defaults() -> None:
    """Initialise les champs du formulaire de simulation dans la session Streamlit."""
    for key, val in PRESET_SCENARIOS["nominal"].items():
        state_key = f"form_{key}"
        if state_key not in st.session_state:
            st.session_state[state_key] = val


def _apply_preset(preset_key: str) -> None:
    """Applique un jeu de paramètres prédéfini au formulaire."""
    for key, val in PRESET_SCENARIOS[preset_key].items():
        st.session_state[f"form_{key}"] = val


def _format_dialect_name(dialect: str) -> str:
    """Formate proprement le nom du moteur de base de données pour l'affichage."""
    mapping = {"sqlite": "SQLite", "postgresql": "PostgreSQL"}
    return mapping.get(dialect.lower(), dialect)


MACHINE_TYPE_NAMES = {
    "L": "Faible / Low",
    "M": "Moyen / Medium",
    "H": "Élevé / High",
}

FAILURE_MODE_LABELS = {
    "TWF": "TWF — Usure outil (Tool Wear Failure)",
    "HDF": "HDF — Dissipation thermique (Heat Dissipation Failure)",
    "OSF": "OSF — Surcharge mécanique (Overstrain Failure)",
    "PWF": "PWF — Puissance (Power Failure)",
    "RNF": "RNF — Aléatoire (Random Failure)",
}

OSF_THRESHOLDS_BY_TYPE = {"L": 11000.0, "M": 12000.0, "H": 13000.0}


def _machine_type_label(machine_type: Any) -> str:
    """Retourne le code de type accompagné d'une signification lisible."""
    code = str(machine_type or "").strip().upper()
    if not code:
        return "Type inconnu"
    meaning = MACHINE_TYPE_NAMES.get(code, "Signification inconnue")
    return f"Type {code} ({meaning})"


def _machine_display_label(machine_id: Any, machine_type: Any) -> str:
    """Construit le libellé machine affiché dans les sélecteurs et synthèses."""
    return f"{machine_id} — {_machine_type_label(machine_type)}"


def _format_failure_modes(modes: Any) -> str:
    """Traduit les codes de panne sans perdre les codes utiles au diagnostic."""
    if not isinstance(modes, (list, tuple)) or not modes:
        return "Aucun"
    labels = [
        FAILURE_MODE_LABELS.get(str(mode).upper(), str(mode))
        for mode in modes
    ]
    return " · ".join(labels)


def _format_factor(value: Any, suffix: str, decimals: int = 1) -> str:
    """Formate proprement une valeur de capteur ou une grandeur physique."""
    try:
        return f"{float(value):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return "—"


def _render_diagnostic_factors(
    sensor_readings: Dict[str, Any],
    ml_prediction: Dict[str, Any],
    suspected_modes: List[str],
) -> str:
    """Rend les capteurs et grandeurs physiques clés sous forme de repères compacts."""
    readings = sensor_readings or {}
    ml = ml_prediction or {}
    values = [
        ("Temp. process", _format_factor(readings.get("process_temperature", readings.get("Process temperature")), " K")),
        ("Vitesse", _format_factor(readings.get("rotational_speed", readings.get("Rotational speed")), " rpm", 0)),
        ("Couple", _format_factor(readings.get("torque", readings.get("Torque")), " Nm")),
        ("Usure outil", _format_factor(readings.get("tool_wear", readings.get("Tool wear")), " min", 0)),
        ("Écart thermique", _format_factor(ml.get("temp_diff_k"), " K")),
        ("Puissance", _format_factor(ml.get("power_w"), " W", 0)),
        ("Usure × couple", _format_factor(ml.get("wear_torque_min_nm"), " min·Nm", 0)),
    ]
    chips = "".join(
        '<div class="factor-chip">'
        f'<span class="factor-label">{html.escape(label)}</span>'
        f'<span class="factor-value">{html.escape(value)}</span>'
        "</div>"
        for label, value in values
    )
    modes = _format_failure_modes(suspected_modes)
    return (
        '<div class="diagnostic-factors">'
        f"{chips}"
        f'<div class="factor-modes"><strong>Modes suspectés :</strong> {html.escape(modes)}</div>'
        "</div>"
    )


def _render_failure_analysis(
    sensor_readings: Dict[str, Any],
    ml_prediction: Dict[str, Any],
    suspected_modes: List[str],
    severity: str,
) -> str:
    """Explique visuellement la sévérité, les modes suspectés et leurs facteurs."""
    readings = sensor_readings or {}
    ml = ml_prediction or {}
    modes = [str(mode).upper() for mode in (suspected_modes or [])]

    machine_type = str(readings.get("machine_type", readings.get("Type", "L"))).upper()
    osf_limit = OSF_THRESHOLDS_BY_TYPE.get(machine_type, OSF_THRESHOLDS_BY_TYPE["L"])
    process_temp = readings.get("process_temperature", readings.get("Process temperature"))
    air_temp = readings.get("air_temperature", readings.get("Air temperature"))
    speed = readings.get("rotational_speed", readings.get("Rotational speed"))
    torque = readings.get("torque", readings.get("Torque"))
    tool_wear = readings.get("tool_wear", readings.get("Tool wear"))

    try:
        temp_diff = float(ml.get("temp_diff_k"))
    except (TypeError, ValueError):
        try:
            temp_diff = float(process_temp) - float(air_temp)
        except (TypeError, ValueError):
            temp_diff = None
    try:
        power = float(ml.get("power_w"))
    except (TypeError, ValueError):
        try:
            power = float(torque) * (float(speed) * 2.0 * 3.141592653589793 / 60.0)
        except (TypeError, ValueError):
            power = None
    try:
        wear_torque = float(ml.get("wear_torque_min_nm"))
    except (TypeError, ValueError):
        try:
            wear_torque = float(tool_wear) * float(torque)
        except (TypeError, ValueError):
            wear_torque = None

    failure_probability = float(ml.get("failure_probability", 0.0) or 0.0)
    anomaly_score = float(ml.get("anomaly_score", 0.0) or 0.0)
    is_anomaly = bool(ml.get("is_anomaly_detected", False))

    severity_key = str(severity).upper()
    severity_class = {
        "NORMAL": "normal",
        "SURVEILLANCE": "warn",
        "CRITIQUE": "critical",
    }.get(severity_key, "warn")

    severity_reasons: List[str] = []
    if severity_key == "CRITIQUE":
        if failure_probability >= 0.50:
            severity_reasons.append(f"risque ML à {failure_probability:.1%} (seuil critique 50 %)")
        elif modes and failure_probability >= 0.35:
            severity_reasons.append(f"mode suspecté et risque ML à {failure_probability:.1%} (seuil 35 %)")
        elif modes and tool_wear is not None and float(tool_wear) >= 210:
            severity_reasons.append(f"mode suspecté et usure outil à {float(tool_wear):.0f} min (seuil critique 210 min)")
    elif severity_key == "SURVEILLANCE":
        if failure_probability >= 0.25:
            severity_reasons.append(f"risque ML à {failure_probability:.1%} (seuil 25 %)")
        if is_anomaly:
            severity_reasons.append(f"comportement atypique (score {anomaly_score:.1%})")
        if modes:
            severity_reasons.append("un ou plusieurs modes physiques suspectés")
        if tool_wear is not None and float(tool_wear) >= 170:
            severity_reasons.append(f"usure outil à {float(tool_wear):.0f} min (seuil de surveillance 170 min)")

    if severity_key == "NORMAL":
        severity_summary = "Aucun seuil d'alerte n'est actuellement déclenché."
    elif severity_reasons:
        severity_summary = "Sévérité déterminée par : " + " ; ".join(severity_reasons) + "."
    else:
        severity_summary = "La sévérité et les causes ci-dessous proviennent du diagnostic enregistré."

    mode_details: Dict[str, str] = {
        "TWF": (
            f"Usure actuelle : {_format_factor(tool_wear, ' min', 0)}. "
            "Alerte critique à partir de 200 min ; surveillance préventive dès 170 min."
        ),
        "HDF": (
            f"Écart thermique : {_format_factor(temp_diff, ' K')}; vitesse : "
            f"{_format_factor(speed, ' rpm', 0)}. Le mode HDF est suspecté si ΔT < 8,6 K "
            "et vitesse < 1 380 rpm."
        ),
        "OSF": (
            f"Usure × couple : {_format_factor(wear_torque, ' min·Nm', 0)}; seuil du type "
            f"{machine_type} : {osf_limit:.0f} min·Nm."
        ),
        "PWF": (
            f"Puissance calculée : {_format_factor(power, ' W', 0)}; plage nominale : "
            "3 500–9 000 W."
        ),
        "RNF": "Le mode RNF est indiqué comme cause aléatoire dans les données de diagnostic.",
    }

    mode_rows = []
    for mode in modes:
        label = FAILURE_MODE_LABELS.get(mode, mode)
        mode_rows.append(
            '<div class="failure-mode-row">'
            f'<span class="failure-mode-code">{html.escape(mode)}</span>'
            '<span class="failure-mode-copy">'
            f'<strong>{html.escape(label)}</strong>'
            f'<span>{html.escape(mode_details.get(mode, "Mode signalé par le diagnostic."))}</span>'
            '</span>'
            f'<span class="failure-mode-status {severity_class}">{html.escape(severity_key)}</span>'
            '</div>'
        )

    if not mode_rows:
        if severity_key == "NORMAL":
            empty_text = "Aucun mode de défaillance suspecté. Les mesures sont dans les plages surveillées."
        else:
            empty_text = "Aucun mode TWF, HDF, OSF, PWF ou RNF n'est explicitement suspecté."
        mode_rows.append(f'<div class="failure-analysis-empty">{html.escape(empty_text)}</div>')

    wear_status = "critical" if tool_wear is not None and float(tool_wear) >= 200 else (
        "warn" if tool_wear is not None and float(tool_wear) >= 170 else "normal"
    )
    factor_rows = [
        ("Usure outil", f"{_format_factor(tool_wear, ' min', 0)} / 200 min", wear_status),
        ("Couple", _format_factor(torque, " Nm"), "warn" if "OSF" in modes else "normal"),
        ("Vitesse", _format_factor(speed, " rpm", 0), "warn" if "HDF" in modes else "normal"),
        ("Température process", _format_factor(process_temp, " K"), "warn" if "HDF" in modes else "normal"),
        ("Puissance", _format_factor(power, " W", 0), "warn" if "PWF" in modes else "normal"),
    ]
    factor_html = "".join(
        '<div class="failure-factor-row">'
        f'<span>{html.escape(label)}</span>'
        f'<strong>{html.escape(value)}</strong>'
        f'<i class="{level}" aria-label="{level}"></i>'
        '</div>'
        for label, value, level in factor_rows
    )

    mode_summary = _format_failure_modes(modes)
    banner_title = (
        "Aucun mode suspecté" if not modes else f"Causes suspectées : {mode_summary}"
    )
    return (
        '<section class="failure-analysis">'
        '<div class="failure-analysis-title">Causes de défaillance &amp; analyse des pannes</div>'
        f'<div class="failure-alert {severity_class}">'
        f'<strong>{html.escape(severity_key)} — {html.escape(banner_title)}</strong>'
        f'<span>{html.escape(severity_summary)}</span>'
        '</div>'
        '<div class="failure-mode-list">'
        + "".join(mode_rows)
        + '</div>'
        '<div class="failure-factor-list">'
        '<div class="failure-factor-heading">Facteurs observés</div>'
        + factor_html
        + '</div>'
        '</section>'
    )


def _render_sensor_card(
    icon_svg: str,
    value_text: str,
    label: str,
    status_text: str,
    level: str = "normal",
) -> str:
    """Construit une carte capteur verticale fidèle au design de référence."""
    stroke_color = PRIMARY_DARK
    card_cls = "sensor-card"
    badge_cls = "sensor-badge"
    if level == "warn":
        stroke_color = AMBER_WARN
        card_cls = "sensor-card sensor-card-warn"
        badge_cls = "sensor-badge sensor-badge-warn"
    elif level == "crit":
        stroke_color = RED_CRIT
        card_cls = "sensor-card sensor-card-crit"
        badge_cls = "sensor-badge sensor-badge-crit"

    svg = icon_svg.replace("CURRENT", stroke_color)
    return (
        f'<div class="{card_cls}">'
        f'<div class="{badge_cls}">{html.escape(status_text)}</div>'
        f'<div class="sensor-icon">{svg}</div>'
        f'<div class="sensor-val">{html.escape(value_text)}</div>'
        f'<div class="sensor-label">{html.escape(label)}</div>'
        f"</div>"
    )


def _render_assistant_card(
    title: str,
    source: str,
    summary: str,
    steps: List[str],
) -> str:
    """Construit la carte d'assistance IA avec bandeau bleu supérieur."""
    items_html = "".join(f"<li>{html.escape(step)}</li>" for step in steps)
    return (
        '<div class="assistant-shell">'
        '<div class="assistant-head">'
        '<div class="assistant-head-left">'
        '<span class="assistant-avatar">IA</span>'
        f'<span>{html.escape(title)}</span>'
        "</div>"
        f'<span class="assistant-source">{html.escape(source)}</span>'
        "</div>"
        '<div class="assistant-body">'
        f"<div>{html.escape(summary)}</div>"
        f'<ol class="assistant-steps">{items_html}</ol>'
        "</div>"
        "</div>"
    )


def render_header(
    client: MaintenanceAPIClient,
    page_title: str = "Vue d'ensemble",
    page_subtitle: str = "État des équipements, tendances et alertes récentes.",
) -> bool:
    """Affiche le titre de la page, l'état des services et l'action d'actualisation."""
    health: Dict[str, Any] | None = None
    api_error: str | None = None
    try:
        health = client.get_health()
    except requests.RequestException as exc:
        api_error = str(exc)

    with st.container():
        c_title, c_status = st.columns([7.5, 3.5], vertical_alignment="center")
        with c_title:
            st.markdown(
                '<div class="page-heading">'
                f'<div class="page-heading-title">{html.escape(page_title)}</div>'
                f'<div class="page-heading-subtitle">{html.escape(page_subtitle)}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
        with c_status:
            if health is not None:
                dialect = html.escape(_format_dialect_name(str(health.get("database_dialect", "inconnue"))))
                models_state = "Modèles prêts" if health.get("ml_models_loaded") else "Modèles absents"
                st.markdown(
                    f'<div class="status-wrap">'
                    f'<div class="status-pill">'
                    f'<span class="dot-ok"></span>'
                    f"<span>API en ligne &middot; Base {dialect} &middot; {models_state}</span>"
                    f"</div></div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="status-wrap">'
                    '<div class="status-pill">'
                    '<span class="dot-err"></span>'
                    "<span>API hors ligne</span>"
                    "</div></div>",
                    unsafe_allow_html=True,
                )
    if api_error is not None:
        st.error(
            f"Impossible de joindre le backend FastAPI ({client.base_url}). "
            "Démarrez le serveur avec : `uvicorn src.api.main:app --reload`."
        )
        return False
    return True


def _build_trend_chart(df_machine: pd.DataFrame, machine_id: str) -> go.Figure:
    """Graphique linéaire style supervision avec seuils verts acceptables."""
    df_sorted = df_machine.sort_values("id").reset_index(drop=True)
    x_labels = [f"#{i + 1}" for i in range(len(df_sorted))]

    fig = go.Figure()
    fig.add_hrect(
        y0=3500, y1=9000, fillcolor="rgba(22, 42, 34, 0.07)",
        line_width=0, layer="below",
    )
    fig.add_hline(y=3500, line_dash="dash", line_width=1, line_color=PRIMARY_DARK, annotation_text="Seuil min (3500 W)")
    fig.add_hline(y=9000, line_dash="dash", line_width=1, line_color=PRIMARY_DARK, annotation_text="Seuil max (9000 W)")

    fig.add_trace(
        go.Scatter(
            x=x_labels,
            y=df_sorted["power_w"],
            mode="lines+markers",
            name="Puissance mécanique (W)",
            line=dict(color=PRIMARY_DARK, width=2.8),
            marker=dict(size=8, color=PRIMARY_BLUE, line=dict(width=1.5, color="#FFFFFF")),
            hovertemplate="Mesure %{x}<br>Puissance: %{y:.0f} W<br>Prob. panne: %{customdata[0]:.1f}%<extra></extra>",
            customdata=df_sorted[["failure_probability_pct"]].values,
        )
    )

    fig.update_layout(
        title=dict(text=f"{machine_id} — Puissance mécanique & Plage nominale", font=dict(size=14, color=PRIMARY_DARK)),
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=315,
        margin=dict(l=16, r=16, t=46, b=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis_title="Puissance (W)",
        xaxis_title="Séquence de mesures",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2DFD3")
    fig.update_yaxes(showgrid=True, gridcolor="#E2DFD3")
    return fig


def _render_history_table(predictions: List[Dict[str, Any]]) -> None:
    """Affiche l'historique des diagnostics sous forme de tableau Power BI-like."""
    if not predictions:
        st.info("Aucun diagnostic enregistré pour le moment.")
        return

    df_pred = pd.DataFrame(predictions).copy()
    df_pred["failure_probability_pct"] = df_pred["failure_probability"] * 100.0
    df_pred["anomaly_score_pct"] = df_pred["anomaly_score"] * 100.0
    df_pred["modes_str"] = df_pred["suspected_modes"].apply(_format_failure_modes)
    df_pred["machine_type_label"] = df_pred["machine_type"].apply(_machine_type_label)
    table_cols = [
        "id", "machine_id", "machine_type_label", "severity", "failure_probability_pct",
        "anomaly_score_pct", "modes_str", "tool_wear", "power_w", "created_at",
    ]
    display_df = df_pred[table_cols].rename(
        columns={
            "id": "ID",
            "machine_id": "Machine",
            "machine_type_label": "Type",
            "severity": "Sévérité",
            "failure_probability_pct": "Prob. panne (%)",
            "anomaly_score_pct": "Score anomalie (%)",
            "modes_str": "Modes suspectés",
            "tool_wear": "Usure (min)",
            "power_w": "Puissance (W)",
            "created_at": "Horodatage",
        }
    )
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Prob. panne (%)": st.column_config.NumberColumn(format="%.1f"),
            "Score anomalie (%)": st.column_config.NumberColumn(format="%.1f"),
            "Puissance (W)": st.column_config.NumberColumn(format="%.0f"),
        },
    )


def render_history_tab(client: MaintenanceAPIClient) -> None:
    """Affiche la page Historique & Rapports à partir des diagnostics existants."""
    try:
        predictions = client.list_predictions(limit=500)
    except requests.RequestException as exc:
        st.error(f"Impossible de charger l'historique : {exc}")
        return
    with st.container(border=True):
        _render_history_table(predictions)


def render_overview_tab(client: MaintenanceAPIClient) -> None:
    """Affiche les indicateurs, l'analyse des causes, la tendance et les recommandations."""
    try:
        machines = client.list_machines()
        predictions = client.list_predictions(limit=200)
        work_orders = client.list_work_orders()
    except requests.RequestException as exc:
        st.error(f"Erreur de chargement des données depuis l'API : {exc}")
        return

    critical_count = sum(1 for item in predictions if item.get("severity") == "CRITIQUE")
    pending_count = sum(1 for item in work_orders if item.get("status") == "PENDING_APPROVAL")
    with st.container(key="overview-kpis"):
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Machines suivies", len(machines))
        k2.metric("Diagnostics enregistrés", len(predictions))
        k3.metric("Alertes critiques", critical_count)
        k4.metric("Ordres en attente", pending_count)

    if not predictions:
        st.info(
            "Aucun diagnostic enregistré pour le moment. "
            "Ouvrez Diagnostic & Agent IA pour lancer une première analyse."
        )
        return

    df_pred = pd.DataFrame(predictions)
    df_pred["failure_probability_pct"] = df_pred["failure_probability"] * 100.0
    machine_type_by_id = {
        str(machine["machine_id"]): machine.get("machine_type")
        for machine in machines
        if machine.get("machine_id") is not None
    }
    for _, row in df_pred[["machine_id", "machine_type"]].drop_duplicates("machine_id").iterrows():
        if pd.notna(row.get("machine_type")):
            machine_type_by_id[str(row["machine_id"])] = row["machine_type"]

    machine_ids = df_pred["machine_id"].drop_duplicates().tolist()
    analysis_col, chart_col = st.columns([4.2, 7.8], gap="medium", vertical_alignment="top")
    with analysis_col:
        selected_machine = st.selectbox(
            "Machine supervisée",
            options=machine_ids,
            format_func=lambda machine_id: _machine_display_label(
                machine_id, machine_type_by_id.get(str(machine_id))
            ),
            label_visibility="collapsed",
            key="overview_machine_select",
        )
        df_machine = df_pred[df_pred["machine_id"] == selected_machine].copy()
        latest = df_machine.iloc[0]
        modes = latest["suspected_modes"] if isinstance(latest["suspected_modes"], list) else []
        sev = str(latest["severity"])
        st.markdown(
            _render_failure_analysis(latest.to_dict(), latest.to_dict(), modes, sev),
            unsafe_allow_html=True,
        )

    with chart_col:
        with st.container(border=True):
            fig_trend = _build_trend_chart(df_machine, selected_machine)
            st.plotly_chart(fig_trend, use_container_width=True)

        recs = latest.get("recommendations")
        if recs is None:
            recs = []
        elif not isinstance(recs, list):
            recs = [str(recs)]
        summary = latest.get("diagnosis_summary")
        if not summary:
            summary = "Aucune synthèse n’a été fournie par l’API pour ce diagnostic."
        if not recs:
            recs = ["Aucune recommandation n’a été fournie par l’API pour ce diagnostic."]
        st.markdown(
            _render_assistant_card(
                title="Recommandations & Maintenance Guidance",
                source="Agent IA",
                summary=str(summary),
                steps=[str(item) for item in recs],
            ),
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="summary-header" style="margin-top:0.8rem;">Historique global des diagnostics</div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        _render_history_table(predictions)


def render_diagnosis_tab(client: MaintenanceAPIClient) -> None:
    """Onglet 2 : Saisie capteurs/scénarios à gauche et Assistant IA à droite."""
    _init_form_defaults()

    p1, p2, p3 = st.columns(3)
    if p1.button("Scénario M-101 : Nominal", use_container_width=True):
        _apply_preset("nominal")
    if p2.button("Scénario M-204 : Surcharge OSF + HDF", use_container_width=True):
        _apply_preset("critical_hdf_osf")
    if p3.button("Scénario M-309 : Usure critique TWF", use_container_width=True):
        _apply_preset("critical_twf")

    left_col, right_col = st.columns([5.5, 6.5], gap="large")

    with left_col:
        with st.form("diagnosis_form"):
            st.markdown("**Paramètres capteurs**")
            r1c1, r1c2 = st.columns(2)
            machine_id = r1c1.text_input("Identifiant machine", key="form_machine_id")
            machine_type = r1c2.selectbox("Qualité produit", options=["L", "M", "H"], key="form_machine_type")

            r2c1, r2c2 = st.columns(2)
            air_temp = r2c1.number_input("Température air (K)", min_value=250.0, max_value=400.0, step=0.5, key="form_air_temperature")
            proc_temp = r2c2.number_input("Température process (K)", min_value=250.0, max_value=450.0, step=0.5, key="form_process_temperature")

            r3c1, r3c2, r3c3 = st.columns(3)
            speed = r3c1.number_input("Vitesse (rpm)", min_value=500, max_value=5000, step=10, key="form_rotational_speed")
            torque = r3c2.number_input("Couple (Nm)", min_value=0.0, max_value=200.0, step=0.5, key="form_torque")
            tool_wear = r3c3.number_input("Usure (min)", min_value=0, max_value=500, step=1, key="form_tool_wear")

            submitted = st.form_submit_button("Exécuter le diagnostic", type="primary", use_container_width=True)

        if submitted:
            cleaned_id = machine_id.strip()
            if len(cleaned_id) < 2:
                st.warning("Veuillez saisir un identifiant machine valide (au moins 2 caractères).")
                return
            payload = {
                "machine_id": cleaned_id,
                "machine_type": machine_type,
                "air_temperature": float(air_temp),
                "process_temperature": float(proc_temp),
                "rotational_speed": int(speed),
                "torque": float(torque),
                "tool_wear": int(tool_wear),
            }
            try:
                with st.spinner("Analyse ML et Agent LangGraph en cours..."):
                    st.session_state["last_diagnosis_result"] = client.predict_and_diagnose(payload)
                    st.session_state["last_diagnosis_readings"] = payload
            except requests.RequestException as exc:
                st.error(f"Échec de l'analyse auprès de l'API : {exc}")

    with right_col:
        result = st.session_state.get("last_diagnosis_result")
        if not result:
            st.markdown(
                _render_assistant_card(
                    title="Assistant de Maintenance Prédictive",
                    source="En attente d'analyse",
                    summary="Sélectionnez un scénario ou saisissez des valeurs capteurs à gauche puis cliquez sur Exécuter le diagnostic.",
                    steps=[
                        "Prétraitement physique des capteurs (Delta_T, Power_W, Wear_Torque).",
                        "Évaluation Isolation Forest (anomalies) et Random Forest (risque de panne).",
                        "Rédaction des recommandations et création d'ordre de travail si nécessaire.",
                    ],
                ),
                unsafe_allow_html=True,
            )
        else:
            ml = result["ml_prediction"]
            readings = st.session_state.get("last_diagnosis_readings", {})
            machine_label = _machine_display_label(
                result["machine_id"], readings.get("machine_type", readings.get("Type"))
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Sévérité", result["severity"])
            m2.metric("Risque de panne", f"{ml['failure_probability'] * 100:.1f} %")
            m3.metric("Score anomalie", f"{ml['anomaly_score'] * 100:.1f} %")

            st.markdown(
                _render_failure_analysis(
                    readings,
                    ml,
                    result.get("suspected_modes", []),
                    result.get("severity", "NORMAL"),
                ),
                unsafe_allow_html=True,
            )
            st.markdown(
                _render_assistant_card(
                    title=f"Diagnostic & Solutions — {machine_label}",
                    source=result["interpretation_source"],
                    summary=result["diagnosis_summary"],
                    steps=result["recommendations"],
                ),
                unsafe_allow_html=True,
            )

            work_order = result.get("work_order")
            if work_order is not None:
                st.info(
                    f"Ordre de travail créé : {work_order['work_order_id']} "
                    f"({work_order['priority']} · {work_order['status']}). "
                    "Validez ou rejetez cet ordre dans l'onglet Ordres de travail."
                )


def render_work_orders_tab(client: MaintenanceAPIClient) -> None:
    """Onglet 3 : Validation humaine des ordres en attente et historique des décisions."""
    try:
        orders = client.list_work_orders()
        machines = client.list_machines()
    except requests.RequestException as exc:
        st.error(f"Impossible de récupérer les ordres de travail et les machines : {exc}")
        return

    machine_type_by_id = {
        str(machine["machine_id"]): machine.get("machine_type")
        for machine in machines
        if machine.get("machine_id") is not None
    }
    pending = [o for o in orders if o.get("status") == "PENDING_APPROVAL"]
    processed = [o for o in orders if o.get("status") != "PENDING_APPROVAL"]

    st.markdown(f'<div class="summary-header">Ordres en attente de validation ({len(pending)})</div>', unsafe_allow_html=True)
    if not pending:
        st.info("Aucun ordre de travail en attente de validation humaine.")
    else:
        for order in pending:
            wo_id = order["work_order_id"]
            modes = _format_failure_modes(order.get("suspected_failure_modes"))
            machine_label = _machine_display_label(
                order["machine_id"], machine_type_by_id.get(str(order["machine_id"]))
            )
            st.markdown(
                _render_assistant_card(
                    title=f"Ordre {wo_id} · {machine_label}",
                    source=f"Priorité : {order['priority']}",
                    summary=f"Modes suspectés : {modes}",
                    steps=[order["recommended_action"]],
                ),
                unsafe_allow_html=True,
            )
            comment = st.text_input(
                "Commentaire opérateur",
                key=f"comment_{wo_id}",
                placeholder="Motif de validation ou de report (optionnel)",
            )
            b1, b2 = st.columns(2)
            if b1.button(f"Approuver {wo_id}", key=f"approve_{wo_id}", type="primary", use_container_width=True):
                try:
                    client.submit_work_order_decision(wo_id, "approved", comment)
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Erreur lors de l'approbation de {wo_id} : {exc}")

            if b2.button(f"Rejeter {wo_id}", key=f"reject_{wo_id}", use_container_width=True):
                try:
                    client.submit_work_order_decision(wo_id, "rejected", comment)
                    st.rerun()
                except requests.RequestException as exc:
                    st.error(f"Erreur lors du rejet de {wo_id} : {exc}")

    st.markdown(f'<div class="summary-header" style="margin-top:1rem;">Historique des décisions ({len(processed)})</div>', unsafe_allow_html=True)
    if not processed:
        st.caption("Aucune décision enregistrée pour l'instant.")
    else:
        with st.container(border=True):
            df_proc = pd.DataFrame(processed)
            df_proc["machine_type_label"] = df_proc["machine_id"].map(
                lambda machine_id: _machine_type_label(
                    machine_type_by_id.get(str(machine_id))
                )
            )
            df_proc["modes_str"] = df_proc["suspected_failure_modes"].apply(
                _format_failure_modes
            )
            display_cols = [
                "work_order_id",
                "machine_id",
                "machine_type_label",
                "priority",
                "status",
                "modes_str",
                "recommended_action",
                "operator_comment",
                "updated_at",
            ]
            st.dataframe(
                df_proc[display_cols].rename(
                    columns={
                        "work_order_id": "Ordre",
                        "machine_id": "Machine",
                        "machine_type_label": "Type machine",
                        "priority": "Priorité",
                        "status": "Statut",
                        "modes_str": "Modes",
                        "recommended_action": "Action recommandée",
                        "operator_comment": "Commentaire opérateur",
                        "updated_at": "Mis à jour",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )


def main() -> None:
    """Point d'entrée principal de l'application Streamlit."""
    st.set_page_config(
        page_title="Maintenance Prédictive — Supervision",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)

    client = MaintenanceAPIClient(base_url=_resolve_api_url())
    sections = [
        ("overview", "▦", "Vue d'ensemble"),
        ("diagnosis", "◈", "Diagnostic & Agent IA"),
        ("work_orders", "▤", "Ordres de travail"),
        ("history", "◷", "Historique & Rapports"),
    ]
    if "dashboard_section" not in st.session_state:
        st.session_state["dashboard_section"] = "overview"
    current_section = st.session_state["dashboard_section"]

    with st.sidebar:
        with st.container(key="dashboard-nav"):
            nav_logo = SVG_LOGO.replace('width="44" height="44"', 'width="38" height="38"')
            st.markdown(
                '<div class="nav-brand">'
                f'<span class="nav-brand-icon">{nav_logo}</span>'
                '<div class="nav-brand-copy"><div class="nav-brand-name">Maintenance Prédictive</div>'
                '<div class="nav-brand-sub">Centre de supervision</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )
            for section_key, icon, label in sections:
                if st.button(
                    f"{icon}  {label}",
                    key=f"navigate_{section_key}",
                    type="primary" if current_section == section_key else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["dashboard_section"] = section_key
                    st.rerun()
            st.markdown(
                '<div class="nav-footer">Opérateur :<br><strong>Équipe Maintenance</strong></div>',
                unsafe_allow_html=True,
            )

    with st.container():
        page_headings = {
            "overview": (
                "Vue d'ensemble",
                "État des équipements, tendances et alertes récentes.",
            ),
            "diagnosis": (
                "Diagnostic & Agent IA",
                "Analysez une machine à partir de ses mesures capteurs.",
            ),
            "work_orders": (
                "Ordres de travail",
                "Consultez les interventions proposées et suivez leurs décisions.",
            ),
            "history": (
                "Historique & Rapports",
                "Retrouvez les diagnostics et les indicateurs enregistrés.",
            ),
        }
        page_title, page_subtitle = page_headings.get(
            current_section, page_headings["overview"]
        )
        if not render_header(client, page_title, page_subtitle):
            st.stop()

        # La navigation se fait uniquement par les boutons de la barre latérale.
        if current_section == "overview":
            render_overview_tab(client)
        elif current_section == "diagnosis":
            render_diagnosis_tab(client)
        elif current_section == "work_orders":
            render_work_orders_tab(client)
        elif current_section == "history":
            render_history_tab(client)


if __name__ == "__main__":
    main()
