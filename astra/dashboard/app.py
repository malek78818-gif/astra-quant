"""Entry point: ``streamlit run astra/dashboard/app.py``."""

from __future__ import annotations

import streamlit as st

from astra.dashboard import common
from astra.dashboard.pages import PAGES

st.set_page_config(page_title="ASTRA QUANT", page_icon="📊", layout="wide")
common.sidebar()
nav = st.navigation([st.Page(p.render, title=p.TITLE, icon=p.ICON, url_path=p.__name__.rsplit(".", 1)[-1])
                     for p in PAGES])
nav.run()
