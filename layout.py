"""Shared layout for the CareMessage AI System.

This version uses a single compact sidebar navigation list rather than
individual Streamlit buttons. That gives stable left alignment, predictable
spacing, and a simpler real-world dashboard appearance.
"""

from html import escape

import streamlit as st

# NHS-inspired colours
NHS_BLUE = "#005EB8"
NHS_DARK_BLUE = "#003087"
NHS_PALE_BLUE = "#E8F1F8"
NHS_WHITE = "#FFFFFF"
TEXT_DARK = "#24313F"
TEXT_MUTED = "#667684"
BORDER = "#D8E0E8"
SIDEBAR_BG = "#F7F9FC"

PAGES = [
    "Home",
    "Appointments",
    "No-show Risk",
    "Explanation & Message",
    "Past Appointment Follow-up",
    "Performance",
    "Fairness & Disclaimer",
]

PUBLIC_PAGES = ["Home"]
LOGIN_PAGE = "Login"

PAGE_LABELS = {
    "Home": "Home",
    "Appointments": "Appointments",
    "No-show Risk": "No-show Risk",
    "Explanation & Message": "Explanation & Message",
    "Past Appointment Follow-up": "Past Appointment Follow-up",
    "Performance": "Performance",
    "Fairness & Disclaimer": "Fairness & Disclaimer",
    LOGIN_PAGE: "Staff log in",
}


def _inject_css() -> None:
    """Apply stable styling to the application shell and navigation list."""

    st.markdown(
        f"""
        <style>
        #MainMenu,
        footer,
        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"] {{
            display: none !important;
        }}

        * {{
            box-sizing: border-box;
        }}

        /* Main content */
        div[data-testid="stAppViewContainer"]
        section.main > div[data-testid="stMainBlockContainer"] {{
            max-width: 1180px;
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background: {SIDEBAR_BG};
            border-right: 1px solid {BORDER};
            min-width: 292px;
            max-width: 292px;
        }}

        section[data-testid="stSidebar"]
        div[data-testid="stSidebarContent"] {{
            padding-top: 0 !important;
        }}

        section[data-testid="stSidebar"]
        div[data-testid="stSidebarUserContent"] {{
            padding: 1.35rem 1rem 1.2rem !important;
        }}

        .cm-sidebar-brand {{
            margin: 0 0 0.85rem;
            text-align: left;
        }}

        .cm-sidebar-brand h2 {{
            color: {NHS_DARK_BLUE};
            font-size: 1.22rem;
            font-weight: 750;
            line-height: 1.25;
            margin: 0;
            text-align: left;
        }}

        .cm-sidebar-brand p {{
            color: #5D6B78;
            font-size: 0.79rem;
            line-height: 1.4;
            margin: 0.28rem 0 0;
            text-align: left;
        }}

        .cm-account-card {{
            align-items: center;
            background: {NHS_PALE_BLUE};
            border: 1px solid #C7DCEB;
            border-radius: 9px;
            display: flex;
            gap: 0.7rem;
            margin: 0 0 1rem;
            padding: 0.68rem 0.75rem;
            text-align: left;
        }}

        .cm-account-avatar {{
            align-items: center;
            background: {NHS_BLUE};
            border-radius: 999px;
            color: {NHS_WHITE};
            display: flex;
            flex: 0 0 36px;
            font-size: 0.82rem;
            font-weight: 750;
            height: 36px;
            justify-content: center;
            width: 36px;
        }}

        .cm-account-label {{
            color: #52606D;
            font-size: 0.65rem;
            font-weight: 750;
            letter-spacing: 0.07em;
            line-height: 1.15;
            margin: 0;
            text-align: left;
            text-transform: uppercase;
        }}

        .cm-account-name {{
            color: {TEXT_DARK};
            font-size: 0.9rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0.12rem 0 0;
            text-align: left;
        }}

        .cm-navigation-label {{
            color: {TEXT_MUTED};
            font-size: 0.68rem;
            font-weight: 750;
            letter-spacing: 0.065em;
            line-height: 1.2;
            margin: 0 0 0.35rem 0.15rem;
            text-align: left;
            text-transform: uppercase;
        }}

        /* Navigation list */
        section[data-testid="stSidebar"]
        div[role="radiogroup"] {{
            gap: 0.22rem !important;
            width: 100% !important;
        }}

        section[data-testid="stSidebar"]
        label[data-baseweb="radio"] {{
            align-items: center !important;
            border: 1px solid transparent !important;
            border-radius: 7px !important;
            cursor: pointer !important;
            display: flex !important;
            margin: 0 !important;
            min-height: 39px !important;
            padding: 0.52rem 0.72rem !important;
            text-align: left !important;
            transition:
                background-color 120ms ease,
                border-color 120ms ease,
                color 120ms ease;
            width: 100% !important;
        }}

        /* Hide the native radio circle but keep the accessible input */
        section[data-testid="stSidebar"]
        label[data-baseweb="radio"] > div:first-child {{
            height: 1px !important;
            margin: 0 !important;
            opacity: 0 !important;
            overflow: hidden !important;
            position: absolute !important;
            width: 1px !important;
        }}

        section[data-testid="stSidebar"]
        label[data-baseweb="radio"] > div:last-child {{
            color: {TEXT_DARK} !important;
            flex: 1 1 auto !important;
            font-size: 0.88rem !important;
            font-weight: 550 !important;
            line-height: 1.25 !important;
            margin: 0 !important;
            padding: 0 !important;
            text-align: left !important;
            white-space: normal !important;
            width: 100% !important;
        }}

        section[data-testid="stSidebar"]
        label[data-baseweb="radio"]:hover {{
            background: #EAF0F5 !important;
            border-color: #D7E0E8 !important;
        }}

        section[data-testid="stSidebar"]
        label[data-baseweb="radio"]:has(input:checked) {{
            background: {NHS_BLUE} !important;
            border-color: {NHS_BLUE} !important;
        }}

        section[data-testid="stSidebar"]
        label[data-baseweb="radio"]:has(input:checked)
        > div:last-child {{
            color: {NHS_WHITE} !important;
            font-weight: 650 !important;
        }}

        section[data-testid="stSidebar"]
        label[data-baseweb="radio"]:has(input:focus-visible) {{
            box-shadow: 0 0 0 3px rgba(0, 94, 184, 0.22) !important;
        }}

        .cm-sidebar-divider {{
            border-top: 1px solid {BORDER};
            margin: 0.9rem 0 0.7rem;
        }}

        /* Log-off button */
        .st-key-cm_logout button {{
            align-items: center !important;
            background: transparent !important;
            border: 1px solid {BORDER} !important;
            border-radius: 7px !important;
            color: {TEXT_DARK} !important;
            display: flex !important;
            justify-content: flex-start !important;
            min-height: 39px !important;
            padding: 0.52rem 0.72rem !important;
            text-align: left !important;
            width: 100% !important;
        }}

        .st-key-cm_logout button:hover {{
            background: #F2F5F8 !important;
            border-color: #BBC7D2 !important;
        }}

        .st-key-cm_logout
        div[data-testid="stMarkdownContainer"] {{
            display: block !important;
            text-align: left !important;
            width: 100% !important;
        }}

        .st-key-cm_logout
        div[data-testid="stMarkdownContainer"] p {{
            margin: 0 !important;
            text-align: left !important;
            width: 100% !important;
        }}

        /* Main header */
        .cm-header {{
            align-items: center;
            background: {NHS_BLUE};
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
            margin-bottom: 1.2rem;
            min-height: 60px;
            padding: 0.72rem 1.05rem;
        }}

        .cm-header h1 {{
            color: {NHS_WHITE};
            font-size: 1.32rem;
            font-weight: 750;
            letter-spacing: 0.01em;
            margin: 0;
        }}

        .cm-header-page {{
            background: rgba(255, 255, 255, 0.13);
            border: 1px solid rgba(255, 255, 255, 0.22);
            border-radius: 999px;
            color: {NHS_WHITE};
            font-size: 0.76rem;
            font-weight: 650;
            margin: 0;
            padding: 0.27rem 0.6rem;
        }}

        a[data-testid="stHeaderActionElements"] {{
            display: none !important;
        }}

        @media (max-width: 760px) {{
            .cm-header {{
                align-items: flex-start;
                flex-direction: column;
                gap: 0.45rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    """Set up session state on first run."""

    if "page" not in st.session_state:
        st.session_state.page = "Home"

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if "username" not in st.session_state:
        st.session_state.username = ""

    if "_sidebar_synced_page" not in st.session_state:
        st.session_state._sidebar_synced_page = st.session_state.page


def log_out() -> None:
    """Clear the session and return the user to Home."""

    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.page = "Home"
    if "sidebar_navigation" in st.session_state:
        del st.session_state["sidebar_navigation"]
    if "_sidebar_synced_page" in st.session_state:
        del st.session_state["_sidebar_synced_page"]


def _sync_navigation_widget(visible_pages: list[str]) -> None:
    """Keep the radio selection aligned with programmatic page changes."""

    current_page = st.session_state.page

    if current_page not in visible_pages:
        current_page = visible_pages[0]
        st.session_state.page = current_page

    if "sidebar_navigation" not in st.session_state:
        st.session_state.sidebar_navigation = current_page
        st.session_state._sidebar_synced_page = current_page
        return

    if st.session_state._sidebar_synced_page != current_page:
        st.session_state.sidebar_navigation = current_page
        st.session_state._sidebar_synced_page = current_page


def _render_sidebar() -> None:
    """Render the compact sidebar navigation."""

    visible_pages = (
        PAGES
        if st.session_state.logged_in
        else PUBLIC_PAGES + [LOGIN_PAGE]
    )

    _sync_navigation_widget(visible_pages)

    with st.sidebar:
        st.markdown(
            """
            <div class="cm-sidebar-brand">
                <h2>CareMessage AI</h2>
                <p>Clinical decision-support prototype</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.logged_in:
            username = escape(st.session_state.username or "Staff user")
            initial = escape(username[:1].upper() or "S")

            st.markdown(
                f"""
                <div class="cm-account-card">
                    <div class="cm-account-avatar">{initial}</div>
                    <div>
                        <p class="cm-account-label">Signed in as</p>
                        <p class="cm-account-name">{username}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            '<p class="cm-navigation-label">Navigation</p>',
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=visible_pages,
            format_func=lambda page_name: PAGE_LABELS[page_name],
            key="sidebar_navigation",
            label_visibility="collapsed",
        )

        if selected_page != st.session_state.page:
            st.session_state.page = selected_page
            st.session_state._sidebar_synced_page = selected_page
            st.rerun()

        if st.session_state.logged_in:
            st.markdown(
                '<div class="cm-sidebar-divider"></div>',
                unsafe_allow_html=True,
            )

            with st.container(key="cm_logout"):
                if st.button(
                    "Log off",
                    key="nav_logout",
                    use_container_width=True,
                ):
                    log_out()
                    st.rerun()


def render_header() -> str:
    """Render the application shell and return the selected page."""

    _inject_css()
    _init_state()

    if (
        not st.session_state.logged_in
        and st.session_state.page not in PUBLIC_PAGES + [LOGIN_PAGE]
    ):
        st.session_state.page = "Home"

    _render_sidebar()

    current_page = (
        "Staff login"
        if st.session_state.page == LOGIN_PAGE
        else st.session_state.page
    )

    st.markdown(
        f"""
        <div class="cm-header">
            <h1>CareMessage AI System</h1>
            <p class="cm-header-page">{escape(current_page)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return st.session_state.page