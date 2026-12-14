import streamlit as st

st.set_page_config(
    page_title = "Deadlock Analytics",
    layout = "wide"
)

# page for player stat  analysis
player_page = st.Page(
    "pages/player_analysis.py",
    title = "Player Analysis",
    icon = ":material/manage_search:",
    default = True
)
# page with poster
summary_page = st.Page(
    "pages/summary.py",
    title = "Research Summary",
    icon = ":material/analytics:",

)


pg = st.navigation(
    [player_page, summary_page],
    position = "top"
)

pg.run()