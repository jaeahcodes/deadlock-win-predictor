import streamlit as st
from pathlib import Path

st.markdown("""
    <style>
        .block-container {
            padding-top: 25px;
        }
    </style>
""", unsafe_allow_html = True)

image_path = Path(__file__).resolve().parent / "TeamDeadlockPoster.png"

st.image(
    str(image_path),
    use_container_width=True
)