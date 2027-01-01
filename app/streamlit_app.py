# Pintu masuk aplikasi StunCare, mengatur halaman Home, Recommendation, dan Model Evaluation
# Jalankan dari root repo: streamlit run app/streamlit_app.py

import streamlit as st

st.set_page_config(page_title="StunCare", page_icon=":material/nutrition:", layout="wide")

halaman = st.navigation(
    [
        st.Page("home.py", title="Home", icon=":material/home:", default=True),
        st.Page("menu.py", title="Recommendation", icon=":material/restaurant_menu:", url_path="recommendation"),
        st.Page("evaluasi.py", title="Model Evaluation", icon=":material/monitoring:", url_path="model-evaluation"),
    ],
    position="top",
)
halaman.run()
