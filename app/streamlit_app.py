# Pintu masuk aplikasi StunCare, mengatur halaman Beranda, Buat menu, dan Evaluasi model
# Jalankan dari root repo: streamlit run app/streamlit_app.py

import streamlit as st

st.set_page_config(page_title="StunCare", page_icon=":material/nutrition:", layout="wide")

halaman = st.navigation(
    [
        st.Page("home.py", title="Beranda", icon=":material/home:", default=True),
        st.Page("menu.py", title="Buat menu", icon=":material/restaurant_menu:", url_path="buat-menu"),
        st.Page("evaluasi.py", title="Evaluasi model", icon=":material/monitoring:", url_path="evaluasi"),
    ],
    position="top",
)
halaman.run()
