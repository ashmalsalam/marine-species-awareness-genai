import streamlit as st

st.set_page_config(
    page_title="Marine Species Awareness Assistant",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 Marine Species Awareness Content Assistant")

st.markdown(
    """
    Welcome to the Marine Species Awareness Content Assistant.

    This Applied Generative AI project explores marine conservation
    awareness using generative models and natural language processing.
    """
)

st.info("Project modules and interactive features are being integrated.")

st.subheader("Planned Capabilities")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📝 Content Generation")
    st.write("Generate educational marine conservation content.")

with col2:
    st.subheader("🔎 Semantic Analysis")
    st.write("Explore NLP-based analysis of marine awareness text.")

with col3:
    st.subheader("🐠 Image AI")
    st.write("Explore experimental generative image models.")

st.caption("Applied Generative AI Project | Development Version")
