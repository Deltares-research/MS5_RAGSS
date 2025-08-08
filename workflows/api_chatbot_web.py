import streamlit as st

from ms5_ragss.chat import ChatBot
from ms5_ragss.chat_personalities import ChatPersonality


@st.cache_resource
def load_chatbot():
    return ChatBot(
        vector_store_path=[
            # r"p:\11211476-ragss\vectorstores\faiss_index_nobv2024",
            r"p:\11211476-ragss\vectorstores\faiss_index_geology_nl",
            # r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature",
            r"p:\11211476-ragss\vectorstores\faiss_index_dinoloket",
        ],
        personality=ChatPersonality.SUBSURFACE_SCHEMATIZER,
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Geologist 2.0", page_icon=":rock:", layout="wide")

    with st.spinner("Studying Geology. This may take a while..."):
        chatbot = load_chatbot()

    st.title("Geologist 2.0")
    st.write("Hi, I'm Geologist 2.0. Ask me anything about geology and related topics!")

    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input("Your question:", "")
        submitted = st.form_submit_button("Ask")

    if submitted and user_input.strip():
        answer = chatbot.answer_query_with_spatial_context(user_input)
        st.markdown(f"**You:** {user_input}")
        st.markdown(f"**Geologist 2.0:**\n{answer}", unsafe_allow_html=True)
