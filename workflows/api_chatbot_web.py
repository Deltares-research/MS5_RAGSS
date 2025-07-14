import streamlit as st

from ms5_ragss.chat import ChatBot


@st.cache_resource
def load_chatbot():
    return ChatBot(
        vector_store_path=[
            r"p:\11211476-ragss\vectorstores\faiss_index_geology_nl",
            r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature",
            r"p:\11211476-ragss\vectorstores\faiss_index_dinoloket",
        ],
    )


if __name__ == "__main__":
    st.set_page_config(page_title="Geology Chatbot", page_icon=":rock:", layout="wide")

    with st.spinner("Studying geology. This may take a while..."):
        chatbot = load_chatbot()

    st.title("🪨 Geology Chatbot")
    st.write("Your loyal Subsurface Systems and Technologies chatbot")

    with st.form("chat_form", clear_on_submit=True):
        user_input = st.text_input("Your question:", "")
        submitted = st.form_submit_button("Ask")

    if submitted and user_input.strip():
        answer = chatbot.answer_query(user_input)
        st.markdown(f"**You:** {user_input}")
        st.markdown(f"**Bot:**\n{answer}", unsafe_allow_html=True)
