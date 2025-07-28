from pathlib import Path

from ms5_ragss.chat import ChatBot
from ms5_ragss.chat_personalities import ChatPersonality

if __name__ == "__main__":
    chatbot = ChatBot(
        vector_store_path=Path(
            r"p:\11211476-ragss\vectorstores\faiss_index_geology_nl"
        ),
        personality=ChatPersonality.EXPERT_EARTH_SCIENTIST,
    )

    print(chatbot.answer_query("What causes earthquakes in Groningen? "))
    print("Done.")
