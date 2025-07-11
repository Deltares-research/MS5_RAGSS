from pathlib import Path

from ms5_ragss.chat import ChatBot

if __name__ == "__main__":
    chatbot = ChatBot(
        vector_store_path=Path(
            r"p:\11211476-ragss\vectorstores\faiss_index_geology_nl"
        ),
    )

    print(chatbot.answer_query("What causes earthquakes in Groningen? "))
    print("Done.")
