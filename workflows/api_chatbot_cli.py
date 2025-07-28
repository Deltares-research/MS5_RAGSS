# Call this one from the command line to start the chatbot and have fun!

import requests
from requests.packages.urllib3.exceptions import InsecureRequestWarning

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

from ms5_ragss.chat import ChatBot
from ms5_ragss.chat_personalities import ChatPersonality


def main():
    print("\nStudying geology. This may take a while...\n")
    chatbot = ChatBot(
        vector_store_path=[
            r"p:\11211476-ragss\vectorstores\faiss_index_geology_nl",
            r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature",
            r"p:\11211476-ragss\vectorstores\faiss_index_dinoloket",
        ],
        personality=ChatPersonality.EXPERT_EARTH_SCIENTIST,
    )

    print("Type your question or 'exit' to quit.\n")
    while True:
        question = input("\nYou: ")
        if question.strip().lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        answer = chatbot.answer_query(question)
        print(f"Bot: {answer}")


if __name__ == "__main__":
    main()
