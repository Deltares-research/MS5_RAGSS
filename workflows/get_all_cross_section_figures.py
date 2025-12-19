# Call this one from the command line to start the chatbot and have fun!

import json

import requests
from requests.packages.urllib3.exceptions import InsecureRequestWarning

requests.packages.urllib3.disable_warnings(InsecureRequestWarning)

from ms5_ragss.chat import ChatBot
from ms5_ragss.chat_personalities import ChatPersonality


def main():
    vector_store = r"p:\11211476-ragss\vectorstores\faiss_index_hijma_literature"
    chatbot = ChatBot(
        vector_store_path=vector_store,
        personality=ChatPersonality.SUBSURFACE_SCHEMATIZER,
        llm_model_name="qwen3:latest",
        retriever_k=100,
        retriever_score_threshold=0.7,
    )
    print("Retriever created. You can now search for relevant figures.")
    query = "Caption of a figure of a 2d geological cross-section"
    relevant_information = chatbot.retriever.invoke(query)
    context_extra = []
    for result in relevant_information:
        prompt = f"""
        /no_think I am trying to create a database of the geological cross-section figures
        contained in the index. For that I am retrieving from the vector store
        the information related to the query: {query}.
        I am now looping through the results to extract the relevant figures.
        I want to now if the context I extracted is refering to a figure or
        appendix or if it is just general information about the geological
        cross-section. What I got is:
        {result.page_content}
        Please answer with "figure", "appendix" or "general information".
        """
        response = chatbot.answer_query(prompt)
        context_extra.append(
            (result.id, response.split("<think>\n\n</think>")[-1].strip())
        )
    print("Context extractions completed:")
    # plot them in a bar
    import matplotlib.pyplot as plt

    labels, values = zip(*context_extra)
    plt.bar(labels, values)
    plt.xlabel("Result ID")
    plt.ylabel("Context Type")
    plt.title("Geological Cross-Section Figures Context Types")
    plt.show()

    # extract the metadata, page_content, id and  context_extra in one dataframe and output it
    global_dict = {
        "page_content": [result.page_content for result in relevant_information],
        "id": [result.id for result in relevant_information],
        "context_extra": [context for _, context in context_extra],
    }
    # collect all keys from metadata
    metadata_keys = relevant_information[0].metadata.keys()
    for key in metadata_keys:
        global_dict[key] = [result.metadata.get(key) for result in relevant_information]

    # save as json file
    with open("geological_cross_section_figures.json", "w") as f:
        json.dump(global_dict, f)


if __name__ == "__main__":
    main()
