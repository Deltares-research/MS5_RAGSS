
from ms5_ragss.data_processing.docling_utils import find_and_loop_over_pkl_files, find_pdf_in_dir
import json
import pathlib
from ms5_ragss.chat import ChatBot
from geotext import GeoText
from pypdf import PdfReader
from langchain.schema import HumanMessage
from langchain.embeddings import HuggingFaceEmbeddings
import re
import urllib3
from ms5_ragss.chat import ChatBot


urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

graph_db_fields = {
    "document_name": "name",
    "title": "metadata.title",
    "authors": "metadata.authors",
    "publication_year": "metadata.publication_year",
    "publication_type": "metadata.publication_type",
    "geographical_location": "metadata.geographical_location",
    "survey_type": "metadata.survey_type",
    "keywords": "metadata.keywords",
    "type_of_chunk": "metadata.type_of_chunk",
    "text": "orig",
    "vector": "embedding",
    "page_no": "page_no",
}

PROMPT_EXTRACT_VALUES = """
/no_thinkYou are an expert at extracting metadata from scientific documents.
I will provide you with a part of an extracted document.
Extract the following metadata fields from the document and provide them in a JSON format.
Do not include any fields that are not present in the document. If a field is not present, omit it from the JSON.
Can you also make sure that the geographical locations are refering to to the locations investigated in the study, 
not the affiliations of the authors.
The metadata fields to extract are:
- Title
- Authors
- Publication Year
- Publication Type (e.g., Journal Article, Conference Paper, Report)
- Geographical Location (e.g., countries, cities mentioned)
- Survey Type (e.g., experimental, observational)
- Keywords
- Also add an explanation field describing how you extracted the information.

Output format (strict):
    "title": <title>,
    "authors": [<author1>, <author2>, ...],
    "publication_year": <year>,
    "publication_type": <type>,
    "geographical_location": 
        "cities": [<city1>, <city2>, ...],
        "countries": [<country1>, <country2>, ...]
    ,
    "survey_type": <type>,
    "keywords": [<keyword1>, <keyword2>, ...],
    "explanation": <explanation>
Document: {context}
"""

WITH_LLM = True

def extract_geografical_location_from_document(docling_document):
    geografical_location = None
    cities = []
    countries = []
    for text_item in docling_document.texts:
        geo_text = GeoText(text_item.orig)
        cities.extend(geo_text.cities)
        countries.extend(geo_text.countries)
    # all lowercase and unique
    cities = list(set([city.lower() for city in cities]))
    countries = list(set([country.lower() for country in countries]))
    if cities or countries:
        geografical_location = {
            "cities": cities,
            "countries": countries,
        }
    return geografical_location

def get_title_from_document(docling_document):
    title = None
    for text_item in docling_document.texts:
        if getattr(text_item, "label", None) == "title":
            title = text_item.text
    for text_item in docling_document.texts:
        if getattr(text_item, "label", None) == 'section_header':
            title = text_item.text
    return title

def get_document_metadata(pdf_location):
    reader = PdfReader(pdf_location)
    metadata = reader.metadata
    return metadata

def parse_llm_json_response(response_text):
    """
    Parse JSON from LLM response that may contain thinking tags and markdown code blocks.
    
    Args:
        response_text: Raw text response from LLM
        
    Returns:
        Parsed JSON as dictionary, or None if parsing fails
    """
    try:
        # Remove thinking tags
        text = re.sub(r'<think>.*?</think>', '', response_text, flags=re.DOTALL)
        
        # Extract JSON from code blocks (```json ... ```)
        json_match = re.search(r'```json\s*\n(.*?)\n```', text, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find JSON without code blocks
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                return None
        
        # Parse JSON
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        return None
    except Exception as e:
        print(f"Unexpected error: {e}")
        return None


def extract_text_with_llm(docling_document, chat_bot, prompt_template=PROMPT_EXTRACT_VALUES):
    element_tree = docling_document.export_to_element_tree()
    max_token = 5000
    max_char = max_token * 4  # rough estimate
    prompt = prompt_template.format(context=element_tree)
    # crop prompt to max 8000 characters
    if len(prompt) > 8000:
        prompt = prompt[:8000]
    messages = [HumanMessage(content=prompt)]
    chat_result = chat_bot.llm._generate(
        messages,
        temperature=0.1,
        max_tokens=5000,
    )
    metadata = parse_llm_json_response(chat_result.generations[0].message.content)
    if metadata:
        return metadata
    else:
        return None

def embed_text(embedding_model, text):
    embedding = embedding_model.embed_query(text)
    return embedding

def process_document(docling_document, chat_bot, embedding_model):
    pdf_location = find_pdf_in_dir(
        r"p:\11211476-ragss\database\literature_reports\Literature Hijma",
        docling_document.name,
    )
    document_dictionary = graph_db_fields.copy()
    metadata = extract_text_with_llm(docling_document, chat_bot)
    if metadata:
        document_dictionary.update(metadata)
    document_dictionary["document_name"] = docling_document.name
    document_dictionary["pdf_location"] = str(pdf_location)
    text_chunks = [subt.text for subt in docling_document.texts]
    type_text_chunks = [str(getattr(subt, "label", "unknown")) for subt in docling_document.texts]
    page_numbers = [subt.prov[0].page_no for subt in docling_document.texts]
    embeddings = [embed_text(embedding_model, text) for text in text_chunks]
    document_dictionary["text"] = text_chunks
    document_dictionary["type_of_chunk"] = type_text_chunks
    document_dictionary["page_no"] = page_numbers
    document_dictionary["vector"] = embeddings
    # save the dictionary as a json file
    with open(f"output_metadata/{docling_document.name}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(document_dictionary, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    directory_pickles = r"P:\11211476-ragss\docling_exports"
    extracted_docling_documents = find_and_loop_over_pkl_files(
        directory_pickles, len_limit=3000
    )
    # huggingface embedding model
    embedding_model = HuggingFaceEmbeddings(model_name=r"P:\11211476-ragss\embedding_snaps\Qwen3-Embedding-8B")
    # output local dir json files mkdir if not exist
    pathlib.Path("output_metadata").mkdir(parents=True, exist_ok=True)
    print(f"Extracted {len(extracted_docling_documents)} docling documents.")
    chat_bot = ChatBot()
    futures = []
    for i, docling_document in enumerate(extracted_docling_documents):
        print(f"Processing document {i+1}/{len(extracted_docling_documents)}: {docling_document.name}")
        process_document(docling_document, chat_bot, embedding_model)
