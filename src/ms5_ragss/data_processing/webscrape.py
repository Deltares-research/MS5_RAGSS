import re
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup


class WebScraper:
    def __init__(
        self,
        url,
        min_url_level: str = None,
        link_keywords: list = None,
        max_levels_down: int = 2,
    ):
        """
        Initialize the WebScraper with a URL and an optional flag to allow higher-level URLs.
        (= pages one or more levels above the provided url) This class is designed to
        scrape web pages and extract text content from them. It uses the requests library
        to fetch the page content and BeautifulSoup to parse it.

        Parameters
        ----------
        url : str
            The URL to scrape.
        allow_higher_levels : bool, optional
            If True, allows scraping higher-level URLs (default is False).
        """
        self._base_url = url
        self.min_url_level = min_url_level or urlparse(url).path
        self.max_levels_down = max_levels_down
        self.link_keywords = link_keywords or [""]

        # Attributes to store visited URLs and content
        self.pages_to_visit = set([url])
        self.visited = set()
        self.content = {}
        self.soups = {}

    @property
    def base_url(self):
        return self._base_url

    @staticmethod
    def get_content_from_url(url):
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        return soup

    def get_links_from_soup(self, soup):
        """
        Extracts all links from the current page's BeautifulSoup object.
        """
        links = []
        for link in soup.find_all("a", href=True):
            href = link["href"]
            if self.min_url_level in href and any(
                [keyword in link.text for keyword in self.link_keywords]
            ):
                next_url = urljoin(self.base_url, href)
                links.append(next_url)
        return links

    def parse_soups(self):
        for key, content in self.soups.items():
            main_content = content.find("main")
            for tag in main_content.find_all(
                [
                    "script",
                    "style",
                    "nav",
                    "footer",
                    "header",
                    "aside",
                    "button",
                    "a",
                    "li",
                    "ul",
                    "h1",
                ]
            ):
                tag.decompose()
            text = main_content.get_text("\n", strip=True)
            self.content[key] = text

    def scrape(self):
        level = 0
        while len(self.pages_to_visit) > 0 and level <= self.max_levels_down:
            # Update yet to visit pages by comparing with already visited pages
            self.pages_to_visit = self.pages_to_visit.difference(self.visited)
            print(
                f"LEVEL {level}: Pages to visit at this level: {len(self.pages_to_visit)}"
            )
            level += 1
            for page_to_visit in self.pages_to_visit.copy():
                print(f"Collecting info from: {page_to_visit}")
                try:
                    soup = self.get_content_from_url(page_to_visit)
                    self.soups[soup.title.string] = soup
                except requests.RequestException:
                    continue
                self.visited.add(page_to_visit)

                links = self.get_links_from_soup(soup)

                # Add links on the current page that should be visited when going to the
                # next level
                self.pages_to_visit.update(
                    link for link in links if link not in self.visited
                )


if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape

    scraper_dino = WebScraper(
        url_dino,
        min_url_level="stratigrafische-nomenclator",
        link_keywords=["NU"],
        max_levels_down=2,
    )
    scraper_dino.scrape()
    scraper_dino.parse_soups()
    scraper_dino.content

    from langchain.text_splitter import RecursiveCharacterTextSplitter

    # Split the document into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=30)
    split_docs = {}
    for key, text in scraper_dino.content.items():
        chunks = text_splitter.split_text(text)
        split_docs[key] = chunks

    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    # Load embedding model
    embedding_model_name = "sentence-transformers/all-mpnet-base-v2"
    model_kwargs = {"device": "cpu"}
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model_name, model_kwargs=model_kwargs
    )

    # Create FAISS vector store
    vectorstore = FAISS.from_texts(
        [v for v in [v for k, v in split_docs.items()]], embeddings
    )

    # Save and reload the vector store
    vectorstore.save_local("faiss_index_")
    persisted_vectorstore = FAISS.load_local(
        "faiss_index_", embeddings, allow_dangerous_deserialization=True
    )

    # Create a retriever
    retriever = persisted_vectorstore.as_retriever()
