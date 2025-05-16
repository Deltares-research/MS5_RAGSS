import re
from pathlib import Path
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

        # Attributes to store scraped content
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

    def scrape(self, limit: int = None):
        level_counter = 0
        iteration_counter = 0
        while len(self.pages_to_visit) > 0 and level_counter <= self.max_levels_down:
            # Update yet to visit pages by comparing with already visited pages
            self.pages_to_visit = self.pages_to_visit.difference(self.visited)
            print(
                f"LEVEL {level_counter}: Pages to visit at this level: {len(self.pages_to_visit)}"
            )
            level_counter += 1
            for page_to_visit in self.pages_to_visit.copy():
                print(f"Collecting info from: {page_to_visit}")
                try:
                    soup = self.get_content_from_url(page_to_visit)
                    self.soups[soup.title.string] = soup
                    self.visited.add(page_to_visit)
                    links = self.get_links_from_soup(soup)

                    # Add links on the current page that should be visited when going to the
                    # next level
                    self.pages_to_visit.update(
                        link for link in links if link not in self.visited
                    )
                except requests.RequestException:
                    pass
                iteration_counter += 1
                if limit and iteration_counter >= limit:
                    print(f"Limit of {limit} iterations reached.")
                    break

    def save_soups(self, filename: str):
        """
        Save the scraped soups to a file.
        """
        file = Path(filename).with_suffix(".html")
        with open(file, "w", encoding="utf-8") as f:
            for title, soup in self.soups.items():
                f.write(f"<!-- Title: {title} -->\n")
                f.write(soup.prettify())
                f.write("\n\n")

    def load_soups(self, filename: str):
        """
        Load soups from a file saved by save_soups.

        Parameters
        ----------
        filename : str
            The name of the file to load soups from.

        Notes
        -----
        (1) The attribute soups is overwritten with the loaded soups.

        (2) The file should contain HTML content with title comments indicating the
        title of each soup. The format should be:

        <!-- Title: <title> -->

        Files save using the method save_soups can be loaded using this method.
        """
        self.soups = {}
        with open(filename, "r", encoding="utf-8") as f:
            content = f.read()
            # Split by title comments
            parts = re.split(r"<!-- Title: (.*?) -->", content)
            # parts[0] is before the first title, skip it
            for i in range(1, len(parts), 2):
                title = parts[i].strip()
                soup_html = parts[i + 1].strip()
                soup = BeautifulSoup(soup_html, "html.parser")
                self.soups[title] = soup
