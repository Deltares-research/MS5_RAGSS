from ms5_ragss.data_processing import chunk, webscrape

if __name__ == "__main__":
    url_dino = "https://www.dinoloket.nl/stratigrafische-nomenclator/boven-noordzee-groep"  # Replace with the URL you want to scrape

    scraper_dino = webscrape.WebScraper(
        url_dino,
        min_url_level="stratigrafische-nomenclator",
        link_keywords=["NU"],
        max_levels_down=2,
    )
    scraper_dino.scrape()
    scraper_dino.parse_soups()
    scraper_dino.content

    # Split the document into chunks
    split_docs = chunk.chunk_text(scraper_dino.content)
    print(1)
