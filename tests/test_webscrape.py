from unittest.mock import MagicMock, patch

from ms5_ragss.data_processing.webscrape import WebScraper


def make_mock_soup(main_text="main content"):
    # Mock tag to be removed
    tag_mock = MagicMock()
    tag_mock.decompose = MagicMock()
    tags = [tag_mock for _ in range(3)]

    # Mock main_content
    main_content = MagicMock()
    main_content.find_all.return_value = tags
    main_content.get_text.return_value = main_text

    # Mock soup
    soup = MagicMock()
    soup.find.return_value = main_content
    return soup, main_content, tags


def test_parse_soups_single_entry():
    ws = WebScraper("http://test.com")
    soup, main_content, tags = make_mock_soup(main_text="hello world")
    ws.soups = {"Test Page": soup}

    ws.parse_soups()

    # Should call .find("main") on soup
    soup.find.assert_called_once_with("main")
    # Should call .find_all with the correct tags
    main_content.find_all.assert_called_once()
    # Should call .decompose on each tag
    for tag in tags:
        tag.decompose.assert_called()
    # Should call .get_text
    main_content.get_text.assert_called_once_with("\n", strip=True)
    # Should set content
    assert ws.content["Test Page"] == "hello world"


def test_parse_soups_multiple_entries():
    ws = WebScraper("http://test.com")
    soup1, main_content1, tags1 = make_mock_soup(main_text="page1")
    soup2, main_content2, tags2 = make_mock_soup(main_text="page2")
    ws.soups = {"Page1": soup1, "Page2": soup2}

    ws.parse_soups()

    assert ws.content["Page1"] == "page1"
    assert ws.content["Page2"] == "page2"
    for tag in tags1 + tags2:
        tag.decompose.assert_called()


def test_parse_soups_no_main_found():
    ws = WebScraper("http://test.com")
    soup = MagicMock()
    soup.find.return_value = None
    ws.soups = {"NoMain": soup}

    # Should raise AttributeError when trying to call .find_all on None
    try:
        ws.parse_soups()
    except AttributeError:
        pass
    else:
        assert False, "Expected AttributeError when main_content is None"


def test_scrape():
    ws = WebScraper("http://test.com")
    ws.get_links_from_soup = MagicMock(return_value=["link1", "link2"])
    ws.get_content_from_url = MagicMock(return_value="content")
    ws.pages_to_visit = {"link1", "link2"}
    ws.visited = set()

    # Mock the BeautifulSoup object
    soup_mock = MagicMock()
    ws.get_content_from_url.return_value = soup_mock

    # Call the scrape method
    ws.scrape(limit=1)

    # Check that the methods were called correctly
    assert ws.get_links_from_soup.call_count == 2
    assert ws.get_content_from_url.call_count == 2
