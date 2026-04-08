"""
Web scraper for Debales AI website.
Scrapes content from various pages and saves structured data.
"""

import json
import os
import re
import requests
from bs4 import BeautifulSoup
from config import DEBALES_URLS, SCRAPED_DATA_PATH, DATA_DIR


def clean_text(text: str) -> str:
    """Clean extracted text by removing extra whitespace and newlines."""
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text


def scrape_page(url: str) -> dict:
    """
    Scrape a single page from the Debales AI website.

    Returns:
        dict with keys: url, title, description, content, sections
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"  ⚠ Failed to scrape {url}: {e}")
        return None

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove script, style, nav, footer elements
    for tag in soup(["script", "style", "nav", "footer", "noscript", "svg"]):
        tag.decompose()

    # Extract metadata
    title = ""
    title_tag = soup.find("title")
    if title_tag:
        title = title_tag.get_text(strip=True)

    description = ""
    meta_desc = soup.find("meta", attrs={"name": "description"})
    if meta_desc:
        description = meta_desc.get("content", "")

    og_desc = soup.find("meta", attrs={"property": "og:description"})
    if og_desc and not description:
        description = og_desc.get("content", "")

    # Extract main content sections
    sections = []
    main_content = soup.find("main") or soup.find("body")

    if main_content:
        # Get headings and their following content
        for heading in main_content.find_all(["h1", "h2", "h3"]):
            section_title = clean_text(heading.get_text())
            section_content = []

            # Get all siblings until the next heading
            for sibling in heading.find_next_siblings():
                if sibling.name in ["h1", "h2", "h3"]:
                    break
                text = clean_text(sibling.get_text())
                if text and len(text) > 10:
                    section_content.append(text)

            if section_title and section_content:
                sections.append(
                    {
                        "heading": section_title,
                        "content": " ".join(section_content),
                    }
                )

    # Full page text as fallback
    full_text = clean_text(main_content.get_text() if main_content else "")

    return {
        "url": url,
        "title": title,
        "description": description,
        "content": full_text,
        "sections": sections,
    }


def scrape_all_pages() -> list[dict]:
    """Scrape all configured Debales AI pages."""
    print("🔍 Scraping Debales AI website...")
    results = []

    for url in DEBALES_URLS:
        print(f"  → Scraping {url}")
        page_data = scrape_page(url)
        if page_data:
            results.append(page_data)
            print(f"    ✓ Got {len(page_data['sections'])} sections")

    return results


def save_scraped_data(data: list[dict]):
    """Save scraped data to JSON file."""
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(SCRAPED_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"💾 Saved scraped data to {SCRAPED_DATA_PATH}")


def load_scraped_data() -> list[dict]:
    """Load previously scraped data from JSON file."""
    if not os.path.exists(SCRAPED_DATA_PATH):
        raise FileNotFoundError(
            f"No scraped data found at {SCRAPED_DATA_PATH}. "
            "Run 'python scraper.py' first."
        )
    with open(SCRAPED_DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    data = scrape_all_pages()
    save_scraped_data(data)
    print(f"\n✅ Successfully scraped {len(data)} pages")
    for page in data:
        print(f"   - {page['title'][:60]}... ({len(page['sections'])} sections)")
