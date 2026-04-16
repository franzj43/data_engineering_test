import logging
import re
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

BASE_URL   = 'https://coinmarketcap.com'
TARGET_URL = 'https://coinmarketcap.com/currencies/bitcoin/'
USER_AGENT = 'Mozilla/5.0 (compatible; DataEngineeringBot/1.0)'

# Selectores de precio con fallback en orden de prioridad.
PRICE_SELECTORS = [
    {'type': 'css',  'query': '[data-test="text-cdp-price-display"]'},
    {'type': 'css',  'query': 'div[class*="priceValue"] span'},
    {'type': 'css',  'query': 'span[class*="price"] span'},
    {'type': 'meta', 'query': 'meta[property="og:description"]'},
]


# Chequeo de robots.txt
def check_robots(url: str, user_agent: str = USER_AGENT) -> bool:
    parsed     = urlparse(url)
    robots_url = f'{parsed.scheme}://{parsed.netloc}/robots.txt'
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
    except Exception as exc:
        logger.warning(
            'Could not fetch robots.txt from %s (%s) — assuming allowed.',
            robots_url, exc,
        )
        return True
    allowed = rp.can_fetch(user_agent, url)
    if not allowed:
        logger.error(
            'robots.txt disallows crawling %s for agent "%s"', url, user_agent
        )
    return allowed

def fetch_page(url: str, timeout: int = 10) -> str:
    response = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    logger.info('Fetched %s  [status %s]', url, response.status_code)
    return response.text

# Normalización de precio: elimina símbolos y comas, convierte a float.
def normalize_price(raw: str) -> float:
    cleaned = re.sub(r'[^\d.]', '', raw.strip())
    if not cleaned:
        raise ValueError(f'No numeric content in price string: {raw!r}')
    return float(cleaned)

# Extracción de precio con múltiples selectores y manejo de excepciones.
def extract_price(html: str) -> float:
    soup = BeautifulSoup(html, 'html.parser')

    for i, selector in enumerate(PRICE_SELECTORS):
        try:
            if selector['type'] == 'css':
                element = soup.select_one(selector['query'])
                if element:
                    raw   = element.get_text(strip=True)
                    price = normalize_price(raw)
                    logger.info(
                        'Price extracted via selector[%d] %r: %r → %.2f',
                        i, selector['query'], raw, price,
                    )
                    return price
                logger.debug('Selector[%d] %r matched nothing.', i, selector['query'])

            elif selector['type'] == 'meta':
                tag = soup.select_one(selector['query'])
                if tag and tag.get('content'):
                    match = re.search(r'\$([\d,]+(?:\.\d+)?)', tag['content'])
                    if match:
                        price = normalize_price(match.group(0))
                        logger.info(
                            'Price extracted via meta fallback selector[%d] %r: %.2f',
                            i, selector['query'], price,
                        )
                        return price
                logger.debug(
                    'Meta selector[%d] %r matched nothing useful.', i, selector['query']
                )

        except (ValueError, AttributeError) as exc:
            logger.warning('Selector[%d] %r raised %s — trying next.', i, selector['query'], exc)
            continue

    raise RuntimeError('All selectors exhausted — could not extract price from page.')

def scrape_price(url: str = TARGET_URL) -> float:
    if not check_robots(url):
        raise PermissionError(f'robots.txt disallows scraping {url}')
    html = fetch_page(url)
    return extract_price(html)

if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s — %(message)s',
    )
    try:
        price = scrape_price()
        print(f'Bitcoin price: ${price:,.2f}')
    except Exception as exc:
        logger.error('Scraping failed: %s', exc)
