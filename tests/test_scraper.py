import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.scrapper import check_robots, extract_price, normalize_price, scrape_price

FIXTURE = (Path(__file__).parent / 'fixtures' / 'sample_asset.html').read_text(encoding='utf-8')


# Test para normalización de precios: normalize_price

class TestNormalizePrice:
    def test_full_format(self):
        assert normalize_price('$85,423.12') == 85423.12

    def test_no_cents(self):
        assert normalize_price('$85,423') == 85423.0

    def test_no_symbol(self):
        assert normalize_price('85423.12') == 85423.12

    def test_whitespace_stripped(self):
        assert normalize_price('  $1,234.56  ') == 1234.56

    def test_small_fractional_price(self):
        assert normalize_price('$0.00012345') == pytest.approx(0.00012345)

    def test_non_numeric_raises(self):
        with pytest.raises(ValueError):
            normalize_price('N/A')

    def test_only_symbols_raises(self):
        with pytest.raises(ValueError):
            normalize_price('$$$')


# Test para extracción de precio: extract_price

class TestExtractPrice:
    def test_primary_selector_from_fixture(self):
        assert extract_price(FIXTURE) == pytest.approx(85423.12)

    def test_fallback_to_price_value_div(self):
        html = """
        <html><body>
          <div class="priceValue"><span>$72,100.00</span></div>
        </body></html>
        """
        assert extract_price(html) == pytest.approx(72100.0)

    def test_fallback_to_og_description_meta(self):
        html = """
        <html>
          <head>
            <meta property="og:description"
                  content="Bitcoin price today is $65,000.00 USD." />
          </head>
          <body><p>No price elements.</p></body>
        </html>
        """
        assert extract_price(html) == pytest.approx(65000.0)

    def test_all_selectors_exhausted_raises(self):
        with pytest.raises(RuntimeError, match='All selectors exhausted'):
            extract_price('<html><body><p>Nothing here.</p></body></html>')

    def test_malformed_html_handled_gracefully(self):
        html = '<div class="priceValue"><span>$50,000'  # unclosed tags
        assert extract_price(html) == pytest.approx(50000.0)

    def test_selector_with_bad_text_falls_through(self):
        html = """
        <html>
          <head>
            <meta property="og:description" content="Price is $99,999.99 USD." />
          </head>
          <body>
            <!-- data-test element exists but contains non-numeric text -->
            <span data-test="text-cdp-price-display">Loading...</span>
          </body>
        </html>
        """
        assert extract_price(html) == pytest.approx(99999.99)


# Test para verificación de robots.txt: check_robots

class TestCheckRobots:
    def test_allowed_url_returns_true(self):
        mock_rp = MagicMock()
        mock_rp.can_fetch.return_value = True
        with patch('src.scrapper.RobotFileParser', return_value=mock_rp):
            assert check_robots('https://example.com/page') is True

    def test_disallowed_url_returns_false(self):
        mock_rp = MagicMock()
        mock_rp.can_fetch.return_value = False
        with patch('src.scrapper.RobotFileParser', return_value=mock_rp):
            assert check_robots('https://example.com/page') is False

    def test_robots_fetch_error_fails_open(self):
        mock_rp = MagicMock()
        mock_rp.read.side_effect = OSError('connection refused')
        with patch('src.scrapper.RobotFileParser', return_value=mock_rp):
            assert check_robots('https://example.com/page') is True


# Test de integración: scrape_price con HTTP mockeado

class TestScrapePriceIntegration:
    def test_full_pipeline_returns_float(self):
        with patch('src.scrapper.check_robots', return_value=True), \
             patch('src.scrapper.fetch_page', return_value=FIXTURE):
            price = scrape_price()
        assert price == pytest.approx(85423.12)

    def test_robots_blocked_raises_permission_error(self):
        with patch('src.scrapper.check_robots', return_value=False):
            with pytest.raises(PermissionError):
                scrape_price()

    def test_http_error_propagates(self):
        import requests as req
        with patch('src.scrapper.check_robots', return_value=True), \
             patch('src.scrapper.fetch_page', side_effect=req.HTTPError('403')):
            with pytest.raises(req.HTTPError):
                scrape_price()
