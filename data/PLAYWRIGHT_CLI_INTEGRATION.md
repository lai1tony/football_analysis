# Playwright CLI Integration

This project supports `playwright-cli` as an optional browser-backed scraper and as the primary external supplement path inside the unified collection strategy.

## Current behavior

- Default backend is still `requests`.
- Routine single-match collection fetches the four core 500.com detail pages concurrently only on the `requests` backend. When the scraper backend is `playwright-cli`, batch fetching falls back to the existing serial `fetch_html()` path.
- Browser scraping is opt-in via environment variables.
- For `https://trade.500.com/sfc/`, direct headless Playwright currently lands on a `403 Forbidden` page.
- The same page works with `playwright-cli` in headed mode.
- For `500.com` pages that hit an EdgeOne verification or HTTP `567` security block, the Playwright CLI client invokes the OpenCLI recovery path through the already-connected Chrome session. It returns HTML only after normal business content is confirmed; unresolved verification or a hard block raises an error instead of leaking the block page into parsers. The recovery path never clicks verification controls, solves challenges, or extracts/replays cookies.
- Per-field supplemental collection now follows `primary/existing -> playwright-cli -> anysearch`. Browser search extraction should read only Bing result-list links and must filter UI/navigation text such as accessibility, privacy, terms, language, and rewards links before writing field summaries.
- Team squad market value collection uses Transfermarkt through Playwright first, then AnySearch when Playwright does not find a usable value.

That means Playwright CLI should be treated as a supplemental scraper for this repo, not the default 500.com list/detail fetcher.

## Files

- [playwright_cli_client.py](playwright_cli_client.py)
- [source_500_client.py](source_500_client.py)
- [collection_strategy.py](collection_strategy.py)
- [source_market_value_client.py](source_market_value_client.py)
- [list_current_matches_playwright.py](list_current_matches_playwright.py)

## Environment variables

- `FOOTBALL_SCRAPER_BACKEND=requests|playwright-cli`
- `PLAYWRIGHT_CLI_HEADED=1|0`
- `PLAYWRIGHT_CLI_BIN=<path to playwright-cli>`
- `PLAYWRIGHT_CLI_WAIT_MS=800`
- `PLAYWRIGHT_CLI_TIMEOUT_MS=120000`
- `PLAYWRIGHT_CLI_SESSION_PREFIX=football-analysis`
- `OPENCLI_BIN=<path to opencli>` (optional; defaults to `opencli` on `PATH`)
- `OPENCLI_TIMEOUT_MS=120000`
- `OPENCLI_SECURITY_TIMEOUT_MS=60000`

The OpenCLI recovery path requires the OpenCLI Chrome extension to be connected. A disconnected extension, unresolved verification, or a hard security block is reported as a collection error.

Recommended settings for 500.com:

```powershell
$env:FOOTBALL_SCRAPER_BACKEND = "playwright-cli"
$env:PLAYWRIGHT_CLI_HEADED = "1"
```

## Quick probe

```powershell
& "D:\football_analysis\.venv\Scripts\python.exe" data\list_current_matches_playwright.py
```

## Full pipeline with browser backend

```powershell
$env:FOOTBALL_SCRAPER_BACKEND = "playwright-cli"
$env:PLAYWRIGHT_CLI_HEADED = "1"
& "D:\football_analysis\.venv\Scripts\python.exe" data\run_full_pipeline.py
```

## Notes

- Headed mode will open a visible browser window.
- Browser-backed collection is slower than the current `requests` path.
- Keep `requests` as the default path for routine batch collection unless the target page needs browser execution or anti-bot mitigation.
- Do not broaden `SEARCH_LINKS_JS` back to all `a[href]`; page chrome links can look like successful data and pollute `analyses` fields.
