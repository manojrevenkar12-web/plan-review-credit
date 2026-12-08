"""Console screenshots. Needs `npx vite preview --port 4343` running in web/."""

import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

OUT = Path(__file__).parent


async def main(url: str = "http://localhost:4343/") -> None:
    async with async_playwright() as p:
        b = await p.chromium.launch()
        page = await b.new_page(viewport={"width": 1280, "height": 900}, reduced_motion="reduce")
        await page.goto(url)
        await page.wait_for_selector("#credit-title")
        await page.wait_for_timeout(600)
        await page.screenshot(path=OUT / "overview.png", full_page=True)
        await page.locator("section:has(#credit-title)").screenshot(path=OUT / "credit.png")
        await b.close()


if __name__ == "__main__":
    asyncio.run(main())
