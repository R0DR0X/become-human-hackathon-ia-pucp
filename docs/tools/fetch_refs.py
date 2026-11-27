"""Download the reference paper (CC-BY) and the PUCP thesis PDFs with a headless browser.

Usage: python docs/tools/fetch_refs.py docs/refs
Saves PDFs plus a screenshot/HTML of each landing page for debugging. The output folder is git-ignored.
"""
import re, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/refs")
OUT.mkdir(parents=True, exist_ok=True)
TARGETS = {
    "carhuancho2025_aiig": "https://doi.org/10.1016/j.aiig.2025.100143",
    "tesis_pucp_33909": "https://tesis.pucp.edu.pe/repositorio/handle/20.500.12404/33909",
}
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")


def save_pdf(ctx, url, dest):
    r = ctx.request.get(url, timeout=120_000)
    body = r.body()
    if r.ok and body[:4] == b"%PDF":
        dest.write_bytes(body)
        return True
    print("   not a PDF:", r.status, r.headers.get("content-type"), url)
    return False


with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    ctx = browser.new_context(user_agent=UA, accept_downloads=True, locale="es-PE")
    for name, url in TARGETS.items():
        print("==", name, url)
        page = ctx.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=120_000)
            for _ in range(30):  # wait out JS anti-bot checks / redirects
                time.sleep(2)
                if "not a bot" not in page.content().lower():
                    break
            page.wait_for_load_state("networkidle", timeout=60_000)
        except Exception as e:
            print("   load issue:", e)
        print("   landed on:", page.url)
        (OUT / f"{name}.html").write_text(page.content())
        page.screenshot(path=str(OUT / f"{name}.png"), full_page=False)
        hrefs = page.eval_on_selector_all("a[href]", "els => els.map(e => e.href)")
        pdfs = [h for h in hrefs if re.search(r"(\.pdf|pdfft|/bitstream/|download)", h, re.I)]
        if "sciencedirect.com" in page.url:
            pii = re.search(r"pii/(S[0-9X]+)", page.url)
            if pii:
                pdfs.insert(0, f"https://www.sciencedirect.com/science/article/pii/{pii.group(1)}/pdfft?isDTMRedir=true&download=true")
        seen, ok = set(), False
        for h in pdfs:
            if h in seen:
                continue
            seen.add(h)
            dest = OUT / f"{name}.pdf"
            if save_pdf(ctx, h, dest):
                print("   saved", dest, dest.stat().st_size, "bytes from", h)
                ok = True
                break
        if not ok:
            print("   no PDF saved; candidate links:", pdfs[:10])
        page.close()
    browser.close()
