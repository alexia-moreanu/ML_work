"""Print the notebook's HTML export to PDF through a real browser.

nbconvert's own PDF path goes via LaTeX and throws the JupyterLab styling away;
--to webpdf wants a full Chromium build. Driving Playwright directly keeps the
page exactly as the HTML renders it -- syntax-highlighted code cells, In/Out
prompts, table borders -- while leaving the text selectable and searchable,
which screenshots would not.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

# Playwright's own download is a headless shell with no system libraries behind
# it; on a machine without root it cannot be made to run. A system Chrome, where
# there is one, works straight away -- so try the real browsers first and say
# plainly what is missing rather than failing with a shared-library error.
CHROME_PATHS = [
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

ROOT = Path(__file__).resolve().parent
HTML = ROOT / "notebooks" / "second_pipeline.html"
PDF = ROOT / "notebooks" / "second_pipeline.pdf"


def main():
    with sync_playwright() as p:
        executable = next((c for c in CHROME_PATHS if Path(c).exists()), None)
        if executable is None:
            sys.exit("No Chrome/Chromium found. Install one, or run this where "
                     "a system Chrome exists; Playwright's bundled headless "
                     "shell needs root to install its system libraries.")
        browser = p.chromium.launch(executable_path=executable,
                                    args=["--no-sandbox", "--disable-dev-shm-usage"])
        page = browser.new_page(viewport={"width": 1280, "height": 1600})
        page.goto(HTML.as_uri(), wait_until="networkidle")
        # The lab template lazily sizes some blocks; give layout a beat so no
        # figure is clipped at a page boundary.
        page.wait_for_timeout(2500)
        page.emulate_media(media="screen")   # keep the on-screen styling
        # Stop figures, tables and code blocks being sliced at a page boundary.
        page.add_style_tag(content="""
            .jp-Cell, .jp-OutputArea-output, table, pre, img { break-inside: avoid; }
            .jp-Notebook { padding: 0 !important; }
            body { background: #fff !important; }
        """)
        page.pdf(
            path=str(PDF),
            format="A4",
            print_background=True,           # without this the code cells lose their shading
            margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"},
            scale=0.72,                      # fits the lab column onto A4
            prefer_css_page_size=False,
        )
        browser.close()
    print(f"wrote {PDF} ({PDF.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
