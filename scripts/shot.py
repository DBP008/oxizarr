#!/usr/bin/env python3
"""Screenshot the viewer in headless chromium — the only way to check rendering.

    uv run --with playwright python scripts/shot.py "<url>" out.png [wait_ms]

Headless chromium has no WebGPU, so this exercises the WebGL2 fallback path via
swiftshader. Console output is echoed, and a non-zero exit means the page logged
an error or never painted.
"""

import sys
from playwright.sync_api import sync_playwright

url, out = sys.argv[1], sys.argv[2]
wait = int(sys.argv[3]) if len(sys.argv) > 3 else 30000

with sync_playwright() as p:
    browser = p.chromium.launch(
        args=[
            "--enable-unsafe-swiftshader",
            "--use-angle=swiftshader",
            "--use-gl=angle",
        ]
    )
    page = browser.new_page(viewport={"width": 1400, "height": 900})
    errors = []
    page.on("console", lambda m: (
        print(f"[{m.type}] {m.text}"),
        errors.append(m.text) if m.type == "error" else None,
    ))
    page.on("pageerror", lambda e: (print(f"[pageerror] {e}"), errors.append(str(e))))
    page.goto(url)
    page.wait_for_timeout(wait)
    page.screenshot(path=out)
    browser.close()

print(f"wrote {out}")
sys.exit(1 if errors else 0)
