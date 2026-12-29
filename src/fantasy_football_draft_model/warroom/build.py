"""Inline the web assets and the payload into one self-contained `warroom.html`.

    ff-warroom              # or: python -m fantasy_football_draft_model.warroom.build

Reads `web/` for the markup and the view layer, `output/warroom_payload.json`
for the data, and writes `warroom.html` at the repo root. Nothing here is
computed -- if a number is on the page, `fantasy_football_draft_model.warroom.payload` put it
in the payload. That is the whole point of the split; see `docs/how-it-works.md`, step 14.

`$WARROOM_HTML` overrides the destination, `$FF_ROOT` the source root.
"""
from __future__ import annotations

import os
import re

from fantasy_football_draft_model import paths

PAYLOAD_NAME = "warroom_payload.json"


def read_asset(name: str) -> str:
    with open(os.path.join(paths.WEB_DIR, name), encoding="utf-8") as f:
        return f.read()


def namespace(module_src: str, name: str = "DraftView") -> str:
    """Wrap an ES module in an IIFE that exports the same names as a global.

    The page is one file with no module loader, but the source has to stay a
    real ES module so the node test suites can import it. Stripping `export`
    at build time is what lets one file be both -- there is no second copy of
    the view layer, which is the mistake this replaced.
    """
    names = re.findall(r"^export (?:function|const|let) (\w+)", module_src, re.M)
    if not names:
        raise SystemExit(f"{name}: no exports found -- refusing to build an empty namespace")
    body = re.sub(r"^export ", "", module_src, flags=re.M)
    return (f"const {name} = (function () {{\n" + body
            + "\nreturn { " + ", ".join(names) + " };\n})();\n")


def main() -> None:
    payload_path = os.path.join(paths.OUT_DIR, PAYLOAD_NAME)
    if not os.path.isfile(payload_path):
        raise SystemExit(f"no payload at {payload_path} -- run `ff-payload` first")
    with open(payload_path, encoding="utf-8") as f:
        payload = f.read()

    out = os.environ.get("WARROOM_HTML") or os.path.join(paths.ROOT, "warroom.html")
    page = (read_asset("app_head.html")
            + read_asset("app_body.html")
            + "\n<script>\n" + namespace(read_asset("draftview.js"))
            + "\nconst BOARD_DATA = " + payload + ";\n</script>\n"
            + "<script>\n" + read_asset("app_script.js") + "\n</script>\n")
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"built {out}  ({len(page):,} chars, payload {len(payload):,})")


if __name__ == "__main__":
    main()
