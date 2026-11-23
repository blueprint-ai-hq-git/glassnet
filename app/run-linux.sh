#!/bin/bash
# GlassNet Runner on Linux - a real window, no browser chrome, no server, no internet.
# Uses the Chrome engine already installed; the page and the model are both local files.
HERE="$(cd "$(dirname "$0")" && pwd)"
PAGE="file://$HERE/index.html"
BIN=""
for c in google-chrome google-chrome-stable chromium chromium-browser brave-browser microsoft-edge; do
  command -v "$c" >/dev/null 2>&1 && BIN="$c" && break
done
if [ -z "$BIN" ]; then echo "no Chrome-family browser found; open $PAGE manually"; exit 1; fi
exec "$BIN" --app="$PAGE" --window-size=1180,880 --window-position=80,60 \
  --user-data-dir="$HOME/.config/glassnet-runner" --no-first-run --no-default-browser-check \
  --disable-features=Translate --disable-background-networking >/dev/null 2>&1
