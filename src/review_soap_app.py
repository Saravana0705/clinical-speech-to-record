"""Serve a read-only review screen for one saved SOAP request and candidate."""

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re


TRANSCRIPT_HEADER = "Create the SOAP output from these transcript units:"
TRANSCRIPT_LINE = re.compile(r"\[([A-Za-z0-9_.-]+)\]\s+([^:]+):\s*(.*)")
SECTIONS = {
    "subjective": "Subjective",
    "objective": "Objective",
    "assessment": "Assessment",
    "plan": "Plan",
    "review_flags": "Review flags",
}
STYLE = """
* { box-sizing: border-box; }
body { margin: 0; background: #f5f7fa; color: #172832;
       font: 16px/1.5 system-ui, sans-serif; }
header, main { width: min(96%, 1440px); margin-inline: auto; }
header { padding: 22px 0 14px; }
h1, h2, h3, p { margin: 0; }
h1 { font-size: 1.8rem; }
h2 { font-size: 1.2rem; margin-bottom: 10px; }
h3 { font-size: 1rem; margin: 20px 0 6px; }
.meta { color: #455767; margin-top: 6px; }
.warning { color: #843519; font-weight: 600; }
main { display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
       padding-bottom: 18px; }
.pane { min-width: 0; height: 77vh; height: 77dvh; overflow: auto;
        scroll-padding: 12px; padding: 16px; background: white;
        border: 1px solid #ced7df; border-radius: 8px; }
.unit, .item { padding: 10px 12px; border-bottom: 1px solid #e1e7ec;
               overflow-wrap: anywhere; }
.unit:target { background: #e0f2ff; outline: 2px solid #216489; }
.unit p { margin-top: 3px; white-space: pre-wrap; }
.unit small, .item small { color: #455767; }
.evidence { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.evidence a { display: inline-block; color: #104c70; background: #eaf4fb;
              border-radius: 4px; padding: 2px 6px; font-size: .78rem; }
.empty { color: #455767; font-style: italic; }
@media (max-width: 760px) {
    main { grid-template-columns: 1fr; }
    .pane { height: auto; overflow: visible; }
}
"""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def parse_transcript(request):
    units = {}
    for message in request["messages"]:
        if message["role"] != "user":
            continue
        for line in message["content"].splitlines():
            if not line.strip() or line.strip() == TRANSCRIPT_HEADER:
                continue
            match = TRANSCRIPT_LINE.fullmatch(line.strip())
            if not match:
                raise ValueError("Unexpected transcript line format in the request")
            unit_id, speaker, text = match.groups()
            if unit_id in units:
                raise ValueError(f"Duplicate transcript ID: {unit_id}")
            units[unit_id] = (speaker, text)
    if not units:
        raise ValueError("No bracketed transcript units found in the request")
    return units


def render_page(request, candidate):
    units = parse_transcript(request)
    if set(candidate) != set(SECTIONS):
        raise ValueError("The candidate must contain the five SOAP sections")
    transcript = []
    for unit_id, (speaker, text) in units.items():
        transcript.append(
            f'<article class="unit" id="{escape(unit_id)}">'
            f"<strong>{escape(speaker)}</strong> <small>{escape(unit_id)}</small>"
            f"<p>{escape(text)}</p></article>"
        )

    sections = []
    item_count = citation_count = missing_count = 0
    for section, label in SECTIONS.items():
        items = candidate[section]
        sections.append(f"<h3>{label} <small>({len(items)})</small></h3>")
        if not items:
            sections.append('<p class="empty">No items in the saved draft.</p>')
        for number, item in enumerate(items, 1):
            item_count += 1
            uncertainty = " · Source marked uncertain" if item["source_uncertain"] else ""
            evidence = []
            for unit_id in item["evidence_ids"]:
                citation_count += 1
                safe_id = escape(unit_id)
                if unit_id in units:
                    evidence.append(f'<a href="#{safe_id}">{safe_id}</a>')
                else:
                    missing_count += 1
                    evidence.append(f'<small class="warning">Unresolved: {safe_id}</small>')
            sections.append(
                f'<article class="item"><small>{label} {number}{uncertainty}</small>'
                f'<p>{escape(item["text"])}</p>'
                f'<div class="evidence">{"".join(evidence)}</div></article>'
            )

    missing = ""
    if missing_count:
        missing = (
            f'<p class="warning">{missing_count} citation links could not be resolved. '
            'Check that both files are from the same run.</p>'
        )
    source_type = "ASR transcript" if all("_asr_turn_" in key for key in units) else "Transcript"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SOAP pilot review</title>
<style>{STYLE}</style>
</head>
<body>
<header>
  <h1>SOAP pilot review</h1>
  <p class="meta">{len(units)} transcript units · {item_count} draft items ·
     {citation_count - missing_count}/{citation_count} citation links resolved</p>
  <p class="meta">Saved research draft. Select a citation to locate its source turn.
     A resolved link identifies the cited turn. Review its content for support.</p>
  {missing}
</header>
<main>
  <section class="pane" aria-label="Source transcript" tabindex="0">
    <h2>{source_type}</h2>{"".join(transcript)}
  </section>
  <section class="pane" aria-label="Draft SOAP note" tabindex="0">
    <h2>Draft SOAP note</h2>{"".join(sections)}
  </section>
</main>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    try:
        page = render_page(read_json(args.request), read_json(args.candidate)).encode("utf-8")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Unable to load the saved run: {exc}\n")

    class ReviewHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)

    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler) as server:
            print(f"Open http://127.0.0.1:{server.server_port}/  (Ctrl+C to stop)", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        parser.exit(1, f"Unable to start the local viewer: {exc}\n")


if __name__ == "__main__":
    main()
