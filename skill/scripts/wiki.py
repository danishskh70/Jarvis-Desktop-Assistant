#!/usr/bin/env python3
"""Print title, URL and plain text of the best Wikipedia match."""
import json
import sys
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/w/api.php"


def fetch(topic):
    params = {
        "action": "query", "format": "json", "formatversion": "2",
        "generator": "search", "gsrsearch": topic, "gsrlimit": "1",
        "prop": "extracts|info", "explaintext": "1", "inprop": "url",
    }
    req = urllib.request.Request(
        API + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": "jarvis-wiki-skill/1.0"},
    )
    with urllib.request.urlopen(req, timeout=15) as res:
        return json.load(res)


def render(data, limit=6000):
    pages = data.get("query", {}).get("pages")
    if not pages:
        return "No result."
    p = pages[0]
    return f"{p['title']}\n{p['fullurl']}\n\n{p.get('extract', '')[:limit]}"


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]).strip()
    if not topic:
        sys.exit('usage: wiki.py "<topic>"')
    print(render(fetch(topic)))
