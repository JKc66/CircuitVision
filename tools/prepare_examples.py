"""Fetch candidate example circuits from Wikimedia Commons and test them.

  python tools/prepare_examples.py fetch   # downloads PNG renders + licences to examples/candidates/
  python tools/prepare_examples.py test    # runs each candidate through the real pipeline

Only files under a free licence (public domain, CC0, CC BY, CC BY-SA) are kept,
and each one's credit line is saved for the page.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "examples", "candidates")
UA = "CircuitVisionDemo/1.0 (example fetcher)"

CANDIDATES = [
    "DC circuit 3 resistors 1 voltage source.svg",
    "Ohms law voltage source.svg",
    "Ohm's Law with Voltage source.svg",
    "Ohms law current source.svg",
    "Series RC resistor voltage.svg",
    "AC Source-R-C-Branches.svg",
    "Voltage divider.svg",
    "Wheatstonebridge.svg",
    "Wheatstone Bridge.svg",
    "Wbridge.svg",
    "Voltage divider.jpg",
]

OK_LICENCE = re.compile(r"^(pd|public domain|cc0|cc[- ]by(-sa)?([- ]\d(\.\d)?)?)", re.I)


def _get(url, timeout=30):
    """GET with backoff on HTTP 429 (Commons rate-limits bursts)."""
    for delay in (5, 15, 45, None):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429 or delay is None:
                raise
            print(f"  rate-limited, waiting {delay}s")
            time.sleep(delay)


def api(params):
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(params)
    return json.loads(_get(url))


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s or "").strip()


def fetch():
    os.makedirs(OUT, exist_ok=True)
    kept = []
    for title in CANDIDATES:
        try:
            item = _fetch_one(title)
        except Exception as e:
            print(f"failed ({e}):", title)
            continue
        if item:
            kept.append(item)
        time.sleep(1)
    with open(os.path.join(OUT, "candidates.json"), "w") as f:
        json.dump(kept, f, indent=2)
    print(f"\n{len(kept)} kept in {OUT}")


def _fetch_one(title):
    data = api({"action": "query", "format": "json", "titles": f"File:{title}",
                "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 1200})
    page = next(iter(data["query"]["pages"].values()))
    if "imageinfo" not in page:
        print("missing:", title)
        return None
    info = page["imageinfo"][0]
    meta = info.get("extmetadata", {})
    lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
    artist = strip_html(meta.get("Artist", {}).get("value", "")) or "unknown"
    if not OK_LICENCE.match(lic):
        print(f"skip (licence {lic!r}):", title)
        return None
    src = info.get("thumburl") or info["url"]
    slug = re.sub(r"[^a-z0-9]+", "-", title.rsplit(".", 1)[0].lower()).strip("-")
    dest = os.path.join(OUT, slug + ".png")
    data = _get(src, timeout=60)
    with open(dest, "wb") as f:
        f.write(data)
    # flatten transparency onto white, as the models expect paper-like images
    from PIL import Image
    im = Image.open(dest)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        bg.save(dest)
    print(f"ok ({lic}):", title)
    return {"slug": slug, "file": f"candidates/{slug}.png", "source": f"File:{title}",
            "licence": lic, "credit": f"{artist}, {lic}, via Wikimedia Commons"}


def test():
    sys.path.insert(0, ROOT)
    from api import pipeline
    with open(os.path.join(OUT, "candidates.json")) as f:
        items = json.load(f)
    items += [{"slug": "hand-drawn-dc", "file": "hand-drawn-dc.jpg"},
              {"slug": "wheatstone-bridge", "file": "wheatstone-bridge.png"}]
    pipeline.load_analyzer()
    for it in items:
        with open(os.path.join(ROOT, "examples", it["file"]), "rb") as f:
            img = pipeline.decode_image(f.read())
        try:
            s, _, _ = pipeline.run_analysis(img)
            print(f"\n== {it['slug']}  ({s['elapsed']}s, {s['node_count']} nodes)")
            print("   parts:", {k: v["count"] for k, v in s["stats"].items()})
            print("   " + (s["netlist_valueless"] or "(no netlist)").replace("\n", "\n   "))
            for m in s["messages"]:
                print("   note:", m["text"][:120])
        except Exception as e:
            print(f"\n== {it['slug']}  FAILED: {e}")


if __name__ == "__main__":
    {"fetch": fetch, "test": test}[sys.argv[1] if len(sys.argv) > 1 else "fetch"]()
