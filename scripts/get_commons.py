"""Fetch openly licensed photos of named pets from Wikimedia Commons, with credits.

Standard library only. Safe to stop and restart. Usage: get_commons.py OUT_DIR
"""
import html, json, re, sys, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path

CATS = "Gillie (cat);Miss Stevie Nicks (cat);Rum Tum Tugger (red tabby cat);Miyako (cat);Uthello (Sphynx cat);Peach (red tabby and white cat);Miss Truffles (cat);Miss Kitty (black silver cat);Onapromise Pyanfar (cat);Ms. Squeaky (cat);Fiumi (cat);Prickles (Asian cat);Leerie (Asian cat);Tesla (Ragdoll cat);Larry the cat;Poseidon (cat);Víkingur (NFO cat);Ellie (cat);Bella (cat);Cola (solid black cat);Jule (female tuxedo patterned red bloched tabby and white cat);Alpha (cat);Samouraï (cat);SuzieQ (cat);Stephanie (cat);Kater Stanislaus;Tomcat Matata (cat);Nanouk (cat);Osiris (Bengal cat);Socks (cat)".split(";")
DOGS = "Liberty (dog);Bo (dog);Vorli;Buddy (dog);Madsen the dog (Esbjerg);Zazu the dog;Andromeda Galaktika;Taro the Shiba Inu;Skinna (dog);Eddi (dog);Misty (dog);WikiWuff;Negro Matapacos;Reks;Monk (dog);Major (dog);Sansão (dog);Mathilda (dog);Duffy (dog);Victory (dog);Vicky (dog);Sunny (dog);Charlie (dog);Pasha (dog);Messi (dog);Patron (dog);Commander (dog);Bailey (Elizabeth Warren's dog);Teddy (dog);Koko (dog);Champ (dog);Babydog".split(";")
PER_PET = 5
UA = {"User-Agent": "openly-licensed-photo-search/1.0 (generic client)"}
OPEN = re.compile(r"^(cc0|public domain|pd|cc[ -]by([ -]sa)?[ -]\d)", re.I)


def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            wait = e.headers.get("Retry-After", "")
            time.sleep(min(int(wait) if wait.isdigit() else 10 * (attempt + 1), 90))
    raise RuntimeError("still rate-limited")


def plain(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def candidates(pet, kind):
    q = {"action": "query", "format": "json", "formatversion": 2, "generator": "categorymembers",
         "gcmtitle": "Category:" + pet, "gcmtype": "file", "gcmlimit": 200, "prop": "imageinfo",
         "iiprop": "url|extmetadata|mime|size", "iiurlwidth": 960}
    d = json.loads(get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(q)))
    out = []
    for p in d.get("query", {}).get("pages", []):
        i = (p.get("imageinfo") or [{}])[0]
        m = {k: plain(v.get("value") if isinstance(v.get("value"), str) else "") for k, v in i.get("extmetadata", {}).items()}
        date = re.search(r"(19|20)\d\d-\d\d-\d\d", m.get("DateTimeOriginal", ""))
        if i.get("mime") == "image/jpeg" and date and OPEN.match(m.get("LicenseShortName", "")) and min(i["width"], i["height"]) >= 500:
            out.append({"pet": pet, "type": kind, "title": p["title"], "date": date[0], "author": m.get("Artist", "")[:150],
                        "licence": m["LicenseShortName"], "licence_url": m.get("LicenseUrl", ""), "page": i["descriptionurl"], "thumb": i["thumburl"]})
    out.sort(key=lambda r: (r["date"], r["title"]))
    if len({r["date"] for r in out}) < 2:
        return []
    n = min(PER_PET, len(out))
    return [out[round(k * (len(out) - 1) / (n - 1))] for k in range(n)]


out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); meta = out / "meta.json"
if meta.exists():
    rows = json.loads(meta.read_text())
else:
    rows, seen = [], set()
    for kind, names in ((2, CATS), (1, DOGS)):
        for pet in names:
            for r in candidates(pet, kind):
                if r["title"] not in seen:
                    seen.add(r["title"]); rows.append(r | {"file": f"{len(rows):03}.jpg"})
            time.sleep(0.5)
    meta.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
print(len(rows), "photos listed for", len({r["pet"] for r in rows}), "pets", flush=True)
for r in rows:
    f = out / r["file"]
    if not f.exists():
        try:
            b = get(r["thumb"])
            assert b[:2] == b"\xff\xd8", "not a JPEG"
            f.with_suffix(".part").write_bytes(b); f.with_suffix(".part").rename(f)
        except Exception as e:
            print("failed", r["title"], e, flush=True)
        time.sleep(1)
print("have", len(list(out.glob("*.jpg"))), flush=True)
