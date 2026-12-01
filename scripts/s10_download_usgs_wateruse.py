"""Step 10. USGS public-supply water use reanalysis, 2000-2020 (Luukkonen et al.,
2023, ver. 2.0 2024; doi:10.5066/P9FUL880), from ScienceBase.

Used to (i) check the per-capita demand assumptions against modelled
public-supply deliveries and (ii) estimate the seasonal (largely outdoor)
component of residential demand by water service area.

The release has several child items. List them and their files first:
    python scripts\\s10_download_usgs_wateruse.py --list
Then download files whose names match patterns, for example:
    python scripts\\s10_download_usgs_wateruse.py --match PS_HUC12_Tot statistics
The 3.3 GB model archive (public_water_use_model.zip, WSA-level estimates) is
downloaded only if requested explicitly:
    python scripts\\s10_download_usgs_wateruse.py --match public_water_use_model
"""
from __future__ import annotations

import argparse
import json

import requests

from common import USER_AGENT, download, get_logger, load_config, paths, write_manifest

cfg = load_config()
log = get_logger("s10_download_usgs_wateruse", cfg)
P = paths(cfg)
PARENT = "65f86970d34e97daac9ff4c8"
SB = "https://www.sciencebase.gov/catalog"
S = requests.Session()
S.headers.update({"User-Agent": USER_AGENT})


def item(i):
    return S.get(f"{SB}/item/{i}", params={"format": "json"}, timeout=120).json()


def children(i):
    js = S.get(f"{SB}/items", params={"parentId": i, "format": "json", "max": 100,
                                      "fields": "title,files"}, timeout=120).json()
    return js.get("items", [])


S3_PUBLISH = "https://prod-is-usgs-sb-prod-publish.s3.amazonaws.com"
GRAPHQL = "https://api.sciencebase.gov/graphql"
GQL_QUERY = """query getS3DownloadUrl($input: SaveFileInputs){
  getS3DownloadUrl(input: $input){ downloadUri }
}"""


def signed_link(f):
    """Ask the ScienceBase GraphQL API for a time-limited download link to a
    cloud-stored file (the same request the ScienceBase web page makes; see
    sciencebasepy/sb3 client.bulk_cloud_download). Returns None on failure."""
    if not f.get("cuid"):
        return None
    row = {"cuid": f.get("cuid"), "key": f.get("key", ""), "title": f.get("title", ""),
           "useForPreview": bool(f.get("useForPreview", False))}
    try:
        r = requests.post(GRAPHQL, json={"query": GQL_QUERY,
                                         "variables": {"input": {"selectedRows": [row]}}},
                          headers={"content-type": "application/json",
                                   "accept": "application/json", "User-Agent": USER_AGENT},
                          timeout=60)
        js = r.json()
        uri = js["data"]["getS3DownloadUrl"][0]["downloadUri"]
        return uri if isinstance(uri, str) and uri.startswith("http") else None
    except Exception as e:  # noqa: BLE001
        log.warning("signed link request failed for %s: HTTP %s %s", f.get("name"),
                    getattr(locals().get("r"), "status_code", "?"),
                    (getattr(locals().get("r"), "text", "") or str(e))[:200])
        return None


def candidate_urls(f, item_id):
    """Possible direct links for a ScienceBase file, best first. Files kept in
    ScienceBase cloud storage have a 'url' that opens the web file manager (an
    HTML page), so the direct S3 links are tried first."""
    c = []
    for k in ("downloadUri", "publishedS3Uri", "cloudUri"):
        v = f.get(k)
        if isinstance(v, str) and v.startswith("http"):
            c.append(v)
    s3o = f.get("s3Object") if isinstance(f.get("s3Object"), dict) else {}
    key = f.get("key") or s3o.get("key")
    if key:
        c.append(f"{S3_PUBLISH}/{key}")
    c.append(f"{S3_PUBLISH}/{item_id}/{f.get('name')}")
    if f.get("url"):
        c.append(f["url"])
    return list(dict.fromkeys(c))


def all_files():
    rows, raw = [], []
    for it in [item(PARENT)] + children(PARENT):
        full = item(it["id"]) if "files" not in it else it
        for f in full.get("files", []) or []:
            raw.append({"item_id": it["id"], **f})
            rows.append({"item": full.get("title", it["id"])[:80], "id": it["id"],
                         "name": f.get("name"), "size_MB": (f.get("size") or 0) / 1e6,
                         "size": f.get("size"), "urls": candidate_urls(f, it["id"]),
                         "file": f})
    (P["logs"] / "s10_sciencebase_files.json").write_text(json.dumps(raw, indent=1, default=str))
    return rows


def is_html(path):
    with open(path, "rb") as fh:
        head = fh.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def fetch(r):
    dest = P["usgs_wateruse"] / r["name"]
    if dest.exists() and is_html(dest):
        log.info("removing %s (it is a web page, not the data file)", dest.name)
        dest.unlink()
    if dest.exists() and r["size"] and dest.stat().st_size == r["size"]:
        log.info("already complete: %s", dest.name)
        return
    link = signed_link(r["file"])
    urls = ([link] if link else []) + r["urls"]
    for url in urls:
        try:
            download(url, dest, log, retries=2, timeout=600)
        except Exception as e:  # noqa: BLE001
            log.warning("%s: %s failed (%s)", r["name"], url, str(e)[:120])
            continue
        if is_html(dest):
            log.warning("%s: %s returned a web page; trying the next link", r["name"], url)
            dest.unlink()
            continue
        if r["size"] and dest.stat().st_size != r["size"]:
            log.warning("%s: size %d differs from catalog size %d", r["name"],
                        dest.stat().st_size, r["size"])
        log.info("%s OK (%s)", r["name"], "signed cloud link" if url == link else url)
        return
    log.error("%s: no working download link. Download it in a web browser from "
              "https://doi.org/10.5066/P9FUL880 and save it as %s", r["name"], dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--match", nargs="*", default=[])
    a = ap.parse_args()
    files = all_files()
    if a.list or not a.match:
        for r in files:
            log.info("%-60s %-55s %9.1f MB", r["item"], r["name"], r["size_MB"])
        return
    sel = [r for r in files if any(m.lower() in (r["name"] or "").lower() for m in a.match)]
    # the same file name can appear in two items; download it once
    sel = list({r["name"]: r for r in sel}.values())
    log.info("%d files selected: %s", len(sel), [r["name"] for r in sel])
    P["usgs_wateruse"].mkdir(parents=True, exist_ok=True)
    for r in sel:
        fetch(r)
    write_manifest(P["usgs_wateruse"], log)


if __name__ == "__main__":
    main()
