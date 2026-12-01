"""Shared helpers: configuration, folder layout, logging, downloads, manifests."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import requests
import yaml

CODE_DIR = Path(__file__).resolve().parents[1]
USER_AGENT = "RWH-US-research-workflow/1.0 (python-requests)"


def load_config(path: Path | None = None) -> dict:
    if path is None:
        path = CODE_DIR / "config.yml"
        if not path.exists():           # fresh clone: use the template
            path = CODE_DIR / "config.example.yml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Environment override, e.g. for testing:  set RWH_ROOT=D:\RWH_US
    cfg["root"] = os.environ.get("RWH_ROOT", cfg["root"])
    return cfg


def paths(cfg: dict) -> dict:
    root = Path(cfg["root"])
    p = {
        "root": root,
        "raw": root / "data" / "raw",
        "interim": root / "data" / "interim",
        "processed": root / "data" / "processed",
        "results": root / "results",
        "figures": root / "figures",
        "logs": root / "logs",
    }
    for name in ["census", "acs", "svi", "epa_cso", "usa_structures",
                 "usgs_wateruse", "loca2", "conus404", "gridmet", "aorc"]:
        p[name] = p["raw"] / name
    return p


def get_logger(name: str, cfg: dict) -> logging.Logger:
    logdir = paths(cfg)["logs"]
    logdir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                            "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(logdir / f"{name}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


def sha256(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, log: logging.Logger, retries: int = 5,
             timeout: int = 120, session: requests.Session | None = None) -> Path:
    """Download with resume, retries and size check. Skips complete files."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    s = session or requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            head = s.head(url, allow_redirects=True, timeout=timeout)
            total = int(head.headers.get("Content-Length", 0)) if head.ok else 0
            if dest.exists() and total and dest.stat().st_size == total:
                log.info("already complete: %s (%d bytes)", dest.name, total)
                return dest
            pos = tmp.stat().st_size if tmp.exists() else 0
            headers = {"Range": f"bytes={pos}-"} if pos and total else {}
            with s.get(url, stream=True, timeout=timeout, headers=headers,
                       allow_redirects=True) as r:
                if r.status_code == 416:  # range not satisfiable: already complete
                    tmp.replace(dest)
                    return dest
                r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            size = tmp.stat().st_size
            if total and size != total:
                raise IOError(f"size mismatch {size} != {total}")
            tmp.replace(dest)
            log.info("downloaded %s (%d bytes)", dest.name, dest.stat().st_size)
            return dest
        except Exception as e:  # noqa: BLE001
            log.warning("attempt %d/%d failed for %s: %s", attempt, retries, url, e)
            time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"could not download {url}")


def write_manifest(folder: Path, log: logging.Logger, pattern: str = "*") -> Path:
    """Record name, size and SHA-256 of every file in a folder."""
    rows = []
    for f in sorted(folder.rglob(pattern)):
        if f.is_file() and not f.name.endswith((".part", "manifest.json")):
            rows.append({"file": str(f.relative_to(folder)), "bytes": f.stat().st_size,
                         "sha256": sha256(f)})
    out = folder / "manifest.json"
    out.write_text(json.dumps({"created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                               "files": rows}, indent=1))
    log.info("manifest with %d files written to %s", len(rows), out)
    return out


def osn_storage_options(cfg: dict) -> dict:
    return {"anon": True, "client_kwargs": {"endpoint_url": cfg["osn_endpoint"]}}


CONUS_STATE_FIPS = [
    "01", "04", "05", "06", "08", "09", "10", "11", "12", "13", "16", "17", "18",
    "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",
    "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "44", "45",
    "46", "47", "48", "49", "50", "51", "53", "54", "55", "56"]

STATE_ABBR = {
    "01": "AL", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT",
    "10": "DE", "11": "DC", "12": "FL", "13": "GA", "16": "ID", "17": "IL",
    "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
    "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO",
    "30": "MT", "31": "NE", "32": "NV", "33": "NH", "34": "NJ", "35": "NM",
    "36": "NY", "37": "NC", "38": "ND", "39": "OH", "40": "OK", "41": "OR",
    "42": "PA", "44": "RI", "45": "SC", "46": "SD", "47": "TN", "48": "TX",
    "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
    "56": "WY"}


def _is_network_error(exc: BaseException) -> bool:
    """True if the exception (or anything in its chain) is a network failure."""
    import socket
    names = ("ClientError", "ClientConnectorError", "ServerDisconnectedError",
             "ClientPayloadError", "ConnectionError", "TimeoutError",
             "ReadTimeoutError", "EndpointConnectionError", "IncompleteRead")
    seen = set()
    e = exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (socket.gaierror, ConnectionError, TimeoutError)):
            return True
        if any(n in type(e).__name__ for n in names):
            return True
        e = e.__cause__ or e.__context__
    return False


def run_with_network_retry(main, log, max_restarts: int = 200, wait_s: int = 120):
    """Run main(); if it fails because the network dropped, wait and run it
    again (finished files are skipped by the scripts). Any other error stops."""
    for attempt in range(1, max_restarts + 1):
        try:
            return main()
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            if not _is_network_error(e):
                raise
            log.warning("network problem (%s: %s). Waiting %d s, then resuming "
                        "(restart %d of %d). Press Ctrl+C to stop.",
                        type(e).__name__, str(e)[:150], wait_s, attempt, max_restarts)
            time.sleep(wait_s)
    raise RuntimeError("network did not recover; run the same command later")
