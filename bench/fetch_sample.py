# -*- coding: utf-8 -*-
"""Resumable parallel downloader for the OPARA sample archive.

The TU Dresden DSpace throttles roughly 16 KB/s *per connection*, but the aggregate scales with the number
of connections, so a single curl gets 3 GB in ~50 hours while 24 parallel range requests get it in ~2.
Every part is written to <out>.partNN and kept on disk, so an interrupted run resumes where it stopped.

    python bench/fetch_sample.py --out data/opara/00_B_sample_plot.7z --parts 24

Re-run the same command to resume. When all parts are complete they are merged into --out and removed.
"""
import argparse
import os
import sys
import threading
import time
import urllib.request

URL = ("https://opara.zih.tu-dresden.de/server/api/core/bitstreams/"
       "9bb38664-5340-4c9d-ac88-eacfdb77ccee/content")


def total_size(url, timeout=60):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.rsplit("/", 1)[1])
        cl = r.headers.get("Content-Length")
        if cl:
            return int(cl)
    raise SystemExit("server did not report a size; cannot split the download")


def fetch_range(url, start, end, path, retries=8):
    """Download [start, end] into path, resuming whatever is already there."""
    for attempt in range(1, retries + 1):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        want = end - start + 1
        if have >= want:
            return
        req = urllib.request.Request(
            url, headers={"Range": f"bytes={start + have}-{end}", "User-Agent": "python-urllib"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab") as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
        except Exception as exc:                       # noqa: BLE001 - any network error is retried
            if attempt == retries:
                raise
            print(f"  part {os.path.basename(path)}: {type(exc).__name__}, retry {attempt}/{retries}", flush=True)
            time.sleep(2 * attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", required=True, help="final file path")
    ap.add_argument("--parts", type=int, default=24, help="parallel connections (server caps ~16 KB/s per conn)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    total = total_size(args.url)
    print(f"remote size: {total / 1e9:.2f} GB, {args.parts} parts", flush=True)

    chunk = total // args.parts
    ranges = []
    for i in range(args.parts):
        start = i * chunk
        end = total - 1 if i == args.parts - 1 else (i + 1) * chunk - 1
        ranges.append((start, end, f"{args.out}.part{i:02d}"))

    # already complete?
    if all(os.path.exists(p) and os.path.getsize(p) == e - s + 1 for s, e, p in ranges):
        print("all parts already complete, merging", flush=True)
    else:
        done = 0
        t0 = time.time()
        stop = threading.Event()

        def worker(s, e, p):
            try:
                fetch_range(args.url, s, e, p)
            except Exception as exc:                    # noqa: BLE001
                print(f"  part {os.path.basename(p)} gave up: {exc}", flush=True)
                stop.set()

        def report():
            while not stop.is_set():
                got = sum(os.path.getsize(p) for _s, _e, p in ranges if os.path.exists(p))
                el = time.time() - t0
                rate = got / el if el > 0 else 0
                eta = (total - got) / rate / 3600 if rate > 0 else float("inf")
                print(f"  {got / 1e9:.3f}/{total / 1e9:.2f} GB  "
                      f"{rate / 1024:.0f} KB/s  ETA {eta:.2f} h", flush=True)
                time.sleep(20)

        threads = [threading.Thread(target=worker, args=r, daemon=True) for r in ranges]
        for t in threads:
            t.start()
        rep = threading.Thread(target=report, daemon=True)
        rep.start()
        for t in threads:
            t.join()
        stop.set()
        incomplete = [p for s, e, p in ranges if not (os.path.exists(p) and os.path.getsize(p) == e - s + 1)]
        if incomplete:
            print(f"INCOMPLETE: {len(incomplete)} part(s); rerun to resume", flush=True)
            sys.exit(1)

    with open(args.out, "wb") as out:
        for _s, _e, p in ranges:
            with open(p, "rb") as f:
                while True:
                    buf = f.read(8 << 20)
                    if not buf:
                        break
                    out.write(buf)
    size = os.path.getsize(args.out)
    print(f"merged -> {args.out} ({size / 1e9:.2f} GB)", flush=True)
    if size != total:
        print(f"SIZE MISMATCH: expected {total}, got {size}", flush=True)
        sys.exit(1)
    for _s, _e, p in ranges:
        os.remove(p)
    print("parts removed; done", flush=True)


if __name__ == "__main__":
    main()
