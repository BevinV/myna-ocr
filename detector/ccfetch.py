"""Fetch one PDF from CommonCrawl by its WARC file and record offset (FinePDFs'
file_path, offset): one HTTP range request, one gzip member."""
import http.client
import random
import time
import urllib.error
import urllib.request
import zlib

CC = "https://data.commoncrawl.org/"


def _get(url: str, a: int, b: int, timeout: int, tries: int = 6) -> bytes:
    """One range request; CommonCrawl answers 503 (slow down) under load: back off."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "ocr-research/0.1"})
    for k in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=timeout).read()
        except (urllib.error.HTTPError, http.client.IncompleteRead, TimeoutError, ConnectionError) as e:
            if k == tries - 1 or (isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504)):
                raise
            time.sleep(2 ** k + random.random() * 2 ** k)


def fetch_pdf(file_path: str, offset: int, max_bytes: int = 8 << 20, timeout: int = 60) -> bytes | None:
    """The PDF, or None (record over max_bytes, not a PDF, chunked body)."""
    raw, size = b"", 1 << 20  # most records fit in 1 MB; the server sends the whole range
    d = zlib.decompressobj(31)  # the record is one gzip member: stop at its end
    rec = b""
    while True:
        part = _get(CC + file_path, offset + len(raw), offset + size, timeout)
        raw += part
        rec += d.decompress(part)
        if d.eof:
            break
        if size >= max_bytes or not part:
            return None
        size = min(max_bytes, size * 4)
    # WARC headers, blank line, HTTP headers, blank line, body
    _, _, rest = rec.partition(b"\r\n\r\n")
    head, _, body = rest.partition(b"\r\n\r\n")
    if not head.startswith(b"HTTP/") or not body.startswith(b"%PDF"):
        return None
    if b"transfer-encoding: chunked" in head.lower():
        return None
    return body
