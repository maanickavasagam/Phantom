"""Find website addresses spoken in a call and check them with the BLACKBOX link checker.

Scam callers often read out a link ("open s-b-i-k-y-c update dot com"). Whisper writes it
in several ways: "sbikycupdate.com", "SBIKYC update.com", "sbi kyc update dot com". We
rebuild the address from the words just before the ending (.com, .in ...), stopping at
ordinary English words, then judge it from the address alone (no page is opened).
"""

from __future__ import annotations

import re

from phantom.blackbox.brands import BRANDS
from phantom.blackbox.urlcheck import check_url, split_host

ENDINGS = ("co.in", "org.in", "net.in", "gov.in", "bank.in", "com", "sbi", "bank", "in", "net",
           "org", "info", "xyz", "shop", "online", "site", "top", "app", "link", "live", "io",
           "co", "me", "club")
STOP = {"the", "a", "an", "link", "website", "site", "web", "page", "open", "visit", "go", "to",
        "on", "at", "in", "and", "or", "please", "click", "this", "our", "your", "my", "is",
        "it", "type", "enter", "called", "named", "address", "url", "from", "of", "via", "sir",
        "madam", "just", "now", "then", "first", "official", "simply", "log", "login", "into",
        "check", "use", "call", "download", "install", "search", "try", "write", "note", "send",
        "message", "sms", "whatsapp", "app", "with", "for", "here", "there"}
MAX_WORDS = 3

_SPOKEN_DOT = re.compile(r"\s+dot\s+", re.I)
_ENDING = re.compile(r"\.(" + "|".join(re.escape(e) for e in ENDINGS) + r")\b(/[\w\-./?=&%]*)?",
                     re.I)
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-.]*$")


def find_links(text: str) -> list[str]:
    """Web addresses mentioned in a transcript, normalised to lowercase, in order."""
    norm = _SPOKEN_DOT.sub(".", text)
    found: list[str] = []
    for m in _ENDING.finditer(norm):
        before = norm[:m.start()].rstrip()
        words: list[str] = []
        while before and len(words) < MAX_WORDS:
            w = _WORD.search(before)
            if not w:
                break
            token = w.group(0)
            if token.lower().strip(".") in STOP and words:
                break
            if token.lower().strip(".") in STOP:
                break
            words.insert(0, token)
            before = before[:w.start()]
            if not before.endswith(" "):  # punctuation before the word ends the address
                break
            before = before.rstrip()
        if not words:
            continue
        host = "".join(words).strip(".-").lower()
        host = re.sub(r"^(https?://)?(www\.)?", "", host)
        if not host or len(host) > 63:
            continue
        url = f"{host}.{m.group(1).lower()}{m.group(2) or ''}"
        if url not in found:
            found.append(url)
    return found


def check_links(text: str) -> list[dict]:
    """Each spoken link with the link checker's verdict and reasons."""
    out = []
    for url in find_links(text)[:5]:
        report = check_url(url)
        verdict, brand, summary = report.verdict, report.brand, report.summary
        reasons = [s.detail for s in report.signals][:4]
        if verdict == "no_brand_link":
            # Spoken words lose their separators ("sbi kyc update" -> "sbikycupdate"), so a
            # short brand name such as "sbi" can hide inside the joined address. In a call,
            # an unofficial address containing a brand name is treated as an imitation.
            label = split_host(url.split("/")[0])[1]
            for b in BRANDS.values():
                tok = next((t for t in (b.key, *b.tokens) if len(t) >= 3 and t in label), None)
                if tok:
                    verdict, brand = "likely_fake", b.key
                    summary = (f"The address contains '{tok}' ({b.name}) but is not one of "
                               f"{b.name}'s official domains.")
                    reasons = [summary]
                    break
        out.append({"url": url, "verdict": verdict, "brand": brand, "summary": summary,
                    "signals": reasons})
    return out
