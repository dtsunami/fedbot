#!/usr/bin/env python3
"""
pull_tax_data.py
Downloads and parses official U.S. Title 26 (IRC) USLM XML and Title 26 eCFR XML,
filtering to individual income tax provisions (Subtitle A, Chapter 1 & 26 CFR Part 1)
with full hierarchical breadcrumbs and cross-reference graphs.
"""

import json
import re
import zipfile
from pathlib import Path
from urllib.parse import urljoin
import xml.etree.ElementTree as ET
import requests

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

from urllib.parse import urljoin, urlunparse

HOUSE_DOWNLOAD_PAGE = urlunparse(("https", "uscode.house.gov", "/download.html", "", "", ""))
ECFR_TITLE26_URL = urlunparse(("https", "www.govinfo.gov", "/bulkdata/ECFR/title-26/ECFR-title26.xml", "", "", ""))

HEADERS = {"User-Agent": "FedBot-DataPipeline/1.0 (Research/Educational)"}


def setup_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def get_latest_usc26_zip_url() -> str:
    """Finds the current Title 26 XML zip link on the OLRC download page."""
    resp = requests.get(HOUSE_DOWNLOAD_PAGE, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    match = re.search(
        r'href=["\']([^"\']*usc26[^"\']*\.zip)["\']',
        resp.text,
        flags=re.IGNORECASE,
    )
    if not match:
        raise RuntimeError(
            f"Could not locate Title 26 XML zip link on {HOUSE_DOWNLOAD_PAGE}"
        )
    return urljoin(HOUSE_DOWNLOAD_PAGE, match.group(1))


def download_file(url: str, dest_path: Path) -> Path:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[skip] Already exists: {dest_path}")
        return dest_path
    print(f"[download] {url} -> {dest_path}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest_path


def local_name(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def extract_clean_text(elem: ET.Element) -> str:
    """Recursively extracts normalized text from an XML node."""
    parts = []
    for text in elem.itertext():
        cleaned = re.sub(r"\s+", " ", text).strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)


def parse_uslm_title26(xml_path: Path, out_jsonl: Path) -> int:
    """
    Parses Title 26 USLM XML and exports Subtitle A, Chapter 1 sections
    with hierarchical breadcrumbs and <ref> cross-reference targets.
    """
    print(f"[parse] Parsing USLM XML: {xml_path}")
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Build parent map to reconstruct exact statutory breadcrumbs
    parent_map = {child: parent for parent in root.iter() for child in parent}

    def get_breadcrumb(node: ET.Element) -> list[str]:
        crumbs = []
        curr = parent_map.get(node)
        while curr is not None:
            lname = local_name(curr.tag)
            if lname in {"title", "subtitle", "chapter", "subchapter", "part", "subpart"}:
                num = ""
                heading = ""
                for child in curr:
                    cname = local_name(child.tag)
                    if cname == "num":
                        num = extract_clean_text(child)
                    elif cname == "heading":
                        heading = extract_clean_text(child)
                label = f"{num} {heading}".strip()
                if label:
                    crumbs.append(label)
            curr = parent_map.get(curr)
        return list(reversed(crumbs))

    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for elem in root.iter():
            if local_name(elem.tag) != "section":
                continue

            identifier = elem.attrib.get("identifier", "")
            # Filter strictly to Subtitle A, Chapter 1 (/us/usc/t26/s1 through /s1400Z-2)
            breadcrumbs = get_breadcrumb(elem)
            crumb_str = " > ".join(breadcrumbs)
            if "Subtitle A" not in crumb_str or "CHAPTER 1" not in crumb_str.upper():
                continue

            sec_num = ""
            sec_heading = ""
            for child in elem:
                cname = local_name(child.tag)
                if cname == "num":
                    sec_num = extract_clean_text(child)
                elif cname == "heading":
                    sec_heading = extract_clean_text(child)

            # Extract cross-references (<ref href="/us/usc/t26/s...">)
            refs = set()
            for ref in elem.iter():
                if local_name(ref.tag) == "ref":
                    href = ref.attrib.get("href", "")
                    if href.startswith("/us/usc/t26/"):
                        refs.add(href)

            full_text = extract_clean_text(elem)
            record = {
                "source": "26_USC",
                "identifier": identifier,
                "section_num": sec_num,
                "heading": sec_heading,
                "breadcrumbs": breadcrumbs,
                "cross_references": sorted(refs),
                "text": full_text,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"[done] Wrote {count} Title 26 sections to {out_jsonl}")
    return count


def parse_ecfr_title26_part1(xml_path: Path, out_jsonl: Path) -> int:
    """
    Streams 26 CFR XML and extracts Part 1 (Income Taxes) regulations.
    """
    print(f"[parse] Streaming eCFR Title 26 XML: {xml_path}")
    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        context = ET.iterparse(xml_path, events=("end",))
        for _, elem in context:
            if local_name(elem.tag) == "DIV8" and elem.attrib.get("TYPE") == "SECTION":
                raw_n = elem.attrib.get("N", "").strip()
                clean_n = re.sub(r"^§+\s*", "", raw_n)
                # Part 1 income tax regulations start with "1." (e.g., "1.121-1", "1.1091-1")
                if clean_n.startswith("1."):
                    head_node = None
                    for child in elem:
                        if local_name(child.tag) == "HEAD":
                            head_node = child
                            break
                    heading = extract_clean_text(head_node) if head_node is not None else ""
                    text = extract_clean_text(elem)
                    record = {
                        "source": "26_CFR",
                        "section_num": clean_n,
                        "heading": heading,
                        "text": text,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
                elem.clear()

    print(f"[done] Wrote {count} 26 CFR Part 1 sections to {out_jsonl}")
    return count

def main() -> None:
    setup_dirs()

    # 1. Fetch and extract Title 26 USLM XML
    usc_zip_url = get_latest_usc26_zip_url()
    zip_filename = usc_zip_url.split("/")[-1]
    zip_path = download_file(usc_zip_url, RAW_DIR / zip_filename)

    usc_xml_path = RAW_DIR / "usc26.xml"
    if not usc_xml_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            xml_members = [m for m in zf.namelist() if m.endswith(".xml")]
            if not xml_members:
                raise RuntimeError(f"No XML file found inside {zip_path}")
            with zf.open(xml_members[0]) as src, open(usc_xml_path, "wb") as dst:
                dst.write(src.read())

    # 2. Fetch Title 26 eCFR XML
    ecfr_xml_path = download_file(ECFR_TITLE26_URL, RAW_DIR / "ECFR-title26.xml")

    # 3. Parse into normalized JSONL files
    parse_uslm_title26(usc_xml_path, PROCESSED_DIR / "usc26_individual.jsonl")
    parse_ecfr_title26_part1(ecfr_xml_path, PROCESSED_DIR / "ecfr26_part1.jsonl")


if __name__ == "__main__":
    main()
