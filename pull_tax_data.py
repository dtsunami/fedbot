#!/usr/bin/env python3
"""
pull_tax_data.py
Downloads and parses official U.S. tax and foreign account reporting statutes/regulations:
  1. Title 26 U.S.C. (IRC) USLM XML -> Subtitle A, Chapter 1 + Subtitle F foreign reporting (§§ 6038, 6038D, 6048, etc.)
  2. Title 26 C.F.R. (Treasury Regs) eCFR XML -> Part 1 (Income Taxes) + Part 301 FATCA/foreign reporting
  3. Title 31 U.S.C. (Bank Secrecy Act / FBAR) USLM XML -> Subchapter II (§§ 5311-5336)
  4. Title 31 C.F.R. (FinCEN Regs) eCFR XML -> Part 1010 (FBAR / FinCEN Form 114)
"""

import json
import re
import zipfile
from pathlib import Path
from urllib.parse import urljoin, urlunparse
import xml.etree.ElementTree as ET
import requests

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

HOUSE_DOWNLOAD_PAGE = urlunparse(("https", "uscode.house.gov", "/download.html", "", "", ""))
ECFR_TITLE26_URL = urlunparse(("https", "www.govinfo.gov", "/bulkdata/ECFR/title-26/ECFR-title26.xml", "", "", ""))
ECFR_TITLE31_URL = urlunparse(("https", "www.govinfo.gov", "/bulkdata/ECFR/title-31/ECFR-title31.xml", "", "", ""))

HEADERS = {"User-Agent": "FedBot-DataPipeline/1.1 (Research/Educational)"}

# Subtitle F sections governing foreign financial accounts, foreign trusts/gifts, and FATCA reporting
FOREIGN_REPORTING_USC26 = {
    "6038",
    "6038A",
    "6038B",
    "6038D",
    "6039F",
    "6046",
    "6046A",
    "6048",
    "6677",
}

# Title 31 BSA / FBAR sections (31 U.S.C. §§ 5311-5336)
BSA_FBAR_USC31 = {str(n) for n in range(5311, 5337)}


def setup_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def get_latest_usc_zip_url(title_num: int) -> str:
    """Finds the current Title <title_num> XML zip link on uscode.house.gov/download.html."""
    resp = requests.get(HOUSE_DOWNLOAD_PAGE, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    #pattern = rf'href=["']([^"']*usc{title_num:02d}[^"']*\.zip)["']'
    pattern = rf"""href=["']([^"']*usc{title_num:02d}[^"']*\.zip)["']"""
    match = re.search(pattern, resp.text, flags=re.IGNORECASE)
    if not match:
        raise RuntimeError(
            f"Could not locate Title {title_num} XML zip link on {HOUSE_DOWNLOAD_PAGE}"
        )
    return urljoin(HOUSE_DOWNLOAD_PAGE, match.group(1))


def download_file(url: str, dest_path: Path) -> Path:
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[skip] Already exists: {dest_path}")
        return dest_path
    print(f"[download] {url} -> {dest_path}")
    with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest_path


def extract_zip_xml(zip_path: Path, dest_xml: Path) -> Path:
    if dest_xml.exists() and dest_xml.stat().st_size > 0:
        print(f"[skip] Already extracted: {dest_xml}")
        return dest_xml
    print(f"[extract] {zip_path} -> {dest_xml}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        xml_members = [m for m in zf.namelist() if m.lower().endswith(".xml")]
        if not xml_members:
            raise RuntimeError(f"No XML file found inside {zip_path}")
        with zf.open(xml_members[0]) as src, open(dest_xml, "wb") as dst:
            dst.write(src.read())
    return dest_xml


def local_name(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def extract_clean_text(elem: ET.Element | None) -> str:
    """Recursively extracts normalized text from an XML node."""
    if elem is None:
        return ""
    parts = []
    for text in elem.itertext():
        cleaned = re.sub(r"\s+", " ", text).strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts)


def clean_section_num(raw_num: str) -> str:
    """Strips leading section symbols (§ / §§) and trailing periods/whitespace."""
    cleaned = re.sub(r"^§+\s*", "", raw_num.strip())
    return cleaned.rstrip(".").strip()


def build_parent_map(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {child: parent for parent in root.iter() for child in parent}


def get_uslm_breadcrumb(
    node: ET.Element, parent_map: dict[ET.Element, ET.Element]
) -> list[str]:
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


def parse_uslm_title26(xml_path: Path, out_jsonl: Path) -> int:
    """
    Parses Title 26 USLM XML and exports:
      - Subtitle A, Chapter 1 (Individual Income Tax core, including §§ 901-909, 911, 951-965, 1291-1298)
      - Subtitle F foreign account & asset reporting (§§ 6038, 6038A, 6038B, 6038D, 6039F, 6046, 6046A, 6048, 6677)
    """
    print(f"[parse] Parsing Title 26 USLM XML: {xml_path}")
    tree = ET.parse(xml_path)
    root = tree.getroot()
    parent_map = build_parent_map(root)

    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for elem in root.iter():
            if local_name(elem.tag) != "section":
                continue

            sec_num_raw = ""
            sec_heading = ""
            for child in elem:
                cname = local_name(child.tag)
                if cname == "num":
                    sec_num_raw = extract_clean_text(child)
                elif cname == "heading":
                    sec_heading = extract_clean_text(child)

            sec_num = clean_section_num(sec_num_raw)
            breadcrumbs = get_uslm_breadcrumb(elem, parent_map)
            crumb_str = " > ".join(breadcrumbs)

            is_sub_a_ch1 = (
                "Subtitle A" in crumb_str and "CHAPTER 1" in crumb_str.upper()
            )
            is_foreign_reporting = (
                "Subtitle F" in crumb_str and sec_num in FOREIGN_REPORTING_USC26
            )

            if not (is_sub_a_ch1 or is_foreign_reporting):
                continue

            refs = set()
            for ref in elem.iter():
                if local_name(ref.tag) == "ref":
                    href = ref.attrib.get("href", "")
                    if href.startswith("/us/usc/"):
                        refs.add(href)

            record = {
                "source": "26_USC",
                "category": "foreign_reporting" if is_foreign_reporting else "income_tax",
                "identifier": elem.attrib.get("identifier", ""),
                "section_num": sec_num,
                "heading": sec_heading,
                "breadcrumbs": breadcrumbs,
                "cross_references": sorted(refs),
                "text": extract_clean_text(elem),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"[done] Wrote {count} Title 26 sections to {out_jsonl}")
    return count


def parse_uslm_title31_fbar(xml_path: Path, out_jsonl: Path) -> int:
    """
    Parses Title 31 USLM XML and exports Bank Secrecy Act / FBAR provisions
    (31 U.S.C. §§ 5311-5336, including § 5314 foreign financial agency reports and § 5321 penalties).
    """
    print(f"[parse] Parsing Title 31 USLM XML: {xml_path}")
    tree = ET.parse(xml_path)
    root = tree.getroot()
    parent_map = build_parent_map(root)

    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        for elem in root.iter():
            if local_name(elem.tag) != "section":
                continue

            sec_num_raw = ""
            sec_heading = ""
            for child in elem:
                cname = local_name(child.tag)
                if cname == "num":
                    sec_num_raw = extract_clean_text(child)
                elif cname == "heading":
                    sec_heading = extract_clean_text(child)

            sec_num = clean_section_num(sec_num_raw)
            if sec_num not in BSA_FBAR_USC31:
                continue

            breadcrumbs = get_uslm_breadcrumb(elem, parent_map)
            refs = set()
            for ref in elem.iter():
                if local_name(ref.tag) == "ref":
                    href = ref.attrib.get("href", "")
                    if href.startswith("/us/usc/"):
                        refs.add(href)

            record = {
                "source": "31_USC",
                "category": "fbar_bsa",
                "identifier": elem.attrib.get("identifier", ""),
                "section_num": sec_num,
                "heading": sec_heading,
                "breadcrumbs": breadcrumbs,
                "cross_references": sorted(refs),
                "text": extract_clean_text(elem),
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"[done] Wrote {count} Title 31 BSA/FBAR sections to {out_jsonl}")
    return count


def parse_ecfr_xml(
    xml_path: Path,
    out_jsonl: Path,
    source_label: str,
    section_prefixes: tuple[str, ...],
) -> int:
    """
    Streams an eCFR XML file and extracts <DIV8 TYPE="SECTION"> elements whose
    cleaned section number starts with any prefix in `section_prefixes`.
    Skips empty placeholder sections ending in 'xxx'.
    """
    print(f"[parse] Streaming {source_label} XML: {xml_path}")
    count = 0
    with open(out_jsonl, "w", encoding="utf-8") as out_f:
        context = ET.iterparse(xml_path, events=("end",))
        for _, elem in context:
            if local_name(elem.tag) == "DIV8" and elem.attrib.get("TYPE") == "SECTION":
                raw_n = elem.attrib.get("N", "").strip()
                clean_n = clean_section_num(raw_n)

                if any(clean_n.startswith(p) for p in section_prefixes):
                    head_node = None
                    for child in elem:
                        if local_name(child.tag) == "HEAD":
                            head_node = child
                            break
                    heading = extract_clean_text(head_node)
                    # Skip Federal Register placeholder stubs (e.g., "§ 1.23-1 xxx")
                    if not heading.lower().endswith("xxx"):
                        record = {
                            "source": source_label,
                            "section_num": clean_n,
                            "heading": heading,
                            "text": extract_clean_text(elem),
                        }
                        out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        count += 1
                elem.clear()

    print(f"[done] Wrote {count} {source_label} sections to {out_jsonl}")
    return count


def main() -> None:
    setup_dirs()

    # 1. Title 26 U.S.C. (Individual Income Tax + Subtitle F Foreign Reporting)
    usc26_zip_url = get_latest_usc_zip_url(26)
    usc26_zip_path = download_file(usc26_zip_url, RAW_DIR / usc26_zip_url.split("/")[-1])
    usc26_xml_path = extract_zip_xml(usc26_zip_path, RAW_DIR / "usc26.xml")
    parse_uslm_title26(usc26_xml_path, PROCESSED_DIR / "usc26_individual.jsonl")

    # 2. Title 26 C.F.R. (Part 1 Income Taxes + Part 301 FATCA/Foreign Reporting)
    ecfr26_xml_path = download_file(ECFR_TITLE26_URL, RAW_DIR / "ECFR-title26.xml")
    parse_ecfr_xml(
        xml_path=ecfr26_xml_path,
        out_jsonl=PROCESSED_DIR / "ecfr26_individual.jsonl",
        source_label="26_CFR",
        section_prefixes=("1.", "301.6038", "301.6046", "301.6048", "301.6677"),
    )

    # 3. Title 31 U.S.C. (Bank Secrecy Act / FBAR §§ 5311-5336)
    usc31_zip_url = get_latest_usc_zip_url(31)
    usc31_zip_path = download_file(usc31_zip_url, RAW_DIR / usc31_zip_url.split("/")[-1])
    usc31_xml_path = extract_zip_xml(usc31_zip_path, RAW_DIR / "usc31.xml")
    parse_uslm_title31_fbar(usc31_xml_path, PROCESSED_DIR / "usc31_fbar.jsonl")

    # 4. Title 31 C.F.R. (FinCEN FBAR Regulations - Part 1010)
    ecfr31_xml_path = download_file(ECFR_TITLE31_URL, RAW_DIR / "ECFR-title31.xml")
    parse_ecfr_xml(
        xml_path=ecfr31_xml_path,
        out_jsonl=PROCESSED_DIR / "ecfr31_fbar.jsonl",
        source_label="31_CFR",
        section_prefixes=("1010.",),
    )


if __name__ == "__main__":
    main()
