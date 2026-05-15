import re
from html import unescape

from bs4 import BeautifulSoup, Tag

from app.schemas import Document, Section

_NAMED_ENTITY_FALLBACKS = {
    "&period;": ".",
    "&colon;": ":",
    "&semi;": ";",
    "&comma;": ",",
    "&rarr;": "\u2192",
}


def _clean_text(value: str) -> str:
    for entity, replacement in _NAMED_ENTITY_FALLBACKS.items():
        value = value.replace(entity, replacement)
    return re.sub(r"\s+", " ", unescape(value)).strip()


def _remove_noise(soup: BeautifulSoup) -> None:
    for node in soup.find_all(["script", "style", "noscript"]):
        node.decompose()
    for node in soup.find_all(attrs={"hidden": True}):
        node.decompose()
    for node in soup.find_all(style=True):
        style = str(node.get("style", "")).replace(" ", "").lower()
        if "display:none" in style:
            node.decompose()


def _extract_metadata(text: str) -> tuple[str | None, str | None, str | None]:
    version = None
    updated_at = None
    scope = None
    version_match = re.search(r"版本[:：]\s*([^|｜\s]+)", text)
    updated_match = re.search(r"最后更新[:：]\s*([0-9-]+)", text)
    scope_match = re.search(r"适用范围[:：]\s*([^。]+)", text)
    if version_match:
        version = version_match.group(1).strip()
    if updated_match:
        updated_at = updated_match.group(1).strip()
    if scope_match:
        scope = scope_match.group(1).strip()
    return version, updated_at, scope


def _section_text_between(heading: Tag) -> str:
    parts: list[str] = []
    for sibling in heading.next_siblings:
        if isinstance(sibling, Tag) and sibling.name in {"h2", "h3"}:
            break
        if isinstance(sibling, Tag):
            text = _clean_text(sibling.get_text(" ", strip=True))
            if text:
                parts.append(text)
    return _clean_text(" ".join(parts))


def _extract_sections(main: Tag | BeautifulSoup) -> list[Section]:
    sections: list[Section] = []
    current_h2 = ""
    headings = main.find_all(["h2", "h3"])
    for heading in headings:
        heading_text = _clean_text(heading.get_text(" ", strip=True))
        if not heading_text:
            continue
        if heading.name == "h2":
            current_h2 = heading_text
            path = heading_text
        else:
            path = f"{current_h2} > {heading_text}" if current_h2 else heading_text
        text = _section_text_between(heading)
        if text:
            sections.append(Section(heading_path=path, text=text))
    if sections:
        return sections
    fallback = _clean_text(main.get_text(" ", strip=True))
    if fallback:
        return [Section(heading_path="全文", text=fallback)]
    return []


def parse_sop_html(doc_id: str, filename: str, html: str) -> tuple[Document, list[Section]]:
    soup = BeautifulSoup(html, "lxml")
    _remove_noise(soup)

    title_node = soup.find("h1") or soup.find("title")
    title = _clean_text(title_node.get_text(" ", strip=True)) if title_node else doc_id

    header = soup.find("header")
    main = soup.find("main") or soup.body or soup
    footer = soup.find("footer")

    header_text = _clean_text(header.get_text(" ", strip=True)) if header else ""
    main_text = _clean_text(main.get_text(" ", strip=True))
    footer_text = _clean_text(footer.get_text(" ", strip=True)) if footer else ""
    full_text = _clean_text(" ".join(part for part in [header_text, main_text, footer_text] if part))
    version, updated_at, scope = _extract_metadata(header_text)

    document = Document(
        id=doc_id,
        filename=filename,
        title=title,
        version=version,
        updated_at=updated_at,
        scope=scope,
        text=full_text,
        html=html,
    )
    sections = _extract_sections(main)
    return document, sections
