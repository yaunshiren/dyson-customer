import argparse
import hashlib
import io
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
import yaml
from bs4 import BeautifulSoup
from pypdf import PdfReader
from slugify import slugify


USER_AGENT = "customer-hand-kb-crawler/0.1 (+educational MVP knowledge base builder)"


@dataclass
class CrawlConfig:
    allowed_domains: List[str]
    rate_limit_seconds: float
    timeout_seconds: int
    max_pages: int
    follow_same_domain_links: bool
    seed_urls: List[Dict[str, Any]]


def load_config(path: Path) -> CrawlConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return CrawlConfig(
        allowed_domains=data.get("allowed_domains", []),
        rate_limit_seconds=float(data.get("rate_limit_seconds", 2)),
        timeout_seconds=int(data.get("timeout_seconds", 20)),
        max_pages=int(data.get("max_pages", 30)),
        follow_same_domain_links=bool(data.get("follow_same_domain_links", False)),
        seed_urls=data.get("seed_urls", []),
    )


def normalize_url(url: str) -> str:
    url, _frag = urldefrag(url)
    return url.rstrip("/")


def is_allowed_domain(url: str, allowed_domains: List[str]) -> bool:
    host = urlparse(url).netloc.lower()
    return host in {d.lower() for d in allowed_domains}


def robots_allowed(url: str, user_agent: str = USER_AGENT) -> bool:
    parsed = urlparse(url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        rp.set_url(robots_url)
        rp.read()
        return rp.can_fetch(user_agent, url)
    except Exception:
        # robots.txt 无法读取时，保守起见可改成 False。
        # 这里为了 MVP 可用性默认 True，但企业环境建议记录并人工确认。
        return True


def safe_filename(url: str, content_type: str = "") -> str:
    parsed = urlparse(url)
    base = parsed.path.strip("/").replace("/", "_") or "index"
    if not base:
        base = "index"
    base = slugify(base, allow_unicode=False)[:80] or "page"
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    ext = ".pdf" if "pdf" in content_type.lower() or parsed.path.lower().endswith(".pdf") else ".html"
    return f"{base}_{digest}{ext}"


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def html_to_markdown(html: str, url: str) -> Dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "canvas"]):
        tag.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = clean_text(soup.title.string)

    # 优先提取 main/article；没有就退回 body。
    main = soup.find("main") or soup.find("article") or soup.body or soup
    for tag in main.find_all(["nav", "footer", "header"]):
        tag.decompose()

    # 给常见块级元素加换行，避免全文挤在一起。
    for tag in main.find_all(["h1", "h2", "h3", "h4", "p", "li", "tr", "section", "div"]):
        tag.append("\n")

    text = clean_text(main.get_text("\n"))

    links = []
    for a in soup.find_all("a", href=True):
        href = normalize_url(urljoin(url, a["href"]))
        label = clean_text(a.get_text(" "))
        if href and label:
            links.append({"text": label[:120], "url": href})

    return {"title": title, "text": text, "links": links}


def pdf_to_text(content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    parts = []
    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        if page_text.strip():
            parts.append(f"\n\n## Page {i + 1}\n\n{page_text}")
    return clean_text("\n".join(parts))


def make_front_matter(meta: Dict[str, Any]) -> str:
    return "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False).strip() + "\n---\n\n"


def write_markdown(
    out_dir: Path,
    url_meta: Dict[str, Any],
    title: str,
    text: str,
    source_url: str,
    raw_file: str,
) -> Path:
    curated_dir = out_dir / "curated"
    curated_dir.mkdir(parents=True, exist_ok=True)

    doc_slug = slugify(title or urlparse(source_url).path.strip("/") or "page", allow_unicode=False)[:80]
    if not doc_slug:
        doc_slug = "page"
    digest = hashlib.sha1(source_url.encode("utf-8")).hexdigest()[:10]
    md_path = curated_dir / f"{doc_slug}_{digest}.md"

    meta = {
        "source_url": source_url,
        "source_file": raw_file,
        "source_type": "official_public_page",
        "crawled_at": datetime.now(timezone.utc).isoformat(),
        "product_category": url_meta.get("product_category", "unknown"),
        "product_line": url_meta.get("product_line", "unknown"),
        "doc_type": url_meta.get("doc_type", "unknown"),
        "issue_domain": url_meta.get("issue_domain", "unknown"),
        "version": datetime.now().strftime("%Y-%m"),
        "needs_human_review": True,
    }

    body = f"# {title or source_url}\n\n{text}\n"
    md_path.write_text(make_front_matter(meta) + body, encoding="utf-8")
    return md_path


def crawl_one(url_meta: Dict[str, Any], cfg: CrawlConfig, out_dir: Path, session: requests.Session) -> Dict[str, Any]:
    url = normalize_url(url_meta["url"])

    if not is_allowed_domain(url, cfg.allowed_domains):
        return {"url": url, "status": "skipped_domain"}

    if not robots_allowed(url):
        return {"url": url, "status": "skipped_robots"}

    headers = {"User-Agent": USER_AGENT}
    resp = session.get(url, headers=headers, timeout=cfg.timeout_seconds)
    content_type = resp.headers.get("Content-Type", "")

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    filename = safe_filename(url, content_type)
    raw_path = raw_dir / filename
    raw_path.write_bytes(resp.content)

    if resp.status_code >= 400:
        return {"url": url, "status": "http_error", "status_code": resp.status_code, "raw_file": str(raw_path)}

    if "pdf" in content_type.lower() or url.lower().endswith(".pdf"):
        title = Path(urlparse(url).path).name or url
        text = pdf_to_text(resp.content)
        links = []
    else:
        parsed = html_to_markdown(resp.text, url)
        title = parsed["title"] or url
        text = parsed["text"]
        links = parsed["links"]

    if len(text) < 200:
        note = (
            "\n\n> 注意：该页面提取到的正文较短，可能是 JS 渲染页面。"
            "建议人工打开页面核对，或后续改用 Playwright 抓取。"
        )
        text = text + note

    md_path = write_markdown(out_dir, url_meta, title, text, url, str(raw_path.relative_to(out_dir)))

    return {
        "url": url,
        "status": "ok",
        "title": title,
        "raw_file": str(raw_path.relative_to(out_dir)),
        "curated_file": str(md_path.relative_to(out_dir)),
        "content_type": content_type,
        "text_chars": len(text),
        "links": links[:50],
    }


def discover_links(result: Dict[str, Any], cfg: CrawlConfig) -> List[Dict[str, Any]]:
    if not cfg.follow_same_domain_links or result.get("status") != "ok":
        return []
    out = []
    base_meta = {
        "product_category": "unknown",
        "product_line": "unknown",
        "doc_type": "discovered_page",
        "issue_domain": "unknown",
    }
    for link in result.get("links", []):
        href = normalize_url(link["url"])
        if is_allowed_domain(href, cfg.allowed_domains):
            out.append({**base_meta, "url": href})
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--out", required=True, help="Output knowledge base dir")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    queue = list(cfg.seed_urls)
    seen = set()
    manifest = []

    while queue and len(seen) < cfg.max_pages:
        url_meta = queue.pop(0)
        url = normalize_url(url_meta["url"])
        if url in seen:
            continue
        seen.add(url)

        print(f"[crawl] {url}")
        try:
            result = crawl_one(url_meta, cfg, out_dir, session)
        except Exception as exc:
            result = {"url": url, "status": "error", "error": repr(exc)}

        manifest.append(result)

        if result.get("status") == "ok":
            for new_meta in discover_links(result, cfg):
                if normalize_url(new_meta["url"]) not in seen:
                    queue.append(new_meta)

        time.sleep(cfg.rate_limit_seconds)

    metadata_dir = out_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = metadata_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nDone. Crawled/processed: {len(manifest)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
