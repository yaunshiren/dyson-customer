"""
简单质量检查脚本：
- 检查 Markdown 是否有 front matter
- 检查正文长度是否过短
- 检查是否缺少关键 metadata
"""

import argparse
import re
from pathlib import Path

REQUIRED_META = [
    "source_url",
    "product_category",
    "product_line",
    "doc_type",
    "issue_domain",
    "needs_human_review",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kb", required=True, help="data/knowledge/dyson_like")
    args = parser.parse_args()

    root = Path(args.kb)
    curated = root / "curated"
    if not curated.exists():
        raise SystemExit(f"curated dir not found: {curated}")

    problems = []
    for p in curated.glob("*.md"):
        text = p.read_text(encoding="utf-8")
        if not text.startswith("---"):
            problems.append((p, "missing front matter"))
            continue

        fm = text.split("---", 2)[1]
        body = text.split("---", 2)[2]
        for key in REQUIRED_META:
            if not re.search(rf"^{key}:", fm, flags=re.M):
                problems.append((p, f"missing metadata: {key}"))

        if len(body.strip()) < 300:
            problems.append((p, "body too short, possible JS-rendered page"))

    if not problems:
        print("OK: no obvious problems found")
        return

    print("Problems:")
    for p, msg in problems:
        print(f"- {p}: {msg}")


if __name__ == "__main__":
    main()
