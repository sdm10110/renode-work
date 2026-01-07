#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional

from openai import OpenAI
from pydantic import BaseModel, Field


# -----------------------------
# 1) Output schema (Structured Outputs)
# -----------------------------
Severity = Literal["low", "medium", "high", "critical"]
Category = Literal[
    "security",
    "correctness",
    "reliability",
    "concurrency",
    "performance",
    "maintainability",
    "api-design",
]

class Location(BaseModel):
    file: str
    startLine: Optional[int] = None
    startColumn: Optional[int] = None
    endColumn: Optional[int] = None

class PRItem(BaseModel):
    title: str
    category: Category
    severity: Severity
    confidence: Literal["low", "medium", "high"]
    why_it_matters: str
    locations: list[Location] = Field(default_factory=list)

    # “바로 PR로 만들 수 있게” 실무적으로 필요한 것들
    suggested_fix: str
    test_plan: list[str] = Field(default_factory=list)
    related_rules: list[str] = Field(default_factory=list)

class PRList(BaseModel):
    repo: str
    generated_at: str
    scope_notes: str
    items: list[PRItem]


# -----------------------------
# 2) Small helpers
# -----------------------------
def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def is_third_party_path(p: str) -> bool:
    # Renode는 submodule/lib/가 많아서, PR list는 보통 "본체" 위주로 내는 게 유리함
    # 필요하면 아래 조건을 약화/삭제 가능.
    lowered = p.replace("\\", "/").lower()
    return lowered.startswith("lib/") or "/lib/" in lowered

def normalize_record(r: dict[str, Any]) -> dict[str, Any]:
    # stage1_sample_200.json 구조를 가정:
    # { tool, rules, sampleResults:[{ruleId, level, message, file, region:{...}}...] }
    region = r.get("region") or {}
    return {
        "ruleId": r.get("ruleId"),
        "level": r.get("level"),
        "message": r.get("message"),
        "file": r.get("file"),
        "region": {
            "startLine": region.get("startLine"),
            "startColumn": region.get("startColumn"),
            "endColumn": region.get("endColumn"),
        },
    }

def dedup_key(x: dict[str, Any]) -> str:
    reg = x.get("region") or {}
    return f"{x.get('ruleId')}|{x.get('file')}|{reg.get('startLine')}|{reg.get('startColumn')}"

def render_markdown(pr: PRList) -> str:
    lines: list[str] = []
    lines.append(f"# Renode PR Candidate List")
    lines.append("")
    lines.append(f"- Repo: `{pr.repo}`")
    lines.append(f"- Generated: `{pr.generated_at}`")
    lines.append("")
    lines.append(f"**Scope notes:** {pr.scope_notes}")
    lines.append("")
    lines.append(f"## Items ({len(pr.items)})")
    lines.append("")

    for idx, it in enumerate(pr.items, 1):
        lines.append(f"### {idx}. {it.title}")
        lines.append(f"- Category: **{it.category}**")
        lines.append(f"- Severity: **{it.severity}**")
        lines.append(f"- Confidence: **{it.confidence}**")
        if it.related_rules:
            lines.append(f"- Related rules: `{', '.join(it.related_rules)}`")
        lines.append("")
        lines.append("**Why it matters**")
        lines.append(it.why_it_matters.strip())
        lines.append("")
        lines.append("**Locations**")
        if it.locations:
            for loc in it.locations:
                if loc.startLine is not None:
                    lines.append(f"- `{loc.file}:{loc.startLine}`")
                else:
                    lines.append(f"- `{loc.file}`")
        else:
            lines.append("- (not provided)")
        lines.append("")
        lines.append("**Suggested fix**")
        lines.append(it.suggested_fix.strip())
        lines.append("")
        lines.append("**Test plan**")
        if it.test_plan:
            for t in it.test_plan:
                lines.append(f"- {t}")
        else:
            lines.append("- Add/adjust unit tests or regression scenario")
        lines.append("")
    return "\n".join(lines)


# -----------------------------
# 3) Main
# -----------------------------
def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Generate PR list from CodeQL sample JSON via OpenAI API.")
    parser.add_argument("--input", required=True, help="Path to stage1_sample_*.json")
    parser.add_argument("--outdir", default=str(Path.home() / "gptwork" / "prgen" / "out"), help="Output directory")
    parser.add_argument("--repo", default="renode", help="Repo name label")
    parser.add_argument("--max_items", type=int, default=20, help="How many PR candidates to output")
    parser.add_argument("--include_third_party", action="store_true", help="Include lib/ etc")
    parser.add_argument("--model", default="gpt-5", help="Model name (e.g., gpt-5)")
    args = parser.parse_args()

    in_path = Path(args.input).expanduser().resolve()
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    raw = load_json(in_path)
    sample = raw.get("sampleResults") or []
    normalized = [normalize_record(x) for x in sample]

    # Filter + dedup
    filtered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in normalized:
        f = r.get("file") or ""
        if not args.include_third_party and is_third_party_path(f):
            continue
        k = dedup_key(r)
        if k in seen:
            continue
        seen.add(k)
        filtered.append(r)

    # Keep prompt size reasonable: if 너무 많으면 상위 N개만 우선 (ruleId 다양성 유지)
    # 여기서는 간단히 최대 400개 제한
    filtered = filtered[:400]

    # Prepare model input
    instruction = f"""
You are a senior maintainer preparing a PR candidate list for the '{args.repo}' repository.
You will receive static analysis findings (CodeQL sample results).

Goal:
- Produce up to {args.max_items} high-value PR candidates.
- Prefer issues that are actionable and likely true positives.
- Group duplicate/related findings into a single PR when appropriate.
- Focus on security/correctness/reliability/concurrency over style nits.
- If a rule looks low-value (e.g., 'short variable name'), deprioritize heavily.

Output must match the provided JSON schema exactly.
"""

    payload = {
        "repo": args.repo,
        "input_file": str(in_path),
        "findings": filtered,
    }

    client = OpenAI()

    # Structured Outputs (Pydantic)
    # responses.parse ensures schema adherence
    resp = client.responses.parse(
        model=args.model,
        input=[
            {"role": "system", "content": instruction.strip()},
            {
                "role": "user",
                "content": (
                    "Here are the findings as JSON. Create the PR list.\n\n"
                    + json.dumps(payload, ensure_ascii=False)
                ),
            },
        ],
        text_format=PRList,
    )

    pr_list: PRList = resp.output_parsed

    # Write outputs
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_out = outdir / f"pr_list_{ts}.json"
    md_out = outdir / f"pr_list_{ts}.md"

    json_out.write_text(pr_list.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8")
    md_out.write_text(render_markdown(pr_list), encoding="utf-8")

    print(f"[OK] Wrote:\n- {json_out}\n- {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
