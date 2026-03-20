import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from agents.extract_pdf_key_items import extract_key_items
from agents.retrieve_dual_index_context import retrieve_dual_context
from agents.review_drawings_with_context import review_drawings
from agents.review_pipeline_contracts import (
    FinalReport,
    read_drawing_review,
    read_key_items,
    read_retrieval_context,
    write_final_report,
)


def _render_markdown(report: FinalReport) -> str:
    lines = [
        "# Drawing Review Report",
        "",
        f"- Input PDF: `{report.input_pdf}`",
        f"- Generated UTC: `{report.generated_at_utc}`",
        f"- Key items: `{report.key_items_count}`",
        f"- Retrieval items: `{report.retrieval_items_count}`",
        f"- Review items: `{report.review_items_count}`",
        "",
        "## Verdict Counts",
        "",
    ]
    for status, count in report.review_counts.items():
        lines.append(f"- **{status}**: {count}")

    lines.extend(["", "## Item Reviews", ""])
    for row in report.drawing_review:
        lines.append(f"### {row.key_item_id}: {row.key_item_text}")
        lines.append(f"- Status: **{row.status}**")
        if row.evidence_pages:
            lines.append(f"- Evidence pages: {', '.join(str(p) for p in row.evidence_pages)}")
        else:
            lines.append("- Evidence pages: (none)")
        if row.citations:
            lines.append("- Context citations:")
            for c in row.citations[:6]:
                lines.append(f"  - {c}")
        if row.missing_or_contradictions:
            lines.append("- Missing/contradictions:")
            for m in row.missing_or_contradictions[:6]:
                lines.append(f"  - {m}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-stage drawing review pipeline.")
    parser.add_argument("--pdf-path", required=True, help="Input PDF file.")
    parser.add_argument("--out-dir", required=True, help="Output directory for JSON/MD artifacts.")
    parser.add_argument("--checklist", default=str(Path(__file__).resolve().parents[1] / "docs" / "review_checklist.json"))
    parser.add_argument("--manual-tree", default=str(Path(__file__).resolve().parents[1] / "docs" / "training manual tree.json"))
    parser.add_argument("--cache-dir", default=str(Path(__file__).resolve().parent / ".cache"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    key_items_path = str(out_dir / "key_items.json")
    retrieval_path = str(out_dir / "retrieval_context.json")
    review_path = str(out_dir / "drawing_review.json")
    report_json_path = str(out_dir / "final_report.json")
    report_md_path = str(out_dir / "final_report.md")

    key_item_count = __import__("asyncio").run(extract_key_items(args.pdf_path, key_items_path, args.cache_dir))
    print(f"[1/4] Key item extraction complete: {key_item_count} items")

    retrieval_count = retrieve_dual_context(
        key_items_path=key_items_path,
        checklist_path=args.checklist,
        manual_tree_path=args.manual_tree,
        output_path=retrieval_path,
    )
    print(f"[2/4] Dual-index retrieval complete: {retrieval_count} rows")

    review_count = __import__("asyncio").run(
        review_drawings(
            pdf_path=args.pdf_path,
            key_items_path=key_items_path,
            retrieval_context_path=retrieval_path,
            output_path=review_path,
            cache_dir=args.cache_dir,
        )
    )
    print(f"[3/4] Drawing review complete: {review_count} rows")

    key_items = read_key_items(key_items_path)
    retrieval_rows = read_retrieval_context(retrieval_path)
    review_rows = read_drawing_review(review_path)

    counts = Counter([row.status for row in review_rows])
    for status in ["PASS", "FAIL", "NEEDS_REVIEW", "UNVERIFIED"]:
        counts.setdefault(status, 0)

    report = FinalReport(
        input_pdf=args.pdf_path,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        key_items_count=len(key_items),
        retrieval_items_count=len(retrieval_rows),
        review_items_count=len(review_rows),
        review_counts=dict(counts),
        key_items=key_items,
        retrieval_context=retrieval_rows,
        drawing_review=review_rows,
    )
    write_final_report(report_json_path, report)
    Path(report_md_path).write_text(_render_markdown(report), encoding="utf-8")
    print(f"[4/4] Final report written to: {report_json_path} and {report_md_path}")


if __name__ == "__main__":
    main()

