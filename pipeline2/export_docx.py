"""Turn the executed notebook into an editable .docx.

Google Docs imports .docx natively, so this is the shortest path from the
notebook to something whose prose can be rewritten by hand with the figures and
tables still attached.

Markdown cells pass through as prose. Code cells become fenced blocks. Outputs
are unpacked by type: PNGs are written out and linked, pandas HTML tables are
parsed back into DataFrames and re-emitted as pipe tables (Word renders those as
real tables; raw HTML would come through as literal angle brackets), and stdout
becomes a plain code block.
"""

import base64
import io
import re
from pathlib import Path

import nbformat as nbf
import pandas as pd

ROOT = Path(__file__).resolve().parent
NB = ROOT / "notebooks" / "second_pipeline.ipynb"
ASSETS = ROOT / "notebooks" / "docx_assets"
OUT_MD = ASSETS / "second_pipeline.md"


def html_tables_to_markdown(html: str) -> str:
    """pandas renders DataFrames as HTML; Word wants a real table."""
    try:
        frames = pd.read_html(io.StringIO(html))
    except Exception:
        return ""
    out = []
    for df in frames:
        # pandas renders the DataFrame index as a leading unnamed column;
        # it carries no information once the table is flat, so drop it.
        first = str(df.columns[0])
        if first.startswith("Unnamed:") or first.strip() == "":
            df = df.drop(columns=df.columns[0])
        # A MultiIndex header flattens to "a · b" so nothing is silently lost.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" · ".join(str(p) for p in col if str(p) != "nan")
                          for col in df.columns]
        out.append(df.to_markdown(index=False))
    return "\n\n".join(out)


def blank_line_before_lists(md: str) -> str:
    """Markdown needs a blank line before a list, or the items are swallowed
    into the paragraph above as a 'lazy continuation' and Word renders one
    run-on sentence full of stray hyphens."""
    lines, out = md.split("\n"), []
    for line in lines:
        is_item = bool(re.match(r"^\s*([-*+]\s|\d+[.)]\s)", line))
        prev = out[-1] if out else ""
        prev_is_item = bool(re.match(r"^\s*([-*+]\s|\d+[.)]\s)", prev))
        if is_item and prev.strip() and not prev_is_item and not prev.startswith("```"):
            out.append("")
        out.append(line)
    return "\n".join(out)


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    nb = nbf.read(NB, as_version=4)
    parts, n_img = [], 0

    for cell in nb.cells:
        if cell.cell_type == "markdown":
            parts.append(cell.source.strip())
            continue

        if cell.source.strip():
            parts.append("```python\n" + cell.source.strip() + "\n```")

        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                n_img += 1
                name = f"figure_{n_img:02d}.png"
                (ASSETS / name).write_bytes(base64.b64decode(data["image/png"]))
                parts.append(f"![]({name})")
            elif "text/html" in data:
                table = html_tables_to_markdown("".join(data["text/html"]))
                if table:
                    parts.append(table)
            elif out.get("output_type") == "stream":
                text = "".join(out.get("text", "")).strip()
                if text:
                    parts.append("```\n" + text + "\n```")

    md = "\n\n".join(parts)
    md = blank_line_before_lists(md)
    # Notebook headings start at h1; Word's outline reads better one level down,
    # with the document title left as the only h1.
    md = re.sub(r"^# (?!Does my camera roll)", "## ", md, flags=re.MULTILINE)
    OUT_MD.write_text(md, encoding="utf-8")
    print(f"markdown: {len(md):,} chars · figures extracted: {n_img}")


if __name__ == "__main__":
    main()
