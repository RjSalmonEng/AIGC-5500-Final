"""Build a PDF from a Markdown file with the subset of Markdown used here (headings, paragraphs, bullet lists, pipe
tables, images, bold, italics, inline code), printed by headless Google Chrome. pandoc and LaTeX are not installed on
the laptop this project was built on.

    python report/build_pdf.py report/AIGC5500_Final_Project_Report.md report/AIGC5500_Final_Project_Report.pdf
"""
import html
import os
import re
import subprocess
import sys

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 16mm 16mm 16mm 16mm; }
body { font-family: "Times New Roman", Times, serif; font-size: 10.5pt; line-height: 1.32; color: #000; }
h1 { font-size: 16pt; margin: 0 0 6pt 0; }
h2 { font-size: 12.5pt; margin: 12pt 0 4pt 0; page-break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: left; }
ul { margin: 0 0 6pt 0; padding-left: 16pt; }
li { margin: 0 0 2pt 0; }
table { border-collapse: collapse; margin: 4pt 0 8pt 0; font-size: 9pt; width: 100%; page-break-inside: avoid; }
th, td { border-top: 0.5pt solid #000; border-bottom: 0.5pt solid #000; padding: 2pt 4pt; text-align: left; vertical-align: top; }
th { font-weight: bold; }
code { font-family: Menlo, monospace; font-size: 8.5pt; }
figure { margin: 4pt 0 8pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 92%; max-height: 72mm; }
figcaption { font-size: 9pt; margin-top: 2pt; }
"""


def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", text)
    return text


def to_html(markdown, base_dir):
    out, lines, i = [], markdown.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
            i += 1
        elif line.startswith("!["):
            caption, path = re.match(r"!\[(.*)\]\((.*)\)", line).groups()
            src = "file://" + os.path.abspath(os.path.join(base_dir, path))
            out.append(f'<figure><img src="{src}"><figcaption>{inline(caption)}</figcaption></figure>')
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[1:] if not all(set(c) <= set("-: ") for c in r)]
            out.append("<table><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</table>")
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(t)}</li>" for t in items) + "</ul>")
        else:
            paragraph = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "- ", "![")):
                paragraph.append(lines[i])
                i += 1
            out.append(f"<p>{inline(' '.join(paragraph))}</p>")
    return out


def build(md_path, pdf_path, css=CSS):
    body = to_html(open(md_path).read(), os.path.dirname(os.path.abspath(md_path)))
    html_path = os.path.splitext(pdf_path)[0] + ".html"
    with open(html_path, "w") as f:
        f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>"
                + "\n".join(body) + "</body></html>")
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--allow-file-access-from-files", "--no-pdf-header-footer",
                    f"--print-to-pdf={os.path.abspath(pdf_path)}", "file://" + os.path.abspath(html_path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(html_path)
    pages = len(re.findall(rb"/Type\s*/Page[^s]", open(pdf_path, "rb").read()))
    print(f"{pdf_path}: {pages} pages")
    return pages


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
