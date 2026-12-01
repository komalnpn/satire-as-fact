"""Save official HTML citation metadata so the catalog can be checked against its sources."""
import hashlib
import json
import re
import urllib.request
from html.parser import HTMLParser
from .common import ROOT, save


class CitationParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        name = attrs.get("name", "")
        if tag == "meta" and name.startswith("citation_"):
            self.fields.setdefault(name, []).append(attrs.get("content", ""))


def main():
    papers = ROOT / "papers"
    output = []
    sources = json.loads((papers / "pdf_sources.json").read_text())
    for filename, pdf in sources.items():
        if "arxiv.org/pdf/" in pdf:
            url = pdf.replace("/pdf/", "/abs/")
        elif "aclanthology.org" in pdf:
            url = pdf.removesuffix(".pdf") + "/"
        elif filename == "poulsen23.pdf":
            url = "https://pubmed.ncbi.nlm.nih.gov/36656828/"
        else:
            continue
        try:
            with urllib.request.urlopen(url, timeout=45) as response:
                data = response.read()
            html = data.decode()
            parser = CitationParser()
            parser.feed(html)
            if not parser.fields.get("citation_title"):
                raise ValueError("No citation metadata; inspect manually")
            output.append(dict(filename=filename, url=url, html_sha256=hashlib.sha256(data).hexdigest(),
                               metadata=parser.fields, versions=sorted(set(re.findall(r'\[v(\d+)\]',html)))))
        except (OSError, ValueError) as error:
            output.append(dict(filename=filename, url=url, error=str(error)))
    save(papers / "metadata.json", json.dumps(output, indent=2, ensure_ascii=False))
    for row in output:
        print(row["filename"], row.get("metadata", {}).get("citation_title", row.get("error")))


if __name__ == "__main__":
    main()
