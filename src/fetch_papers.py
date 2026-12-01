"""Run on the internet-connected staging host."""
import json
import hashlib
import argparse
from pathlib import Path
import urllib.request
from urllib.parse import urlparse
from .common import ROOT
from .common import save

HOSTS={"arxiv.org","aclanthology.org","robertmbond.github.io","pmc.ncbi.nlm.nih.gov","rkellygarrett.com"}


class ApprovedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).hostname not in HOSTS:
            raise ValueError("Redirect outside approved paper hosts")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def main(refresh=False):
    directory=ROOT/"papers"
    failures=[]
    inventory=[]
    previous_path=directory/"downloads.json"
    previous={r["filename"]:r for r in json.loads(previous_path.read_text())} if previous_path.exists() else {}
    opener=urllib.request.build_opener(ApprovedRedirect())
    for filename,url in json.loads((directory/"pdf_sources.json").read_text()).items():
        path=directory/filename
        if path.exists() and not refresh and previous.get(filename,{}).get("source")==url:
            data=path.read_bytes()
            if (data.startswith(b"%PDF-") and b"%%EOF" in data[-4096:] and
                    previous[filename].get("sha256")==hashlib.sha256(data).hexdigest()):
                inventory.append(previous[filename])
                continue
        try:
            if urlparse(url).hostname not in HOSTS:
                raise ValueError("Unapproved host")
            with opener.open(url,timeout=45) as response:
                data=response.read()
            if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-4096:]:
                raise ValueError("Incomplete or non-PDF response")
            tmp=path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            inventory.append(dict(filename=filename,source=url,resolved_url=response.url,status="DOWNLOADED",bytes=len(data),
                                  sha256=hashlib.sha256(data).hexdigest()))
        except (OSError, ValueError) as error:
            failures.append((filename,str(error)))
            inventory.append(dict(filename=filename,source=url,status="DOWNLOAD_FAILED",error=str(error)))
    save(directory/"downloads.json",json.dumps(inventory,indent=2))
    for problem in failures:
        print(*problem)
    return bool(failures)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--refresh",action="store_true")
    raise SystemExit(main(parser.parse_args().refresh))
