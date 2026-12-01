"""Run on the internet-connected staging host."""
import json
from pathlib import Path
import urllib.request
from urllib.parse import urlparse
from .common import ROOT

HOSTS={"arxiv.org","aclanthology.org","robertmbond.github.io"}


class ApprovedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlparse(newurl).hostname not in HOSTS:
            raise ValueError("Redirect outside approved paper hosts")
        return super().redirect_request(req,fp,code,msg,headers,newurl)


def main():
    directory=ROOT/"papers"
    failures=[]
    opener=urllib.request.build_opener(ApprovedRedirect())
    for filename,url in json.loads((directory/"pdf_sources.json").read_text()).items():
        path=directory/filename
        if path.exists() and path.read_bytes().startswith(b"%PDF-"):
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
        except (OSError, ValueError) as error:
            failures.append((filename,str(error)))
    for problem in failures:
        print(*problem)
    return bool(failures)


if __name__=="__main__":
    raise SystemExit(main())
