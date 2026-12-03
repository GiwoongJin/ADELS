"""Fetch the authors' publicly shared APDDv2 ZIP in resumable ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import time
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
URL = "https://drive.usercontent.google.com/download?id=1wnulfQouSP1Ts6uMd2VrOJJl9em0HJtE&export=download&confirm=t"


def fetch():
    target = HERE / "APDDv2-images.zip"
    if target.is_file():
        with zipfile.ZipFile(target) as z:
            print(len(z.infolist()), "archive entries")
        return
    with urllib.request.urlopen(urllib.request.Request(URL,headers={"Range":"bytes=0-0"}),timeout=40) as r:
        size = int(r.headers["Content-Range"].split("/")[-1])
    block = 32 * 1024**2
    partial = target.with_suffix(".partial")
    markers = HERE/"download_progress"
    markers.mkdir(exist_ok=True)
    if not partial.exists():
        with partial.open("xb") as f:
            f.truncate(size)
        for marker in markers.glob("*.done"):
            marker.unlink()
    if partial.stat().st_size != size:
        raise ValueError("Archive size changed since previous download")
    count = (size+block-1)//block
    def download(i):
        start,end = i*block, min(size,(i+1)*block)-1
        marker = markers/f"{i}.done"
        if marker.exists():
            return
        for attempt in range(6):
            try:
                req = urllib.request.Request(URL,headers={"Range":f"bytes={start}-{end}"})
                with urllib.request.urlopen(req,timeout=90) as r, partial.open("r+b") as f:
                    if r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Server did not return requested range")
                    f.seek(start)
                    remaining = end-start+1
                    while remaining:
                        buf = r.read(min(1024**2,remaining))
                        if not buf:
                            raise EOFError("Incomplete response")
                        f.write(buf)
                        remaining -= len(buf)
                marker.touch()
                return
            except Exception:
                if attempt==5:
                    raise
                time.sleep(min(2**attempt,12))
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,_ in enumerate(pool.map(download,range(count)),1):
            if i%20==0 or i==count:
                print("Downloaded ranges",i,"/",count,flush=True)
    with zipfile.ZipFile(partial) as z:
        print("Archive entries",len(z.infolist()),flush=True)
    os.replace(partial,target)


if __name__=="__main__":
    fetch()
