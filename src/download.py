"""获取 UCI Online Retail II 原版数据，校验后写入本地忽略目录。"""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .data import digest

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
NAME = "online_retail_II.xlsx"
SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"
RAW = Path(__file__).resolve().parents[1]/"data"/"raw"


def workbook(archive):
    with ZipFile(BytesIO(archive)) as z:
        entry = z.getinfo(NAME)
        if entry.file_size > 64 * 1024**2:
            raise ValueError("工作簿大小异常，请复核来源。")
        data = z.read(entry)
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("工作簿版本有变，未保存。请核对来源与版本。")
    return data


def download(folder=RAW):
    dest = folder/NAME
    if dest.exists():
        if digest(dest) != SHA256:
            raise ValueError("本地已有不同版本的工作簿，未覆盖。")
        return dest
    with urlopen(URL, timeout=120) as response:
        data = workbook(response.read(64 * 1024**2))
    folder.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(data)
    return dest


if __name__ == "__main__":
    print(download())
    print("SHA-256", SHA256)
