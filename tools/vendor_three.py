"""Download Three.js into daredevil/web/vendor/ so the 3D view works without internet access.

    python tools/vendor_three.py            (three r160, MIT licence)
The visualiser tries ./vendor/three.module.min.js first, then the jsDelivr / unpkg CDNs.
"""
import urllib.request
from pathlib import Path

URL = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js"
LICENSE = "https://cdn.jsdelivr.net/npm/three@0.160.0/LICENSE"
out = Path(__file__).resolve().parents[1] / "daredevil" / "web" / "vendor"
out.mkdir(parents=True, exist_ok=True)
for url, name in ((URL, "three.module.min.js"), (LICENSE, "THREE_LICENSE.txt")):
    data = urllib.request.urlopen(url, timeout=30).read()
    (out / name).write_bytes(data)
    print(f"saved {out / name} ({len(data)} bytes)")
