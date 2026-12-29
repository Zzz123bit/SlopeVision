"""Package the same RTK dashboard for unattended, offline playback without a server."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def standalone() -> str:
    def read(name: str) -> str:
        return (WEB / name).read_text(encoding="utf-8")

    html = read("live.html")
    # A private, local file cannot navigate to the server-only tools.
    html = re.sub(r'\s*<a class="online"[^>]*>[^<]*</a>', "", html)
    html = html.replace('<link rel="stylesheet" href="/assets/rtk.css">',
                        "<style>\n" + read("rtk.css") + "\n</style>")
    data = json.loads(read("live_dccrp.json"))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    scripts = [f'<script type="application/json" id="rtk-data">{payload}</script>']
    for name in ("plotly.min.js", "rtk.js"):
        code = re.sub(r"</script", lambda _: r"<\/script", read(name), flags=re.I)
        scripts.append("<script>\n" + code + "\n</script>")
    return html.replace('<script src="/assets/rtk.js"></script>', "\n".join(scripts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "SlopeVision-RTK.html")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(standalone(), encoding="utf-8")
    print(args.out.resolve())
