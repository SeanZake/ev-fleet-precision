"""Install the six verified Solomon benchmark inputs from SINTEF."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, help="use a local copy of the official ZIP")
    args = cli.parse_args()
    root = Path(__file__).resolve().parent
    local = root / "local_pool"
    protocol = json.loads((local / "precision/protocol.json").read_text(encoding="utf-8"))
    if args.archive:
        source = args.archive.read_bytes()
    else:
        with urlopen(protocol["source"], timeout=60) as response:
            source = response.read()
    expected = protocol["case_sha256"]
    with ZipFile(io.BytesIO(source)) as zipped:
        by_name = {Path(name).name.lower(): name for name in zipped.namelist()}
        payloads = {case: zipped.read(by_name[f"{case.lower()}.txt"]) for case in expected}
    for case, payload in payloads.items():
        if hashlib.sha256(payload).hexdigest() != expected[case]:
            raise SystemExit(f"Unexpected SHA-256 for {case}. Use the benchmark ZIP cited in the README.")
    for case, payload in payloads.items():
        folders = [local / "precision/data"]
        if case in {"C101", "R101", "RC101"}:
            folders.append(local / "data")
        if case in {"R101", "RC101"}:
            folders.append(root / "fleet_pool/inputs/data")
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{case}.txt").write_bytes(payload)
    print(f"Installed {len(payloads)} benchmark instances with verified SHA-256 hashes.")


if __name__ == "__main__":
    main()
