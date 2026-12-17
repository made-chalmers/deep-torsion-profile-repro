"""Report canonical claim states without collapsing open work into failure."""

from pathlib import Path

import yaml


def main() -> None:
    claims_path = Path("CLAIMS.yaml")
    if not claims_path.exists():
        print("CLAIMS.yaml not found.")
        return
    claims = yaml.safe_load(claims_path.read_text(encoding="utf-8"))
    records = claims.get("claims", [])
    supported = [claim for claim in records if claim["status"] == "supported"]
    open_claims = [claim for claim in records if claim["status"] != "supported"]
    print(f"Supported claims: {len(supported)}")
    for claim in supported:
        print(f"- {claim['id']}: {claim['text'].strip()}")
    print(f"Open or exploratory claim branches: {len(open_claims)}")
    for claim in open_claims:
        print(f"- {claim['id']} [{claim['status']}]: {claim['text'].strip()}")


if __name__ == "__main__":
    main()
