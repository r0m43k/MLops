"""Exercise the real Streamlit form and HTTP chain using Streamlit AppTest."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from streamlit.testing.v1 import AppTest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", default="The product arrived quickly and works perfectly.")
    parser.add_argument("--output", default="/app/evidence/ui-flow.json")
    args = parser.parse_args()
    app = AppTest.from_file("services/ui.py", default_timeout=45).run()
    app.text_area[0].set_value(args.text)
    app.button[0].click().run()
    if app.exception:
        raise RuntimeError(str(app.exception))
    if app.error:
        raise RuntimeError(str([item.value for item in app.error]))
    displayed = json.loads(app.json[0].value)
    assert displayed["prediction"] in (0, 1)
    assert 0 <= displayed["probability_positive"] <= 1
    assert displayed["model_id"] and displayed["model_version"]
    evidence = {"checked_at": datetime.now(timezone.utc).isoformat(), "method": "Streamlit AppTest form submission through real HTTP gateway; no mocked network or predictor", "text": args.text, "displayed_result": displayed, "displayed_heading": app.subheader[0].value}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
