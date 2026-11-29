"""Local Alertmanager receiver. The persisted JSONL is delivery evidence."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

app = FastAPI(title="Local alert delivery receiver")
log_path = Path(os.environ.get("NOTIFICATIONS_LOG", "evidence/notifications.jsonl"))


@app.get("/health")
def health():
    return {"status": "alive"}


@app.post("/alerts")
async def receive_alert(request: Request):
    payload = await request.json()
    if not isinstance(payload, dict) or payload.get("status") not in ("firing", "resolved") or not isinstance(payload.get("alerts"), list):
        raise HTTPException(status_code=422, detail="Expected an Alertmanager webhook payload")
    entry = {"received_at": datetime.now(timezone.utc).isoformat(), "payload": payload}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        stream.flush()
    print(json.dumps(entry, ensure_ascii=False), flush=True)
    return {"delivered": True, "status": payload["status"], "alerts": len(payload["alerts"])}


@app.get("/notifications")
def notifications():
    if not log_path.exists():
        return []
    with log_path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()][-50:]
