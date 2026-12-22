"""Client Telegram MaintiDoc — Bot API via httpx (aucune dépendance externe).

- Messages texte et photos -> POST /v1/ask de l'API FastAPI.
- Si la réponse propose une action (ordre de réparation), un bouton inline
  « Approuver et créer » déclenche POST /v1/approve (approbation humaine).

Configuration : TELEGRAM_BOT_TOKEN, MAINTIDOC_API_URL (défaut http://localhost:8000),
MAINTIDOC_TELEGRAM_USER_ID / _ROLES optionnels.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time

import httpx

from dotenv import load_dotenv
load_dotenv()
logger = logging.getLogger("maintidoc.telegram")

API = os.getenv("MAINTIDOC_API_URL", "http://localhost:8000").rstrip("/")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TG = f"https://api.telegram.org/bot{TOKEN}"
USER_ID = os.getenv("MAINTIDOC_TELEGRAM_USER_ID", "telegram-user")
ROLES = [r for r in os.getenv("MAINTIDOC_TELEGRAM_ROLES", "technicien").split(",") if r]
PENDING: dict[str, dict] = {}  # callback_id -> {vehicle_id,title,description}


def _tg(method: str, **params) -> dict:
    with httpx.Client(timeout=40) as c:
        r = c.post(f"{TG}/{method}", json=params)
        r.raise_for_status()
        return r.json().get("result", {})


def _send(chat_id: int, text: str, reply_markup: dict | None = None) -> None:
    params = {"chat_id": chat_id, "text": text[:4000]}
    if reply_markup:
        params["reply_markup"] = reply_markup
    _tg("sendMessage", **params)


def _ask_api(question: str, image_b64: str | None = None) -> dict:
    payload = {"question": question, "user_id": USER_ID, "roles": ROLES,
               "conversation_id": f"tg-{USER_ID}"}
    if image_b64:
        payload["image_b64"] = image_b64
    with httpx.Client(timeout=120) as c:
        r = c.post(f"{API}/v1/ask", json=payload)
        r.raise_for_status()
        return r.json()


def _approve_api(vehicle_id: str, title: str, description: str) -> dict:
    with httpx.Client(timeout=60) as c:
        r = c.post(f"{API}/v1/approve", json={
            "vehicle_id": vehicle_id, "title": title, "description": description,
            "user_id": USER_ID, "roles": ROLES,
            "idempotency_key": f"tg-{USER_ID}-{int(time.time())}",
        })
        if r.status_code >= 400:
            return {"ok": False, "error": r.json().get("detail", r.text)}
        return r.json()


def _format_answer(data: dict) -> str:
    lines = [data.get("answer") or "(pas de réponse)"]
    for cit in data.get("citations") or []:
        ref = cit.get("ref") or cit.get("document_id") or "?"
        page = cit.get("page")
        lines.append(f"📄 source : {ref}" + (f" p.{page}" if page else ""))
    for u in data.get("uncertainties") or []:
        lines.append(f"⚠️ {u}")
    if data.get("clarification_question"):
        lines.append(f"❓ {data['clarification_question']}")
    return "\n".join(lines)


def handle_update(update: dict) -> None:
    cb = update.get("callback_query")
    if cb:
        cid = cb.get("id", "")
        chat_id = cb.get("message", {}).get("chat", {}).get("id")
        data = cb.get("data", "")
        pending = PENDING.pop(data, None)
        if data.startswith("appr-") and pending and chat_id:
            res = _approve_api(pending["vehicle_id"], pending["title"], pending["description"])
            if res.get("ok"):
                order = res.get("order") or {}
                _send(chat_id, f"✅ Ordre créé : {order.get('order_id', '?')} "
                               f"({pending['vehicle_id']})")
            else:
                _send(chat_id, f"❌ Approbation refusée : {res.get('error')}")
        elif chat_id:
            _send(chat_id, "Action expirée ou inconnue.")
        _tg("answerCallbackQuery", callback_query_id=cid)
        return

    msg = update.get("message") or {}
    chat_id = msg.get("chat", {}).get("id")
    if not chat_id:
        return
    photo = msg.get("photo") or []
    caption = msg.get("caption") or msg.get("text") or ""
    image_b64 = None
    if photo:
        # Plus grande taille disponible.
        file_id = photo[-1]["file_id"]
        f = _tg("getFile", file_id=file_id)
        path = f.get("file_path")
        if path:
            with httpx.Client(timeout=60) as c:
                img = c.get(f"https://api.telegram.org/file/bot{TOKEN}/{path}")
                image_b64 = base64.b64encode(img.content).decode()
    try:
        data = _ask_api(caption or "Analyse cette image.", image_b64)
    except Exception as exc:  # noqa: BLE001
        _send(chat_id, f"❌ Erreur API : {exc}")
        return
    _send(chat_id, _format_answer(data))
    action = data.get("proposed_action") or {}
    if action.get("type") in ("create_repair_order", "repair_order") or action.get("vehicle_id"):
        cbid = f"appr-{chat_id}-{int(time.time())}"
        PENDING[cbid] = {
            "vehicle_id": action.get("vehicle_id") or "VEH-2000",
            "title": action.get("title") or caption[:80] or "Ordre de réparation",
            "description": action.get("description") or caption,
        }
        _send(chat_id, "Un ordre de réparation est proposé. Approuvez-vous sa création ?",
              reply_markup={"inline_keyboard": [[{
                  "text": "✅ Approuver et créer",
                  "callback_data": cbid,
              }]]})


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant")
    logger.info("Bot Telegram démarré (API=%s)", API)
    offset = 0
    while True:
        try:
            updates = _tg("getUpdates", offset=offset, timeout=30)
            for u in updates if isinstance(updates, list) else []:
                offset = max(offset, u.get("update_id", 0) + 1)
                try:
                    handle_update(u)
                except Exception:  # noqa: BLE001
                    logger.exception("update en échec")
        except Exception:  # noqa: BLE001
            logger.exception("getUpdates en échec, nouvelle tentative dans 5 s")
            time.sleep(5)


if __name__ == "__main__":
    main()
