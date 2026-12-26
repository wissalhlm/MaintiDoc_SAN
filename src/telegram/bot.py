"""Client Telegram MaintiDoc — Bot API via httpx et API FastAPI.

- Messages texte et photos -> POST /v1/ask (l'orchestration multi-agents
  reste côté API, jamais dupliquée ici).
- Photos : getFile -> téléchargement -> image_b64 (vision via le runtime).
- Action proposée -> boutons « Approuver » / « Refuser » -> POST /v1/approve
  (permission tickets:approve vérifiée côté serveur, rôle relu depuis
  auth_users.json — jamais envoyé par le client).

Authentification service-to-service : en-têtes ``X-Service-Token``
(MAINTIDOC_API_SERVICE_TOKEN) + ``X-On-Behalf-Of: <username>``.

Whitelist : ``TELEGRAM_ALLOWED_USERS`` = "id_telegram:username,..."
(ex. "123456:alice,789012:bob"). Le rôle est résolu côté API ; un ID non
listé est refusé avant tout appel.
"""
from __future__ import annotations

import base64
import html
import logging
import os
import re
import secrets
import tempfile
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

from src.common.voyants import find_voyant
from src.telegram import avatar

load_dotenv()
logger = logging.getLogger("maintidoc.telegram")
logging.getLogger("httpx").setLevel(logging.WARNING)

API = os.getenv("MAINTIDOC_API_URL", "http://localhost:8000").rstrip("/")
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TG = f"https://api.telegram.org/bot{TOKEN}"
MAX_MESSAGE_LENGTH = 4096
PENDING: dict[str, dict] = {}  # request_id -> {user_id, chat_id, order}

_STATUS_TITLES = {
    "answered": "✅ Réponse",
    "success": "✅ Réponse",
    "ok": "✅ Réponse",
    "clarification_needed": "❓ Clarification nécessaire",
    "needs_clarification": "❓ Clarification nécessaire",
    "clarification": "❓ Clarification nécessaire",
    "insufficient_evidence": "⚠️ Preuves insuffisantes",
    "insufficient": "⚠️ Preuves insuffisantes",
    "error": "⚠️ Preuves insuffisantes",
}
_SAFETY_WARNINGS = (
    (
        re.compile(r"(?:voyant|témoin).{0,35}(?:critique|rouge)|(?:critique|rouge).{0,35}(?:voyant|témoin)", re.I),
        "Voyant critique : immobiliser le véhicule en sécurité et suivre la procédure constructeur.",
    ),
    (
        re.compile(r"(?:ballast.{0,40}(?:xénon|xenon)|(?:xénon|xenon).{0,40}ballast|haute tension)", re.I),
        "Haute tension : ne pas intervenir sur le ballast xénon sans procédure et habilitation adaptées.",
    ),
    (
        re.compile(r"(?:gaz d['’ ]?échappement|monoxyde de carbone|fumées d['’ ]?échappement)", re.I),
        "Gaz d’échappement : ventiler la zone et éviter toute exposition aux fumées.",
    ),
    (
        re.compile(r"(?:fluide frigorigène|frigorigène|réfrigérant)", re.I),
        "Fluide frigorigène : utiliser les équipements et la procédure adaptés ; ne pas le relâcher dans l’air.",
    ),
)


def _allowed_users() -> dict[str, str]:
    """Whitelist : telegram_id -> username MaintiDoc (rôle résolu côté API)."""
    users: dict[str, str] = {}
    for entry in os.getenv("TELEGRAM_ALLOWED_USERS", "").split(","):
        tg_id, separator, username = entry.strip().partition(":")
        if separator and tg_id.strip() and username.strip():
            users[tg_id.strip()] = username.strip()
    return users


def _identity(telegram_user_id: object) -> tuple[str, str] | None:
    """(telegram_id, username) si l'utilisateur est whitelisté, sinon None."""
    tg_id = str(telegram_user_id or "")
    username = _allowed_users().get(tg_id)
    return (tg_id, username) if username else None


def _api_headers(username: str) -> dict[str, str]:
    service_token = os.getenv("MAINTIDOC_API_SERVICE_TOKEN", "")
    if not service_token:
        return {}
    return {"X-Service-Token": service_token, "X-On-Behalf-Of": username}


def _tg(method: str, **params) -> dict:
    with httpx.Client(timeout=40) as client:
        response = client.post(f"{TG}/{method}", json=params)
        response.raise_for_status()
        result = response.json().get("result", {})
        return result if isinstance(result, dict) else result


def _tokenize_html(text: str) -> list[str]:
    return re.findall(
        r"</?[A-Za-z][^>]*>|&(?:#\d+|#x[\da-fA-F]+|[A-Za-z][A-Za-z0-9]+);|[^<&]+|[<&]",
        text,
        flags=re.I,
    )


def _split_html(text: str, limit: int = MAX_MESSAGE_LENGTH) -> list[str]:
    """Split escaped Telegram HTML while keeping tags and entities intact."""
    chunks: list[str] = []
    current = ""
    open_tags: list[str] = []

    def closing_tags(tags: list[str]) -> str:
        return "".join(f"</{tag}>" for tag in reversed(tags))

    def begin_next() -> None:
        nonlocal current
        chunks.append(current + closing_tags(open_tags))
        current = "".join(f"<{tag}>" for tag in open_tags)

    for token in _tokenize_html(text):
        if token.startswith("<"):
            match = re.fullmatch(r"</?([A-Za-z][A-Za-z0-9]*)[^>]*>", token)
            if match:
                tag = match.group(1).lower()
                next_tags = open_tags.copy()
                if token.startswith("</"):
                    if tag in next_tags:
                        next_tags = next_tags[: len(next_tags) - 1 - next_tags[::-1].index(tag)]
                else:
                    next_tags.append(tag)
                if len(current) + len(token) + len(closing_tags(next_tags)) > limit:
                    begin_next()
                current += token
                open_tags = next_tags
                continue

        pieces = re.findall(r"&(?:#\d+|#x[\da-fA-F]+|[A-Za-z][A-Za-z0-9]+);|.", token, re.S)
        for piece in pieces:
            if len(current) + len(piece) + len(closing_tags(open_tags)) > limit:
                begin_next()
            current += piece

    if current or not chunks:
        chunks.append(current + closing_tags(open_tags))
    return [chunk for chunk in chunks if chunk]


def _send(chat_id: int, text: str, reply_markup: dict | None = None) -> dict:
    chunks = _split_html(text)
    result = {}
    for index, chunk in enumerate(chunks):
        params = {"chat_id": chat_id, "text": chunk, "parse_mode": "HTML"}
        if reply_markup and index == len(chunks) - 1:
            params["reply_markup"] = reply_markup
        result = _tg("sendMessage", **params)
    return result


def _replace_waiting(chat_id: int, message_id: int | None, text: str,
                     reply_markup: dict | None = None) -> None:
    chunks = _split_html(text)
    if message_id is None:
        _send(chat_id, text, reply_markup)
        return
    params = {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": chunks[0],
        "parse_mode": "HTML",
    }
    if reply_markup and len(chunks) == 1:
        params["reply_markup"] = reply_markup
    _tg("editMessageText", **params)
    for index, chunk in enumerate(chunks[1:], start=1):
        _send(chat_id, chunk, reply_markup if index == len(chunks) - 1 else None)


def _ask_api(question: str, identity: tuple[str, str],
             image_b64: str | None = None) -> dict:
    tg_id, username = identity
    payload = {
        "question": question,
        "conversation_id": f"tg-{tg_id}",
    }
    if image_b64:
        payload["image_b64"] = image_b64
    with httpx.Client(timeout=120) as client:
        response = client.post(f"{API}/v1/ask", json=payload,
                               headers=_api_headers(username))
        response.raise_for_status()
        return response.json()


def _approve_api(order: dict, identity: tuple[str, str], request_id: str) -> dict:
    _, username = identity
    with httpx.Client(timeout=60) as client:
        response = client.post(
            f"{API}/v1/approve",
            json={
                "vehicle_id": order.get("vehicle_id", ""),
                "title": order.get("title", ""),
                "description": order.get("description", ""),
                "idempotency_key": f"tg-{username}-{request_id}",
            },
            headers=_api_headers(username),
        )
        if response.status_code >= 400:
            return {"ok": False, "error": response.json().get("detail", response.text)}
        return response.json()


def _download_photo(photo: list[dict]) -> str | None:
    """Télécharge la plus grande variante de la photo -> base64."""
    if not photo:
        return None
    file_info = _tg("getFile", file_id=photo[-1]["file_id"])
    file_path = file_info.get("file_path")
    if not file_path:
        raise RuntimeError("Photo Telegram sans chemin de fichier.")
    file_url = TG.replace("api.telegram.org/bot", "api.telegram.org/file/bot")
    with httpx.Client(timeout=60) as client:
        image_response = client.get(f"{file_url}/{file_path}")
        image_response.raise_for_status()
        return base64.b64encode(image_response.content).decode("ascii")


def _download_voice(voice: dict) -> Path:
    """Download Telegram voice/audio to a temporary local file."""
    file_id = voice.get("file_id")
    if not file_id:
        raise ValueError("Message vocal sans identifiant de fichier.")
    file_info = _tg("getFile", file_id=file_id)
    file_path = file_info.get("file_path")
    if not file_path:
        raise RuntimeError("Fichier vocal Telegram sans chemin.")
    file_url = TG.replace("api.telegram.org/bot", "api.telegram.org/file/bot")
    with httpx.Client(timeout=60) as client:
        response = client.get(f"{file_url}/{file_path}")
        response.raise_for_status()
    suffix = Path(file_path).suffix or ".ogg"
    with tempfile.NamedTemporaryFile(
            prefix="maintidoc-telegram-voice-", suffix=suffix, delete=False) as audio:
        audio.write(response.content)
        return Path(audio.name)


def _send_voyant(chat_id: int, question: str) -> None:
    """Envoie le symbole demandé ; un échec ne remplace pas la réponse texte."""
    found = find_voyant(question)
    if not found:
        return
    path, label = found
    try:
        with httpx.Client(timeout=60) as client, path.open("rb") as image:
            client.post(f"{TG}/sendPhoto", data={"chat_id": str(chat_id), "caption": label},
                        files={"photo": (path.name, image, "image/png")}).raise_for_status()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Échec d'envoi du voyant (%s).", type(exc).__name__)


def _send_video(chat_id: int, video_path: str | Path) -> dict:
    """Upload an MP4 using Telegram's multipart sendVideo endpoint."""
    path = Path(video_path)
    with httpx.Client(timeout=120) as client, path.open("rb") as video:
        response = client.post(
            f"{TG}/sendVideo",
            data={"chat_id": str(chat_id)},
            files={"video": (path.name, video, "video/mp4")},
        )
        response.raise_for_status()
        payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError("Telegram a refusé la vidéo.")
    result = payload.get("result") or {}
    return result if isinstance(result, dict) else {}


def _send_avatar(chat_id: int, data: dict, action: dict | None) -> None:
    video_path = None
    try:
        readout = avatar.speech_text(data, _safety_warnings(data, action))
        if not readout:
            return
        video_path = avatar.create_avatar_video(readout)
        _send_video(chat_id, video_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Échec de la génération ou de l’envoi vidéo (%s).",
                       type(exc).__name__)
    finally:
        if video_path is not None:
            try:
                Path(video_path).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Échec du nettoyage vidéo (%s).",
                               type(exc).__name__)


def _plain_text(value: object) -> str:
    text = str(value)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", text)
    text = re.sub(r"(?<!_)_([^_]+)_(?!_)", r"\1", text)
    text = re.sub(r"~~(.+?)~~", r"\1", text)
    text = re.sub(r"`+", "", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    return text.replace("**", "").replace("__", "").replace("~~", "")


def _safe(value: object) -> str:
    return html.escape(_plain_text(value), quote=True)


def _response_lines(answer: object) -> list[str]:
    lines = [
        re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", line).strip()
        for line in str(answer or "").splitlines()
        if line.strip()
    ]
    if not lines:
        return []
    if len(lines) > 6:
        lines = lines[:5] + ["… Réponse abrégée."]
    return [f"• {_safe(line)}" for line in lines]


def _citation_text(citation: object) -> str:
    if isinstance(citation, str):
        return citation.strip()
    if not isinstance(citation, dict):
        return ""
    document = (
        citation.get("document_title")
        or citation.get("document")
        or citation.get("ref")
        or citation.get("document_id")
        or citation.get("source")
    )
    details = []
    if citation.get("page") is not None:
        details.append(f"p. {citation['page']}")
    if citation.get("figure") is not None:
        details.append(f"fig. {citation['figure']}")
    return " – ".join(([str(document)] if document else []) + details).strip()


def _safety_warnings(data: dict, action: dict | None) -> list[str]:
    text_parts = [
        str(data.get("answer") or ""),
        *(str(item) for item in (data.get("uncertainties") or [])),
    ]
    text_parts.extend(str(item) for item in (data.get("citations") or []))
    text_parts.append(str(data.get("clarification_question") or ""))
    if action:
        text_parts.extend(str(action.get(key) or "") for key in ("title", "description"))
    text = " ".join(text_parts)
    return [warning for pattern, warning in _SAFETY_WARNINGS if pattern.search(text)]


def _format_answer(data: dict, action: dict | None = None) -> str:
    status = str(data.get("status") or "").lower()
    title = _STATUS_TITLES.get(status, "✅ Réponse")
    sections = []

    warnings = _safety_warnings(data, action)
    if warnings:
        sections.append(
            "<b>⚠️ Sécurité</b>\n" + "\n".join(f"• {_safe(warning)}" for warning in warnings)
        )

    sections.append(f"<b>{title}</b>")

    has_clarification = bool(data.get("clarification_question"))
    answer_lines = _response_lines(data.get("answer"))
    if has_clarification:
        if len(answer_lines) >= 6:
            answer_lines = answer_lines[:5]
        answer_lines.append(f"• {_safe(data['clarification_question'])}")
    if answer_lines:
        sections.append("<b>Réponse</b>\n" + "\n".join(answer_lines[:6]))

    citations = [
        _citation_text(item) for item in data.get("citations") or []
    ]
    citations = [citation for citation in citations if citation]
    if citations:
        sections.append(
            "<b>Sources</b>\n" + "\n".join(f"• {_safe(citation)}" for citation in citations)
        )

    uncertainties = [
        str(item).strip() for item in data.get("uncertainties") or []
        if str(item).strip() and "garde-fou code" not in str(item)
    ]
    if uncertainties:
        uncertainty_text = "\n".join(f"• {_safe(item)}" for item in uncertainties)
    else:
        uncertainty_text = "• Non vérifié : aucun autre élément ne peut être confirmé ici."
    sections.append("<b>Incertitudes</b>\n" + uncertainty_text)

    if action:
        vehicle = _safe(action.get("vehicle_id") or "Non précisé")
        order_title = _safe(action.get("title") or "Non précisé")
        description = _safe(action.get("description") or "Non précisée")
        sections.append(
            "<b>Action proposée</b>\n"
            f"• Véhicule : {vehicle}\n"
            f"• Titre : {order_title}\n"
            f"• Description : {description}"
        )
    return "\n\n".join(sections)


def _action_from_response(data: dict) -> dict | None:
    action = data.get("proposed_action")
    if not isinstance(action, dict) or not any(
        action.get(key) for key in ("vehicle_id", "title", "description")
    ):
        action = data.get("proposed_order")
    return action if isinstance(action, dict) and action else None


def _error_message(exc: Exception) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "⏳ Le délai de réponse est dépassé. Réessayez dans un instant."
    if isinstance(exc, httpx.ConnectError):
        return "🔌 Le service est momentanément indisponible. Réessayez plus tard."
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code in (401, 403):
            return "⛔ Accès refusé."
        if exc.response.status_code >= 500:
            return "🔌 Le service est momentanément indisponible. Réessayez plus tard."
    return "❌ La demande n’a pas pu être traitée. Vérifiez-la et réessayez."


def handle_update(update: dict) -> None:
    callback = update.get("callback_query")
    if callback:
        callback_id = callback.get("id", "")
        message = callback.get("message") or {}
        chat_id = message.get("chat", {}).get("id")
        try:
            user = callback.get("from") or {}
            identity = _identity(user.get("id"))
            data = str(callback.get("data") or "")
            prefix, separator, request_id = data.partition(":")
            pending = PENDING.get(request_id) if separator else None
            if identity is None:
                if chat_id:
                    _send(chat_id, "⛔ Accès refusé. Contactez votre responsable pour être autorisé.")
                return
            if not pending:
                if chat_id:
                    _send(chat_id, "Cette action a expiré ou n’est plus disponible.")
                return
            if (identity[0] != pending["user_id"]
                    or chat_id != pending["chat_id"]):
                if chat_id:
                    _send(chat_id, "⛔ Seule la personne ayant demandé cet ordre peut agir.")
                return
            if prefix == "approve":
                result = _approve_api(pending["order"], identity, request_id)
                if result.get("ok"):
                    PENDING.pop(request_id, None)
                    order = result.get("order") or {}
                    order_id = _safe(order.get("order_id") or "créé")
                    _send(chat_id, f"✅ Ordre approuvé : {order_id}")
                else:
                    _send(chat_id, "❌ L’approbation de l’ordre a été refusée.")
            elif prefix == "refuse":
                PENDING.pop(request_id, None)
                _send(chat_id, "❌ Ordre refusé. Aucune création n’a été demandée.")
            else:
                _send(chat_id, "Cette action a expiré ou n’est plus disponible.")
        except Exception as exc:  # noqa: BLE001
            if chat_id:
                _send(chat_id, _error_message(exc))
        finally:
            _tg("answerCallbackQuery", callback_query_id=callback_id)
        return

    message = update.get("message") or {}
    chat_id = (message.get("chat") or {}).get("id")
    if not chat_id:
        return
    sender = message.get("from") or {}
    identity = _identity(sender.get("id"))
    if identity is None:
        _send(chat_id, "⛔ Accès refusé. Contactez votre responsable pour être autorisé.")
        return

    text = str(message.get("text") or "")
    command = (
        text.split(maxsplit=1)[0].split("@", 1)[0].lower()
        if text.startswith("/") and not message.get("photo")
        else ""
    )
    if command in ("/start", "/aide"):
        _send(
            chat_id,
            "Bonjour ! Posez une question sur un document, envoyez une photo avec une légende, "
            "un message vocal, ou consultez l'historique d'un véhicule.\n"
            "Exemples : « Comment tester la sonde lambda ? », « Analyse cette photo », "
            "« /historique VEH-2000 ».",
        )
        return
    if command == "/historique":
        parts = text.split()
        if len(parts) != 2 or not re.fullmatch(r"[A-Za-z0-9_-]+", parts[1]):
            _send(chat_id, "Utilisation : /historique VEH-2000")
            return
        vehicle_id = parts[1]
        waiting = _send(chat_id, "🔎 Analyse en cours…")
        try:
            result = _ask_api(
                f"Donne-moi l'historique des interventions du véhicule {vehicle_id}.",
                identity)
            _replace_waiting(
                chat_id, waiting.get("message_id"), _format_answer(result))
        except Exception as exc:  # noqa: BLE001
            _replace_waiting(chat_id, waiting.get("message_id"), _error_message(exc))
        return
    if command:
        _send(chat_id, "Commande inconnue. Utilisez /aide pour voir les exemples.")
        return

    photo = message.get("photo") or []
    voice = message.get("voice") or message.get("audio")
    caption = str(message.get("caption") or text or "").strip()
    if not caption and not photo and not voice:
        _send(chat_id, "Envoyez une question ou une photo à analyser, ou un message vocal.")
        return

    question = caption
    if voice:
        voice_path = None
        try:
            voice_path = _download_voice(voice)
            question = avatar.transcribe_voice(voice_path).strip()
            if not question:
                raise ValueError("La transcription est vide.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Échec de la transcription vocale (%s).",
                           type(exc).__name__)
            _send(chat_id, "Je n’ai pas pu transcrire ce vocal. Merci de le répéter.")
            return
        finally:
            if voice_path is not None:
                try:
                    voice_path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Échec du nettoyage vocal (%s).",
                                   type(exc).__name__)
        _send(chat_id, f"<b>Transcription</b>\n{_safe(question)}")

    waiting = _send(chat_id, "🔎 Analyse en cours…")
    try:
        image_b64 = _download_photo(photo) if photo else None
        question = question or "Que faut-il analyser sur cette image ?"
        result = _ask_api(question, identity, image_b64)
        action = _action_from_response(result)
        keyboard = None
        if action is not None:
            request_id = secrets.token_urlsafe(12)
            PENDING[request_id] = {
                "user_id": identity[0],
                "chat_id": chat_id,
                "order": action,
            }
            keyboard = {
                "inline_keyboard": [[
                    {"text": "✅ Approuver", "callback_data": f"approve:{request_id}"},
                    {"text": "❌ Refuser", "callback_data": f"refuse:{request_id}"},
                ]]
            }
        _replace_waiting(
            chat_id,
            waiting.get("message_id"),
            _format_answer(result, action),
            keyboard,
        )
        _send_voyant(chat_id, question)
        _send_avatar(chat_id, result, action)
    except Exception as exc:  # noqa: BLE001
        _replace_waiting(chat_id, waiting.get("message_id"), _error_message(exc))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    if not TOKEN:
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant")
    logger.info("Bot Telegram démarré (API=%s)", API)
    if not os.getenv("MAINTIDOC_API_SERVICE_TOKEN"):
        logger.warning("MAINTIDOC_API_SERVICE_TOKEN absent : les appels API seront refusés (401).")
    if not _allowed_users():
        logger.warning("TELEGRAM_ALLOWED_USERS vide : tout utilisateur sera refusé.")
    offset = 0
    while True:
        try:
            updates = _tg("getUpdates", offset=offset, timeout=30)
            for update in updates if isinstance(updates, list) else []:
                offset = max(offset, update.get("update_id", 0) + 1)
                try:
                    handle_update(update)
                except Exception:  # noqa: BLE001
                    logger.warning("Échec du traitement d’une mise à jour Telegram.")
        except Exception:  # noqa: BLE001
            logger.warning("API Telegram indisponible, nouvelle tentative dans 5 s.")
            time.sleep(5)


if __name__ == "__main__":
    main()
