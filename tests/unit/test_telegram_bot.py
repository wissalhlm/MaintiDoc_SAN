"""Tests Phase 4 — Bot Telegram multimodal.

Couvre : whitelist, texte, photo, citations, /historique, boutons
Approuver/Refuser, identité de l'approbateur, anti double-validation,
callbacks falsifiés, erreurs API/Telegram.
"""
from __future__ import annotations

import base64
from html.parser import HTMLParser
from pathlib import Path

import httpx
import pytest

from src.telegram import bot


@pytest.fixture(autouse=True)
def clear_pending_actions():
    bot.PENDING.clear()
    yield
    bot.PENDING.clear()


@pytest.fixture(autouse=True)
def whitelist(monkeypatch):
    monkeypatch.setenv(
        "TELEGRAM_ALLOWED_USERS", "17:alice,18:bob,19:carol")


@pytest.fixture(autouse=True)
def stub_tg(monkeypatch):
    """Évite tout appel réseau Telegram ; les tests peuvent le remplacer."""
    monkeypatch.setattr(
        bot, "_tg",
        lambda method, **params: {"message_id": 5, "file_path": "photos/f.jpg"})


class _TagBalanceParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)

    def handle_endtag(self, tag):
        assert self.tags
        assert self.tags.pop() == tag


def _message(user_id=17, text="Question?", **extra):
    msg = {
        "chat": {"id": 101},
        "from": {"id": user_id},
        "text": text,
    }
    msg.update(extra)
    return {"message": msg}


def _photo_message(user_id=17, caption="Analyse cette image."):
    return _message(
        user_id=user_id, text="",
        photo=[{"file_id": "small"}, {"file_id": "large"}],
        caption=caption,
    )


def _callback(user_id, data, chat_id=101, callback_id="cb-1"):
    return {
        "callback_query": {
            "id": callback_id,
            "from": {"id": user_id},
            "message": {"chat": {"id": chat_id}},
            "data": data,
        }
    }


# ------------------------------------------------------------- formatage ----
def test_answer_formatting_covers_all_statuses():
    expected = {
        "answered": "✅ Réponse",
        "clarification_needed": "❓ Clarification nécessaire",
        "insufficient_evidence": "⚠️ Preuves insuffisantes",
    }
    for status, title in expected.items():
        formatted = bot._format_answer({"status": status, "answer": "Procéder au contrôle."})
        assert title in formatted
        assert "<b>Réponse</b>" in formatted
        assert "<b>Incertitudes</b>" in formatted
        assert "<b>Sources</b>" not in formatted


def test_answer_formatting_escapes_model_documents_and_unclosed_tags():
    formatted = bot._format_answer({
        "status": "answered",
        "answer": "<script>alert(1)</script> <b>non fermé\n**étape suivante**",
        "citations": [{"document_title": "<img src=x>", "page": 8}],
        "uncertainties": ["<iframe>contenu"],
    })

    assert "<script>" not in formatted
    assert "<img " not in formatted
    assert "<iframe>" not in formatted
    assert "&lt;script&gt;" in formatted
    assert "&lt;b&gt;non fermé" in formatted
    assert "**" not in formatted
    assert "étape suivante" in formatted
    parser = _TagBalanceParser()
    parser.feed(formatted)
    assert parser.tags == []


def test_answer_formatting_includes_citations_and_safety():
    formatted = bot._format_answer({
        "status": "answered",
        "answer": "Remplacez le ballast xénon.",
        "citations": [{"document_title": "Sonde lambda", "page": 3}],
        "uncertainties": ["Couple de serrage non vérifié."],
    })
    assert "<b>Sources</b>" in formatted
    assert "Sonde lambda" in formatted and "p. 3" in formatted
    assert "Haute tension" in formatted  # avertissement sécurité xénon


def test_long_message_is_split_without_broken_html(monkeypatch):
    sent = []
    monkeypatch.setattr(bot, "_tg", lambda method, **params: sent.append(params) or {})

    bot._send(101, "<b>" + ("texte & contenu " * 500) + "</b>")

    assert len(sent) > 1
    assert all(len(item["text"]) <= 4096 for item in sent)
    for item in sent:
        parser = _TagBalanceParser()
        parser.feed(item["text"])
        assert parser.tags == []


# --------------------------------------------------------------- whitelist --
def test_identity_whitelist():
    assert bot._identity(17) == ("17", "alice")
    assert bot._identity(999) is None
    assert bot._identity(None) is None


def test_unauthorized_user_is_refused_without_calling_api(monkeypatch):
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})
    monkeypatch.setattr(bot, "_ask_api", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("API ne doit pas être appelée")
    ))

    bot.handle_update(_message(user_id=999))

    assert any("Accès refusé" in message for message in sent)


# ------------------------------------------------------------------ texte ---
def test_text_question_calls_api_and_formats(monkeypatch):
    calls = []
    displays = []
    monkeypatch.setattr(bot, "_tg", lambda method, **params: {"message_id": 5})
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))
    monkeypatch.setattr(bot, "_ask_api", lambda *args, **kwargs: calls.append(args) or {
        "status": "answered",
        "answer": "Contrôlez la sonde.",
        "citations": [{"document_title": "Doc A", "page": 2}],
        "uncertainties": [],
    })

    bot.handle_update(_message(user_id=17, text="Comment tester la sonde lambda ?"))

    assert calls and calls[0][0] == "Comment tester la sonde lambda ?"
    assert calls[0][1] == ("17", "alice")
    formatted = displays[0][2]
    assert "Contrôlez la sonde" in formatted
    assert "Doc A" in formatted


def test_empty_message_prompts(monkeypatch):
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})
    monkeypatch.setattr(bot, "_identity", lambda uid: ("17", "alice"))

    bot.handle_update({"message": {"chat": {"id": 101}, "from": {"id": 17}}})

    assert any("question ou une photo" in m for m in sent)


# ------------------------------------------------------------------ photo ---
def test_photo_is_downloaded_and_sent_as_base64(monkeypatch):
    calls = []
    displays = []
    tg_calls = []

    def fake_tg(method, **params):
        tg_calls.append((method, params))
        if method == "getFile":
            return {"file_path": "photos/file_1.jpg"}
        return {"message_id": 5}

    class FakeResponse:
        content = b"\xff\xd8\xffjpegbytes"

        def raise_for_status(self):
            pass

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, url):
            assert "file_1.jpg" in url
            return FakeResponse()

    monkeypatch.setattr(bot, "_tg", fake_tg)
    monkeypatch.setattr(bot.httpx, "Client", FakeClient)
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))

    def fake_ask(question, identity, image_b64=None):
        calls.append((question, identity, image_b64))
        return {"status": "answered", "answer": "Photo analysée.", "citations": []}

    monkeypatch.setattr(bot, "_ask_api", fake_ask)

    bot.handle_update(_photo_message(caption="Quel est cet élément ?"))

    assert calls, "API non appelée"
    question, identity, image_b64 = calls[0]
    assert question == "Quel est cet élément ?"
    assert identity == ("17", "alice")
    assert image_b64 == base64.b64encode(b"\xff\xd8\xffjpegbytes").decode("ascii")
    assert any(m == "getFile" for m, _ in tg_calls)


def test_photo_without_caption_uses_default_question(monkeypatch):
    calls = []
    monkeypatch.setattr(bot, "_tg", lambda method, **params: {"file_path": "p.jpg"})
    monkeypatch.setattr(bot, "_download_photo", lambda photo: "aGVsbG8=")
    monkeypatch.setattr(bot, "_replace_waiting", lambda *a, **kw: None)
    monkeypatch.setattr(bot, "_ask_api",
                        lambda q, i, img=None: calls.append(q) or {"status": "answered", "answer": "ok"})

    bot.handle_update(_photo_message(caption=""))

    assert calls and "image" in calls[0].lower()


# -------------------------------------------------------------- historique --
def test_historique_command_routes_through_ask(monkeypatch):
    calls = []
    displays = []
    monkeypatch.setattr(bot, "_tg", lambda method, **params: {"message_id": 5})
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))
    monkeypatch.setattr(bot, "_ask_api", lambda *args, **kwargs: calls.append(args) or {
        "status": "answered", "answer": "Historique : vidange le 12/03.", "citations": []})

    bot.handle_update(_message(user_id=17, text="/historique VEH-2000"))

    assert "VEH-2000" in calls[0][0]
    assert calls[0][1] == ("17", "alice")


def test_historique_invalid_usage(monkeypatch):
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(user_id=17, text="/historique"))
    bot.handle_update(_message(user_id=17, text="/historique VEH-1; DROP"))

    assert sum("Utilisation" in m for m in sent) == 2


# ------------------------------------------------------- approbation ------
def _ask_with_action(monkeypatch):
    displays = []
    monkeypatch.setattr(bot, "_tg", lambda method, **params: {"message_id": 5})
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))
    monkeypatch.setattr(bot, "_ask_api", lambda *args, **kwargs: {
        "status": "answered",
        "answer": "Ordre proposé.",
        "proposed_action": {
            "vehicle_id": "VEH-2000",
            "title": "Contrôle",
            "description": "Inspecter le capteur.",
        },
    })
    return displays


def test_approve_button_only_for_requesting_user(monkeypatch):
    api_calls = []
    displays = _ask_with_action(monkeypatch)
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *args, **kwargs: api_calls.append(args) or {"ok": True})
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(user_id=17))
    request_id = next(iter(bot.PENDING))
    assert bot.PENDING[request_id]["user_id"] == "17"
    keyboard = displays[0][3]["inline_keyboard"][0]
    assert [b["text"] for b in keyboard] == ["✅ Approuver", "❌ Refuser"]

    # Un autre utilisateur whitelisté ne peut pas approuver à la place.
    bot.handle_update(_callback(18, f"approve:{request_id}"))
    assert api_calls == []
    assert any("Seule la personne" in m for m in sent)
    assert request_id in bot.PENDING


def test_requester_can_approve_and_pending_is_consumed(monkeypatch):
    api_calls = []
    _ask_with_action(monkeypatch)
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *args, **kwargs: api_calls.append(args) or {
                            "ok": True, "order": {"order_id": "RO-1"}})
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(user_id=17))
    request_id = next(iter(bot.PENDING))
    bot.handle_update(_callback(17, f"approve:{request_id}"))

    assert len(api_calls) == 1
    order, identity, rid = api_calls[0]
    assert order["vehicle_id"] == "VEH-2000"
    assert identity == ("17", "alice")
    assert rid == request_id
    assert request_id not in bot.PENDING  # anti double-validation
    assert any("RO-1" in m for m in sent)


def test_refuse_consumes_pending_without_api_call(monkeypatch):
    api_calls = []
    _ask_with_action(monkeypatch)
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *args, **kwargs: api_calls.append(args))
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(user_id=17))
    request_id = next(iter(bot.PENDING))
    bot.handle_update(_callback(17, f"refuse:{request_id}"))

    assert api_calls == []
    assert request_id not in bot.PENDING
    assert any("refusé" in m.lower() for m in sent)


def test_callback_falsified_unknown_request_refused(monkeypatch):
    sent = []
    api_calls = []
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *args, **kwargs: api_calls.append(args))
    monkeypatch.setattr(bot, "_send",
                        lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_callback(17, "approve:inexistant"))

    assert api_calls == []
    assert any("expiré" in m for m in sent)


def test_callback_from_non_whitelisted_user_refused(monkeypatch):
    api_calls = []
    _ask_with_action(monkeypatch)
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *args, **kwargs: api_calls.append(args))
    monkeypatch.setattr(bot, "_send", lambda *a, **kw: {})

    bot.handle_update(_message(user_id=17))
    request_id = next(iter(bot.PENDING))
    bot.handle_update(_callback(999, f"approve:{request_id}"))

    assert api_calls == []
    assert request_id in bot.PENDING


def test_callback_wrong_chat_refused(monkeypatch):
    api_calls = []
    _ask_with_action(monkeypatch)
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *args, **kwargs: api_calls.append(args))
    monkeypatch.setattr(bot, "_send", lambda *a, **kw: {})

    bot.handle_update(_message(user_id=17))
    request_id = next(iter(bot.PENDING))
    # Même utilisateur Telegram mais depuis un autre chat.
    bot.handle_update(_callback(17, f"approve:{request_id}", chat_id=999))

    assert api_calls == []
    assert request_id in bot.PENDING


def test_approve_api_failure_keeps_pending_and_reports(monkeypatch):
    _ask_with_action(monkeypatch)
    monkeypatch.setattr(bot, "_approve_api",
                        lambda *a, **kw: {"ok": False, "error": "Permission refusée"})
    sent = []
    monkeypatch.setattr(bot, "_send", lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(user_id=17))
    request_id = next(iter(bot.PENDING))
    bot.handle_update(_callback(17, f"approve:{request_id}"))

    assert request_id in bot.PENDING
    assert any("refusée" in m for m in sent)


# ------------------------------------------------------------------ erreurs -
def test_api_timeout_shows_friendly_error(monkeypatch):
    monkeypatch.setattr(bot, "_tg", lambda method, **params: {"message_id": 5})
    displays = []
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))

    def timeout_ask(*a, **kw):
        raise httpx.TimeoutException("timeout")

    monkeypatch.setattr(bot, "_ask_api", timeout_ask)

    bot.handle_update(_message(user_id=17, text="Question ?"))

    assert "délai" in displays[0][2]


def test_api_403_shows_access_denied(monkeypatch):
    monkeypatch.setattr(bot, "_tg", lambda method, **params: {"message_id": 5})
    displays = []
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))

    def forbidden(*a, **kw):
        req = httpx.Request("POST", "http://api/v1/ask")
        resp = httpx.Response(403, request=req)
        raise httpx.HTTPStatusError("forbidden", request=req, response=resp)

    monkeypatch.setattr(bot, "_ask_api", forbidden)

    bot.handle_update(_message(user_id=17, text="Question ?"))

    assert "Accès refusé" in displays[0][2]


def test_api_headers_use_service_token_and_username(monkeypatch):
    seen = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "answered", "answer": "ok"}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def post(self, url, json=None, headers=None):
            seen["url"] = url
            seen["json"] = json
            seen["headers"] = headers
            return FakeResponse()

    monkeypatch.setenv("MAINTIDOC_API_SERVICE_TOKEN", "svc-secret")
    monkeypatch.setattr(bot.httpx, "Client", FakeClient)

    bot._ask_api("Question ?", ("17", "alice"))

    assert seen["url"].endswith("/v1/ask")
    assert seen["json"]["question"] == "Question ?"
    assert "user_id" not in seen["json"] and "roles" not in seen["json"]
    assert seen["headers"]["X-Service-Token"] == "svc-secret"
    assert seen["headers"]["X-On-Behalf-Of"] == "alice"
    assert seen["json"]["conversation_id"] == "tg-17"


# -------------------------------------------------------- vocal et avatar ---
def test_unauthorized_voice_is_refused_before_download(monkeypatch):
    sent = []

    def forbidden_download(_voice):
        raise AssertionError("Le vocal ne doit pas être téléchargé.")

    monkeypatch.setattr(bot, "_download_voice", forbidden_download)
    monkeypatch.setattr(bot, "_send",
                        lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(user_id=999, text="",
                                voice={"file_id": "private-voice"}))

    assert any("Accès refusé" in text for text in sent)


def test_voice_is_transcribed_displayed_answered_then_sent_as_video(
        monkeypatch, tmp_path):
    events = []
    voice_path = tmp_path / "voice.ogg"
    voice_path.write_bytes(b"telegram audio")
    video_path = tmp_path / "avatar.mp4"
    video_path.write_bytes(b"video")

    monkeypatch.setattr(bot, "_download_voice",
                        lambda voice: events.append(("download", voice["file_id"]))
                        or voice_path)
    monkeypatch.setattr(
        bot.avatar, "transcribe_voice",
        lambda path: events.append(("transcribe", Path(path).read_bytes()))
        or "Comment contrôler le freinage ?")
    monkeypatch.setattr(
        bot, "_send",
        lambda chat_id, text, **kwargs: events.append(("send", text))
        or {"message_id": 5})
    monkeypatch.setattr(
        bot, "_ask_api",
        lambda question, identity, image=None: events.append(("ask", question))
        or {"status": "answered", "answer": "Contrôlez les plaquettes."})
    monkeypatch.setattr(
        bot, "_replace_waiting",
        lambda chat_id, message_id, text, reply_markup=None:
        events.append(("written", text)))
    monkeypatch.setattr(
        bot.avatar, "create_avatar_video",
        lambda text: events.append(("synthesize", text)) or video_path)
    monkeypatch.setattr(
        bot, "_send_video",
        lambda chat_id, path: events.append(("video", Path(path).read_bytes()))
        or {})

    bot.handle_update(_message(
        user_id=17, text="", voice={"file_id": "voice-1"}))

    transcript_index = next(i for i, event in enumerate(events)
                            if event[0] == "send" and "Transcription" in event[1])
    written_index = next(i for i, event in enumerate(events)
                         if event[0] == "written")
    video_index = next(i for i, event in enumerate(events)
                       if event[0] == "video")
    assert transcript_index < written_index < video_index
    assert ("ask", "Comment contrôler le freinage ?") in events
    assert not voice_path.exists()
    assert not video_path.exists()


def test_failed_transcription_requests_repeat_and_skips_api(monkeypatch, tmp_path):
    sent = []
    voice_path = tmp_path / "voice.ogg"
    voice_path.write_bytes(b"audio")
    monkeypatch.setattr(bot, "_download_voice", lambda voice: voice_path)
    monkeypatch.setattr(
        bot.avatar, "transcribe_voice",
        lambda _path: (_ for _ in ()).throw(RuntimeError("transcription indisponible")))
    monkeypatch.setattr(bot, "_ask_api",
                        lambda *args, **kwargs: pytest.fail("L’API ne doit pas être appelée."))
    monkeypatch.setattr(bot, "_send",
                        lambda chat_id, text, **kwargs: sent.append(text) or {})

    bot.handle_update(_message(
        user_id=17, text="", audio={"file_id": "audio-1"}))

    assert any("répéter" in text for text in sent)
    assert not voice_path.exists()


def test_video_upload_uses_multipart_send_video(monkeypatch, tmp_path):
    seen = {}
    video = tmp_path / "answer.mp4"
    video.write_bytes(b"mp4 content")

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"ok": True, "result": {"message_id": 77}}

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, url, data=None, files=None):
            seen["url"] = url
            seen["data"] = data
            seen["filename"], file_handle, seen["content_type"] = files["video"]
            seen["content"] = file_handle.read()
            return FakeResponse()

    monkeypatch.setattr(bot.httpx, "Client", FakeClient)
    result = bot._send_video(101, video)

    assert seen["url"].endswith("/sendVideo")
    assert seen["data"] == {"chat_id": "101"}
    assert seen["filename"] == "answer.mp4"
    assert seen["content_type"] == "video/mp4"
    assert seen["content"] == b"mp4 content"
    assert result["message_id"] == 77


def test_avatar_failure_does_not_replace_written_answer(monkeypatch):
    displays = []
    monkeypatch.setattr(bot, "_send", lambda *args, **kwargs: {"message_id": 5})
    monkeypatch.setattr(bot, "_replace_waiting",
                        lambda *args, **kwargs: displays.append(args))
    monkeypatch.setattr(bot, "_ask_api", lambda *args, **kwargs: {
        "status": "answered", "answer": "Vérifiez le niveau d’huile."})
    monkeypatch.setattr(
        bot.avatar, "create_avatar_video",
        lambda _text: (_ for _ in ()).throw(RuntimeError("Piper absent")))

    bot.handle_update(_message(user_id=17, text="Vérifier l’huile ?"))

    assert len(displays) == 1
    assert "Vérifiez le niveau d’huile" in displays[0][2]
