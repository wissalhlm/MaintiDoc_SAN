from __future__ import annotations

from collections import OrderedDict
import io
import json
import logging
import math
import re
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import ValidationError

from config.settings import Settings, get_settings
from src.common.exceptions import LLMError
from src.common.models import AnswerStatus, Citation, GeneratedAnswer, SearchCandidate, enum_value
from config.domain import get_system_prompt
from src.llm.ollama_client import OllamaService
from src.llm.prompt_templates import ANSWER_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from src.utils.helpers import resolve_asset_path, tokenize, truncate_text

logger = logging.getLogger(__name__)

_REF_RE = re.compile(r"[A-Z0-9]+(?:-[A-Za-z0-9]+)+:p\d+:[A-Za-z0-9_\-]+")
_VISION_REQUEST_RE = re.compile(
    r"\b(ocr|analyse(?:r)?\s+l['’]?image|décris|decris|description\s+d['’]?une?\s+image|"
    r"que\s+vois|qu['’]est-ce\s+que\s+tu\s+vois|photo|capture|screenshot|"
    r"image\s+(?:de|du|de\s+la|jointe)|visuel(?:le)?s?\s+(?:analyse|inspection|détail|detail))\b",
    re.IGNORECASE,
)


def _candidate_ref(candidate: SearchCandidate) -> str:
    return f"{candidate.document_id}:p{candidate.page}:{candidate.evidence_id}"


def _clean_citation_text(raw: object) -> str:
    if isinstance(raw, dict):
        raw = raw.get("ref") or raw.get("id") or raw.get("citation") or ""
    text = str(raw or "").strip()
    text = re.sub(r"^\[?SOURCE\s+", "", text, flags=re.IGNORECASE)
    text = text.replace("]", "").strip()
    return text


def normalize_citations(raw_citations: Iterable[object], candidates: Sequence[SearchCandidate]) -> tuple[list[Citation], list[str]]:
    """Ne conserve que les citations correspondant à des preuves réellement fournies."""
    allowed_refs = {_candidate_ref(c): c for c in candidates}
    by_element = {c.evidence_id: c for c in candidates}
    by_figure = {c.figure_id: c for c in candidates if c.figure_id}
    citations: list[Citation] = []
    invalid: list[str] = []
    seen: set[str] = set()

    for raw in raw_citations or []:
        text = _clean_citation_text(raw)
        if not text:
            continue
        match = _REF_RE.search(text)
        candidate = None
        if match:
            ref = match.group(0)
            candidate = allowed_refs.get(ref)
        if candidate is None:
            # Tolère une référence exacte contenue dans le texte ou un élément/figure seul.
            for ref, cand in allowed_refs.items():
                if text == ref or ref in text:
                    candidate = cand
                    break
        if candidate is None:
            candidate = by_element.get(text) or by_figure.get(text.upper())
        if candidate is None:
            for element_id, cand in by_element.items():
                if element_id in text:
                    candidate = cand
                    break
        if candidate is None:
            invalid.append(text)
            continue
        ref = _candidate_ref(candidate)
        if ref in seen:
            continue
        seen.add(ref)
        citations.append(Citation(
            ref=ref,
            document_id=candidate.document_id,
            page=candidate.page,
            element_id=candidate.evidence_id,
            type=enum_value(candidate.type),
            valid=True,
        ))
    return citations, invalid


class ResponseGenerator:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        # Le prompt système vient de config/domain.yaml (prompts.system) ;
        # repli sur le gabarit embarqué si la config est absente ou vide.
        domain_prompt = ""
        try:
            domain_prompt = get_system_prompt(getattr(self.settings, "domain_config_path", None))
        except Exception:
            domain_prompt = ""
        self.system_prompt = domain_prompt.strip() or SYSTEM_PROMPT
        self.llm = OllamaService(self.settings)
        self.vision_llm = (
            OllamaService(
                self.settings,
                model=self.settings.vision_llm_model,
                num_ctx=self.settings.vision_llm_num_ctx,
                num_predict=self.settings.vision_llm_num_predict,
            )
            if getattr(self.settings, "vision_llm_enabled", True)
            else None
        )
        self._answer_cache: OrderedDict[tuple, GeneratedAnswer] = OrderedDict()
        self._answer_cache_limit = max(0, int(getattr(self.settings, "answer_cache_size", 64)))

    @staticmethod
    def _explicit_vision_question(question: str) -> bool:
        return bool(_VISION_REQUEST_RE.search(question or ""))

    def _evidence_blocks(self, candidates: Sequence[SearchCandidate], attach_images: bool = True,
                         max_chars: int | None = None) -> list[str]:
        budget = self.settings.max_context_chars if max_chars is None else max_chars
        text_count = sum(1 for c in candidates if enum_value(c.type) != "image")
        item_cap = max(240, min(1600, budget // max(1, text_count))) if text_count else 0
        blocks = []
        for c in candidates:
            ref = _candidate_ref(c)
            if enum_value(c.type) == "image":
                figure = f" | figure {c.figure_id}" if c.figure_id else ""
                suffix = "(image jointe)" if attach_images else "(image non jointe ; cite via la référence/figure)"
                blocks.append(f"[SOURCE {ref} | image originale{figure} | page {c.page}] {suffix}")
            else:
                content = truncate_text(c.content, item_cap or budget)
                blocks.append(f"[SOURCE {ref} | {enum_value(c.type)} | page {c.page}]\n{content}")
        return blocks

    @staticmethod
    def _compress_image_bytes(data: bytes, max_px: int, quality: int) -> bytes:
        if not data:
            return data
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(data))
            img.load()
            if img.mode in {"RGBA", "LA", "P"}:
                rgba = img.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                img = background
            else:
                img = img.convert("RGB")
            if max(img.size) > max_px:
                img.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=quality, optimize=True)
            return buffer.getvalue()
        except Exception:
            return data

    def _prepare_image(self, data: bytes) -> bytes:
        return self._compress_image_bytes(
            data,
            max_px=self.settings.vision_image_max_px,
            quality=self.settings.vision_image_quality,
        )

    def _estimate_prompt_tokens(self, messages: Sequence[dict[str, object]], image_count: int = 0) -> int:
        text = "\n".join(str(m.get("content") or "") for m in messages)
        text += json.dumps(ANSWER_SCHEMA, ensure_ascii=False)
        tokens = math.ceil(len(text) / 3)
        return tokens + image_count * self.settings.vision_image_token_estimate

    @staticmethod
    def _coerce_answer(parsed: object, raw: str) -> GeneratedAnswer | None:
        """Tente de récupérer une réponse JSON valide mais hors schéma ANSWER_SCHEMA.

        Certains modèles VL renvoient un objet JSON d'extraction au lieu du schéma
        attendu. On conserve le contenu en needs_clarification plutôt que d'échouer.
        """
        if not isinstance(parsed, dict):
            return None
        status_raw = str(parsed.get("status") or "").strip().lower()
        try:
            status = AnswerStatus(status_raw)
        except ValueError:
            status = AnswerStatus.NEEDS_CLARIFICATION
        answer_text = parsed.get("answer")
        if not isinstance(answer_text, str) or not answer_text.strip():
            # Cherche une valeur texte longue exploitable, sinon sérialise l'objet.
            candidates_text = [
                v for v in parsed.values()
                if isinstance(v, str) and len(v.strip()) > 40
            ]
            answer_text = max(candidates_text, key=len) if candidates_text else json.dumps(
                parsed, ensure_ascii=False, indent=2
            )
        uncertainties = parsed.get("uncertainties")
        uncertainties = [str(u) for u in uncertainties] if isinstance(uncertainties, list) else []
        uncertainties.append("Le modèle n'a pas respecté le schéma de réponse attendu ; contenu repris tel quel.")
        clarification = parsed.get("clarification_question")
        return GeneratedAnswer(
            status=status,
            answer=answer_text.strip(),
            citations=[],
            uncertainties=uncertainties,
            clarification_question=clarification if isinstance(clarification, str) else None,
            raw_response=raw,
        )

    def _image_bytes(self, candidates: Sequence[SearchCandidate]) -> list[bytes]:
        images = []
        for c in candidates:
            if enum_value(c.type) != "image":
                continue
            path = resolve_asset_path(c.image_path or c.image_relpath, self.settings.storage_dir)
            if path and path.exists():
                images.append(path.read_bytes())
        return images[: self.settings.max_context_images]

    def _extractive_fallback(self, question: str, candidates: Sequence[SearchCandidate],
                             operational_context: str | None) -> GeneratedAnswer:
        """Réponse de repli sans LLM : extrait les phrases les plus pertinentes."""
        q_tokens = set(tokenize(question))
        scored: list[tuple[float, SearchCandidate, str]] = []
        for c in candidates:
            if enum_value(c.type) == "image" or not c.content:
                continue
            for seg in re.split(r"\n+|(?<=[.!?])\s+", c.content):
                seg = seg.strip()
                if len(seg) < 18:
                    continue
                overlap = len(q_tokens & set(tokenize(seg))) / max(len(q_tokens), 1)
                code_bonus = 0.25 if any("-" in t and t in tokenize(seg) for t in q_tokens) else 0.0
                scored.append((overlap + code_bonus, c, seg))
        scored.sort(key=lambda x: -x[0])
        top = [s for s in scored if s[0] > 0][:3]
        if not top:
            answer = "Aucune preuve suffisamment pertinente dans la documentation automobile pour répondre avec certitude."
            return GeneratedAnswer(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE, answer=answer,
                uncertainties=["Preuves insuffisantes : abstention (mode extractif local)."],
            )
        citations, _ = normalize_citations(
            [{"ref": _candidate_ref(c)} for _, c, _ in top], list(candidates)
        )
        answer = "\n".join(f"- {seg}" for _, _, seg in top)
        uncertainties = ["Réponse extractive locale (LLM indisponible) : vérifiez les citations humainement."]
        if operational_context:
            uncertainties.append("Des données opérationnelles MCP étaient disponibles mais non exploitées en mode extractif.")
        return GeneratedAnswer(
            status=AnswerStatus.ANSWERED if citations else AnswerStatus.INSUFFICIENT_EVIDENCE,
            answer=answer, citations=citations, uncertainties=uncertainties,
        )

    def generate(self, question: str, selected: Sequence[SearchCandidate],
                 operational_context: str | None = None, prefer_vision: bool = False,
                 user_images: Sequence[bytes] | None = None) -> GeneratedAnswer:
        user_image_bytes = [self._prepare_image(bytes(img)) for img in (user_images or []) if img][:1]
        if not selected and not operational_context and not user_image_bytes:
            return GeneratedAnswer(status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                                   answer="Aucune preuve documentaire pertinente n'a été récupérée.",
                                   uncertainties=["Le corpus ne contient pas d'information suffisante."])

        candidates = list(selected)
        wants_vision = bool(prefer_vision) or self._explicit_vision_question(question) or bool(user_image_bytes)
        manual_image_bytes = [self._prepare_image(img) for img in self._image_bytes(candidates)] if wants_vision else []

        service = self.llm
        attach_images = False
        service_verified = False
        if wants_vision and (user_image_bytes or manual_image_bytes) and self.vision_llm is not None and self.vision_llm.is_available():
            service = self.vision_llm
            attach_images = True
            service_verified = True

        if not service_verified and not service.is_available():
            # Repli extractif local : réponse déterministe construite depuis les
            # preuves (phrases à fort recouvrement lexical), toujours citée.
            logger.warning("LLM indisponible : repli extractif local.")
            return self._extractive_fallback(question, candidates, operational_context)

        attach_user_image = attach_images and bool(user_image_bytes)
        if attach_user_image:
            images = user_image_bytes[:1]
        elif attach_images:
            images = manual_image_bytes[: self.settings.max_context_images]
        else:
            images = []

        operational_context = truncate_text(operational_context or "", self.settings.max_operational_context_chars) or None
        context_chars = self.settings.vision_max_context_chars if attach_images else self.settings.max_context_chars
        allowed_refs = [_candidate_ref(c) for c in candidates]
        cache_key = None
        if self._answer_cache_limit > 0 and not images and not operational_context and isinstance(service, OllamaService):
            cache_key = (question.strip(), tuple(allowed_refs), bool(attach_images), getattr(service, "model", ""))
            cached = self._answer_cache.get(cache_key)
            if cached is not None:
                self._answer_cache.move_to_end(cache_key)
                return cached.model_copy(deep=True)
        messages: list[dict[str, object]] = []
        prompt_tokens = 0
        for _ in range(4):
            blocks = self._evidence_blocks(candidates, attach_images=attach_images, max_chars=context_chars)
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": build_user_prompt(
                    question, blocks, allowed_refs,
                    operational_context=operational_context,
                    has_user_image=attach_user_image,
                )},
            ]
            prompt_tokens = self._estimate_prompt_tokens(messages, image_count=len(images))
            if prompt_tokens <= self.settings.max_prompt_tokens:
                break
            context_chars = max(800, int(context_chars * 0.7))

        parsed, raw = service.chat_json(messages, schema=ANSWER_SCHEMA, images=images)

        coerced = False
        try:
            # Les citations du modèle sont des chaînes : on les normalise après validation Pydantic.
            answer = GeneratedAnswer.model_validate({**parsed, "citations": [], "raw_response": raw})
        except ValidationError as exc:
            coerced_answer = self._coerce_answer(parsed, raw)
            if coerced_answer is None:
                raise LLMError(f"Réponse structurée invalide : {exc}") from exc
            logger.warning("Réponse LLM hors schéma (dégradée) : %s", raw[:800])
            answer = coerced_answer
            coerced = True

        citation_hints = parsed.get("citations") if isinstance(parsed, dict) else []
        if not isinstance(citation_hints, list):
            citation_hints = []
        if coerced:
            # Récupère aussi les références citées dans le texte libre de la réponse brute
            # (fréquent quand le modèle renvoie un JSON hors schéma).
            citation_hints = list(citation_hints) + _REF_RE.findall(raw)
        citations, invalid = normalize_citations(citation_hints, candidates)
        uncertainties = list(answer.uncertainties)
        if invalid:
            uncertainties.append("Certaines citations du modèle ne correspondaient pas aux preuves fournies et ont été écartées.")
        if prompt_tokens > self.settings.max_prompt_tokens:
            uncertainties.append("Le prompt a été réduit au maximum ; certaines preuves peuvent avoir été tronquées.")
        if user_image_bytes and not attach_user_image:
            uncertainties.append("L'image fournie n'a pas pu être analysée : modèle vision indisponible ou image non jointe.")
        if coerced and citations and answer.status == AnswerStatus.NEEDS_CLARIFICATION \
                and not answer.clarification_question:
            # Réponse hors schéma mais substantielle et sourcée : on la présente comme répondue.
            answer.status = AnswerStatus.ANSWERED
        if answer.status == AnswerStatus.ANSWERED and not citations:
            if user_image_bytes:
                uncertainties.append("Analyse basée sur l'image fournie par l'utilisateur ; aucune citation documentaire n'a pu être associée.")
            else:
                answer.status = AnswerStatus.INSUFFICIENT_EVIDENCE
                uncertainties.append("La réponse n'était pas accompagnée d'une citation valide ; elle n'est pas présentée comme sourcée.")
        answer.citations = citations
        answer.uncertainties = uncertainties
        if invalid:
            answer.raw_response = raw
        if cache_key is not None and answer.status != AnswerStatus.ERROR:
            self._answer_cache[cache_key] = answer.model_copy(deep=True)
            self._answer_cache.move_to_end(cache_key)
            while len(self._answer_cache) > self._answer_cache_limit:
                self._answer_cache.popitem(last=False)
        return answer
