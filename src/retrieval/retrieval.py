from __future__ import annotations

from collections import OrderedDict
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from config.domain import get_axes_config, get_diagnostic_penalties, get_retrieval_config
from config.settings import Settings, get_settings
from src.common.models import ElementType, SearchCandidate, enum_value
from src.embeddings.embeddings import EmbeddingService
from src.utils.helpers import normalize_text
from src.vectorstore.qdrant_store import QdrantStore

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9àâäéèêëîïôöùûüç_-]{2,}", re.IGNORECASE)


def _norm_ascii(text: str) -> str:
    return normalize_text(text or "").lower()


def _phrase_in_text(phrase_norm: str, text_norm: str) -> bool:
    if not phrase_norm or not text_norm:
        return False
    if " " in phrase_norm or "-" in phrase_norm:
        return phrase_norm in text_norm
    stem = phrase_norm[:-1] if phrase_norm.endswith("s") and len(phrase_norm) > 3 else phrase_norm
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(stem)}s?(?![a-z0-9])", text_norm))


def detect_axes(query: str, domain_config_path: Path | None = None) -> list[str]:
    """Détecte le ou les axes automobiles mentionnés dans la question depuis config/domain.yaml."""
    q_norm = _norm_ascii(query)
    if not q_norm:
        return []
    scores: list[tuple[int, str]] = []
    for axis in get_axes_config(domain_config_path):
        axis_id = str(axis.get("id") or "")
        keywords = axis.get("keywords") or []
        hits = 0
        for kw in keywords:
            kw_norm = _norm_ascii(str(kw))
            if _phrase_in_text(kw_norm, q_norm):
                hits += 2 if " " in kw_norm else 1
        if hits > 0:
            scores.append((hits, axis_id))
    scores.sort(key=lambda item: (-item[0], item[1]))
    return [axis_id for _, axis_id in scores]


def is_diagnostic_query(query: str, domain_config_path: Path | None = None) -> bool:
    """Indique si la question relève d'un diagnostic / dépannage technique."""
    q_norm = _norm_ascii(query)
    if not q_norm:
        return False
    cfg = get_retrieval_config(domain_config_path)
    keywords = cfg.get("diagnostic_keywords") or []
    return any(_phrase_in_text(_norm_ascii(str(kw)), q_norm) for kw in keywords)


def _domain_id_regex(domain_config_path: Path | None = None) -> re.Pattern[str]:
    cfg = get_retrieval_config(domain_config_path)
    pat = str(cfg.get("domain_id_regex") or r"\b(AUTO-[A-Z0-9-]+)\b")
    return re.compile(pat, re.IGNORECASE)


def _wants_table(query_norm: str, domain_config_path: Path | None = None) -> bool:
    cfg = get_retrieval_config(domain_config_path)
    keywords = cfg.get("table_query_keywords") or ["tableau", "cause", "code", "symptome"]
    return any(_phrase_in_text(_norm_ascii(str(kw)), query_norm) for kw in keywords)


def default_visual_query(question: str, domain_config_path: Path | None = None) -> str:
    q = _norm_ascii(question)
    hints = get_retrieval_config(domain_config_path).get("visual_hints") or {}
    extras = [str(hint) for key, hint in hints.items() if _phrase_in_text(_norm_ascii(str(key)), q)]
    if extras:
        return " ".join(dict.fromkeys(extras))
    return f"{question} automotive technical document diagram"


def question_needs_visual(question: str, domain_config_path: Path | None = None) -> bool:
    q_norm = _norm_ascii(question)
    if not q_norm:
        return False
    triggers = get_retrieval_config(domain_config_path).get("visual_query_triggers") or [
        "ocr", "photo", "capture", "screenshot", "image", "schema", "diagramme", "figure", "decris", "que vois"
    ]
    return any(_phrase_in_text(_norm_ascii(str(t)), q_norm) for t in triggers)


def _payload_to_candidate(payload: dict[str, Any], kind: str, rank: int, score: float) -> SearchCandidate | None:
    try:
        element_type = ElementType(payload.get("type", "text"))
    except ValueError:
        element_type = ElementType.IMAGE if kind == "image" else ElementType.TEXT
    candidate = SearchCandidate(
        evidence_id=str(payload.get("evidence_id") or payload.get("ref") or ""),
        document_id=str(payload.get("document_id") or ""),
        page=int(payload.get("page") or 0),
        type=element_type,
        content=str(payload.get("content") or ""),
        image_path=payload.get("image_path"),
        image_relpath=payload.get("image_relpath"),
        figure_id=payload.get("figure_id"),
        document_sha256=str(payload.get("document_sha256") or ""),
        version=str(payload.get("version") or ""),
        axe=str(payload.get("axe") or "autre"),
        type_document=str(payload.get("type_document") or "guide_technique"),
        access_groups=[str(g) for g in (payload.get("access_groups") or [])],
        access_roles=[str(r).lower() for r in (payload.get("access_roles") or [])],
        text_rank=rank if kind == "text" else None,
        image_rank=rank if kind == "image" else None,
        text_score=score if kind == "text" else None,
        image_score=score if kind == "image" else None,
        sources=[kind],
    )
    if not candidate.evidence_id or not candidate.document_id or candidate.page < 1:
        return None
    return candidate


def _load_cross_encoder(model_name_or_path: str, max_length: int):
    from sentence_transformers import CrossEncoder

    try:
        return CrossEncoder(model_name_or_path, device="cpu", max_length=max_length, local_files_only=True)
    except Exception:
        return CrossEncoder(model_name_or_path, device="cpu", max_length=max_length)


def _domain_features(
    query: str,
    candidate: SearchCandidate,
    domain_config_path: Path | None = None,
) -> tuple[float, float, float]:
    """Calcule (recouvrement lexical, correspondance identifiants domaine, indice tableau)."""
    q_norm = _norm_ascii(query)
    c_norm = _norm_ascii(candidate.content)
    q_tokens = set(_TOKEN_RE.findall(q_norm))
    c_tokens = set(_TOKEN_RE.findall(c_norm))
    lex = len(q_tokens & c_tokens) / max(len(q_tokens), 1) if q_tokens else 0.0

    id_re = _domain_id_regex(domain_config_path)
    q_ids = {m.group(1).upper().replace(" ", "-") for m in id_re.finditer(query or "")}
    c_ids = {m.group(1).upper().replace(" ", "-") for m in id_re.finditer(candidate.content or "")}
    id_match = (len(q_ids & c_ids) / len(q_ids)) if q_ids else 0.0

    is_table = 1.0 if (_wants_table(q_norm, domain_config_path) and enum_value(candidate.type) == ElementType.TABLE.value) else 0.0
    return lex, id_match, is_table


class Reranker:
    """Reranker cross-encoder multilingue avec adaptation/calibration domaine optionnelle."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._model = None
        self._calibration: dict[str, float] | None = None
        self._calibration_mtime: float | None = None

    def _model_source(self) -> str:
        adapted_dir = getattr(self.settings, "adapted_reranker_dir", None)
        if adapted_dir is not None:
            p = Path(adapted_dir)
            if p.exists() and (p / "config.json").exists():
                return str(p)
        return self.settings.reranker_model

    def _load(self):
        if self._model is None:
            max_len = int(getattr(self.settings, "rerank_max_length", 256))
            self._model = _load_cross_encoder(self._model_source(), max_length=max_len)
        return self._model

    def _load_calibration(self) -> dict[str, float] | None:
        cal_path = getattr(self.settings, "reranker_calibration_path", None)
        if cal_path is None:
            return None
        path = Path(cal_path)
        if not path.exists():
            self._calibration = None
            self._calibration_mtime = None
            return None
        mtime = path.stat().st_mtime
        if self._calibration is not None and self._calibration_mtime == mtime:
            return self._calibration
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            weights = data.get("weights") if isinstance(data, dict) else None
            if isinstance(weights, dict):
                self._calibration = {str(k): float(v) for k, v in weights.items()}
                self._calibration_mtime = mtime
                return self._calibration
        except Exception as exc:
            logger.warning("Calibration reranker illisible (%s) : %s", path, exc)
        return None

    def reload(self) -> None:
        self._model = None
        self._calibration = None
        self._calibration_mtime = None

    def rerank(self, query: str, candidates: Sequence[SearchCandidate]) -> list[SearchCandidate]:
        if not self.settings.rerank_enabled or not candidates:
            return list(candidates)
        text_candidates = [c for c in candidates if enum_value(c.type) != ElementType.IMAGE.value and c.content.strip()]
        if not text_candidates:
            return list(candidates)
        max_chars = max(200, int(getattr(self.settings, "rerank_max_chars", 800)))
        calibration = self._load_calibration()
        ce_scores: list[float] | None = None
        try:
            model = self._load()
            pairs = [(query, c.content[:max_chars]) for c in text_candidates]
            raw_scores = model.predict(pairs, show_progress_bar=False)
            ce_scores = [float(s) for s in raw_scores]
        except Exception as exc:
            logger.warning("Reranker indisponible, fallback sur les scores initiaux : %s", exc)
            if not calibration:
                return list(candidates)

        domain_cfg_path = getattr(self.settings, "domain_config_path", None)
        diag = is_diagnostic_query(query, domain_cfg_path)
        penalties = get_diagnostic_penalties(domain_cfg_path) if diag else {}

        if calibration and ce_scores is not None:
            # Normalisation min-max des scores cross-encoder pour combinaison stable avec les signaux domaine.
            lo, hi = min(ce_scores), max(ce_scores)
            span = (hi - lo) if (hi - lo) > 1e-6 else 1.0
            w_ce = calibration.get("w_ce", 1.0)
            w_vec = calibration.get("w_vec", 0.25)
            w_lex = calibration.get("w_lex", 0.4)
            w_id = calibration.get("w_domain_id", 0.6)
            w_tbl = calibration.get("w_table", 0.15)
            for candidate, raw_ce in zip(text_candidates, ce_scores):
                ce_norm = (raw_ce - lo) / span
                vec_score = float(candidate.text_score or 0.0)
                lex, id_match, is_table = _domain_features(query, candidate, domain_cfg_path)
                penalty = float(penalties.get(candidate.type_document, 0.0))
                candidate.rerank_score = round(
                    w_ce * ce_norm + w_vec * vec_score + w_lex * lex + w_id * id_match + w_tbl * is_table - penalty,
                    6,
                )
        elif ce_scores is not None:
            lo, hi = min(ce_scores), max(ce_scores)
            penalty_scale = max(hi - lo, 2.0)
            for candidate, score in zip(text_candidates, ce_scores):
                penalty = float(penalties.get(candidate.type_document, 0.0)) * penalty_scale
                candidate.rerank_score = round(float(score) - penalty, 6)
        else:
            # Fallback calibré même sans cross-encoder
            w_vec = calibration.get("w_vec", 0.5) if calibration else 0.5
            w_lex = calibration.get("w_lex", 0.6) if calibration else 0.6
            w_id = calibration.get("w_domain_id", 0.8) if calibration else 0.8
            w_tbl = calibration.get("w_table", 0.2) if calibration else 0.2
            for candidate in text_candidates:
                vec_score = float(candidate.text_score or 0.0)
                lex, id_match, is_table = _domain_features(query, candidate, domain_cfg_path)
                penalty = float(penalties.get(candidate.type_document, 0.0))
                candidate.rerank_score = round(
                    w_vec * vec_score + w_lex * lex + w_id * id_match + w_tbl * is_table - penalty,
                    6,
                )

        text_candidates.sort(key=lambda c: (c.rerank_score if c.rerank_score is not None else -1e9), reverse=True)
        reranked_ids = {c.evidence_id for c in text_candidates}
        others = [c for c in candidates if c.evidence_id not in reranked_ids]
        return text_candidates + others

    def unload(self) -> None:
        self._model = None


@dataclass
class RetrievalResult:
    query: str
    visual_query: str
    text_candidates: list[SearchCandidate] = field(default_factory=list)
    image_candidates: list[SearchCandidate] = field(default_factory=list)
    selected: list[SearchCandidate] = field(default_factory=list)
    images: list[SearchCandidate] = field(default_factory=list)
    page_ranking: list[dict[str, Any]] = field(default_factory=list)
    detected_axes: list[str] = field(default_factory=list)
    is_diagnostic: bool = False


def rrf_pages(text_candidates: Sequence[SearchCandidate], image_candidates: Sequence[SearchCandidate], k: int = 60) -> list[dict[str, Any]]:
    """Fusion RRF au niveau (document, page) à partir des rangs des deux branches."""
    scores: dict[tuple[str, int], float] = {}
    sources: dict[tuple[str, int], set[str]] = {}
    for kind, candidates in (("text", text_candidates), ("image", image_candidates)):
        best_rank: dict[tuple[str, int], int] = {}
        for c in candidates:
            key = (c.document_id, c.page)
            rank = c.text_rank if kind == "text" else c.image_rank
            if rank is None:
                continue
            best_rank[key] = min(best_rank.get(key, 10**9), int(rank))
        for key, rank in best_rank.items():
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            sources.setdefault(key, set()).add(kind)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0][1], item[0][0]))
    return [
        {"document_id": doc, "page": page, "rrf": score, "sources": sorted(sources[(doc, page)])}
        for (doc, page), score in ordered
    ]


class Retriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.store = QdrantStore(self.settings)
        self.embeddings = EmbeddingService(self.settings)
        self.reranker = Reranker(self.settings)
        self._cache: OrderedDict[tuple, RetrievalResult] = OrderedDict()
        self._cache_limit = max(0, int(getattr(self.settings, "retrieval_cache_size", 64)))

    def invalidate_cache(self) -> None:
        self._cache.clear()

    def _effective_roles(self, roles: Sequence[str] | None) -> Sequence[str] | None:
        # admin explicite -> pas de filtre (None). Sinon la liste est conservée,
        # même vide : le store refuse alors tout accès (fail-closed).
        if roles is not None and "admin" in {r.lower() for r in roles}:
            return None
        return list(roles or [])

    def search_text(
        self,
        query: str,
        roles: Sequence[str] | None = None,
        top_k: int | None = None,
        axes: Sequence[str] | None = None,
    ) -> list[SearchCandidate]:
        domain_cfg_path = getattr(self.settings, "domain_config_path", None)
        eff_axes = list(axes) if axes is not None else detect_axes(query, domain_cfg_path)
        vector = self.embeddings.encode_texts([query])[0]
        limit = top_k or self.settings.top_k_text
        eff_roles = self._effective_roles(roles)
        hits = self.store.search(
            self.settings.text_collection,
            vector,
            limit=limit,
            roles=eff_roles,
            axes=eff_axes or None,
        )
        # Repli sans filtre d'axe si aucun document ne correspond à l'axe détecté.
        if not hits and eff_axes:
            hits = self.store.search(self.settings.text_collection, vector, limit=limit, roles=eff_roles)
        candidates = [c for c in (_payload_to_candidate(h["payload"], "text", h["rank"], h["score"]) for h in hits) if c]
        return self.reranker.rerank(query, candidates)

    def search_images(
        self,
        query: str,
        visual_query: str | None = None,
        roles: Sequence[str] | None = None,
        top_k: int | None = None,
        axes: Sequence[str] | None = None,
    ) -> list[SearchCandidate]:
        domain_cfg_path = getattr(self.settings, "domain_config_path", None)
        eff_axes = list(axes) if axes is not None else detect_axes(query, domain_cfg_path)
        vq = visual_query or default_visual_query(query, domain_cfg_path)
        vector = self.embeddings.encode_visual_query(vq)
        limit = top_k or self.settings.top_k_image
        eff_roles = self._effective_roles(roles)
        hits = self.store.search(
            self.settings.image_collection,
            vector,
            limit=limit,
            roles=eff_roles,
            axes=eff_axes or None,
        )
        if not hits and eff_axes:
            hits = self.store.search(self.settings.image_collection, vector, limit=limit, roles=eff_roles)
        candidates = [c for c in (_payload_to_candidate(h["payload"], "image", h["rank"], h["score"]) for h in hits) if c]
        return candidates

    def hybrid_search(self, question: str, visual_query: str | None = None, roles: Sequence[str] | None = None,
                      top_pages: int | None = None) -> RetrievalResult:
        domain_cfg_path = getattr(self.settings, "domain_config_path", None)
        detected_axes = detect_axes(question, domain_cfg_path)
        diag = is_diagnostic_query(question, domain_cfg_path)
        visual_query = (visual_query or "").strip() or None
        cache_limit = getattr(self, "_cache_limit", 0)
        cache_obj = getattr(self, "_cache", None)
        cache_key = None
        if cache_limit > 0 and cache_obj is not None:
            role_key = tuple(sorted(str(r).lower() for r in roles)) if roles is not None else None
            cache_key = (question.strip(), visual_query, role_key, top_pages)
            cached = cache_obj.get(cache_key)
            if cached is not None:
                cache_obj.move_to_end(cache_key)
                return cached
        needs_visual = bool(visual_query) or question_needs_visual(question, domain_cfg_path)
        run_visual = self.settings.visual_search_enabled and (
            not self.settings.visual_search_on_demand or needs_visual
        )
        text_candidates = self.search_text(question, roles=roles)
        if run_visual:
            image_candidates = self.search_images(question, visual_query=visual_query, roles=roles)
            effective_visual_query = visual_query or default_visual_query(question, domain_cfg_path)
        else:
            image_candidates = []
            effective_visual_query = visual_query or question
        page_ranking = rrf_pages(text_candidates, image_candidates, k=self.settings.rrf_k)
        selected_pages = {(p["document_id"], p["page"]) for p in page_ranking[: (top_pages or self.settings.max_evidence_items)]}

        selected: list[SearchCandidate] = []
        images: list[SearchCandidate] = []
        used_chars = 0
        used_images = 0
        seen: set[str] = set()

        def add_candidate(candidate: SearchCandidate) -> None:
            nonlocal used_chars, used_images
            if candidate.evidence_id in seen:
                return
            key = (candidate.document_id, candidate.page)
            if key not in selected_pages:
                return
            if enum_value(candidate.type) == ElementType.IMAGE.value:
                if used_images >= self.settings.max_context_images:
                    return
                used_images += 1
                images.append(candidate)
            else:
                if used_chars >= self.settings.max_context_chars:
                    return
                used_chars += len(candidate.content)
            candidate.rrf_score = next((p["rrf"] for p in page_ranking if p["document_id"] == candidate.document_id and p["page"] == candidate.page), 0.0)
            seen.add(candidate.evidence_id)
            selected.append(candidate)

        # D'abord les pages les mieux classées, puis les preuves par modalité.
        for page_info in page_ranking:
            if len(selected) >= self.settings.max_evidence_items:
                break
            doc_id, page = page_info["document_id"], page_info["page"]
            for candidate in text_candidates:
                if (candidate.document_id, candidate.page) == (doc_id, page):
                    add_candidate(candidate)
            for candidate in image_candidates:
                if (candidate.document_id, candidate.page) == (doc_id, page):
                    add_candidate(candidate)

        result = RetrievalResult(
            query=question,
            visual_query=effective_visual_query,
            text_candidates=text_candidates,
            image_candidates=image_candidates,
            selected=selected,
            images=images,
            page_ranking=page_ranking,
            detected_axes=detected_axes,
            is_diagnostic=diag,
        )
        if cache_key is not None and cache_obj is not None:
            cache_obj[cache_key] = result
            cache_obj.move_to_end(cache_key)
            while len(cache_obj) > cache_limit:
                cache_obj.popitem(last=False)
        return result

    def close(self) -> None:
        self.embeddings.unload_all()
        self.reranker.unload()
