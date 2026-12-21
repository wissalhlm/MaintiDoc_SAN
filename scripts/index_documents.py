from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.domain import get_excluded_dirs
from config.settings import get_settings
from src.common.exceptions import MaintiDocError
from src.vectorstore.indexer import DocumentIndexer


def _discover_pdfs(root: Path, excluded_dirs: set[str], include_excluded: bool = False) -> list[Path]:
    pdfs: list[Path] = []
    for pdf in sorted(root.rglob("*.pdf")):
        if not include_excluded:
            rel_parts = set(pdf.relative_to(root).parts[:-1])
            if rel_parts & excluded_dirs:
                continue
        pdfs.append(pdf)
    return pdfs


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Indexer des PDF du corpus automobile dans Qdrant local.")
    parser.add_argument("pdf", nargs="*", help="Fichier(s) PDF à indexer (défaut: data/documents/**/*.pdf hors _hors_sujet/)")
    parser.add_argument("--list", action="store_true", help="Lister les documents indexés")
    parser.add_argument("--delete", metavar="DOC_ID", help="Supprimer un document de l'index")
    parser.add_argument("--reindex", metavar="DOC_ID", help="Réindexer un document existant")
    parser.add_argument("--include-hors-sujet", action="store_true", help="Inclure les répertoires exclus (ex. _hors_sujet/)")
    args = parser.parse_args()

    settings = get_settings()
    indexer = DocumentIndexer(settings)

    if args.list:
        from src.ingestion.metadata_manager import list_documents
        for doc in list_documents(settings):
            print(
                f"{doc.document_id} | {doc.axe} | {doc.type_document} | v={doc.version or '-'} | "
                f"{doc.file_name} | {doc.status} | pages={doc.page_count} | sha256={doc.sha256[:12]}"
            )
        return 0

    if args.delete:
        deleted = indexer.delete_document(args.delete)
        print(f"{args.delete}: {deleted} point(s) supprimé(s).")
        return 0

    if args.reindex:
        result = indexer.reindex_document(args.reindex)
        print(result.message)
        return 0

    excluded = get_excluded_dirs(settings.domain_config_path)
    pdfs = (
        [Path(p) for p in args.pdf]
        if args.pdf
        else _discover_pdfs(settings.documents_dir, excluded, include_excluded=args.include_hors_sujet)
    )
    if not pdfs:
        print("Aucun PDF trouvé dans data/documents/.")
        return 1
    for pdf in pdfs:
        try:
            resolved = pdf.resolve()
            docs_root = settings.documents_dir.resolve()
            if docs_root in resolved.parents:
                logical_name = str(resolved.relative_to(docs_root)).replace("\\", "/")
            else:
                logical_name = pdf.name
            result = indexer.index_pdf_bytes(pdf.read_bytes(), logical_name)
            print(
                f"{logical_name}: {result.message} "
                f"(document_id={result.document.document_id}, axe={result.document.axe}, type={result.document.type_document})"
            )
        except MaintiDocError as exc:
            print(f"{pdf.name}: ERREUR {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
