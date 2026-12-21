from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import get_settings
from src.common.exceptions import MaintiDocError
from src.vectorstore.indexer import DocumentIndexer


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Indexer des PDF du corpus juridique dans Qdrant local.")
    parser.add_argument("pdf", nargs="*", help="Fichier(s) PDF à indexer (défaut: data/documents/**/*.pdf)")
    parser.add_argument("--list", action="store_true", help="Lister les documents indexés")
    parser.add_argument("--delete", metavar="DOC_ID", help="Supprimer un document de l'index")
    parser.add_argument("--reindex", metavar="DOC_ID", help="Réindexer un document existant")
    args = parser.parse_args()

    settings = get_settings()
    indexer = DocumentIndexer(settings)

    if args.list:
        from src.ingestion.metadata_manager import list_documents
        for doc in list_documents(settings):
            print(f"{doc.document_id} | {doc.file_name} | {doc.status} | pages={doc.page_count} | sha256={doc.sha256[:12]}")
        return 0

    if args.delete:
        deleted = indexer.delete_document(args.delete)
        print(f"{args.delete}: {deleted} point(s) supprimé(s).")
        return 0

    if args.reindex:
        result = indexer.reindex_document(args.reindex)
        print(result.message)
        return 0

    pdfs = [Path(p) for p in args.pdf] if args.pdf else sorted(settings.documents_dir.rglob("*.pdf"))
    if not pdfs:
        print("Aucun PDF trouvé dans data/documents/.")
        return 1
    for pdf in pdfs:
        try:
            result = indexer.index_pdf_bytes(pdf.read_bytes(), pdf.name)
            print(f"{pdf.name}: {result.message} (document_id={result.document.document_id})")
        except MaintiDocError as exc:
            print(f"{pdf.name}: ERREUR {exc}")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
