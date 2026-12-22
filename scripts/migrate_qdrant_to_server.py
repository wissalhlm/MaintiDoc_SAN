"""Migre les collections Qdrant locales (mode fichier) vers un serveur Qdrant.

Usage :
    python scripts/migrate_qdrant_to_server.py --url http://localhost:6333

Recrée les collections avec les mêmes paramètres (dense cosinus) puis copie
points + payloads par scroll/upsert. Idempotent : upsert par ID de point.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

COLLECTIONS = ["maintidoc_text", "maintidoc_images"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="URL du serveur Qdrant (ex: http://qdrant:6333)")
    parser.add_argument("--local", default="storage/qdrant")
    args = parser.parse_args()

    src = QdrantClient(path=args.local)
    dst = QdrantClient(url=args.url, timeout=60)

    for name in COLLECTIONS:
        try:
            info = src.get_collection(name)
        except Exception:
            print(f"{name}: absente en local, ignorée")
            continue
        dim = info.config.params.vectors.size
        existing = {c.name for c in dst.get_collections().collections}
        if name not in existing:
            dst.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )
            print(f"{name}: collection créée (dim={dim})")
        else:
            print(f"{name}: collection existante, upsert par ID")

        offset = None
        total = 0
        while True:
            points, offset = src.scroll(name, limit=256, offset=offset, with_payload=True, with_vectors=True)
            if not points:
                break
            batch = [{"id": p.id, "vector": p.vector, "payload": p.payload or {}}
                     for p in points]
            dst.upsert(name, batch)
            total += len(points)
            if offset is None:
                break
        print(f"{name}: {total} points migrés")

    dst.close()
    print("Migration terminée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
