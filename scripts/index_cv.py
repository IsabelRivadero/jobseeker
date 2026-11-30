#!/usr/bin/env python3
"""CLI para indexar / reindexar el MASTER_CV en ChromaDB.

Uso:
    python scripts/index_cv.py
    python scripts/index_cv.py --persist-dir ./data/chroma_db --collection master_cv_blocks
    python scripts/index_cv.py --no-clear
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from master_cv import MASTER_CV  # noqa: E402
from vector_store import MasterCVDatabase  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Indexa o reindexa el MASTER_CV en la base vectorial ChromaDB."
    )
    parser.add_argument(
        "--persist-dir",
        default=None,
        help="Ruta de persistencia de ChromaDB (default: CHROMA_PERSIST_DIR o ./data/chroma_db)",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Nombre de la colección (default: CHROMA_COLLECTION_NAME o master_cv_blocks)",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="No limpiar la colección antes de indexar (por defecto se reindexa desde cero)",
    )
    args = parser.parse_args()

    db = MasterCVDatabase(
        persist_dir=args.persist_dir,
        collection_name=args.collection,
    )
    n = db.reindex_master_cv(MASTER_CV, clear_existing=not args.no_clear)
    print(
        f"✅ Indexados {n} bloques del MASTER_CV en la colección "
        f"'{db.collection_name}' ({db.persist_dir})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
