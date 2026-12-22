"""Lance le serveur MCP automobile en stdio.

    python scripts/run_mcp_server.py

Variables utiles : MAINTIDOC_MCP_DB_PATH, MAINTIDOC_APPROVAL_HMAC_SECRET,
MAINTIDOC_MCP_USER_ID, MAINTIDOC_MCP_USER_ROLES (injectées par le client).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mcp.server import mcp  # noqa: E402

if __name__ == "__main__":
    mcp.run()
