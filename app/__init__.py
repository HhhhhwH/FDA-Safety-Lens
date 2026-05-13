from __future__ import annotations

from pathlib import Path

# Allow `uvicorn app.main:app` from the repository root by exposing
# `backend/app` as part of this package's import path.
_BACKEND_APP = Path(__file__).resolve().parent.parent / "backend" / "app"
if _BACKEND_APP.is_dir():
    __path__.append(str(_BACKEND_APP))
