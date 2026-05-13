from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

from app.models import ApiQuery


class OpenFDAError(RuntimeError):
    pass


class OpenFDATool:
    BASE = "https://api.fda.gov"

    def __init__(self, api_key: str | None = None, raw_root: str | Path = "evidence/raw") -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENFDA_API_KEY")
        self.raw_root = Path(raw_root)

    @property
    def has_key(self) -> bool:
        return bool(self.api_key)

    def request(self, path: str, params: dict[str, Any], run_id: str, label: str) -> tuple[dict[str, Any], ApiQuery, str]:
        clean_params = {k: v for k, v in params.items() if v not in (None, "")}
        if self.api_key:
            clean_params["api_key"] = self.api_key
        url = f"{self.BASE}{path}"
        try:
            response = requests.get(url, params=clean_params, timeout=20)
        except requests.Timeout as exc:
            raise OpenFDAError("openFDA request timed out after 20 seconds") from exc
        except requests.RequestException as exc:
            raise OpenFDAError(f"openFDA request failed: {exc}") from exc

        safe_params = dict(clean_params)
        safe_params.pop("api_key", None)
        display_url = f"{url}?{urlencode(safe_params)}"
        query = ApiQuery(
            endpoint=path,
            search=str(clean_params.get("search", "")),
            limit=clean_params.get("limit"),
            count=clean_params.get("count"),
            skip=clean_params.get("skip"),
            used_api_key=bool(self.api_key),
            url=display_url,
        )

        if response.status_code == 404:
            data: dict[str, Any] = {"meta": {"results": {"total": 0}}, "results": []}
        elif response.status_code == 429:
            raise OpenFDAError("openFDA rate limit reached. Configure OPENFDA_API_KEY or try again later.")
        elif response.status_code >= 400:
            raise OpenFDAError(f"openFDA HTTP {response.status_code}: {response.text[:300]}")
        else:
            try:
                data = response.json()
            except ValueError as exc:
                raise OpenFDAError("openFDA returned a non-JSON response") from exc

        file_path = self._save_raw(run_id, label, path, data)
        return data, query, file_path

    def _save_raw(self, run_id: str, label: str, path: str, data: dict[str, Any]) -> str:
        out_dir = self.raw_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = hashlib.sha1(f"{path}:{label}".encode("utf-8")).hexdigest()[:8]
        name = f"{label}_{suffix}.json"
        target = out_dir / name
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(target)

    def search(self, path: str, search: str, limit: int, run_id: str, label: str) -> tuple[dict[str, Any], ApiQuery, str]:
        return self.request(path, {"search": search, "limit": limit}, run_id, label)

    def count(self, path: str, search: str, count_field: str, run_id: str, label: str) -> tuple[dict[str, Any], ApiQuery, str]:
        return self.request(path, {"search": search, "count": count_field}, run_id, label)

    def drug_event_search(self, query: str, run_id: str, limit: int = 100):
        return self.search("/drug/event.json", query, limit, run_id, "drug_event_search")

    def drug_event_count(self, query: str, count_field: str, run_id: str):
        return self.count("/drug/event.json", query, count_field, run_id, "drug_event_count")

    def food_enforcement_search(self, query: str, run_id: str, limit: int = 100):
        return self.search("/food/enforcement.json", query, limit, run_id, "food_enforcement_search")

    def food_enforcement_count(self, query: str, count_field: str, run_id: str):
        return self.count("/food/enforcement.json", query, count_field, run_id, "food_enforcement_count")

    def device_event_search(self, query: str, run_id: str, limit: int = 100):
        return self.search("/device/event.json", query, limit, run_id, "device_event_search")

    def device_event_count(self, query: str, count_field: str, run_id: str):
        return self.count("/device/event.json", query, count_field, run_id, "device_event_count")

    def device_enforcement_search(self, query: str, run_id: str, limit: int = 100):
        return self.search("/device/enforcement.json", query, limit, run_id, "device_enforcement_search")

    def device_enforcement_count(self, query: str, count_field: str, run_id: str):
        return self.count("/device/enforcement.json", query, count_field, run_id, "device_enforcement_count")

