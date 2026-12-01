"""Backend HTTP helpers for the Streamlit UI (the UI never reads the workspace directly)."""
import os

import httpx

BACKEND_URL = os.getenv("GADS_BACKEND_URL", "http://127.0.0.1:8001")


def api_get(path):
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{BACKEND_URL}{path}")
            return resp.json()
    except Exception as e:
        print(f"  [API] GET {path} failed: {e}")
        return None

def api_post(path, json_data=None):
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.post(f"{BACKEND_URL}{path}", json=json_data)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        print(f"  [API] POST {path} failed: {e}")
        return None

def api_get_long(path, timeout=60.0):
    """GET for endpoints that run sandbox code (kernel probes) — the 10s default is too tight."""
    try:
        with httpx.Client(timeout=timeout) as client:
            return client.get(f"{BACKEND_URL}{path}").json()
    except Exception as e:
        print(f"  [API] GET(long) {path} failed: {e}")
        return None

def api_post_long(path, json_data=None, timeout=900.0):
    """POST for long operations — rehydration replays a run's code and can take minutes."""
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(f"{BACKEND_URL}{path}", json=json_data)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        print(f"  [API] POST(long) {path} failed: {e}")
        return None

def api_upload(path, filename, data: bytes, timeout=300.0):
    """Multipart upload (POST /projects/{id}/datasets). Returns (json, error_detail)."""
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(f"{BACKEND_URL}{path}", files={"file": (filename, data)})
            if resp.status_code >= 400:
                try:
                    return None, resp.json().get("detail", resp.text)
                except Exception:
                    return None, resp.text
            return resp.json(), None
    except Exception as e:
        return None, str(e)

def workspace_files(project_id):
    """Top-level workspace entries via the API (the UI never reads the workspace directly)."""
    res = api_get(f"/projects/{project_id}/files") if project_id else None
    return [f["name"] for f in (res or {}).get("files", [])]

def api_delete(path):
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.delete(f"{BACKEND_URL}{path}")
            return resp.json()
    except Exception:
        return None


def workspace_entries(project_id):
    """Top-level workspace entries with size ({name, is_dir, size_mb})."""
    res = api_get(f"/projects/{project_id}/files") if project_id else None
    return (res or {}).get("files", [])


def project_details(project_id):
    """GET /projects/{id}, shared by the polling fragments (one fetch per ~1.5 s, not one each)."""
    return _project_details_cached(str(project_id))


def _cached(fn):
    import streamlit as st
    return st.cache_data(ttl=1.5, show_spinner=False)(fn)


@_cached
def _project_details_cached(project_id):
    return api_get(f"/projects/{project_id}")
