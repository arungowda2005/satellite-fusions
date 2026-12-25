"""Native OS certificate store injection using PyPA `truststore` (strict TLS verification, NO verify=False)."""

import ssl
import sys
import time
from typing import Optional

import certifi
import requests
import urllib3

from backend.app.core.logging import get_logger

log = get_logger(__name__)

_SSL_STATE = {
    "truststore_injected": False,
    "truststore_error": None,
}


def init_ssl_truststore() -> dict:
    """Configure Python's `ssl` module to use the native OS CA store while keeping strict verification enabled."""
    if _SSL_STATE["truststore_injected"]:
        return dict(_SSL_STATE)
    try:
        import truststore
        truststore.inject_into_ssl()
        _SSL_STATE["truststore_injected"] = True
        _SSL_STATE["truststore_error"] = None
        log.info("Injected native OS certificate store via truststore (strict TLS verification active).")
    except ImportError:
        _SSL_STATE["truststore_error"] = "truststore not installed; falling back to certifi bundle."
        log.warning(_SSL_STATE["truststore_error"])
    except Exception as exc:
        _SSL_STATE["truststore_error"] = str(exc)
        log.warning("truststore injection failed: %s", exc)
    return dict(_SSL_STATE)


def get_ssl_diagnostics(check_urls: Optional[list[tuple[str, str]]] = None) -> dict:
    """Return full SSL environment details and optional live HTTPS connectivity probes."""
    init_ssl_truststore()
    info = {
        "python_version": sys.version.split()[0],
        "openssl_version": ssl.OPENSSL_VERSION,
        "requests_version": requests.__version__,
        "urllib3_version": urllib3.__version__,
        "certifi_version": certifi.__version__,
        "certifi_bundle": certifi.where(),
        "truststore_active": _SSL_STATE["truststore_injected"],
        "truststore_note": _SSL_STATE["truststore_error"] or "Using native OS certificate store with strict TLS verification.",
        "verify_disabled": False,
    }

    if check_urls:
        probes = []
        for label, url in check_urls:
            t0 = time.time()
            try:
                resp = requests.get(
                    url,
                    headers={"User-Agent": "AgriSatFusionResearchPlatform/2.0"},
                    timeout=10,
                )
                probes.append({
                    "service": label,
                    "url": url,
                    "reachable": resp.status_code < 500,
                    "http_status": resp.status_code,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "error": None,
                })
            except Exception as exc:
                probes.append({
                    "service": label,
                    "url": url,
                    "reachable": False,
                    "http_status": None,
                    "latency_ms": round((time.time() - t0) * 1000, 1),
                    "error": f"{type(exc).__name__}: {exc}",
                })
        info["probes"] = probes

    return info
