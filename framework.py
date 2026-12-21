"""Offline feature extraction and interchangeable analyzers. Never retrieves URLs."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
import ctypes
import ctypes.util
import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit, urlunsplit


def host_name(url: str) -> str:
    u = urlsplit(url)
    if u.scheme.lower() not in {"http", "https"} or not u.hostname:
        raise ValueError("Expected HTTP(S) URL with hostname")
    host = u.hostname.rstrip(".").lower().encode("idna").decode("ascii")
    if not host or any(c.isspace() for c in host):
        raise ValueError("Invalid hostname")
    return host


@lru_cache(maxsize=100000)
def registered_domain(host: str) -> str:
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        return _psl_domain(host)


try:
    import tldextract
    _extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=False)
    PSL_BACKEND = "tldextract packaged PSL"
    def _psl_domain(host):
        p = _extract(host)
        return ".".join(x for x in (p.domain, p.suffix) if x) if p.suffix else host
except ImportError:
    # Local Linux fallback. Windows users install tldextract as documented.
    _lib = ctypes.util.find_library("psl")
    if not _lib:
        raise RuntimeError("Install requirements.txt (tldextract is required).")
    _psl = ctypes.CDLL(_lib)
    _psl.psl_builtin.restype = ctypes.c_void_p
    _psl.psl_registrable_domain.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    _psl.psl_registrable_domain.restype = ctypes.c_char_p
    PSL_BACKEND = "system libpsl (may include private suffixes; disclose backend)"
    def _psl_domain(host):
        return (_psl.psl_registrable_domain(_psl.psl_builtin(), host.encode()) or host.encode()).decode()


def normalized_url(url: str) -> str:
    # Normalization is for deduplication, not retrieval. No decoding of path/query.
    u = urlsplit(url.strip())
    host = host_name(url)
    port = u.port
    netloc = ("[" + host + "]") if ":" in host else host
    if port and port != {"http":80, "https":443}[u.scheme.lower()]:
        netloc += ":" + str(port)
    if u.username is not None:
        netloc = u.netloc.rsplit("@", 1)[0] + "@" + netloc
    return urlunsplit((u.scheme.lower(), netloc, u.path or "/", u.query, ""))


def entropy(s):
    if not s:
        return 0.0
    return -sum((n/len(s))*math.log2(n/len(s)) for n in Counter(s).values())


def digit_fraction(s):
    return sum(c.isdigit() for c in s) / max(1, len(s))


def lexical_features(url):
    u = urlsplit(url)
    path, query = u.path, u.query
    payload = path + "?" + query
    return {
        "url_length":len(url), "path_length":len(path), "query_length":len(query),
        "path_depth":len([p for p in path.split("/") if p]),
        "path_query_entropy":entropy(payload), "path_query_digit_fraction":digit_fraction(payload),
        "percent_encoded_count":len(re.findall(r"%[0-9a-fA-F]{2}", payload)),
        "query_separator_count":query.count("&"), "has_userinfo":int(u.username is not None),
        "has_fragment":int(bool(u.fragment)), "uses_http":int(u.scheme.lower()=="http"),
        "path_query_hyphen_count":payload.count("-"),
    }


def host_features(url):
    h = host_name(url)
    d = registered_domain(h)
    try:
        ipaddress.ip_address(h); ip_literal = 1
    except ValueError:
        ip_literal = 0
    return {
        "host_length":len(h), "host_entropy":entropy(h),
        "host_digit_fraction":digit_fraction(h), "host_hyphens":h.count("-"),
        "host_label_count":h.count(".")+1, "registered_domain_length":len(d),
        "subdomain_length":max(0,len(h)-len(d)-1),
        "has_punycode":int(any(part.startswith("xn--") for part in h.split("."))),
        "ip_literal":ip_literal,
    }


METADATA = ("domain_age_days", "dns_record_count", "tls_valid", "prior_feed_hit")
def parse_time(x):
    if not x or "T" not in x:
        raise ValueError("timestamp must include date and time")
    d = datetime.fromisoformat(x.replace("Z","+00:00"))
    if d.tzinfo is None:
        raise ValueError("timezone required")
    return d


def passive_features(row):
    """Accept only user-provided snapshots with explicit temporal provenance.
    Timestamp validation is necessary, not proof that sources are independent."""
    try:
        usable = bool(row.get("metadata_source","").strip()) and (
            parse_time(row.get("snapshot_at","")) <= parse_time(row.get("analysis_at",""))
        )
    except (ValueError, TypeError):
        usable = False
    out = {}
    for name in METADATA:
        val = None
        if usable:
            try:
                z = float(row.get(name,""))
                if math.isfinite(z) and z>=0 and (name not in {"tls_valid","prior_feed_hit"} or z in {0,1}):
                    val = z
            except (ValueError,TypeError):
                pass
        out[name] = 0.0 if val is None else val
        out[name+"_missing"] = int(val is None)
    return out


@dataclass(frozen=True)
class ThreatIndicator:
    url: str
    source: str
    metadata: dict
    @property
    def domain(self):
        return registered_domain(host_name(self.url))


class BaseAnalyzer(ABC):
    @abstractmethod
    def analyze(self, indicator: ThreatIndicator) -> dict:
        raise NotImplementedError


class URLAnalyzer(BaseAnalyzer):
    def analyze(self, indicator):
        return lexical_features(indicator.url)


class DomainAnalyzer(BaseAnalyzer):
    def analyze(self, indicator):
        return host_features(indicator.url)


class PassiveOSINTAnalyzer(BaseAnalyzer):
    def analyze(self, indicator):
        return passive_features(indicator.metadata)


class CorrelationEngine:
    """Composition and polymorphism: independent modules share one contract."""
    def __init__(self, analyzers):
        self._analyzers = tuple(analyzers)
    def analyze(self, indicator):
        out = {}
        for analyzer in self._analyzers:
            features = analyzer.analyze(indicator)
            overlap = out.keys() & features.keys()
            if overlap:
                raise ValueError("Duplicate feature names")
            out.update(features)
        return out


def procedural_extract(indicator, include_passive=False):
    # Functional baseline: same primitives and same feature order.
    out = lexical_features(indicator.url)
    out.update(host_features(indicator.url))
    if include_passive:
        out.update(passive_features(indicator.metadata))
    return out
