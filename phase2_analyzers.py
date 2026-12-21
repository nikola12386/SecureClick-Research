"""Additional interchangeable extractors. Offline archive metadata only."""
from math import isfinite, log1p
from framework import BaseAnalyzer, CorrelationEngine, URLAnalyzer, DomainAnalyzer, procedural_extract

def nonnegative(value):
    try:
        x=float(value)
        return x if isfinite(x) and x>=0 else None
    except (TypeError,ValueError):
        return None

def archived_ip_features(metadata):
    count=nonnegative(metadata.get("archived_ip_count"))
    # Empty/default DNS responses have ambiguous semantics, treated as unavailable.
    present=count is not None and count>0 and count.is_integer()
    return {"dns_ip_count_log":log1p(count) if present else 0.0,
            "dns_ip_count_missing":int(not present)}

def archived_ttl_features(metadata):
    ttl=nonnegative(metadata.get("archived_ttl"))
    has_ip=not archived_ip_features(metadata)["dns_ip_count_missing"]
    # No IPs or TTL=0 may represent padding/non-responsiveness; avoid treating
    # them as proven current network status.
    present=has_ip and ttl is not None and ttl>0
    return {"dns_ttl_log":log1p(ttl) if present else 0.0,
            "dns_ttl_missing":int(not present)}

class ArchivedTTLAnalyzer(BaseAnalyzer):
    def analyze(self, indicator):
        return archived_ttl_features(indicator.metadata)

class ArchivedIPCountAnalyzer(BaseAnalyzer):
    def analyze(self, indicator):
        return archived_ip_features(indicator.metadata)

class ArchivedDNSAvailabilityAnalyzer(BaseAnalyzer):
    """Negative control: only missingness, no numeric DNS values."""
    def analyze(self, indicator):
        return {k:v for k,v in {**archived_ttl_features(indicator.metadata),
                               **archived_ip_features(indicator.metadata)}.items()
                if k.endswith("_missing")}

def make_archive_oop():
    return CorrelationEngine([URLAnalyzer(),DomainAnalyzer(),ArchivedTTLAnalyzer(),ArchivedIPCountAnalyzer()]).analyze

def archive_functional(indicator):
    out=procedural_extract(indicator)
    for extra in (archived_ttl_features(indicator.metadata),archived_ip_features(indicator.metadata)):
        if out.keys() & extra.keys():
            raise ValueError("Duplicate feature names")
        out.update(extra)
    return out
