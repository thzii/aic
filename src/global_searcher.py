"""Implements a true, thread-safe singleton pattern for the FVMRSearcher."""
from __future__ import annotations
import threading

# Lazy import to avoid circular dependency issues at startup
_FVMRSearcher = None

def _get_fvmr_searcher_class():
    global _FVMRSearcher
    if _FVMRSearcher is None:
        from .search_kis_fvmr_indexed import FVMRSearcher
        _FVMRSearcher = FVMRSearcher
    return _FVMRSearcher


class GlobalSearcher:
    """Manages a single, globally accessible instance of FVMRSearcher."""
    _instance: object | None = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> object:
        """Get the single, shared instance of FVMRSearcher."""
        if cls._instance is None:
            with cls._lock:
                # Double-check locking to ensure thread safety
                if cls._instance is None:
                    print("[Global Searcher] Creating and caching FVMRSearcher instance...")
                    FVMRSearcherClass = _get_fvmr_searcher_class()
                    cls._instance = FVMRSearcherClass()
        return cls._instance
