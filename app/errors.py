STORAGE_UNAVAILABLE_DETAIL = "Document storage is temporarily unavailable"


class StorageUnavailable(RuntimeError):
    """MongoDB or Redis could not be reached; callers get a 503, not an empty result."""
