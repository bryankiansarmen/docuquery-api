class StorageUnavailable(RuntimeError):
    """MongoDB or Redis could not be reached; callers get a 503, not an empty result."""
