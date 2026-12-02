__all__ = ["MemoryBank", "TokenUsageTracker"]


def __getattr__(name):
    if name == "MemoryBank":
        from meddox.utils.memory_bank import MemoryBank

        return MemoryBank
    if name == "TokenUsageTracker":
        from meddox.utils.token_usage import TokenUsageTracker

        return TokenUsageTracker
    raise AttributeError(f"module 'meddox.utils' has no attribute {name!r}")
