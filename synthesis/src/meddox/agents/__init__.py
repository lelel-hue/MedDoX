_EXPORTS = {
    "Planner": "meddox.agents.planner",
    "EntityMiner": "meddox.agents.entity_miner",
    "Examiner": "meddox.agents.examiner",
    "BestOfNExaminer": "meddox.agents.best_of_n_examiner",
    "ClinicalExaminer": "meddox.agents.clinical_examiner",
    "Student": "meddox.agents.student",
    "ClinicalStudent": "meddox.agents.clinical_student",
    "Judge": "meddox.agents.judge",
    "Reflector": "meddox.agents.reflector",
    "ConsistencyRefiner": "meddox.agents.consistency_refiner",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        import importlib

        return getattr(importlib.import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module 'meddox.agents' has no attribute {name!r}")
