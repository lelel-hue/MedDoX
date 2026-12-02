def __getattr__(name):
    if name == "MedDocAgent":
        from meddox.doc_preprocess.med_doc_agent import MedDocAgent
        return MedDocAgent
    if name == "KnowledgeConstructionBoard":
        from meddox.orchestration.knowledge_construction_board import KnowledgeConstructionBoard
        return KnowledgeConstructionBoard
    if name == "ClinicalIntegrationBoard":
        from meddox.orchestration.clinical_integration_board import ClinicalIntegrationBoard
        return ClinicalIntegrationBoard
    if name == "MultiAgentModelConfig":
        from meddox.multi_agent_models import MultiAgentModelConfig
        return MultiAgentModelConfig
    raise AttributeError(f"module 'meddox' has no attribute {name!r}")

__all__ = ["MedDocAgent", "KnowledgeConstructionBoard", "ClinicalIntegrationBoard", "MultiAgentModelConfig"]
