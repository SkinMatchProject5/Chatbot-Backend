"""
Compat settings module bridging to app.core.config.settings

This keeps legacy imports (config.settings) working while ensuring
all configuration values come from a single source of truth.
"""

from app.core.config import settings as _settings

# OpenAI / Model
OPENAI_API_KEY = _settings.OPENAI_API_KEY
MODEL = _settings.MODEL
EMBEDDING_MODEL = _settings.EMBEDDING_MODEL
EMBEDDING_DIMENSION = _settings.EMBEDDING_DIMENSION

# Qdrant
QDRANT_URL = _settings.QDRANT_URL
QDRANT_API_KEY = _settings.QDRANT_API_KEY

# Collections
CHILDREN_COLLECTION = _settings.CHILDREN_COLLECTION
PARENTS_COLLECTION = _settings.PARENTS_COLLECTION
DISEASES_COLLECTION = _settings.DISEASES_COLLECTION
MEDICAL_COLLECTION = _settings.MEDICAL_COLLECTION

# Search / retriever
DEFAULT_TOP_K = _settings.DEFAULT_TOP_K
DISEASES_RETRIEVER_K = _settings.DISEASES_RETRIEVER_K
DISEASES_MMR_LAMBDA = _settings.DISEASES_MMR_LAMBDA

# Rerank (compat)
RERANK_STRATEGY = _settings.RERANK_STRATEGY
RERANK_TOP_K = _settings.RERANK_TOP_K
RERANK_WEIGHT = _settings.RERANK_WEIGHT

# AI enhancement guardrails
DISEASES_AI_ENHANCE = _settings.DISEASES_AI_ENHANCE
DISEASES_AI_CONFIDENCE = _settings.DISEASES_AI_CONFIDENCE
DISEASES_AI_MAX_LEN = _settings.DISEASES_AI_MAX_LEN

# Hospital prefetch toggle
HOSPITAL_PREFETCH = _settings.HOSPITAL_PREFETCH

# Disease detection/synonyms (config-driven)
DISEASE_EXPLICIT_TERMS = _settings.DISEASE_EXPLICIT_TERMS
DISEASE_SYNONYMS_JSON = _settings.DISEASE_SYNONYMS_JSON
