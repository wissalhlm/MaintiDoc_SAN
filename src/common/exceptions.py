"""Exceptions métier de MaintiDoc."""


class MaintiDocError(Exception):
    """Erreur de base de l'application."""


class IngestionError(MaintiDocError):
    """Erreur lors de l'ingestion d'un document."""


class EmbeddingError(MaintiDocError):
    """Erreur lors du calcul d'embeddings."""


class VectorStoreError(MaintiDocError):
    """Erreur du stockage vectoriel."""


class RetrievalError(MaintiDocError):
    """Erreur de recherche documentaire."""


class LLMError(MaintiDocError):
    """Erreur d'appel ou de génération du modèle local."""


class SecurityError(MaintiDocError):
    """Erreur d'authentification, d'autorisation ou de validation."""


class ApprovalRequiredError(MaintiDocError):
    """Une action sensible nécessite une validation humaine."""
