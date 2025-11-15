"""
Vector Models Package - Модели эмбеддингов для NLP

Для использования импортируйте напрямую из модулей:
    from vector_models.embedding_models import Word2VecTrainer
    from vector_models.embedding_evaluation import WordEmbeddingsEvaluator
"""

__version__ = "1.0.0"

# Ленивый импорт - модули импортируются только при использовании
__all__ = [
    "embedding_models",
    "embedding_evaluation",
    "train_embeddings_experiments",
    "embeddings_visualization",
    "quick_test_embeddings",
    "use_embeddings_example",
    "check_dependencies",
]

