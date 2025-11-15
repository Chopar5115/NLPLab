"""
Модуль для обучения различных моделей эмбеддингов:
- Word2Vec (Skip-gram, CBOW)
- FastText (skipgram, cbow)
- GloVe
- Doc2Vec (PV-DM, PV-DBOW)
"""

import json
import time
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, TYPE_CHECKING, Any
from collections import Counter

# Gensim
from gensim.models import Word2Vec, FastText, Doc2Vec
from gensim.models.doc2vec import TaggedDocument

# GloVe - условный импорт для аннотаций типов
if TYPE_CHECKING:
    from glove import Corpus, Glove
else:
    # В runtime импортируем только если доступен
    try:
        from glove import Corpus, Glove
        GLOVE_AVAILABLE = True
    except ImportError:
        GLOVE_AVAILABLE = False
        Glove = None  # Заглушка для проверок типов
        Corpus = None
        logging.warning("GloVe не установлен. Используйте: pip install glove-python-binary")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class CorpusLoader:
    """Класс для загрузки и предобработки корпуса"""
    
    @staticmethod
    def load_corpus(corpus_path: str, max_docs: Optional[int] = None) -> List[Dict]:
        """Загружает корпус из JSONL файла"""
        documents = []
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_docs and i >= max_docs:
                    break
                doc = json.loads(line)
                documents.append(doc)
        logging.info(f"Загружено {len(documents)} документов")
        return documents
    
    @staticmethod
    def prepare_sentences(documents: List[Dict], text_field: str = 'text') -> List[List[str]]:
        """Подготавливает предложения для обучения word-level моделей"""
        sentences = []
        for doc in documents:
            text = doc.get(text_field, '')
            # Разбиваем на слова (простая токенизация по пробелам)
            words = text.lower().split()
            if words:
                sentences.append(words)
        logging.info(f"Подготовлено {len(sentences)} предложений")
        return sentences
    
    @staticmethod
    def prepare_tagged_documents(documents: List[Dict], text_field: str = 'text') -> List[TaggedDocument]:
        """Подготавливает документы для обучения Doc2Vec"""
        tagged_docs = []
        for idx, doc in enumerate(documents):
            text = doc.get(text_field, '')
            words = text.lower().split()
            if words:
                tagged_docs.append(TaggedDocument(words, [idx]))
        logging.info(f"Подготовлено {len(tagged_docs)} размеченных документов")
        return tagged_docs


class Word2VecTrainer:
    """Класс для обучения Word2Vec моделей"""
    
    def __init__(self):
        self.models = {}
    
    def train(self, sentences: List[List[str]], 
              vector_size: int = 100,
              window: int = 5,
              min_count: int = 5,
              sg: int = 0,  # 0=CBOW, 1=Skip-gram
              workers: int = 4,
              epochs: int = 5) -> Tuple[Word2Vec, Dict]:
        """
        Обучает Word2Vec модель
        
        Args:
            sentences: список предложений (список списков слов)
            vector_size: размерность векторов
            window: размер окна контекста
            min_count: минимальная частота слова
            sg: архитектура (0=CBOW, 1=Skip-gram)
            workers: количество потоков
            epochs: количество эпох
        """
        arch_name = 'Skip-gram' if sg == 1 else 'CBOW'
        model_name = f"Word2Vec_{arch_name}_dim{vector_size}_win{window}"
        
        logging.info(f"Начало обучения {model_name}")
        start_time = time.time()
        
        model = Word2Vec(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            workers=workers,
            epochs=epochs,
            seed=42
        )
        
        training_time = time.time() - start_time
        
        metrics = {
            'model_name': model_name,
            'model_type': 'Word2Vec',
            'architecture': arch_name,
            'vector_size': vector_size,
            'window': window,
            'min_count': min_count,
            'vocab_size': len(model.wv),
            'training_time': training_time,
            'epochs': epochs
        }
        
        logging.info(f"Обучение завершено за {training_time:.2f} сек. Словарь: {len(model.wv)} слов")
        
        self.models[model_name] = model
        return model, metrics
    
    def train_multiple_configs(self, sentences: List[List[str]], 
                               vector_sizes: List[int] = [100, 200, 300],
                               windows: List[int] = [5, 8, 10],
                               architectures: List[int] = [0, 1],
                               min_count: int = 5) -> List[Tuple[Word2Vec, Dict]]:
        """Обучает несколько моделей с разными конфигурациями"""
        results = []
        
        for vector_size in vector_sizes:
            for window in windows:
                for sg in architectures:
                    model, metrics = self.train(
                        sentences=sentences,
                        vector_size=vector_size,
                        window=window,
                        min_count=min_count,
                        sg=sg
                    )
                    results.append((model, metrics))
        
        return results


class FastTextTrainer:
    """Класс для обучения FastText моделей"""
    
    def __init__(self):
        self.models = {}
    
    def train(self, sentences: List[List[str]], 
              vector_size: int = 100,
              window: int = 5,
              min_count: int = 5,
              sg: int = 0,  # 0=CBOW, 1=Skip-gram
              workers: int = 4,
              epochs: int = 5,
              min_n: int = 3,
              max_n: int = 6) -> Tuple[FastText, Dict]:
        """
        Обучает FastText модель
        
        Args:
            sentences: список предложений
            vector_size: размерность векторов
            window: размер окна контекста
            min_count: минимальная частота слова
            sg: архитектура (0=CBOW, 1=Skip-gram)
            workers: количество потоков
            epochs: количество эпох
            min_n: минимальная длина n-грамм символов
            max_n: максимальная длина n-грамм символов
        """
        arch_name = 'skipgram' if sg == 1 else 'cbow'
        model_name = f"FastText_{arch_name}_dim{vector_size}_win{window}"
        
        logging.info(f"Начало обучения {model_name}")
        start_time = time.time()
        
        model = FastText(
            sentences=sentences,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            sg=sg,
            workers=workers,
            epochs=epochs,
            min_n=min_n,
            max_n=max_n,
            seed=42
        )
        
        training_time = time.time() - start_time
        
        metrics = {
            'model_name': model_name,
            'model_type': 'FastText',
            'architecture': arch_name,
            'vector_size': vector_size,
            'window': window,
            'min_count': min_count,
            'vocab_size': len(model.wv),
            'training_time': training_time,
            'epochs': epochs,
            'min_n': min_n,
            'max_n': max_n
        }
        
        logging.info(f"Обучение завершено за {training_time:.2f} сек. Словарь: {len(model.wv)} слов")
        
        self.models[model_name] = model
        return model, metrics
    
    def train_multiple_configs(self, sentences: List[List[str]], 
                               vector_sizes: List[int] = [100, 200, 300],
                               windows: List[int] = [5, 8, 10],
                               architectures: List[int] = [0, 1],
                               min_count: int = 5) -> List[Tuple[FastText, Dict]]:
        """Обучает несколько моделей с разными конфигурациями"""
        results = []
        
        for vector_size in vector_sizes:
            for window in windows:
                for sg in architectures:
                    model, metrics = self.train(
                        sentences=sentences,
                        vector_size=vector_size,
                        window=window,
                        min_count=min_count,
                        sg=sg
                    )
                    results.append((model, metrics))
        
        return results


class GloVeTrainer:
    """Класс для обучения GloVe моделей"""
    
    def __init__(self):
        self.models = {}
        if not GLOVE_AVAILABLE:
            raise ImportError("GloVe не установлен. Используйте: pip install glove-python-binary")
    
    def train(self, sentences: List[List[str]], 
              vector_size: int = 100,
              window: int = 5,
              min_count: int = 5,
              learning_rate: float = 0.05,
              epochs: int = 10,
              workers: int = 4) -> Tuple[Any, Dict]:
        """
        Обучает GloVe модель
        
        Args:
            sentences: список предложений
            vector_size: размерность векторов
            window: размер окна контекста
            min_count: минимальная частота слова
            learning_rate: скорость обучения
            epochs: количество эпох
            workers: количество потоков
        """
        model_name = f"GloVe_dim{vector_size}_win{window}"
        
        logging.info(f"Начало обучения {model_name}")
        start_time = time.time()
        
        # Создаем корпус для GloVe
        corpus = Corpus()
        corpus.fit(sentences, window=window)
        
        # Обучаем модель
        model = Glove(no_components=vector_size, learning_rate=learning_rate)
        model.fit(corpus.matrix, epochs=epochs, no_threads=workers, verbose=False)
        model.add_dictionary(corpus.dictionary)
        
        training_time = time.time() - start_time
        
        # Подсчитываем размер словаря (с учетом min_count)
        word_counts = Counter()
        for sentence in sentences:
            word_counts.update(sentence)
        vocab_size = sum(1 for count in word_counts.values() if count >= min_count)
        
        metrics = {
            'model_name': model_name,
            'model_type': 'GloVe',
            'vector_size': vector_size,
            'window': window,
            'min_count': min_count,
            'vocab_size': vocab_size,
            'training_time': training_time,
            'epochs': epochs,
            'learning_rate': learning_rate
        }
        
        logging.info(f"Обучение завершено за {training_time:.2f} сек. Словарь: {vocab_size} слов")
        
        self.models[model_name] = model
        return model, metrics
    
    def train_multiple_configs(self, sentences: List[List[str]], 
                               vector_sizes: List[int] = [100, 200, 300],
                               windows: List[int] = [5, 8, 10],
                               min_count: int = 5,
                               epochs: int = 10) -> List[Tuple[Any, Dict]]:
        """Обучает несколько моделей с разными конфигурациями"""
        results = []
        
        for vector_size in vector_sizes:
            for window in windows:
                model, metrics = self.train(
                    sentences=sentences,
                    vector_size=vector_size,
                    window=window,
                    min_count=min_count,
                    epochs=epochs
                )
                results.append((model, metrics))
        
        return results


class Doc2VecTrainer:
    """Класс для обучения Doc2Vec моделей"""
    
    def __init__(self):
        self.models = {}
    
    def train(self, tagged_documents: List[TaggedDocument], 
              vector_size: int = 100,
              window: int = 5,
              min_count: int = 5,
              dm: int = 1,  # 1=PV-DM, 0=PV-DBOW
              workers: int = 4,
              epochs: int = 10) -> Tuple[Doc2Vec, Dict]:
        """
        Обучает Doc2Vec модель
        
        Args:
            tagged_documents: список размеченных документов
            vector_size: размерность векторов
            window: размер окна контекста
            min_count: минимальная частота слова
            dm: архитектура (1=PV-DM, 0=PV-DBOW)
            workers: количество потоков
            epochs: количество эпох
        """
        arch_name = 'PV-DM' if dm == 1 else 'PV-DBOW'
        model_name = f"Doc2Vec_{arch_name}_dim{vector_size}_win{window}"
        
        logging.info(f"Начало обучения {model_name}")
        start_time = time.time()
        
        model = Doc2Vec(
            documents=tagged_documents,
            vector_size=vector_size,
            window=window,
            min_count=min_count,
            dm=dm,
            workers=workers,
            epochs=epochs,
            seed=42
        )
        
        training_time = time.time() - start_time
        
        metrics = {
            'model_name': model_name,
            'model_type': 'Doc2Vec',
            'architecture': arch_name,
            'vector_size': vector_size,
            'window': window,
            'min_count': min_count,
            'vocab_size': len(model.wv),
            'document_count': len(model.dv),
            'training_time': training_time,
            'epochs': epochs
        }
        
        logging.info(f"Обучение завершено за {training_time:.2f} сек. Словарь: {len(model.wv)} слов, Документов: {len(model.dv)}")
        
        self.models[model_name] = model
        return model, metrics
    
    def train_multiple_configs(self, tagged_documents: List[TaggedDocument], 
                               vector_sizes: List[int] = [100, 200, 300],
                               windows: List[int] = [5, 8, 10],
                               architectures: List[int] = [0, 1],
                               min_count: int = 5,
                               epochs: int = 10) -> List[Tuple[Doc2Vec, Dict]]:
        """Обучает несколько моделей с разными конфигурациями"""
        results = []
        
        for vector_size in vector_sizes:
            for window in windows:
                for dm in architectures:
                    model, metrics = self.train(
                        tagged_documents=tagged_documents,
                        vector_size=vector_size,
                        window=window,
                        min_count=min_count,
                        dm=dm,
                        epochs=epochs
                    )
                    results.append((model, metrics))
        
        return results


class ModelSaver:
    """Класс для сохранения обученных моделей"""
    
    @staticmethod
    def save_model(model, model_name: str, output_dir: str = "models"):
        """Сохраняет модель на диск"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        model_path = output_path / f"{model_name}.model"
        
        if isinstance(model, (Word2Vec, FastText, Doc2Vec)):
            model.save(str(model_path))
        elif GLOVE_AVAILABLE and hasattr(model, 'dictionary') and hasattr(model, 'word_vectors'):
            # GloVe сохраняется в формате word2vec
            # Проверяем по атрибутам, так как isinstance может не работать если Glove = None
            model_path_txt = output_path / f"{model_name}.txt"
            # Сохраняем вручную
            with open(model_path_txt, 'w', encoding='utf-8') as f:
                f.write(f"{len(model.dictionary)} {model.no_components}\n")
                for word, idx in model.dictionary.items():
                    vector = model.word_vectors[idx]
                    vector_str = ' '.join(map(str, vector))
                    f.write(f"{word} {vector_str}\n")
        
        logging.info(f"Модель сохранена: {model_path}")
    
    @staticmethod
    def load_model(model_path: str, model_type: str):
        """Загружает модель с диска"""
        if model_type in ['Word2Vec', 'FastText', 'Doc2Vec']:
            if model_type == 'Word2Vec':
                return Word2Vec.load(model_path)
            elif model_type == 'FastText':
                return FastText.load(model_path)
            elif model_type == 'Doc2Vec':
                return Doc2Vec.load(model_path)
        
        logging.info(f"Модель загружена: {model_path}")


if __name__ == "__main__":
    # Пример использования
    logging.info("Загрузка корпуса...")
    corpus_path = "../ria_ru_corpus_advanced_cleaned.jsonl"
    
    loader = CorpusLoader()
    documents = loader.load_corpus(corpus_path, max_docs=1000)  # Тестовая загрузка
    
    # Подготовка данных
    sentences = loader.prepare_sentences(documents)
    tagged_docs = loader.prepare_tagged_documents(documents)
    
    # Word2Vec
    logging.info("\n=== Обучение Word2Vec ===")
    w2v_trainer = Word2VecTrainer()
    w2v_model, w2v_metrics = w2v_trainer.train(sentences, vector_size=100, window=5, sg=1)
    print(f"Word2Vec метрики: {w2v_metrics}")
    
    # FastText
    logging.info("\n=== Обучение FastText ===")
    ft_trainer = FastTextTrainer()
    ft_model, ft_metrics = ft_trainer.train(sentences, vector_size=100, window=5, sg=1)
    print(f"FastText метрики: {ft_metrics}")
    
    # Doc2Vec
    logging.info("\n=== Обучение Doc2Vec ===")
    d2v_trainer = Doc2VecTrainer()
    d2v_model, d2v_metrics = d2v_trainer.train(tagged_docs, vector_size=100, window=5, dm=1)
    print(f"Doc2Vec метрики: {d2v_metrics}")
    
    # GloVe (если доступен)
    if GLOVE_AVAILABLE:
        logging.info("\n=== Обучение GloVe ===")
        glove_trainer = GloVeTrainer()
        glove_model, glove_metrics = glove_trainer.train(sentences, vector_size=100, window=5)
        print(f"GloVe метрики: {glove_metrics}")

