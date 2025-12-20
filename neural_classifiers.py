"""
Модуль для нейросетевых и трансформерных методов классификации:
- Простые архитектуры: MLP на эмбеддингах
- Сверточные нейросети: CNN для текста (Kim CNN)
- Рекуррентные нейросети: LSTM/GRU, BiRNN
- Гибридные архитектуры: CNN+LSTM, BiRNN+Attention
- Трансформерные модели: RuBERT, ruRoBERTa, DistilBERT
- Оптимизация: Knowledge Distillation, Quantization, Pruning
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from scipy.sparse import issparse
import warnings
warnings.filterwarnings('ignore')

# Попытка импорта TensorFlow/Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers, callbacks
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("[WARNING] TensorFlow/Keras не установлен. Установите: pip install tensorflow")

# Попытка импорта PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("[WARNING] PyTorch не установлен. Установите: pip install torch")

# Попытка импорта Transformers
try:
    from transformers import (
        AutoTokenizer, AutoModel, AutoModelForSequenceClassification,
        TrainingArguments, Trainer, DataCollatorWithPadding,
        BertTokenizer, BertModel, RobertaTokenizer, RobertaModel,
        DistilBertTokenizer, DistilBertModel,
        AutoConfig
    )
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[WARNING] Transformers не установлен. Установите: pip install transformers")

# Попытка импорта Sentence Transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("[WARNING] Sentence Transformers не установлен. Установите: pip install sentence-transformers")

# Попытка импорта модуля для борьбы с дисбалансом классов
try:
    from class_imbalance_handler import ClassImbalanceHandler
    CLASS_IMBALANCE_AVAILABLE = True
except ImportError:
    CLASS_IMBALANCE_AVAILABLE = False
    print("[WARNING] class_imbalance_handler не найден")


class NeuralClassifiers:
    """Класс для работы с нейросетевыми и трансформерными методами классификации"""
    
    def __init__(
        self,
        texts: Optional[List[str]] = None,
        y: Optional[np.ndarray] = None,
        embeddings: Optional[Union[np.ndarray, Dict]] = None,
        corpus_path: Optional[str] = None
    ):
        """
        Инициализация классификатора
        
        Args:
            texts: Список текстов для классификации
            y: Вектор меток (n_samples,)
            embeddings: Эмбеддинги текстов (n_samples, embedding_dim) или словарь эмбеддингов слов
            corpus_path: Путь к файлу корпуса в формате JSONL
        """
        self.texts = texts or []
        self.y = y
        self.embeddings = embeddings
        self.models = {}
        self.results = {}
        self.label_encoder = LabelEncoder()
        
        if texts is None and corpus_path is not None:
            self._load_corpus(corpus_path)
        
        if self.y is not None:
            self.y_encoded = self.label_encoder.fit_transform(self.y)
            self.n_classes = len(self.label_encoder.classes_)
        else:
            self.y_encoded = None
            self.n_classes = None
    
    def _load_corpus(self, corpus_path: str):
        """Загрузка корпуса из JSONL файла"""
        import json
        try:
            with open(corpus_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        doc = json.loads(line)
                        text = doc.get('text', '')
                        if text:
                            self.texts.append(text)
        except FileNotFoundError:
            raise FileNotFoundError(f"Файл корпуса не найден: {corpus_path}")
    
    # ==================== ПРОСТЫЕ АРХИТЕКТУРЫ ====================
    
    def mlp_classifier(
        self,
        X_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        hidden_layers: List[int] = [128, 64],
        activation: str = 'relu',
        dropout: float = 0.5,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50,
        test_size: float = 0.2,
        random_state: int = 42,
        use_embeddings: bool = True,
        use_class_weight: bool = False
    ) -> Dict[str, Any]:
        """
        Многослойный персептрон (MLP) на усредненных/суммированных эмбеддингах
        
        Args:
            X_train: Обучающая выборка (тексты или эмбеддинги)
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка
            y_test: Тестовая выборка меток
            hidden_layers: Список размеров скрытых слоев
            activation: Функция активации
            dropout: Коэффициент dropout
            learning_rate: Скорость обучения
            batch_size: Размер батча
            epochs: Количество эпох
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            use_embeddings: Использовать эмбеддинги (True) или векторизовать тексты (False)
            use_class_weight: Использовать взвешивание классов для борьбы с дисбалансом
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Подготовка данных
        if X_train is None:
            if use_embeddings and self.embeddings is not None:
                if isinstance(self.embeddings, dict):
                    # Словарь эмбеддингов слов - нужно усреднить по текстам
                    X = self._get_averaged_embeddings(self.texts, self.embeddings)
                else:
                    X = self.embeddings
            else:
                # Используем простую векторизацию (TF-IDF)
                from classical_vectorizers import ClassicalVectorizers
                vectorizer = ClassicalVectorizers(texts=self.texts)
                X, _, _ = vectorizer.tfidf_vectorization(max_features=5000)
                if issparse(X):
                    X = X.toarray()
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, self.y_encoded, test_size=test_size, random_state=random_state, stratify=self.y_encoded
            )
        
        input_dim = X_train.shape[1]
        n_classes = len(np.unique(y_train))
        
        # Построение модели
        model = models.Sequential()
        model.add(layers.Input(shape=(input_dim,)))
        
        for hidden_size in hidden_layers:
            model.add(layers.Dense(hidden_size, activation=activation))
            model.add(layers.Dropout(dropout))
        
        model.add(layers.Dense(n_classes, activation='softmax'))
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[TRAINING] MLP (layers={hidden_layers}, epochs={epochs})...")
        
        # Вычисление весов классов для sample_weight
        sample_weight = None
        if use_class_weight and CLASS_IMBALANCE_AVAILABLE:
            handler = ClassImbalanceHandler()
            sample_weight = handler.get_class_weights_for_neural_network(y_train, method='balanced')
            print("[INFO] Используется взвешивание классов для борьбы с дисбалансом")
        
        # Обучение
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1,
            sample_weight=sample_weight
        )
        
        # Предсказания
        y_pred_proba = model.predict(X_test)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"MLP_{len(hidden_layers)}layers"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': history.history
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def _get_averaged_embeddings(
        self,
        texts: List[str],
        word_embeddings: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """Получить усредненные эмбеддинги для текстов"""
        import re
        embeddings_list = []
        embedding_dim = next(iter(word_embeddings.values())).shape[0]
        
        for text in texts:
            words = re.findall(r'\b\w+\b', text.lower())
            word_vectors = []
            for word in words:
                if word in word_embeddings:
                    word_vectors.append(word_embeddings[word])
            
            if word_vectors:
                avg_embedding = np.mean(word_vectors, axis=0)
            else:
                avg_embedding = np.zeros(embedding_dim)
            embeddings_list.append(avg_embedding)
        
        return np.array(embeddings_list)
    
    # ==================== СВЕРТОЧНЫЕ НЕЙРОСЕТИ ====================
    
    def cnn_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        embedding_dim: int = 100,
        vocab_size: int = 10000,
        max_length: int = 500,
        num_filters: int = 100,
        filter_sizes: List[int] = [3, 4, 5],
        dropout: float = 0.5,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50,
        test_size: float = 0.2,
        random_state: int = 42,
        word_embeddings: Optional[Dict[str, np.ndarray]] = None,
        use_class_weight: bool = False
    ) -> Dict[str, Any]:
        """
        CNN для текста с 1D-свертками (архитектура Kim CNN)
        
        Args:
            X_train: Обучающая выборка текстов
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка текстов
            y_test: Тестовая выборка меток
            embedding_dim: Размерность эмбеддингов
            vocab_size: Размер словаря
            max_length: Максимальная длина последовательности
            num_filters: Количество фильтров для каждого размера
            filter_sizes: Размеры фильтров (n-grams)
            dropout: Коэффициент dropout
            learning_rate: Скорость обучения
            batch_size: Размер батча
            epochs: Количество эпох
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            word_embeddings: Словарь предобученных эмбеддингов слов
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Подготовка данных
        if X_train is None:
            X_train = self.texts
            y_train = self.y_encoded
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train
            )
        
        # Токенизация и создание последовательностей
        tokenizer = keras.preprocessing.text.Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(X_train)
        
        X_train_seq = tokenizer.texts_to_sequences(X_train)
        X_test_seq = tokenizer.texts_to_sequences(X_test)
        
        X_train_padded = pad_sequences(X_train_seq, maxlen=max_length, padding='post', truncating='post')
        X_test_padded = pad_sequences(X_test_seq, maxlen=max_length, padding='post', truncating='post')
        
        vocab_size = min(vocab_size, len(tokenizer.word_index) + 1)
        n_classes = len(np.unique(y_train))
        
        # Построение модели (Kim CNN) - корректно через Functional API
        inputs = layers.Input(shape=(max_length,))

        # Embedding слой
        if word_embeddings is not None:
            embedding_matrix = np.zeros((vocab_size, embedding_dim))
            for word, i in tokenizer.word_index.items():
                if i < vocab_size and word in word_embeddings:
                    embedding_matrix[i] = word_embeddings[word]
            x = layers.Embedding(
                vocab_size,
                embedding_dim,
                weights=[embedding_matrix],
                input_length=max_length,
                trainable=False,
            )(inputs)
        else:
            x = layers.Embedding(vocab_size, embedding_dim, input_length=max_length)(inputs)

        conv_outputs = []
        for fs in filter_sizes:
            conv = layers.Conv1D(num_filters, fs, activation="relu")(x)
            pool = layers.GlobalMaxPooling1D()(conv)
            conv_outputs.append(pool)

        if len(conv_outputs) > 1:
            x = layers.Concatenate()(conv_outputs)
        else:
            x = conv_outputs[0]

        x = layers.Dropout(dropout)(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(dropout)(x)
        outputs = layers.Dense(n_classes, activation="softmax")(x)

        model = models.Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[TRAINING] CNN (filters={filter_sizes}, epochs={epochs})...")
        
        # Вычисление весов классов для sample_weight
        sample_weight = None
        if use_class_weight and CLASS_IMBALANCE_AVAILABLE:
            handler = ClassImbalanceHandler()
            sample_weight = handler.get_class_weights_for_neural_network(y_train, method='balanced')
            print("[INFO] Используется взвешивание классов для борьбы с дисбалансом")
        
        # Обучение
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        history = model.fit(
            X_train_padded, y_train,
            validation_data=(X_test_padded, y_test),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1,
            sample_weight=sample_weight
        )
        
        # Предсказания
        y_pred_proba = model.predict(X_test_padded)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"CNN_{len(filter_sizes)}filters"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': history.history,
            'tokenizer': tokenizer
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    # ==================== РЕКУРРЕНТНЫЕ НЕЙРОСЕТИ ====================
    
    def lstm_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        embedding_dim: int = 100,
        vocab_size: int = 10000,
        max_length: int = 500,
        lstm_units: int = 128,
        bidirectional: bool = False,
        dropout: float = 0.5,
        recurrent_dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50,
        test_size: float = 0.2,
        random_state: int = 42,
        word_embeddings: Optional[Dict[str, np.ndarray]] = None,
        use_class_weight: bool = False
    ) -> Dict[str, Any]:
        """
        LSTM/GRU для учета долгосрочных зависимостей
        
        Args:
            X_train: Обучающая выборка текстов
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка текстов
            y_test: Тестовая выборка меток
            embedding_dim: Размерность эмбеддингов
            vocab_size: Размер словаря
            max_length: Максимальная длина последовательности
            lstm_units: Количество LSTM юнитов
            bidirectional: Использовать двунаправленный LSTM
            dropout: Коэффициент dropout
            recurrent_dropout: Коэффициент recurrent dropout
            learning_rate: Скорость обучения
            batch_size: Размер батча
            epochs: Количество эпох
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            word_embeddings: Словарь предобученных эмбеддингов слов
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Подготовка данных
        if X_train is None:
            X_train = self.texts
            y_train = self.y_encoded
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train
            )
        
        # Токенизация
        tokenizer = keras.preprocessing.text.Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(X_train)
        
        X_train_seq = tokenizer.texts_to_sequences(X_train)
        X_test_seq = tokenizer.texts_to_sequences(X_test)
        
        X_train_padded = pad_sequences(X_train_seq, maxlen=max_length, padding='post', truncating='post')
        X_test_padded = pad_sequences(X_test_seq, maxlen=max_length, padding='post', truncating='post')
        
        vocab_size = min(vocab_size, len(tokenizer.word_index) + 1)
        n_classes = len(np.unique(y_train))
        
        # Построение модели
        model = models.Sequential()
        
        # Embedding слой
        if word_embeddings is not None:
            embedding_matrix = np.zeros((vocab_size, embedding_dim))
            for word, i in tokenizer.word_index.items():
                if i < vocab_size and word in word_embeddings:
                    embedding_matrix[i] = word_embeddings[word]
            
            model.add(layers.Embedding(
                vocab_size, embedding_dim,
                weights=[embedding_matrix],
                input_length=max_length,
                trainable=False
            ))
        else:
            model.add(layers.Embedding(vocab_size, embedding_dim, input_length=max_length))
        
        # LSTM слой
        if bidirectional:
            model.add(layers.Bidirectional(
                layers.LSTM(lstm_units, dropout=dropout, recurrent_dropout=recurrent_dropout, return_sequences=False)
            ))
        else:
            model.add(layers.LSTM(
                lstm_units, dropout=dropout, recurrent_dropout=recurrent_dropout, return_sequences=False
            ))
        
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(n_classes, activation='softmax'))
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        model_type = "BiLSTM" if bidirectional else "LSTM"
        print(f"[TRAINING] {model_type} (units={lstm_units}, epochs={epochs})...")
        
        # Вычисление весов классов для sample_weight
        sample_weight = None
        if use_class_weight and CLASS_IMBALANCE_AVAILABLE:
            handler = ClassImbalanceHandler()
            sample_weight = handler.get_class_weights_for_neural_network(y_train, method='balanced')
            print("[INFO] Используется взвешивание классов для борьбы с дисбалансом")
        
        # Обучение
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        history = model.fit(
            X_train_padded, y_train,
            validation_data=(X_test_padded, y_test),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1,
            sample_weight=sample_weight
        )
        
        # Предсказания
        y_pred_proba = model.predict(X_test_padded)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"{model_type}_{lstm_units}units"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': history.history,
            'tokenizer': tokenizer
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def gru_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        embedding_dim: int = 100,
        vocab_size: int = 10000,
        max_length: int = 500,
        gru_units: int = 128,
        bidirectional: bool = False,
        dropout: float = 0.5,
        recurrent_dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50,
        test_size: float = 0.2,
        random_state: int = 42,
        word_embeddings: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        GRU для учета долгосрочных зависимостей (более быстрая альтернатива LSTM)
        
        Args аналогичны lstm_classifier, но используется GRU вместо LSTM
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Подготовка данных (аналогично LSTM)
        if X_train is None:
            X_train = self.texts
            y_train = self.y_encoded
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train
            )
        
        # Токенизация
        tokenizer = keras.preprocessing.text.Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(X_train)
        
        X_train_seq = tokenizer.texts_to_sequences(X_train)
        X_test_seq = tokenizer.texts_to_sequences(X_test)
        
        X_train_padded = pad_sequences(X_train_seq, maxlen=max_length, padding='post', truncating='post')
        X_test_padded = pad_sequences(X_test_seq, maxlen=max_length, padding='post', truncating='post')
        
        vocab_size = min(vocab_size, len(tokenizer.word_index) + 1)
        n_classes = len(np.unique(y_train))
        
        # Построение модели с GRU
        model = models.Sequential()
        
        # Embedding слой
        if word_embeddings is not None:
            embedding_matrix = np.zeros((vocab_size, embedding_dim))
            for word, i in tokenizer.word_index.items():
                if i < vocab_size and word in word_embeddings:
                    embedding_matrix[i] = word_embeddings[word]
            
            model.add(layers.Embedding(
                vocab_size, embedding_dim,
                weights=[embedding_matrix],
                input_length=max_length,
                trainable=False
            ))
        else:
            model.add(layers.Embedding(vocab_size, embedding_dim, input_length=max_length))
        
        # GRU слой
        if bidirectional:
            model.add(layers.Bidirectional(
                layers.GRU(gru_units, dropout=dropout, recurrent_dropout=recurrent_dropout, return_sequences=False)
            ))
        else:
            model.add(layers.GRU(
                gru_units, dropout=dropout, recurrent_dropout=recurrent_dropout, return_sequences=False
            ))
        
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(n_classes, activation='softmax'))
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        model_type = "BiGRU" if bidirectional else "GRU"
        print(f"[TRAINING] {model_type} (units={gru_units}, epochs={epochs})...")
        
        # Обучение
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        history = model.fit(
            X_train_padded, y_train,
            validation_data=(X_test_padded, y_test),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Предсказания
        y_pred_proba = model.predict(X_test_padded)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"{model_type}_{gru_units}units"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': history.history,
            'tokenizer': tokenizer
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    # ==================== ГИБРИДНЫЕ АРХИТЕКТУРЫ ====================
    
    def cnn_lstm_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        embedding_dim: int = 100,
        vocab_size: int = 10000,
        max_length: int = 500,
        num_filters: int = 64,
        filter_size: int = 3,
        lstm_units: int = 128,
        dropout: float = 0.5,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50,
        test_size: float = 0.2,
        random_state: int = 42,
        word_embeddings: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        CNN + LSTM: CNN извлекает локальные признаки, которые затем анализируются RNN
        
        Args:
            X_train: Обучающая выборка текстов
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка текстов
            y_test: Тестовая выборка меток
            embedding_dim: Размерность эмбеддингов
            vocab_size: Размер словаря
            max_length: Максимальная длина последовательности
            num_filters: Количество фильтров CNN
            filter_size: Размер фильтра CNN
            lstm_units: Количество LSTM юнитов
            dropout: Коэффициент dropout
            learning_rate: Скорость обучения
            batch_size: Размер батча
            epochs: Количество эпох
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            word_embeddings: Словарь предобученных эмбеддингов слов
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Подготовка данных
        if X_train is None:
            X_train = self.texts
            y_train = self.y_encoded
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train
            )
        
        # Токенизация
        tokenizer = keras.preprocessing.text.Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(X_train)
        
        X_train_seq = tokenizer.texts_to_sequences(X_train)
        X_test_seq = tokenizer.texts_to_sequences(X_test)
        
        X_train_padded = pad_sequences(X_train_seq, maxlen=max_length, padding='post', truncating='post')
        X_test_padded = pad_sequences(X_test_seq, maxlen=max_length, padding='post', truncating='post')
        
        vocab_size = min(vocab_size, len(tokenizer.word_index) + 1)
        n_classes = len(np.unique(y_train))
        
        # Построение модели
        model = models.Sequential()
        
        # Embedding слой
        if word_embeddings is not None:
            embedding_matrix = np.zeros((vocab_size, embedding_dim))
            for word, i in tokenizer.word_index.items():
                if i < vocab_size and word in word_embeddings:
                    embedding_matrix[i] = word_embeddings[word]
            
            model.add(layers.Embedding(
                vocab_size, embedding_dim,
                weights=[embedding_matrix],
                input_length=max_length,
                trainable=False
            ))
        else:
            model.add(layers.Embedding(vocab_size, embedding_dim, input_length=max_length))
        
        # CNN слой для извлечения локальных признаков
        model.add(layers.Conv1D(num_filters, filter_size, activation='relu'))
        model.add(layers.MaxPooling1D(pool_size=2))
        
        # LSTM слой для анализа последовательности признаков
        model.add(layers.LSTM(lstm_units, dropout=dropout, return_sequences=False))
        
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(64, activation='relu'))
        model.add(layers.Dropout(dropout))
        model.add(layers.Dense(n_classes, activation='softmax'))
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[TRAINING] CNN+LSTM (filters={num_filters}, lstm_units={lstm_units}, epochs={epochs})...")
        
        # Обучение
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        history = model.fit(
            X_train_padded, y_train,
            validation_data=(X_test_padded, y_test),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Предсказания
        y_pred_proba = model.predict(X_test_padded)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"CNN_LSTM_{num_filters}f_{lstm_units}u"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': history.history,
            'tokenizer': tokenizer
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def birnn_attention_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        embedding_dim: int = 100,
        vocab_size: int = 10000,
        max_length: int = 500,
        rnn_units: int = 128,
        dropout: float = 0.5,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50,
        test_size: float = 0.2,
        random_state: int = 42,
        word_embeddings: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict[str, Any]:
        """
        BiRNN + Attention: механизм внимания для фокусировки на ключевых словах
        
        Args:
            X_train: Обучающая выборка текстов
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка текстов
            y_test: Тестовая выборка меток
            embedding_dim: Размерность эмбеддингов
            vocab_size: Размер словаря
            max_length: Максимальная длина последовательности
            rnn_units: Количество RNN юнитов
            dropout: Коэффициент dropout
            learning_rate: Скорость обучения
            batch_size: Размер батча
            epochs: Количество эпох
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            word_embeddings: Словарь предобученных эмбеддингов слов
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Подготовка данных
        if X_train is None:
            X_train = self.texts
            y_train = self.y_encoded
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train
            )
        
        # Токенизация
        tokenizer = keras.preprocessing.text.Tokenizer(num_words=vocab_size, oov_token='<OOV>')
        tokenizer.fit_on_texts(X_train)
        
        X_train_seq = tokenizer.texts_to_sequences(X_train)
        X_test_seq = tokenizer.texts_to_sequences(X_test)
        
        X_train_padded = pad_sequences(X_train_seq, maxlen=max_length, padding='post', truncating='post')
        X_test_padded = pad_sequences(X_test_seq, maxlen=max_length, padding='post', truncating='post')
        
        vocab_size = min(vocab_size, len(tokenizer.word_index) + 1)
        n_classes = len(np.unique(y_train))
        
        # Построение модели с Attention
        inputs = layers.Input(shape=(max_length,))
        
        # Embedding слой
        if word_embeddings is not None:
            embedding_matrix = np.zeros((vocab_size, embedding_dim))
            for word, i in tokenizer.word_index.items():
                if i < vocab_size and word in word_embeddings:
                    embedding_matrix[i] = word_embeddings[word]
            
            embedding_layer = layers.Embedding(
                vocab_size, embedding_dim,
                weights=[embedding_matrix],
                input_length=max_length,
                trainable=False
            )
        else:
            embedding_layer = layers.Embedding(vocab_size, embedding_dim, input_length=max_length)
        
        embedded = embedding_layer(inputs)
        
        # Bidirectional LSTM
        lstm_out = layers.Bidirectional(
            layers.LSTM(rnn_units, dropout=dropout, return_sequences=True)
        )(embedded)
        
        # Attention механизм
        attention = layers.Dense(1, activation='tanh')(lstm_out)
        attention = layers.Flatten()(attention)
        attention = layers.Activation('softmax')(attention)
        attention = layers.RepeatVector(rnn_units * 2)(attention)  # *2 для bidirectional
        attention = layers.Permute([2, 1])(attention)
        
        attention_output = layers.Multiply()([lstm_out, attention])
        attention_output = layers.Lambda(lambda x: keras.backend.sum(x, axis=1))(attention_output)
        
        # Классификация
        output = layers.Dropout(dropout)(attention_output)
        output = layers.Dense(64, activation='relu')(output)
        output = layers.Dropout(dropout)(output)
        output = layers.Dense(n_classes, activation='softmax')(output)
        
        model = models.Model(inputs=inputs, outputs=output)
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"[TRAINING] BiRNN+Attention (units={rnn_units}, epochs={epochs})...")
        
        # Обучение
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        history = model.fit(
            X_train_padded, y_train,
            validation_data=(X_test_padded, y_test),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping],
            verbose=1
        )
        
        # Предсказания
        y_pred_proba = model.predict(X_test_padded)
        y_pred = np.argmax(y_pred_proba, axis=1)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"BiRNN_Attention_{rnn_units}units"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'history': history.history,
            'tokenizer': tokenizer
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    # ==================== ТРАНСФОРМЕРНЫЕ МОДЕЛИ ====================
    
    def rubert_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        model_name: str = "DeepPavlov/rubert-base-cased",
        max_length: int = 512,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        epochs: int = 3,
        test_size: float = 0.2,
        random_state: int = 42,
        use_fp16: bool = False
    ) -> Dict[str, Any]:
        """
        Fine-tuning RuBERT для классификации
        
        Args:
            X_train: Обучающая выборка текстов
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка текстов
            y_test: Тестовая выборка меток
            model_name: Название модели из HuggingFace
            max_length: Максимальная длина последовательности
            batch_size: Размер батча
            learning_rate: Скорость обучения
            epochs: Количество эпох
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            use_fp16: Использовать mixed precision training
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers не установлен. Установите: pip install transformers")
        
        # Подготовка данных
        if X_train is None:
            X_train = self.texts
            y_train = self.y_encoded
            X_train, X_test, y_train, y_test = train_test_split(
                X_train, y_train, test_size=test_size, random_state=random_state, stratify=y_train
            )
        
        n_classes = len(np.unique(y_train))
        
        # Загрузка токенизатора и модели
        print(f"[LOADING] Загрузка модели {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=n_classes
        )
        
        # Токенизация
        def tokenize_function(texts):
            return tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="np"  # Используем numpy для совместимости
            )
        
        train_encodings = tokenize_function(X_train)
        test_encodings = tokenize_function(X_test)
        
        # Создание датасета для PyTorch
        if PYTORCH_AVAILABLE:
            class TextDataset(Dataset):
                def __init__(self, encodings, labels):
                    self.encodings = encodings
                    self.labels = labels
                
                def __getitem__(self, idx):
                    item = {
                        'input_ids': torch.tensor(self.encodings['input_ids'][idx], dtype=torch.long),
                        'attention_mask': torch.tensor(self.encodings['attention_mask'][idx], dtype=torch.long)
                    }
                    item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
                    return item
                
                def __len__(self):
                    return len(self.labels)
            
            train_dataset = TextDataset(train_encodings, y_train)
            test_dataset = TextDataset(test_encodings, y_test)
            
            # Обучение с использованием Trainer
            training_args = TrainingArguments(
                output_dir='./rubert_results',
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                learning_rate=learning_rate,
                weight_decay=0.01,
                logging_dir='./logs',
                logging_steps=10,
                eval_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True,
                fp16=use_fp16
            )
            
            def compute_metrics(eval_pred):
                predictions, labels = eval_pred
                predictions = np.argmax(predictions, axis=1)
                return {
                    'accuracy': accuracy_score(labels, predictions),
                    'f1': f1_score(labels, predictions, average='weighted', zero_division=0)
                }
            
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=test_dataset,
                compute_metrics=compute_metrics
            )
            
            print(f"[TRAINING] RuBERT fine-tuning (epochs={epochs})...")
            trainer.train()
            
            # Предсказания
            predictions = trainer.predict(test_dataset)
            y_pred_proba = torch.softmax(torch.tensor(predictions.predictions), dim=1).numpy()
            y_pred = np.argmax(y_pred_proba, axis=1)
            
        else:
            # Упрощенная версия без Trainer (требует ручной реализации)
            print("[WARNING] PyTorch не установлен. Используется упрощенная версия.")
            # Здесь можно использовать pipeline для инференса
            classifier = pipeline(
                "text-classification",
                model=model_name,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
            
            # Предсказания (упрощенная версия)
            y_pred = []
            y_pred_proba = []
            for text in X_test[:100]:  # Ограничиваем для демонстрации
                result = classifier(text[:512])[0]
                y_pred.append(result['label'])
                y_pred_proba.append(result['score'])
            
            y_pred = np.array(y_pred)
            y_pred_proba = np.array(y_pred_proba)
        
        # Метрики
        metrics = self._calculate_metrics(y_test[:len(y_pred)], y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name_short = model_name.split('/')[-1]
        self.models[f"RuBERT_{model_name_short}"] = model
        self.results[f"RuBERT_{model_name_short}"] = {
            'model': model,
            'tokenizer': tokenizer,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[f"RuBERT_{model_name_short}"]
    
    def ruroberta_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        model_name: str = "sberbank-ai/ruRoberta-large",
        max_length: int = 512,
        batch_size: int = 8,  # Меньше для large модели
        learning_rate: float = 2e-5,
        epochs: int = 3,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Fine-tuning ruRoBERTa для классификации
        
        Args аналогичны rubert_classifier, но используется ruRoBERTa
        """
        # Используем тот же метод, что и для RuBERT
        return self.rubert_classifier(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            test_size=test_size,
            random_state=random_state
        )
    
    def distilbert_classifier(
        self,
        X_train: Optional[List[str]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[List[str]] = None,
        y_test: Optional[np.ndarray] = None,
        model_name: str = "distilbert-base-multilingual-cased",
        max_length: int = 512,
        batch_size: int = 32,  # Больше для легковесной модели
        learning_rate: float = 2e-5,
        epochs: int = 3,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Fine-tuning DistilBERT для классификации (легковесная модель)
        
        Args аналогичны rubert_classifier, но используется DistilBERT
        """
        # Используем тот же метод, что и для RuBERT
        return self.rubert_classifier(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            learning_rate=learning_rate,
            epochs=epochs,
            test_size=test_size,
            random_state=random_state
        )
    
    # ==================== ОПТИМИЗАЦИЯ МОДЕЛЕЙ ====================
    
    def knowledge_distillation(
        self,
        teacher_model: Any,
        X_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
        student_hidden_layers: List[int] = [64, 32],
        temperature: float = 3.0,
        alpha: float = 0.5,
        learning_rate: float = 0.001,
        batch_size: int = 32,
        epochs: int = 50
    ) -> Dict[str, Any]:
        """
        Knowledge Distillation для создания компактных моделей
        
        Args:
            teacher_model: Обученная большая модель (учитель)
            X_train: Обучающая выборка
            y_train: Обучающая выборка меток
            student_hidden_layers: Архитектура студента
            temperature: Температура для softmax
            alpha: Вес между hard и soft targets
            learning_rate: Скорость обучения
            batch_size: Размер батча
            epochs: Количество эпох
            
        Returns:
            Словарь с моделью студента и метриками
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        # Получаем soft predictions от учителя
        teacher_predictions = teacher_model.predict(X_train)
        teacher_soft = teacher_predictions / temperature
        
        # Создаем модель студента
        input_dim = X_train.shape[1]
        n_classes = teacher_predictions.shape[1]
        
        student = models.Sequential()
        student.add(layers.Input(shape=(input_dim,)))
        
        for hidden_size in student_hidden_layers:
            student.add(layers.Dense(hidden_size, activation='relu'))
            student.add(layers.Dropout(0.5))
        
        student.add(layers.Dense(n_classes, activation='softmax'))
        
        # Функция потерь для distillation
        def distillation_loss(y_true, y_pred):
            # Hard loss
            hard_loss = keras.losses.sparse_categorical_crossentropy(y_train, y_pred)
            # Soft loss
            soft_loss = keras.losses.categorical_crossentropy(teacher_soft, y_pred / temperature)
            return alpha * hard_loss + (1 - alpha) * soft_loss
        
        student.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss=distillation_loss,
            metrics=['accuracy']
        )
        
        print(f"[TRAINING] Knowledge Distillation (student_layers={student_hidden_layers})...")
        
        history = student.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            verbose=1
        )
        
        model_name = f"Distilled_{len(student_hidden_layers)}layers"
        self.models[model_name] = student
        self.results[model_name] = {
            'model': student,
            'history': history.history
        }
        
        return self.results[model_name]
    
    def quantize_model(
        self,
        model: Any,
        representative_dataset: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Квантование модели для ускорения инференса
        
        Args:
            model: Модель для квантования
            representative_dataset: Репрезентативный датасет для калибровки
            
        Returns:
            Квантованная модель
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        try:
            import tensorflow_model_optimization as tfmot
            
            # Квантование после обучения
            quantize_model = tfmot.quantization.keras.quantize_model
            quantized_model = quantize_model(model)
            
            print("[INFO] Модель квантована успешно")
            
            return {
                'quantized_model': quantized_model,
                'original_size': model.count_params(),
                'quantized_size': quantized_model.count_params()
            }
        except ImportError:
            print("[WARNING] tensorflow-model-optimization не установлен. Установите: pip install tensorflow-model-optimization")
            return {'error': 'tensorflow-model-optimization не установлен'}
    
    def prune_model(
        self,
        model: Any,
        X_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
        sparsity: float = 0.5,
        epochs: int = 10,
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """
        Pruning для удаления несущественных весов
        
        Args:
            model: Модель для pruning
            X_train: Обучающая выборка
            y_train: Обучающая выборка меток
            sparsity: Целевая разреженность (0.0 - 1.0)
            epochs: Количество эпох для fine-tuning после pruning
            batch_size: Размер батча
            
        Returns:
            Pruned модель
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow не установлен. Установите: pip install tensorflow")
        
        try:
            import tensorflow_model_optimization as tfmot
            
            # Настройка pruning
            pruning_params = {
                'pruning_schedule': tfmot.sparsity.keras.PolynomialDecay(
                    initial_sparsity=0.0,
                    final_sparsity=sparsity,
                    begin_step=0,
                    end_step=len(X_train) // batch_size * epochs
                )
            }
            
            # Применение pruning
            prune_low_magnitude = tfmot.sparsity.keras.prune_low_magnitude
            model_for_pruning = prune_low_magnitude(model, **pruning_params)
            
            # Компиляция с оптимизатором для pruning
            model_for_pruning.compile(
                optimizer=optimizers.Adam(learning_rate=0.001),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            # Callback для обновления pruning
            callbacks_list = [
                tfmot.sparsity.keras.UpdatePruningStep(),
                callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
            ]
            
            print(f"[TRAINING] Pruning модели (target_sparsity={sparsity}, epochs={epochs})...")
            
            # Fine-tuning с pruning
            if X_train is not None and y_train is not None:
                history = model_for_pruning.fit(
                    X_train, y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    callbacks=callbacks_list,
                    verbose=1
                )
            else:
                history = None
            
            # Удаление обертки pruning для инференса
            model_for_export = tfmot.sparsity.keras.strip_pruning(model_for_pruning)
            
            print("[INFO] Модель обрезана успешно")
            
            return {
                'pruned_model': model_for_export,
                'original_size': model.count_params(),
                'pruned_size': model_for_export.count_params(),
                'sparsity': sparsity,
                'history': history.history if history else None
            }
        except ImportError:
            print("[WARNING] tensorflow-model-optimization не установлен. Установите: pip install tensorflow-model-optimization")
            return {'error': 'tensorflow-model-optimization не установлен'}
    
    # ==================== ВСПОМОГАТЕЛЬНЫЕ МЕТОДЫ ====================
    
    def _calculate_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Вычисление метрик классификации
        
        Args:
            y_true: Истинные метки
            y_pred: Предсказанные метки
            y_pred_proba: Вероятности классов
            
        Returns:
            Словарь с метриками
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
        }
        
        # ROC-AUC для бинарной/многоклассовой классификации
        if y_pred_proba is not None:
            n_classes = len(np.unique(y_true))
            if n_classes == 2:
                try:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                except:
                    metrics['roc_auc'] = None
            else:
                try:
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_pred_proba, multi_class='ovr', average='weighted'
                    )
                except:
                    metrics['roc_auc'] = None
        
        return metrics
    
    def compare_models(self) -> pd.DataFrame:
        """
        Сравнение всех обученных моделей
        
        Returns:
            DataFrame со сравнением метрик
        """
        if not self.results:
            print("[WARNING] Нет обученных моделей для сравнения")
            return pd.DataFrame()
        
        comparison = []
        for model_name, result in self.results.items():
            metrics = result['metrics']
            comparison.append({
                'model': model_name,
                'accuracy': metrics.get('accuracy', 0),
                'precision': metrics.get('precision', 0),
                'recall': metrics.get('recall', 0),
                'f1': metrics.get('f1', 0),
                'roc_auc': metrics.get('roc_auc', None)
            })
        
        df = pd.DataFrame(comparison)
        df = df.sort_values('f1', ascending=False)
        
        print("\n" + "="*60)
        print("СРАВНЕНИЕ НЕЙРОСЕТЕВЫХ МОДЕЛЕЙ")
        print("="*60)
        print(df.to_string(index=False))
        
        return df
    
    def get_best_model(self, metric: str = 'f1') -> Tuple[str, Any]:
        """
        Получить лучшую модель по указанной метрике
        
        Args:
            metric: Метрика для сравнения ('f1', 'accuracy', 'precision', 'recall')
            
        Returns:
            Tuple (название модели, результат)
        """
        if not self.results:
            raise ValueError("Нет обученных моделей")
        
        best_model_name = None
        best_score = -1
        
        for model_name, result in self.results.items():
            score = result['metrics'].get(metric, 0)
            if score > best_score:
                best_score = score
                best_model_name = model_name
        
        return best_model_name, self.results[best_model_name]


def main():
    """Основная функция для демонстрации работы модуля"""
    print("="*60)
    print("НЕЙРОСЕТЕВЫЕ И ТРАНСФОРМЕРНЫЕ МЕТОДЫ КЛАССИФИКАЦИИ")
    print("="*60)
    
    print("\n[INFO] Для использования модуля необходимо:")
    print("1. Загрузить данные (texts, y)")
    print("2. Инициализировать NeuralClassifiers(texts, y)")
    print("3. Вызвать методы обучения моделей")
    print("\nПример:")
    print("""
    from neural_classifiers import NeuralClassifiers
    
    # Инициализация
    classifier = NeuralClassifiers(texts=texts, y=labels)
    
    # MLP на эмбеддингах
    result = classifier.mlp_classifier(hidden_layers=[128, 64])
    
    # CNN
    result = classifier.cnn_classifier(num_filters=100, filter_sizes=[3, 4, 5])
    
    # LSTM
    result = classifier.lstm_classifier(lstm_units=128, bidirectional=True)
    
    # Трансформеры
    result = classifier.rubert_classifier(model_name="DeepPavlov/rubert-base-cased")
    
    # Сравнение моделей
    comparison = classifier.compare_models()
    """)


if __name__ == "__main__":
    main()

