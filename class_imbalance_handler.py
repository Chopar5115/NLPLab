"""
Модуль для борьбы с дисбалансом классов в текстовых данных:
- Взвешивание классов (class_weight в scikit-learn, веса в функциях потерь)
- Сэмплирование (Random Under/Over-sampling, SMOTE, ADASYN)
- Аугментация текстовых данных (синонимы, вставка/удаление/замена, Back Translation, EDA)
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union, Any
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Попытка импорта imbalanced-learn
try:
    from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek, SMOTEENN
    IMBALANCED_LEARN_AVAILABLE = True
except ImportError:
    IMBALANCED_LEARN_AVAILABLE = False
    print("[WARNING] imbalanced-learn не установлен. Установите: pip install imbalanced-learn")

# Попытка импорта nlpaug
try:
    import nlpaug.augmenter.word as naw
    import nlpaug.augmenter.sentence as nas
    NLPAUG_AVAILABLE = True
except ImportError:
    NLPAUG_AVAILABLE = False
    print("[WARNING] nlpaug не установлен. Установите: pip install nlpaug")

# Попытка импорта googletrans для Back Translation
try:
    from googletrans import Translator
    GOOGLETRANS_AVAILABLE = True
except ImportError:
    GOOGLETRANS_AVAILABLE = False
    print("[WARNING] googletrans не установлен. Установите: pip install googletrans==4.0.0rc1")

# Попытка импорта transformers для контролируемого аугментирования
try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("[WARNING] transformers не установлен для аугментации")

# Попытка импорта NLTK для WordNet
try:
    import nltk
    from nltk.corpus import wordnet
    from nltk.tokenize import word_tokenize
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('wordnet', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("[WARNING] NLTK не установлен. Установите: pip install nltk")

# Попытка импорта pymorphy3 для русского языка
try:
    import pymorphy3
    PYMORPHY3_AVAILABLE = True
except ImportError:
    PYMORPHY3_AVAILABLE = False
    print("[WARNING] pymorphy3 не установлен для работы с русским языком")


class ClassImbalanceHandler:
    """Класс для борьбы с дисбалансом классов в текстовых данных"""
    
    def __init__(self, language: str = 'ru'):
        """
        Инициализация обработчика дисбаланса классов
        
        Args:
            language: Язык данных ('ru' для русского, 'en' для английского)
        """
        self.language = language
        self.morph = None
        if language == 'ru' and PYMORPHY3_AVAILABLE:
            self.morph = pymorphy3.MorphAnalyzer()
    
    # ==================== ВЗВЕШИВАНИЕ КЛАССОВ ====================
    
    def compute_class_weights(
        self,
        y: np.ndarray,
        method: str = 'balanced'
    ) -> Dict[int, float]:
        """
        Вычисление весов классов для использования в моделях
        
        Args:
            y: Вектор меток
            method: Метод вычисления весов ('balanced', 'balanced_subsample', или dict)
            
        Returns:
            Словарь весов классов {класс: вес}
        """
        from sklearn.utils.class_weight import compute_class_weight
        
        unique_classes = np.unique(y)
        
        if method == 'balanced':
            weights = compute_class_weight(
                'balanced',
                classes=unique_classes,
                y=y
            )
        elif method == 'balanced_subsample':
            # Для Random Forest с balanced_subsample
            weights = compute_class_weight(
                'balanced',
                classes=unique_classes,
                y=y
            )
        else:
            # Пользовательские веса
            if isinstance(method, dict):
                return method
            else:
                weights = compute_class_weight(
                    'balanced',
                    classes=unique_classes,
                    y=y
                )
        
        class_weights = dict(zip(unique_classes, weights))
        return class_weights
    
    def get_class_weight_dict_for_sklearn(
        self,
        y: np.ndarray,
        method: str = 'balanced'
    ) -> Dict[int, float]:
        """
        Получить словарь весов классов для использования в scikit-learn моделях
        
        Args:
            y: Вектор меток
            method: Метод вычисления весов
            
        Returns:
            Словарь весов для параметра class_weight
        """
        return self.compute_class_weights(y, method)
    
    def get_class_weights_for_neural_network(
        self,
        y: np.ndarray,
        method: str = 'balanced'
    ) -> np.ndarray:
        """
        Получить массив весов для использования в функциях потерь нейросетей
        
        Args:
            y: Вектор меток
            method: Метод вычисления весов
            
        Returns:
            Массив весов для каждого образца
        """
        class_weights = self.compute_class_weights(y, method)
        sample_weights = np.array([class_weights[label] for label in y])
        return sample_weights
    
    # ==================== СЭМПЛИРОВАНИЕ ====================
    
    def random_oversampling(
        self,
        X: Union[np.ndarray, List[str]],
        y: np.ndarray,
        sampling_strategy: Union[str, float, Dict] = 'auto',
        random_state: int = 42
    ) -> Tuple[Union[np.ndarray, List[str]], np.ndarray]:
        """
        Случайная перевыборка (Random Over-sampling)
        
        Args:
            X: Матрица признаков или список текстов
            y: Вектор меток
            sampling_strategy: Стратегия сэмплирования
            random_state: Seed для воспроизводимости
            
        Returns:
            Tuple (X_resampled, y_resampled)
        """
        if not IMBALANCED_LEARN_AVAILABLE:
            raise ImportError("imbalanced-learn не установлен. Установите: pip install imbalanced-learn")
        
        # Для текстовых данных нужно работать с эмбеддингами
        if isinstance(X, list):
            raise ValueError("Для текстовых данных используйте oversampling_texts или сначала векторизуйте тексты")
        
        ros = RandomOverSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )
        X_resampled, y_resampled = ros.fit_resample(X, y)
        
        return X_resampled, y_resampled
    
    def random_undersampling(
        self,
        X: Union[np.ndarray, List[str]],
        y: np.ndarray,
        sampling_strategy: Union[str, float, Dict] = 'auto',
        random_state: int = 42
    ) -> Tuple[Union[np.ndarray, List[str]], np.ndarray]:
        """
        Случайная недо-выборка (Random Under-sampling)
        
        Args:
            X: Матрица признаков или список текстов
            y: Вектор меток
            sampling_strategy: Стратегия сэмплирования
            random_state: Seed для воспроизводимости
            
        Returns:
            Tuple (X_resampled, y_resampled)
        """
        if not IMBALANCED_LEARN_AVAILABLE:
            raise ImportError("imbalanced-learn не установлен. Установите: pip install imbalanced-learn")
        
        if isinstance(X, list):
            raise ValueError("Для текстовых данных используйте undersampling_texts или сначала векторизуйте тексты")
        
        rus = RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )
        X_resampled, y_resampled = rus.fit_resample(X, y)
        
        return X_resampled, y_resampled
    
    def smote_sampling(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sampling_strategy: Union[str, float, Dict] = 'auto',
        k_neighbors: int = 5,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        SMOTE (Synthetic Minority Oversampling Technique) в пространстве эмбеддингов
        
        Args:
            X: Матрица признаков (эмбеддинги)
            y: Вектор меток
            sampling_strategy: Стратегия сэмплирования
            k_neighbors: Количество соседей для SMOTE
            random_state: Seed для воспроизводимости
            
        Returns:
            Tuple (X_resampled, y_resampled)
        """
        if not IMBALANCED_LEARN_AVAILABLE:
            raise ImportError("imbalanced-learn не установлен. Установите: pip install imbalanced-learn")
        
        smote = SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state
        )
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        return X_resampled, y_resampled
    
    def adasyn_sampling(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sampling_strategy: Union[str, float, Dict] = 'auto',
        n_neighbors: int = 5,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        ADASYN (Adaptive Synthetic Sampling) в пространстве эмбеддингов
        
        Args:
            X: Матрица признаков (эмбеддинги)
            y: Вектор меток
            sampling_strategy: Стратегия сэмплирования
            n_neighbors: Количество соседей для ADASYN
            random_state: Seed для воспроизводимости
            
        Returns:
            Tuple (X_resampled, y_resampled)
        """
        if not IMBALANCED_LEARN_AVAILABLE:
            raise ImportError("imbalanced-learn не установлен. Установите: pip install imbalanced-learn")
        
        adasyn = ADASYN(
            sampling_strategy=sampling_strategy,
            n_neighbors=n_neighbors,
            random_state=random_state
        )
        X_resampled, y_resampled = adasyn.fit_resample(X, y)
        
        return X_resampled, y_resampled
    
    def smote_tomek_combination(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sampling_strategy: Union[str, float, Dict] = 'auto',
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Комбинация SMOTE + Tomek Links (очистка границы классов)
        
        Args:
            X: Матрица признаков (эмбеддинги)
            y: Вектор меток
            sampling_strategy: Стратегия сэмплирования
            random_state: Seed для воспроизводимости
            
        Returns:
            Tuple (X_resampled, y_resampled)
        """
        if not IMBALANCED_LEARN_AVAILABLE:
            raise ImportError("imbalanced-learn не установлен. Установите: pip install imbalanced-learn")
        
        smote_tomek = SMOTETomek(
            sampling_strategy=sampling_strategy,
            random_state=random_state
        )
        X_resampled, y_resampled = smote_tomek.fit_resample(X, y)
        
        return X_resampled, y_resampled
    
    # ==================== АУГМЕНТАЦИЯ ТЕКСТОВЫХ ДАННЫХ ====================
    
    def synonym_replacement(
        self,
        text: str,
        aug_p: float = 0.3,
        n_aug: int = 1
    ) -> List[str]:
        """
        Замена слов синонимами с использованием WordNet (для английского) или словарей
        
        Args:
            text: Исходный текст
            aug_p: Вероятность замены слова
            n_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        if self.language == 'en' and NLTK_AVAILABLE:
            return self._synonym_replacement_en(text, aug_p, n_aug)
        elif self.language == 'ru':
            return self._synonym_replacement_ru(text, aug_p, n_aug)
        else:
            return [text] * n_aug
    
    def _synonym_replacement_en(
        self,
        text: str,
        aug_p: float,
        n_aug: int
    ) -> List[str]:
        """Замена синонимами для английского языка"""
        words = word_tokenize(text)
        augmented_texts = []
        
        for _ in range(n_aug):
            new_words = words.copy()
            num_changes = max(1, int(len(new_words) * aug_p))
            indices = np.random.choice(len(new_words), num_changes, replace=False)
            
            for idx in indices:
                word = new_words[idx]
                synonyms = []
                for syn in wordnet.synsets(word):
                    for lemma in syn.lemmas():
                        synonym = lemma.name().replace('_', ' ')
                        if synonym != word and synonym not in synonyms:
                            synonyms.append(synonym)
                
                if synonyms:
                    new_words[idx] = np.random.choice(synonyms)
            
            augmented_texts.append(' '.join(new_words))
        
        return augmented_texts
    
    def _synonym_replacement_ru(
        self,
        text: str,
        aug_p: float,
        n_aug: int
    ) -> List[str]:
        """Замена синонимами для русского языка (упрощенная версия)"""
        # Для русского языка можно использовать pymorphy3 и словари синонимов
        # Здесь упрощенная версия - можно расширить с использованием словарей
        words = text.split()
        augmented_texts = []
        
        for _ in range(n_aug):
            new_words = words.copy()
            num_changes = max(1, int(len(new_words) * aug_p))
            indices = np.random.choice(len(new_words), num_changes, replace=False)
            
            # Упрощенная версия - можно добавить словарь синонимов
            for idx in indices:
                # Здесь можно использовать внешний словарь синонимов
                pass
            
            augmented_texts.append(' '.join(new_words))
        
        return augmented_texts if augmented_texts else [text] * n_aug
    
    def random_insertion(
        self,
        text: str,
        aug_p: float = 0.3,
        n_aug: int = 1
    ) -> List[str]:
        """
        Случайная вставка слов
        
        Args:
            text: Исходный текст
            aug_p: Вероятность вставки
            n_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        words = text.split()
        if len(words) < 2:
            return [text] * n_aug
        
        augmented_texts = []
        vocab = list(set(words))
        
        for _ in range(n_aug):
            new_words = words.copy()
            num_insertions = max(1, int(len(new_words) * aug_p))
            
            for _ in range(num_insertions):
                random_word = np.random.choice(vocab)
                random_idx = np.random.randint(0, len(new_words))
                new_words.insert(random_idx, random_word)
            
            augmented_texts.append(' '.join(new_words))
        
        return augmented_texts
    
    def random_deletion(
        self,
        text: str,
        aug_p: float = 0.3,
        n_aug: int = 1
    ) -> List[str]:
        """
        Случайное удаление слов
        
        Args:
            text: Исходный текст
            aug_p: Вероятность удаления
            n_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        words = text.split()
        if len(words) < 2:
            return [text] * n_aug
        
        augmented_texts = []
        
        for _ in range(n_aug):
            new_words = []
            for word in words:
                if np.random.random() > aug_p:
                    new_words.append(word)
            
            if len(new_words) == 0:
                new_words = [words[0]]  # Оставляем хотя бы одно слово
            
            augmented_texts.append(' '.join(new_words))
        
        return augmented_texts
    
    def random_swap(
        self,
        text: str,
        aug_p: float = 0.3,
        n_aug: int = 1
    ) -> List[str]:
        """
        Случайная перестановка слов
        
        Args:
            text: Исходный текст
            aug_p: Вероятность перестановки
            n_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        words = text.split()
        if len(words) < 2:
            return [text] * n_aug
        
        augmented_texts = []
        
        for _ in range(n_aug):
            new_words = words.copy()
            num_swaps = max(1, int(len(new_words) * aug_p))
            
            for _ in range(num_swaps):
                idx1, idx2 = np.random.choice(len(new_words), 2, replace=False)
                new_words[idx1], new_words[idx2] = new_words[idx2], new_words[idx1]
            
            augmented_texts.append(' '.join(new_words))
        
        return augmented_texts
    
    def easy_data_augmentation(
        self,
        text: str,
        alpha_sr: float = 0.1,
        alpha_ri: float = 0.1,
        alpha_rs: float = 0.1,
        alpha_rd: float = 0.1,
        num_aug: int = 4
    ) -> List[str]:
        """
        Easy Data Augmentation (EDA): комбинация методов аугментации
        
        Args:
            text: Исходный текст
            alpha_sr: Параметр для synonym replacement
            alpha_ri: Параметр для random insertion
            alpha_rs: Параметр для random swap
            alpha_rd: Параметр для random deletion
            num_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        augmented_texts = []
        
        # Synonym replacement
        if alpha_sr > 0:
            augmented_texts.extend(self.synonym_replacement(text, aug_p=alpha_sr, n_aug=1))
        
        # Random insertion
        if alpha_ri > 0:
            augmented_texts.extend(self.random_insertion(text, aug_p=alpha_ri, n_aug=1))
        
        # Random swap
        if alpha_rs > 0:
            augmented_texts.extend(self.random_swap(text, aug_p=alpha_rs, n_aug=1))
        
        # Random deletion
        if alpha_rd > 0:
            augmented_texts.extend(self.random_deletion(text, aug_p=alpha_rd, n_aug=1))
        
        # Если нужно больше вариантов, повторяем
        while len(augmented_texts) < num_aug:
            method = np.random.choice(['sr', 'ri', 'rs', 'rd'])
            if method == 'sr' and alpha_sr > 0:
                augmented_texts.extend(self.synonym_replacement(text, aug_p=alpha_sr, n_aug=1))
            elif method == 'ri' and alpha_ri > 0:
                augmented_texts.extend(self.random_insertion(text, aug_p=alpha_ri, n_aug=1))
            elif method == 'rs' and alpha_rs > 0:
                augmented_texts.extend(self.random_swap(text, aug_p=alpha_rs, n_aug=1))
            elif method == 'rd' and alpha_rd > 0:
                augmented_texts.extend(self.random_deletion(text, aug_p=alpha_rd, n_aug=1))
        
        return augmented_texts[:num_aug]
    
    def back_translation(
        self,
        text: str,
        intermediate_lang: str = 'en',
        n_aug: int = 1
    ) -> List[str]:
        """
        Back Translation: перевод на другой язык и обратно
        
        Args:
            text: Исходный текст
            intermediate_lang: Промежуточный язык для перевода
            n_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        if not GOOGLETRANS_AVAILABLE:
            raise ImportError("googletrans не установлен. Установите: pip install googletrans==4.0.0rc1")
        
        augmented_texts = []
        translator = Translator()
        
        try:
            # Определяем исходный язык
            source_lang = self.language if self.language == 'en' else 'ru'
            
            for _ in range(n_aug):
                # Перевод на промежуточный язык
                translated = translator.translate(text, src=source_lang, dest=intermediate_lang)
                # Перевод обратно
                back_translated = translator.translate(translated.text, src=intermediate_lang, dest=source_lang)
                augmented_texts.append(back_translated.text)
        except Exception as e:
            print(f"[WARNING] Ошибка при back translation: {e}")
            return [text] * n_aug
        
        return augmented_texts if augmented_texts else [text] * n_aug
    
    def nlpaug_augmentation(
        self,
        text: str,
        aug_type: str = 'synonym',
        aug_p: float = 0.3,
        n_aug: int = 1
    ) -> List[str]:
        """
        Аугментация с использованием библиотеки nlpaug
        
        Args:
            text: Исходный текст
            aug_type: Тип аугментации ('synonym', 'word_emb', 'contextual_word_emb')
            aug_p: Вероятность аугментации
            n_aug: Количество вариантов аугментации
            
        Returns:
            Список аугментированных текстов
        """
        if not NLPAUG_AVAILABLE:
            raise ImportError("nlpaug не установлен. Установите: pip install nlpaug")
        
        augmented_texts = []
        
        try:
            if aug_type == 'synonym':
                if self.language == 'en':
                    aug = naw.SynonymAug(aug_src='wordnet', aug_p=aug_p)
                else:
                    # Для русского можно использовать другие источники
                    aug = naw.SynonymAug(aug_src='wordnet', aug_p=aug_p)
            
            elif aug_type == 'word_emb':
                if self.language == 'en':
                    aug = naw.WordEmbsAug(
                        model_type='word2vec',
                        model_path='word2vec',
                        aug_p=aug_p
                    )
                else:
                    aug = naw.WordEmbsAug(
                        model_type='word2vec',
                        model_path='word2vec',
                        aug_p=aug_p
                    )
            
            elif aug_type == 'contextual_word_emb':
                if self.language == 'en':
                    aug = naw.ContextualWordEmbsAug(
                        model_path='bert-base-uncased',
                        action="substitute",
                        aug_p=aug_p
                    )
                else:
                    aug = naw.ContextualWordEmbsAug(
                        model_path='DeepPavlov/rubert-base-cased',
                        action="substitute",
                        aug_p=aug_p
                    )
            else:
                raise ValueError(f"Неизвестный тип аугментации: {aug_type}")
            
            for _ in range(n_aug):
                augmented_text = aug.augment(text)
                if isinstance(augmented_text, list):
                    augmented_texts.append(augmented_text[0])
                else:
                    augmented_texts.append(augmented_text)
        
        except Exception as e:
            print(f"[WARNING] Ошибка при nlpaug аугментации: {e}")
            return [text] * n_aug
        
        return augmented_texts if augmented_texts else [text] * n_aug
    
    def controlled_augmentation_with_lm(
        self,
        text: str,
        model_name: str = None,
        n_aug: int = 1,
        max_length: int = 512
    ) -> List[str]:
        """
        Контролируемое аугментирование с использованием языковых моделей (GPT, T5 и т.д.)
        
        Args:
            text: Исходный текст
            model_name: Название модели для генерации
            n_aug: Количество вариантов аугментации
            max_length: Максимальная длина генерируемого текста
            
        Returns:
            Список аугментированных текстов
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers не установлен. Установите: pip install transformers")
        
        if model_name is None:
            if self.language == 'ru':
                model_name = "sberbank-ai/rugpt3small_based_on_gpt2"
            else:
                model_name = "gpt2"
        
        augmented_texts = []
        
        try:
            # Используем pipeline для генерации текста
            generator = pipeline(
                "text-generation",
                model=model_name,
                tokenizer=model_name,
                device=-1  # CPU
            )
            
            for _ in range(n_aug):
                # Генерируем продолжение текста
                generated = generator(
                    text,
                    max_length=min(len(text.split()) + 50, max_length),
                    num_return_sequences=1,
                    temperature=0.7,
                    do_sample=True
                )
                augmented_texts.append(generated[0]['generated_text'])
        
        except Exception as e:
            print(f"[WARNING] Ошибка при генерации с LM: {e}")
            return [text] * n_aug
        
        return augmented_texts if augmented_texts else [text] * n_aug
    
    def augment_texts_for_minority_class(
        self,
        texts: List[str],
        labels: np.ndarray,
        target_class: int,
        method: str = 'eda',
        n_aug_per_text: int = 2,
        **kwargs
    ) -> Tuple[List[str], np.ndarray]:
        """
        Аугментация текстов для миноритарного класса
        
        Args:
            texts: Список текстов
            labels: Вектор меток
            target_class: Класс для аугментации
            method: Метод аугментации ('eda', 'synonym', 'back_translation', 'nlpaug', 'lm')
            n_aug_per_text: Количество вариантов аугментации на каждый текст
            **kwargs: Дополнительные параметры для методов аугментации
            
        Returns:
            Tuple (augmented_texts, augmented_labels)
        """
        minority_texts = [texts[i] for i in range(len(texts)) if labels[i] == target_class]
        minority_labels = labels[labels == target_class]
        
        augmented_texts = []
        augmented_labels = []
        
        for text, label in zip(minority_texts, minority_labels):
            if method == 'eda':
                aug_texts = self.easy_data_augmentation(text, num_aug=n_aug_per_text, **kwargs)
            elif method == 'synonym':
                aug_texts = self.synonym_replacement(text, n_aug=n_aug_per_text, **kwargs)
            elif method == 'back_translation':
                aug_texts = self.back_translation(text, n_aug=n_aug_per_text, **kwargs)
            elif method == 'nlpaug':
                aug_texts = self.nlpaug_augmentation(text, n_aug=n_aug_per_text, **kwargs)
            elif method == 'lm':
                aug_texts = self.controlled_augmentation_with_lm(text, n_aug=n_aug_per_text, **kwargs)
            else:
                aug_texts = [text] * n_aug_per_text
            
            augmented_texts.extend(aug_texts)
            augmented_labels.extend([label] * len(aug_texts))
        
        # Объединяем с исходными данными
        all_texts = texts + augmented_texts
        all_labels = np.concatenate([labels, np.array(augmented_labels)])
        
        return all_texts, all_labels
    
    def analyze_class_distribution(
        self,
        y: np.ndarray
    ) -> Dict[str, Any]:
        """
        Анализ распределения классов
        
        Args:
            y: Вектор меток
            
        Returns:
            Словарь с информацией о распределении классов
        """
        class_counts = Counter(y)
        total = len(y)
        
        distribution = {
            'class_counts': dict(class_counts),
            'class_proportions': {cls: count / total for cls, count in class_counts.items()},
            'total_samples': total,
            'n_classes': len(class_counts),
            'imbalance_ratio': max(class_counts.values()) / min(class_counts.values()) if len(class_counts) > 1 else 1.0
        }
        
        return distribution


def main():
    """Основная функция для демонстрации работы модуля"""
    print("="*60)
    print("БОРЬБА С ДИСБАЛАНСОМ КЛАССОВ")
    print("="*60)
    
    # Пример использования
    print("\n[INFO] Пример использования:")
    print("""
    from class_imbalance_handler import ClassImbalanceHandler
    
    # Инициализация
    handler = ClassImbalanceHandler(language='ru')
    
    # Анализ распределения классов
    distribution = handler.analyze_class_distribution(y)
    print(distribution)
    
    # Вычисление весов классов
    class_weights = handler.get_class_weight_dict_for_sklearn(y)
    
    # Использование в модели
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(class_weight=class_weights)
    
    # Сэмплирование (для эмбеддингов)
    X_resampled, y_resampled = handler.smote_sampling(X_embeddings, y)
    
    # Аугментация текстов
    augmented_texts, augmented_labels = handler.augment_texts_for_minority_class(
        texts, labels, target_class=1, method='eda', n_aug_per_text=2
    )
    """)


if __name__ == "__main__":
    main()

