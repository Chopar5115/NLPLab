"""
Модуль для классических методов классификации:
- Базовые алгоритмы: логистическая регрессия, SVM, случайный лес, градиентный бустинг
- Ансамблирование: баггинг, стекинг/блендинг, голосование
- AutoML: AutoSklearn, TPOT, H2O
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union, Any
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import (
    RandomForestClassifier, 
    BaggingClassifier, 
    VotingClassifier,
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
from scipy.sparse import csr_matrix, issparse
import json
import warnings
warnings.filterwarnings('ignore')

# Попытка импорта дополнительных библиотек
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost не установлен. Установите: pip install xgboost")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("[WARNING] CatBoost не установлен. Установите: pip install catboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("[WARNING] LightGBM не установлен. Установите: pip install lightgbm")

try:
    import autosklearn.classification
    import autosklearn.metrics
    AUTOSKLEARN_AVAILABLE = True
except ImportError:
    AUTOSKLEARN_AVAILABLE = False
    print("[WARNING] AutoSklearn не установлен. Установите: pip install auto-sklearn")

try:
    from tpot import TPOTClassifier
    TPOT_AVAILABLE = True
except ImportError:
    TPOT_AVAILABLE = False
    print("[WARNING] TPOT не установлен. Установите: pip install tpot")

try:
    import h2o
    from h2o.automl import H2OAutoML
    H2O_AVAILABLE = True
except ImportError:
    H2O_AVAILABLE = False
    print("[WARNING] H2O не установлен. Установите: pip install h2o")

# Попытка импорта модуля для борьбы с дисбалансом классов
try:
    from class_imbalance_handler import ClassImbalanceHandler
    CLASS_IMBALANCE_AVAILABLE = True
except ImportError:
    CLASS_IMBALANCE_AVAILABLE = False
    print("[WARNING] class_imbalance_handler не найден")


class ClassicalClassifiers:
    """Класс для работы с классическими методами классификации"""
    
    def __init__(
        self, 
        X: Optional[Union[np.ndarray, csr_matrix]] = None,
        y: Optional[np.ndarray] = None,
        corpus_path: Optional[str] = None,
        task_type: str = "binary",
        text_field: str = "text"
    ):
        """
        Инициализация классификатора
        
        Args:
            X: Матрица признаков (n_samples, n_features)
            y: Вектор меток (n_samples,)
            corpus_path: Путь к файлу корпуса в формате JSONL (если X и y не указаны)
            task_type: Тип задачи ('binary', 'multiclass', 'multilabel')
            text_field: Поле с текстом в JSONL ('text', 'content', 'body', 'title')
        """
        self.X = X
        self.y = y
        self.models = {}
        self.results = {}
        self.task_type = task_type
        self.text_field = text_field
        
        if X is None or y is None:
            if corpus_path is not None:
                self._load_corpus(corpus_path)
            else:
                raise ValueError("Необходимо указать X и y, либо corpus_path")
    
    def _load_corpus(self, corpus_path: str):
        """
        Загрузка корпуса из JSONL файла с правильным выбором полей:
        - binary: использует поле 'mood'
        - multiclass: использует поле 'category'
        - multilabel: использует оба поля 'mood' и 'category'
        """
        from pathlib import Path
        from classical_vectorizers import ClassicalVectorizers
        
        # Загрузка данных из JSONL
        records = []
        texts = []
        moods = []
        categories = []
        
        corpus_file = Path(corpus_path)
        if not corpus_file.exists():
            raise FileNotFoundError(f"Файл корпуса не найден: {corpus_path}")
        
        with open(corpus_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        article = json.loads(line.strip())
                        text_content = article.get(self.text_field) or article.get('text') or \
                                     article.get('content') or article.get('body') or article.get('title')
                        if text_content and isinstance(text_content, str) and text_content.strip():
                            records.append(article)
                            texts.append(text_content.strip())
                            moods.append(article.get('mood'))
                            categories.append(article.get('category'))
                    except json.JSONDecodeError:
                        continue
        
        if not texts:
            raise ValueError("Корпус пуст или не содержит текстов")
        
        # Векторизация текстов
        vectorizer = ClassicalVectorizers(texts=texts)
        X, features, _ = vectorizer.tfidf_vectorization(max_features=5000)
        self.X = X
        
        # Подготовка меток в зависимости от типа задачи
        if self.task_type == "binary":
            # Бинарная классификация использует поле 'mood'
            le = LabelEncoder()
            mood_labels = [m if m else 'unknown' for m in moods]
            y = le.fit_transform(mood_labels)
            self.y = y
            self.label_encoder = le
            print(f"[LOAD] Binary classification: загружено {len(texts)} текстов, используется поле 'mood'")
            print(f"[LOAD] Классы: {list(le.classes_)}")
            
        elif self.task_type == "multiclass":
            # Многоклассовая классификация использует поле 'category'
            le = LabelEncoder()
            category_labels = [c if c else 'unknown' for c in categories]
            y = le.fit_transform(category_labels)
            self.y = y
            self.label_encoder = le
            print(f"[LOAD] Multiclass classification: загружено {len(texts)} текстов, используется поле 'category'")
            print(f"[LOAD] Классы: {list(le.classes_)}")
            
        elif self.task_type == "multilabel":
            # Многометочная классификация использует оба поля 'mood' и 'category'
            multi_labels = []
            for i in range(len(texts)):
                labels_list = []
                if moods[i]:
                    labels_list.append(f"mood_{moods[i]}")
                if categories[i]:
                    labels_list.append(f"category_{categories[i]}")
                multi_labels.append(labels_list)
            
            mlb = MultiLabelBinarizer()
            y = mlb.fit_transform(multi_labels)
            self.y = y
            self.label_encoder = mlb
            print(f"[LOAD] Multilabel classification: загружено {len(texts)} текстов, используются поля 'mood' и 'category'")
            print(f"[LOAD] Метки: {list(mlb.classes_)}")
            
        else:
            raise ValueError(f"Неизвестный тип задачи: {self.task_type}. Используйте 'binary', 'multiclass' или 'multilabel'")
    
    # ==================== БАЗОВЫЕ АЛГОРИТМЫ ====================
    
    def logistic_regression(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        penalty: str = 'l2',
        C: float = 1.0,
        solver: str = 'lbfgs',
        max_iter: int = 1000,
        test_size: float = 0.2,
        random_state: int = 42,
        class_weight: Optional[Union[str, Dict]] = None
    ) -> Dict[str, Any]:
        """
        Логистическая регрессия с L1/L2 регуляризацией
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            penalty: Тип регуляризации ('l1', 'l2', 'elasticnet', None)
            C: Обратная сила регуляризации (меньше = сильнее регуляризация)
            solver: Алгоритм оптимизации
            max_iter: Максимальное количество итераций
            test_size: Размер тестовой выборки (если не указаны X_test, y_test)
            random_state: Seed для воспроизводимости
            class_weight: Веса классов ('balanced', None или dict)
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Выбор solver в зависимости от penalty
        if penalty == 'l1':
            if solver == 'lbfgs':
                solver = 'liblinear'  # lbfgs не поддерживает l1
        elif penalty == 'elasticnet':
            solver = 'saga'  # только saga поддерживает elasticnet
        
        # Вычисление весов классов если не указаны
        if class_weight is None and CLASS_IMBALANCE_AVAILABLE:
            handler = ClassImbalanceHandler()
            class_weight = handler.get_class_weight_dict_for_sklearn(y_train, method='balanced')
        
        # Обучение модели
        model = LogisticRegression(
            penalty=penalty,
            C=C,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
            n_jobs=-1,
            class_weight=class_weight
        )
        
        print(f"[TRAINING] Логистическая регрессия (penalty={penalty}, C={C})...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"LogisticRegression_{penalty}_C{C}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def svm_classifier(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        kernel: str = 'linear',
        C: float = 1.0,
        gamma: str = 'scale',
        test_size: float = 0.2,
        random_state: int = 42,
        class_weight: Optional[Union[str, Dict]] = None
    ) -> Dict[str, Any]:
        """
        SVM с линейным ядром
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            kernel: Тип ядра ('linear', 'rbf', 'poly', 'sigmoid')
            C: Параметр регуляризации
            gamma: Параметр ядра ('scale', 'auto' или float)
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            class_weight: Веса классов ('balanced', None или dict)
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Вычисление весов классов если не указаны
        if class_weight is None and CLASS_IMBALANCE_AVAILABLE:
            handler = ClassImbalanceHandler()
            class_weight = handler.get_class_weight_dict_for_sklearn(y_train, method='balanced')
        
        # Обучение модели
        model = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            probability=True,  # Для получения вероятностей
            random_state=random_state,
            class_weight=class_weight
        )
        
        print(f"[TRAINING] SVM (kernel={kernel}, C={C})...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"SVM_{kernel}_C{C}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def random_forest(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        test_size: float = 0.2,
        random_state: int = 42,
        class_weight: Optional[Union[str, Dict]] = None
    ) -> Dict[str, Any]:
        """
        Случайный лес
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            n_estimators: Количество деревьев
            max_depth: Максимальная глубина дерева
            min_samples_split: Минимум образцов для разделения узла
            min_samples_leaf: Минимум образцов в листе
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            class_weight: Веса классов ('balanced', 'balanced_subsample', None или dict)
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Вычисление весов классов если не указаны
        if class_weight is None and CLASS_IMBALANCE_AVAILABLE:
            handler = ClassImbalanceHandler()
            class_weight = handler.get_class_weight_dict_for_sklearn(y_train, method='balanced')
        
        # Обучение модели
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
            class_weight=class_weight
        )
        
        print(f"[TRAINING] Случайный лес (n_estimators={n_estimators})...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"RandomForest_{n_estimators}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'feature_importances': model.feature_importances_
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def gradient_boosting(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        method: str = 'xgboost',
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 6,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Градиентный бустинг (XGBoost, CatBoost, LightGBM)
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            method: Метод бустинга ('xgboost', 'catboost', 'lightgbm')
            n_estimators: Количество итераций
            learning_rate: Скорость обучения
            max_depth: Максимальная глубина дерева
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Конвертация sparse в dense для некоторых методов
        if issparse(X_train):
            if method == 'catboost':
                X_train = X_train.toarray()
                X_test = X_test.toarray()
        
        # Выбор и обучение модели
        if method == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost не установлен. Установите: pip install xgboost")
            
            model = xgb.XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1,
                eval_metric='mlogloss'
            )
            
        elif method == 'catboost':
            if not CATBOOST_AVAILABLE:
                raise ImportError("CatBoost не установлен. Установите: pip install catboost")
            
            model = cb.CatBoostClassifier(
                iterations=n_estimators,
                learning_rate=learning_rate,
                depth=max_depth,
                random_state=random_state,
                verbose=False
            )
            
        elif method == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM не установлен. Установите: pip install lightgbm")
            
            model = lgb.LGBMClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1
            )
        else:
            raise ValueError(f"Неизвестный метод: {method}. Используйте 'xgboost', 'catboost' или 'lightgbm'")
        
        print(f"[TRAINING] {method.upper()} (n_estimators={n_estimators}, lr={learning_rate})...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"{method.upper()}_{n_estimators}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        if hasattr(model, 'feature_importances_'):
            self.results[model_name]['feature_importances'] = model.feature_importances_
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    # ==================== АНСАМБЛИРОВАНИЕ ====================
    
    def bagging_classifier(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        base_estimator: str = 'logistic',
        n_estimators: int = 10,
        max_samples: float = 1.0,
        max_features: float = 1.0,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        BaggingClassifier на основе базового классификатора
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            base_estimator: Базовый классификатор ('logistic', 'tree')
            n_estimators: Количество базовых классификаторов
            max_samples: Доля образцов для каждого классификатора
            max_features: Доля признаков для каждого классификатора
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Выбор базового классификатора
        if base_estimator == 'logistic':
            base = LogisticRegression(random_state=random_state, max_iter=1000)
        elif base_estimator == 'tree':
            base = DecisionTreeClassifier(random_state=random_state)
        else:
            raise ValueError(f"Неизвестный базовый классификатор: {base_estimator}")
        
        # Обучение модели
        model = BaggingClassifier(
            base_estimator=base,
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            random_state=random_state,
            n_jobs=-1
        )
        
        print(f"[TRAINING] Bagging ({base_estimator}, n_estimators={n_estimators})...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"Bagging_{base_estimator}_{n_estimators}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def stacking_classifier(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        final_estimator: str = 'logistic',
        cv: int = 5,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Стекинг/Блендинг: комбинация предсказаний SVM, LR и CatBoost
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            final_estimator: Финальная метамодель ('logistic', 'rf')
            cv: Количество фолдов для кросс-валидации
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Конвертация sparse в dense для CatBoost
        if issparse(X_train):
            X_train_dense = X_train.toarray()
            X_test_dense = X_test.toarray()
        else:
            X_train_dense = X_train
            X_test_dense = X_test
        
        # Базовые классификаторы
        estimators = [
            ('svm', SVC(kernel='linear', probability=True, random_state=random_state)),
            ('lr', LogisticRegression(random_state=random_state, max_iter=1000))
        ]
        
        # Добавляем CatBoost если доступен
        if CATBOOST_AVAILABLE:
            estimators.append(('catboost', cb.CatBoostClassifier(
                iterations=50,
                random_state=random_state,
                verbose=False
            )))
        
        # Финальная метамодель
        if final_estimator == 'logistic':
            final = LogisticRegression(random_state=random_state, max_iter=1000)
        elif final_estimator == 'rf':
            final = RandomForestClassifier(n_estimators=50, random_state=random_state)
        else:
            raise ValueError(f"Неизвестная метамодель: {final_estimator}")
        
        # Обучение модели
        model = StackingClassifier(
            estimators=estimators,
            final_estimator=final,
            cv=cv,
            n_jobs=-1
        )
        
        print(f"[TRAINING] Stacking (estimators={len(estimators)}, cv={cv})...")
        
        # Используем dense для CatBoost
        if CATBOOST_AVAILABLE and issparse(X_train):
            model.fit(X_train_dense, y_train)
            y_pred = model.predict(X_test_dense)
            y_pred_proba = model.predict_proba(X_test_dense)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"Stacking_{final_estimator}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def voting_classifier(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        voting: str = 'soft',
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        Hard Voting и Soft Voting
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            voting: Тип голосования ('hard' или 'soft')
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с моделью и метриками
        """
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Базовые классификаторы
        estimators = [
            ('svm', SVC(kernel='linear', probability=True, random_state=random_state)),
            ('lr', LogisticRegression(random_state=random_state, max_iter=1000)),
            ('rf', RandomForestClassifier(n_estimators=50, random_state=random_state))
        ]
        
        # Обучение модели
        model = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=-1
        )
        
        print(f"[TRAINING] Voting Classifier (voting={voting})...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test) if voting == 'soft' else None
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"Voting_{voting}"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    # ==================== AUTOML ====================
    
    def autosklearn_classifier(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        time_left_for_this_task: int = 300,
        per_run_time_limit: int = 30,
        metric: str = 'f1',
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        AutoSklearn: Автоматизирует выбор модели и настройку гиперпараметров
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            time_left_for_this_task: Время на задачу в секундах
            per_run_time_limit: Время на одну модель в секундах
            metric: Метрика оптимизации ('f1', 'accuracy', 'roc_auc')
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с моделью и метриками
        """
        if not AUTOSKLEARN_AVAILABLE:
            raise ImportError("AutoSklearn не установлен. Установите: pip install auto-sklearn")
        
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Конвертация sparse в dense
        if issparse(X_train):
            X_train = X_train.toarray()
            X_test = X_test.toarray()
        
        # Выбор метрики
        if metric == 'f1':
            sklearn_metric = autosklearn.metrics.f1
        elif metric == 'accuracy':
            sklearn_metric = autosklearn.metrics.accuracy
        elif metric == 'roc_auc':
            sklearn_metric = autosklearn.metrics.roc_auc
        else:
            sklearn_metric = autosklearn.metrics.f1
        
        # Обучение модели
        model = autosklearn.classification.AutoSklearnClassifier(
            time_left_for_this_task=time_left_for_this_task,
            per_run_time_limit=per_run_time_limit,
            metric=sklearn_metric,
            random_state=random_state,
            n_jobs=-1
        )
        
        print(f"[TRAINING] AutoSklearn (time_limit={time_left_for_this_task}s)...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"AutoSklearn_{time_left_for_this_task}s"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'leaderboard': model.leaderboard() if hasattr(model, 'leaderboard') else None
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        print(f"[INFO] Лучшая модель: {model.show_models()}")
        
        return self.results[model_name]
    
    def tpot_classifier(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        generations: int = 5,
        population_size: int = 20,
        max_time_mins: int = 5,
        scoring: str = 'f1',
        test_size: float = 0.2,
        random_state: int = 42,
        verbosity: int = 2
    ) -> Dict[str, Any]:
        """
        TPOT: Использует генетическое программирование для поиска оптимального пайплайна
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            generations: Количество поколений
            population_size: Размер популяции
            max_time_mins: Максимальное время в минутах
            scoring: Метрика оптимизации
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            verbosity: Уровень вывода (0-3)
            
        Returns:
            Словарь с моделью и метриками
        """
        if not TPOT_AVAILABLE:
            raise ImportError("TPOT не установлен. Установите: pip install tpot")
        
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Конвертация sparse в dense
        if issparse(X_train):
            X_train = X_train.toarray()
            X_test = X_test.toarray()
        
        # Обучение модели
        model = TPOTClassifier(
            generations=generations,
            population_size=population_size,
            max_time_mins=max_time_mins,
            scoring=scoring,
            random_state=random_state,
            verbosity=verbosity,
            n_jobs=-1
        )
        
        print(f"[TRAINING] TPOT (generations={generations}, max_time={max_time_mins}min)...")
        model.fit(X_train, y_train)
        
        # Предсказания
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)
        
        # Метрики
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        # Сохранение модели
        model_name = f"TPOT_{generations}gen"
        self.models[model_name] = model
        self.results[model_name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'exported_pipeline': model.export() if hasattr(model, 'export') else None
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        
        return self.results[model_name]
    
    def h2o_automl(
        self,
        X_train: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[Union[np.ndarray, csr_matrix]] = None,
        y_test: Optional[np.ndarray] = None,
        max_runtime_secs: int = 300,
        max_models: int = 10,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict[str, Any]:
        """
        H2O.ai: Мощный фреймворк с автоматическим машинным обучением
        
        Args:
            X_train: Обучающая выборка признаков
            y_train: Обучающая выборка меток
            X_test: Тестовая выборка признаков
            y_test: Тестовая выборка меток
            max_runtime_secs: Максимальное время выполнения в секундах
            max_models: Максимальное количество моделей
            test_size: Размер тестовой выборки
            random_state: Seed для воспроизводимости
            
        Returns:
            Словарь с моделью и метриками
        """
        if not H2O_AVAILABLE:
            raise ImportError("H2O не установлен. Установите: pip install h2o")
        
        # Инициализация H2O
        h2o.init()
        
        # Подготовка данных
        if X_train is None:
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
            )
        
        # Конвертация sparse в dense
        if issparse(X_train):
            X_train = X_train.toarray()
            X_test = X_test.toarray()
        
        # Создание DataFrame
        train_df = pd.DataFrame(X_train)
        train_df['target'] = y_train
        test_df = pd.DataFrame(X_test)
        test_df['target'] = y_test
        
        # Конвертация в H2O Frame
        train_h2o = h2o.H2OFrame(train_df)
        test_h2o = h2o.H2OFrame(test_df)
        
        # Определение признаков и целевой переменной
        x = train_h2o.columns[:-1]
        y = 'target'
        
        # Обучение модели
        print(f"[TRAINING] H2O AutoML (max_runtime={max_runtime_secs}s)...")
        aml = H2OAutoML(
            max_runtime_secs=max_runtime_secs,
            max_models=max_models,
            seed=random_state
        )
        aml.train(x=x, y=y, training_frame=train_h2o)
        
        # Предсказания
        y_pred_h2o = aml.predict(test_h2o)
        y_pred = y_pred_h2o.as_data_frame().values.flatten()
        
        # Метрики (используем H2O метрики)
        leaderboard = aml.leaderboard.as_data_frame()
        best_model = aml.leader
        
        # Конвертация меток для метрик
        metrics = self._calculate_metrics(y_test, y_pred, None)
        
        # Сохранение модели
        model_name = f"H2O_AutoML_{max_runtime_secs}s"
        self.models[model_name] = aml
        self.results[model_name] = {
            'model': aml,
            'metrics': metrics,
            'predictions': y_pred,
            'leaderboard': leaderboard,
            'best_model': best_model
        }
        
        print(f"[RESULTS] Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
        print(f"[INFO] Лучшая модель: {best_model.model_id}")
        
        return self.results[model_name]
    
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
        
        # ROC-AUC для бинарной классификации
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
        print("СРАВНЕНИЕ МОДЕЛЕЙ")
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
    
    def save_model(
        self,
        model_name: str,
        output_dir: str = "models",
        vectorizer: Optional[Any] = None,
        task_type: str = "binary"
    ):
        """
        Сохраняет обученную модель на диск
        
        Args:
            model_name: Имя модели для сохранения
            output_dir: Директория для сохранения
            vectorizer: Векторизатор (если используется)
            task_type: Тип задачи ('binary', 'multiclass', 'multilabel')
        """
        if model_name not in self.models:
            raise ValueError(f"Модель {model_name} не найдена в обученных моделях")
        
        try:
            from load_trained_models import TrainedModelLoader
            loader = TrainedModelLoader(models_dir=output_dir)
            
            model = self.models[model_name]
            result = self.results.get(model_name, {})
            
            # Определяем тип задачи по меткам
            if self.y is not None:
                unique_labels = np.unique(self.y)
                if len(unique_labels) == 2:
                    detected_task_type = "binary"
                elif isinstance(self.y[0], (list, np.ndarray)) and len(self.y[0]) > 1:
                    detected_task_type = "multilabel"
                else:
                    detected_task_type = "multiclass"
            else:
                detected_task_type = task_type
            
            metadata = {
                'metrics': result.get('metrics', {}),
                'n_samples': len(self.y) if self.y is not None else None,
                'n_features': self.X.shape[1] if self.X is not None else None
            }
            
            loader.save_model(
                model=model,
                model_name=model_name,
                task_type=detected_task_type,
                vectorizer=vectorizer,
                metadata=metadata
            )
            
            print(f"[SAVED] Модель {model_name} сохранена в {output_dir}/")
            
        except ImportError:
            import joblib
            from pathlib import Path
            import json
            
            output_path = Path(output_dir)
            output_path.mkdir(exist_ok=True)
            
            model_path = output_path / f"{model_name}.joblib"
            joblib.dump(self.models[model_name], model_path)
            
            metadata_path = output_path / f"{model_name}_metadata.json"
            metadata = {
                'model_name': model_name,
                'task_type': task_type,
                'model_type': type(self.models[model_name]).__name__,
                'metrics': result.get('metrics', {}) if model_name in self.results else {}
            }
            
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
            
            print(f"[SAVED] Модель {model_name} сохранена в {output_dir}/")


def main():
    """Основная функция для демонстрации работы модуля"""
    print("="*60)
    print("КЛАССИЧЕСКИЕ МЕТОДЫ КЛАССИФИКАЦИИ")
    print("="*60)
    
    # Пример использования (требует данных)
    print("\n[INFO] Для использования модуля необходимо:")
    print("1. Загрузить данные (X, y)")
    print("2. Инициализировать ClassicalClassifiers(X, y)")
    print("3. Вызвать методы обучения моделей")
    print("\nПример:")
    print("""
    from classical_vectorizers import ClassicalVectorizers
    from classical_classifiers import ClassicalClassifiers
    
    # Векторизация текста
    vectorizer = ClassicalVectorizers()
    X, features, stats = vectorizer.tfidf_vectorization(max_features=5000)
    
    # Загрузка меток (пример)
    # y = load_labels()  # ваша функция загрузки меток
    
    # Классификация
    classifier = ClassicalClassifiers(X, y)
    result = classifier.logistic_regression(penalty='l2', C=1.0)
    result = classifier.svm_classifier(kernel='linear')
    result = classifier.random_forest(n_estimators=100)
    
    # Сравнение моделей
    comparison = classifier.compare_models()
    """)


if __name__ == "__main__":
    main()

