import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import time
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize, regexp_tokenize
from nltk.stem import SnowballStemmer
import razdel
import pymorphy3
import re
import string
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece, Unigram
from tokenizers.trainers import BpeTrainer, WordPieceTrainer, UnigramTrainer
from tokenizers.pre_tokenizers import Whitespace
from typing import List, Optional, Tuple, Dict
from classical_vectorizers import ClassicalVectorizers
import numpy as np
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.manifold import TSNE
from scipy.sparse import issparse
from scipy.spatial.distance import cosine
from pathlib import Path
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    nx = None
from gensim.models import Word2Vec, FastText, Doc2Vec

# Импорты для интерпретации моделей
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    shap = None

try:
    import lime
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    LimeTextExplainer = None

# Импорт модуля интерпретации моделей
try:
    from model_interpretation import ModelInterpreter, quick_model_analysis
    MODEL_INTERPRETER_AVAILABLE = True
except ImportError:
    MODEL_INTERPRETER_AVAILABLE = False
    ModelInterpreter = None
    quick_model_analysis = None

try:
    import umap
    UMAP_AVAILABLE = True
except ImportError:
    UMAP_AVAILABLE = False
    umap = None

try:
    import captum
    from captum.attr import IntegratedGradients, LayerConductance
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    captum = None

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Импорт модуля для нейросетевых моделей
try:
    from neural_models import (
        NeuralModelTrainer, DistilBERTTrainer,
        MLP, TextCNN, LSTMClassifier, GRUClassifier, CNNLSTMClassifier
    )
    # Проверяем доступность transformers через атрибут модуля
    import neural_models
    NEURAL_MODELS_AVAILABLE = True
    TRANSFORMERS_AVAILABLE = getattr(neural_models, '_TRANSFORMERS_AVAILABLE', False)
except ImportError as e:
    NEURAL_MODELS_AVAILABLE = False
    TRANSFORMERS_AVAILABLE = False
    print(f"Neural models not available: {e}")

# Загрузка ресурсов NLTK
nltk.download('punkt_tab')

class TextProcessor:
    def __init__(self):
        self._morph = None
        self._snowball_stemmer = None
    
    @property
    def morph(self):
        if self._morph is None:
            self._morph = pymorphy3.MorphAnalyzer()
        return self._morph
    
    @property
    def snowball_stemmer(self):
        if self._snowball_stemmer is None:
            self._snowball_stemmer = SnowballStemmer("russian")
        return self._snowball_stemmer
    
    def tokenize_naive(self, text):
        tokens = text.split()
        return self._filter_tokens(tokens)
    
    def tokenize_regex(self, text):
        # Только слова и числа, без знаков препинания
        tokens = regexp_tokenize(text, r'\b\w+\b|\d+')
        return self._filter_tokens(tokens)
    
    def tokenize_nltk(self, text):
        tokens = word_tokenize(text, language='russian')
        # Фильтруем знаки препинания
        tokens = [token for token in tokens if token not in string.punctuation and not all(c in string.punctuation for c in token)]
        return self._filter_tokens(tokens)
    
    def tokenize_razdel(self, text):
        tokens = [token.text for token in razdel.tokenize(text)]
        # Фильтруем знаки препинания
        tokens = [token for token in tokens if token not in string.punctuation and not all(c in string.punctuation for c in token)]
        return self._filter_tokens(tokens)
    
    def _filter_tokens(self, tokens):
        """Фильтрация токенов - убирает пустые, знаки препинания и слишком короткие"""
        filtered = []
        for token in tokens:
            clean_token = token.strip()
            if clean_token and len(clean_token) > 0:
                # Убираем знаки препинания и одиночные символы (кроме букв и цифр)
                if (clean_token not in string.punctuation and 
                    not all(c in string.punctuation for c in clean_token) and
                    (clean_token.isalnum() or len(clean_token) > 1)):
                    filtered.append(clean_token)
        return filtered
    
    def _should_normalize(self, token):
        """Определяет, нужно ли нормализовать токен"""
        # Не нормализуем: числа, короткие предлоги/союзы
        if (token.isdigit() or
            token in ['a', 'и', 'в', 'с', 'у', 'о', 'к', 'на', 'по', 'за', 'из']):
            return False
        return True
    
    def stem_snowball(self, tokens):
        """Улучшенный стемминг с проверкой"""
        stemmed = []
        for token in tokens:
            if not self._should_normalize(token):
                stemmed.append(token)
            else:
                try:
                    stemmed_token = self.snowball_stemmer.stem(token)
                    # Проверяем, что стемминг не испортил слово
                    if len(stemmed_token) >= 2:
                        stemmed.append(stemmed_token)
                    else:
                        stemmed.append(token)
                except:
                    stemmed.append(token)
        return stemmed
    
    def lemmatize_pymorphy(self, tokens):
        """Улучшенная лемматизация с контекстной обработкой"""
        lemmatized = []
        for token in tokens:
            if not self._should_normalize(token):
                lemmatized.append(token)
            else:
                try:
                    parsed = self.morph.parse(token)
                    if parsed:
                        # Выбираем наиболее вероятную лемму с учетом контекста
                        best_parse = parsed[0]
                        lemma = best_parse.normal_form
                        
                        # Проверяем, что лемма не короче 2 символов
                        if len(lemma) >= 2:
                            lemmatized.append(lemma)
                        else:
                            lemmatized.append(token)
                    else:
                        lemmatized.append(token)
                except:
                    lemmatized.append(token)
        return lemmatized


class SubwordModelTrainer:
    """Класс для обучения и сравнения подсловных моделей токенизации"""
    
    def __init__(self, texts: List[str]):
        self.texts = texts
        self.results = []
    
    def _reconstruct_wordpiece_text(self, tokens):
        """Кастомная реконструкция для WordPiece"""
        text = ""
        for token in tokens:
            if token.startswith('##'):
                text += token[2:]
            else:
                if text:
                    text += " "
                text += token
        return text
    
    def _texts_semantically_equal(self, text1, text2):
        """Сравнивает тексты по содержанию"""
        def normalize(t):
            t = re.sub(r'\s+', '', t)
            t = re.sub(r'<\s*NUM\s*>', '<NUM>', t)
            t = re.sub(r'<\s*URL\s*>', '<URL>', t)
            t = re.sub(r'<\s*EMAIL\s*>', '<EMAIL>', t)
            return t
        
        text1_norm = normalize(text1)
        text2_norm = normalize(text2)
        compare_length = min(100, len(text1_norm), len(text2_norm))
        return text1_norm[:compare_length] == text2_norm[:compare_length]
    
    def train_bpe(self, vocab_size: int, min_frequency: int = 2) -> Tokenizer:
        """Обучение BPE модели"""
        try:
            tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            trainer = BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=["[UNK]", "<NUM>", "<URL>", "<EMAIL>"]
            )
            tokenizer.train_from_iterator(self.texts, trainer)
            return tokenizer
        except Exception as e:
            st.error(f"Ошибка обучения BPE: {e}")
            return None
    
    def train_wordpiece(self, vocab_size: int, min_frequency: int = 2) -> Tokenizer:
        """Обучение WordPiece модели"""
        try:
            tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
            tokenizer.pre_tokenizer = Whitespace()
            trainer = WordPieceTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=["[UNK]", "<NUM>", "<URL>", "<EMAIL>"]
            )
            tokenizer.train_from_iterator(self.texts, trainer)
            return tokenizer
        except Exception as e:
            st.error(f"Ошибка обучения WordPiece: {e}")
            return None
    
    def train_unigram(self, vocab_size: int, min_frequency: int = 2) -> Tokenizer:
        """Обучение Unigram модели"""
        try:
            tokenizer = Tokenizer(Unigram())
            tokenizer.pre_tokenizer = Whitespace()
            trainer = UnigramTrainer(
                vocab_size=vocab_size,
                unk_token="[UNK]",
                special_tokens=["[UNK]", "<NUM>", "<URL>", "<EMAIL>"],
                shrinking_factor=0.75
            )
            tokenizer.train_from_iterator(self.texts, trainer)
            return tokenizer
        except Exception as e:
            st.error(f"Ошибка обучения Unigram: {e}")
            return None
    
    def calculate_fragmentation_rate(self, tokenizer, sample_texts: List[str]) -> float:
        """Вычисление процента фрагментации слов"""
        try:
            fragmented_count = 0
            total_words = 0
            
            for text in sample_texts:
                words = text.split()
                total_words += len(words)
                
                for word in words:
                    if word in ['<NUM>', '<URL>', '<EMAIL>']:
                        continue
                    tokens = tokenizer.encode(word).tokens
                    if len(tokens) >= 2:
                        fragmented_count += 1
            
            return (fragmented_count / total_words) * 100 if total_words > 0 else 0
        except Exception as e:
            return 0
    
    def calculate_compression_ratio(self, tokenizer, sample_texts: List[str]) -> float:
        """Вычисление коэффициента сжатия"""
        try:
            total_original_words = 0
            total_tokens = 0
            
            for text in sample_texts:
                words = text.split()
                total_original_words += len(words)
                tokens = tokenizer.encode(text).tokens
                total_tokens += len(tokens)
            
            return total_original_words / total_tokens if total_tokens > 0 else 0
        except Exception as e:
            return 0
    
    def calculate_reconstruction_efficiency(self, tokenizer, sample_texts: List[str]) -> float:
        """Эффективность реконструкции"""
        try:
            correct_reconstructions = 0
            total_texts = len(sample_texts)
            
            for text in sample_texts:
                try:
                    encoding = tokenizer.encode(text)
                    tokens = encoding.tokens
                    
                    model_type = str(type(tokenizer.model)).lower()
                    if 'wordpiece' in model_type:
                        reconstructed = self._reconstruct_wordpiece_text(tokens)
                    else:
                        reconstructed = tokenizer.decode(encoding.ids, skip_special_tokens=False)
                    
                    if self._texts_semantically_equal(text, reconstructed):
                        correct_reconstructions += 1
                except:
                    continue
            
            return (correct_reconstructions / total_texts) * 100 if total_texts > 0 else 0
        except Exception as e:
            return 0
    
    def train_and_evaluate(self, vocab_sizes: List[int], min_frequencies: List[int], test_texts: List[str]):
        """Обучение и оценка всех моделей"""
        results = []
        
        for vocab_size in vocab_sizes:
            for min_freq in min_frequencies:
                # BPE
                bpe_tokenizer = self.train_bpe(vocab_size, min_freq)
                if bpe_tokenizer:
                    frag = self.calculate_fragmentation_rate(bpe_tokenizer, test_texts)
                    comp = self.calculate_compression_ratio(bpe_tokenizer, test_texts)
                    recon = self.calculate_reconstruction_efficiency(bpe_tokenizer, test_texts[:10])
                    results.append({
                        'Модель': 'BPE',
                        'Размер словаря': vocab_size,
                        'Мин. частота': min_freq,
                        'Фрагментация (%)': round(frag, 2),
                        'Коэф. сжатия': round(comp, 3),
                        'Реконструкция (%)': round(recon, 2)
                    })
                
                # WordPiece
                wp_tokenizer = self.train_wordpiece(vocab_size, min_freq)
                if wp_tokenizer:
                    frag = self.calculate_fragmentation_rate(wp_tokenizer, test_texts)
                    comp = self.calculate_compression_ratio(wp_tokenizer, test_texts)
                    recon = self.calculate_reconstruction_efficiency(wp_tokenizer, test_texts[:10])
                    results.append({
                        'Модель': 'WordPiece',
                        'Размер словаря': vocab_size,
                        'Мин. частота': min_freq,
                        'Фрагментация (%)': round(frag, 2),
                        'Коэф. сжатия': round(comp, 3),
                        'Реконструкция (%)': round(recon, 2)
                    })
                
                # Unigram
                unigram_tokenizer = self.train_unigram(vocab_size, min_freq)
                if unigram_tokenizer:
                    frag = self.calculate_fragmentation_rate(unigram_tokenizer, test_texts)
                    comp = self.calculate_compression_ratio(unigram_tokenizer, test_texts)
                    recon = self.calculate_reconstruction_efficiency(unigram_tokenizer, test_texts[:10])
                    results.append({
                        'Модель': 'Unigram',
                        'Размер словаря': vocab_size,
                        'Мин. частота': min_freq,
                        'Фрагментация (%)': round(frag, 2),
                        'Коэф. сжатия': round(comp, 3),
                        'Реконструкция (%)': round(recon, 2)
                    })
        
        return results


def validate_texts(texts):
    """Валидация загруженных текстов"""
    if not texts:
        raise ValueError("Нет текстов для обработки")
    
    valid_texts = [text for text in texts if text and isinstance(text, str) and len(text.strip()) > 0]
    
    if len(valid_texts) == 0:
        raise ValueError("Все тексты пустые или некорректного формата")
    
    return valid_texts

def load_texts_from_jsonl(uploaded_file):
    """Загрузка текстов из JSONL файла"""
    texts = []
    success_count = 0
    error_count = 0
    
    uploaded_file.seek(0)
    
    for i, line in enumerate(uploaded_file):
        try:
            line_str = line.decode('utf-8').strip()
            
            if not line_str:
                continue
                
            article = json.loads(line_str)
            
            text_content = article.get('text') or article.get('content') or article.get('body') or article.get('title')
            if text_content and isinstance(text_content, str) and text_content.strip():
                texts.append(text_content.strip())
                success_count += 1
            else:
                error_count += 1
                
        except (json.JSONDecodeError, KeyError, AttributeError, UnicodeDecodeError) as e:
            error_count += 1
            continue
    
    # Убрано предупреждение об ошибках
    return texts

def load_data_from_jsonl(uploaded_file):
    """Загрузка данных из JSONL файла с сохранением всех полей"""
    data = []
    success_count = 0
    error_count = 0
    
    uploaded_file.seek(0)
    
    for i, line in enumerate(uploaded_file):
        try:
            line_str = line.decode('utf-8').strip()
            
            if not line_str:
                continue
                
            article = json.loads(line_str)
            
            text_content = article.get('text') or article.get('content') or article.get('body') or article.get('title')
            if text_content and isinstance(text_content, str) and text_content.strip():
                data.append({
                    'text': text_content.strip(),
                    'mood': article.get('mood'),
                    'category': article.get('category')
                })
                success_count += 1
            else:
                error_count += 1
                
        except (json.JSONDecodeError, KeyError, AttributeError, UnicodeDecodeError) as e:
            error_count += 1
            continue
    
    return data

def create_token_length_distribution(tokens_list):
    """Создание графика распределения длин токенов"""
    token_lengths = [len(token) for tokens in tokens_list for token in tokens if token.strip()]
    
    if not token_lengths:
        return create_empty_plot("Нет данных для отображения")
    
    fig = px.histogram(
        x=token_lengths,
        nbins=30,
        title='Распределение длин токенов',
        labels={'x': 'Длина токена', 'y': 'Количество'},
        color_discrete_sequence=['#1f77b4']
    )
    fig.update_layout(showlegend=False)
    return fig

def create_token_frequency_chart(tokens_list, top_n=20):
    """Создание графика частотности токенов"""
    all_tokens = [token.lower() for tokens in tokens_list for token in tokens if token.strip()]
    
    if not all_tokens:
        return create_empty_plot("Нет данных для отображения")
    
    token_counter = Counter(all_tokens)
    top_tokens = token_counter.most_common(top_n)
    
    tokens, freqs = zip(*top_tokens)
    
    fig = px.bar(
        x=tokens,
        y=freqs,
        title=f'Топ-{top_n} самых частых токенов',
        labels={'x': 'Токен', 'y': 'Частота'},
        color=freqs,
        color_continuous_scale='viridis'
    )
    fig.update_layout(
        xaxis_tickangle=-45, 
        showlegend=False,
        height=400
    )
    return fig

def create_empty_plot(message):
    """Создание пустого графика с сообщением"""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=16)
    )
    fig.update_layout(
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=400
    )
    return fig

def calculate_oov_rate(processed_texts, reference_vocab):
    """Расчет доли OOV слов"""
    all_tokens = [token for tokens in processed_texts for token in tokens if token.strip()]
    
    if not reference_vocab or not all_tokens:
        return 0
    
    oov_count = sum(1 for token in all_tokens if token not in reference_vocab)
    return (oov_count / len(all_tokens)) * 100

def create_oov_gauge(oov_rate):
    """Создание индикатора OOV"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = oov_rate,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Доля OOV (%)"},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 10], 'color': "lightgreen"},
                {'range': [10, 20], 'color': "yellow"},
                {'range': [20, 100], 'color': "red"}],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90}}))
    
    fig.update_layout(
        margin=dict(t=50, b=10, l=10, r=10)
    )
    return fig

def generate_report(processed_texts, method_name, processing_time):
    """Генерация отчета с метриками"""
    all_tokens = [token for tokens in processed_texts for token in tokens if token.strip()]
    
    total_tokens = len(all_tokens)
    unique_tokens = len(set(all_tokens)) if all_tokens else 0
    avg_token_length = sum(len(token) for token in all_tokens) / len(all_tokens) if all_tokens else 0
    
    metrics_df = pd.DataFrame({
        'Метрика': [
            'Метод обработки',
            'Общее количество токенов', 
            'Количество уникальных токенов',
            'Средняя длина токена',
            'Время обработки (сек)'
        ],
        'Значение': [
            method_name,
            f"{total_tokens:,}",
            f"{unique_tokens:,}",
            f"{avg_token_length:.2f}",
            f"{processing_time:.2f}"
        ]
    })
    
    return metrics_df

def preprocess_text(text):
    """Предобработка текста для улучшения токенизации"""
    # Заменяем множественные пробелы на одинарные
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def process_with_progress(processor, texts, tokenize_func, normalize_func):
    """Обработка с улучшенным прогресс-баром"""
    processed_texts = []
    
    progress_text = st.empty()
    progress_bar = st.progress(0)
    
    for i, text in enumerate(texts):
        progress_text.text(f"Обработка текста {i+1}/{len(texts)}")
        
        try:
            # Предобработка текста
            cleaned_text = preprocess_text(text)
            tokens = tokenize_func(cleaned_text)
            
            # Дополнительная фильтрация
            tokens = [token for token in tokens if token.strip()]
            
            # Убираем последовательные дубликаты одиночных символов
            filtered_tokens = []
            for j, token in enumerate(tokens):
                if (j == 0 or 
                    token != tokens[j-1] or 
                    len(token) > 1 or 
                    token.isalnum()):
                    filtered_tokens.append(token)
            
            # Применяем нормализацию
            normalized_tokens = normalize_func(filtered_tokens)
            
            # Финальная фильтрация
            final_tokens = [token for token in normalized_tokens if token.strip()]
            
            processed_texts.append(final_tokens)
        except Exception:
            # Убрано сообщение об ошибке
            processed_texts.append([])
        
        progress_bar.progress((i + 1) / len(texts))
    
    progress_text.empty()
    progress_bar.empty()
    
    return processed_texts

def page1_tokenization():
    """Первая страница: Токенизация, нормализация и подсловные модели"""
    st.header("🔤 Токенизация и нормализация текста")
    st.markdown("Интерактивный инструмент для анализа и обработки текстовых данных")
    
    if 'processor' not in st.session_state:
        st.session_state.processor = TextProcessor()
    
    if 'loaded_texts_page1' not in st.session_state:
        st.session_state.loaded_texts_page1 = []
    
    # Боковая панель для настроек
    with st.sidebar:
        st.header("⚙️ Настройки обработки")
        
        st.subheader("📁 Загрузка данных")
        uploaded_file = st.file_uploader(
            "Выберите JSONL файл", 
            type=['jsonl'],
            help="Файл должен содержать тексты. Каждая строка - отдельный JSON объект.",
            key="uploader_page1"
        )
        
        if uploaded_file is not None:
            if st.button("🔄 Загрузить тексты", use_container_width=True, key="load_btn_page1"):
                with st.spinner("Загружаю файл..."):
                    texts = load_texts_from_jsonl(uploaded_file)
                    if texts:
                        st.session_state.loaded_texts_page1 = texts
                        st.success(f"✅ Загружено {len(texts)} текстов")
                    else:
                        st.error("❌ Не удалось загрузить тексты из файла")
        
        st.subheader("🔤 Метод токенизации")
        tokenization_method = st.selectbox(
            "Как разделить текст на токены:",
            [
                "Наивная (по пробелам)",
                "Регулярные выражения (только слова)", 
                "NLTK (интеллектуальная)",
                "razdel (специализирован для русского)"
            ],
            index=3
        )
        
        st.subheader("🔄 Метод нормализации")
        normalization_method = st.selectbox(
            "Как нормализовать слова:",
            [
                "Без нормализации (исходные слова)",
                "Snowball стемминг (основа слова)",
                "pymorphy3 лемматизация (словарная форма)"
            ],
            index=2
        )
        
        st.subheader("📈 Настройки анализа")
        top_n_tokens = st.slider(
            "Количество токенов для частотного анализа:",
            min_value=10,
            max_value=50,
            value=20
        )
        
        sample_size = st.slider(
            "Количество текстов для обработки:",
            min_value=1,
            max_value=500,
            value=50
        )
        
        process_button = st.button("🚀 Запустить обработку", type="primary", use_container_width=True)
    
    # Основная область
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📋 Данные для обработки")
        
        texts_to_process = []
        if st.session_state.loaded_texts_page1:
            texts_to_process = st.session_state.loaded_texts_page1
            
            if sample_size > 0 and len(texts_to_process) > sample_size:
                texts_to_process = texts_to_process[:sample_size]
            
            st.subheader("📝 Примеры текстов:")
            for i, text in enumerate(texts_to_process[:3]):
                with st.expander(f"Текст {i+1} ({len(text)} символов)"):
                    st.text(text[:500] + "..." if len(text) > 500 else text)
        else:
            st.info("👆 Загрузите JSONL файл и нажмите кнопку 'Загрузить тексты' для начала работы")
    
    with col2:
        st.header("📊 Статистика данных")
        if texts_to_process:
            total_chars = sum(len(text) for text in texts_to_process)
            total_words = sum(len(text.split()) for text in texts_to_process)
            avg_words = total_words / len(texts_to_process) if texts_to_process else 0
            avg_chars = total_chars / len(texts_to_process) if texts_to_process else 0
            
            st.metric("Количество текстов", len(texts_to_process))
            st.metric("Общее количество символов", f"{total_chars:,}")
            st.metric("Общее количество слов", f"{total_words:,}")
            st.metric("Средняя длина текста (слов)", f"{avg_words:.1f}")
            st.metric("Средняя длина текста (символов)", f"{avg_chars:.1f}")
        else:
            st.info("Данные не загружены")
    
    # Обработка и визуализация
    if process_button and texts_to_process:
        try:
            validated_texts = validate_texts(texts_to_process)
        except ValueError as e:
            # Убрано сообщение об ошибке
            return
            
        st.markdown("---")
        st.header("📈 Результаты обработки")
        
        with st.spinner("🔄 Обрабатываю тексты..."):
            token_funcs = {
                "Наивная (по пробелам)": st.session_state.processor.tokenize_naive,
                "Регулярные выражения (только слова)": st.session_state.processor.tokenize_regex,
                "NLTK (интеллектуальная)": st.session_state.processor.tokenize_nltk,
                "razdel (специализирован для русского)": st.session_state.processor.tokenize_razdel
            }
            
            norm_funcs = {
                "Без нормализации (исходные слова)": lambda x: x,
                "Snowball стемминг (основа слова)": st.session_state.processor.stem_snowball,
                "pymorphy3 лемматизация (словарная форма)": st.session_state.processor.lemmatize_pymorphy
            }
            
            tokenize_func = token_funcs[tokenization_method]
            normalize_func = norm_funcs[normalization_method]
            
            start_time = time.time()
            processed_texts = process_with_progress(
                st.session_state.processor, 
                validated_texts, 
                tokenize_func, 
                normalize_func
            )
            processing_time = time.time() - start_time
            
            # Создание референсного словаря для OOV
            split_index = int(len(processed_texts) * 0.8)
            reference_vocab = set()
            for tokens in processed_texts[:split_index]:
                reference_vocab.update(tokens)
            
            test_texts = processed_texts[split_index:] if split_index < len(processed_texts) else processed_texts
            oov_rate = calculate_oov_rate(test_texts, reference_vocab)
            
            method_name = f"{tokenization_method} + {normalization_method}"
            report_df = generate_report(processed_texts, method_name, processing_time)
        
        st.success(f"✅ Обработка завершена за {processing_time:.2f} секунд")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📋 Отчет обработки")
            st.dataframe(report_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("⚠️ Анализ OOV")
            st.plotly_chart(create_oov_gauge(oov_rate), use_container_width=True)
            st.caption("OOV показывает процент токенов, которых нет в обучающем словаре")
        
        with col3:
            st.subheader("🔍 Пример обработки")
            if processed_texts and processed_texts[0]:
                sample_tokens = processed_texts[0][:15]
                st.write("Первые 15 токенов из первого текста:")
                for i, token in enumerate(sample_tokens, 1):
                    st.write(f"{i}. {token}")
        
        # Визуализации
        st.markdown("---")
        st.header("📊 Визуализации")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📏 Распределение длин токенов")
            fig_length = create_token_length_distribution(processed_texts)
            st.plotly_chart(fig_length, use_container_width=True)
        
        with col2:
            st.subheader("📊 Частотность токенов")
            fig_freq = create_token_frequency_chart(processed_texts, top_n_tokens)
            st.plotly_chart(fig_freq, use_container_width=True)
        
        # Детальная статистика
        st.subheader("📈 Детальная статистика токенов")
        
        all_tokens = [token for tokens in processed_texts for token in tokens if token.strip()]
        if all_tokens:
            token_counter = Counter(all_tokens)
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Всего токенов", f"{len(all_tokens):,}")
            with col2:
                st.metric("Уникальных токенов", f"{len(token_counter):,}")
            with col3:
                unique_once = sum(1 for count in token_counter.values() if count == 1)
                st.metric("Токены с частотой 1", f"{unique_once:,}")
            with col4:
                if token_counter:
                    most_common_token, most_common_freq = token_counter.most_common(1)[0]
                    st.metric("Самый частый токен", f"'{most_common_token}': {most_common_freq:,}")
            
            # Таблица с топ токенами
            st.subheader("🏆 Топ токены")
            top_tokens_df = pd.DataFrame(
                token_counter.most_common(20),
                columns=['Токен', 'Частота']
            )
            st.dataframe(top_tokens_df, use_container_width=True, hide_index=True)
    
    # Секция для обучения подсловных моделей
    st.markdown("---")
    st.header("🔤 Обучение подсловных моделей токенизации")
    st.markdown("""
    **Задача:** Обучить три подсловные модели (BPE, WordPiece, Unigram) на едином корпусе и провести их сравнительный анализ.
    
    **Метрики оценки:**
    - **Процент фрагментации слов** — доля слов, разбитых на 2+ подслова
    - **Коэффициент сжатия** — отношение числа исходных слов к числу токенов после обработки
    - **Эффективность реконструкции** — насколько точно модель восстанавливает исходный текст
    """)
    
    if st.session_state.loaded_texts_page1:
        with st.expander("⚙️ Параметры обучения подсловных моделей", expanded=True):
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Размер словаря")
                vocab_size_8000 = st.checkbox("8 000", value=True)
                vocab_size_16000 = st.checkbox("16 000", value=True)
                vocab_size_32000 = st.checkbox("32 000", value=False)
                
                vocab_sizes = []
                if vocab_size_8000:
                    vocab_sizes.append(8000)
                if vocab_size_16000:
                    vocab_sizes.append(16000)
                if vocab_size_32000:
                    vocab_sizes.append(32000)
            
            with col2:
                st.subheader("🔢 Минимальная частота токена")
                min_freq_2 = st.checkbox("2", value=True)
                min_freq_3 = st.checkbox("3", value=False)
                min_freq_5 = st.checkbox("5", value=False)
                
                min_frequencies = []
                if min_freq_2:
                    min_frequencies.append(2)
                if min_freq_3:
                    min_frequencies.append(3)
                if min_freq_5:
                    min_frequencies.append(5)
            
            training_sample_size = st.slider(
                "Количество текстов для обучения:",
                min_value=10,
                max_value=min(200, len(st.session_state.loaded_texts_page1)),
                value=min(50, len(st.session_state.loaded_texts_page1)),
                help="Больше текстов = лучшее качество, но дольше обучение"
            )
            
            test_sample_size = st.slider(
                "Количество текстов для тестирования:",
                min_value=5,
                max_value=min(50, len(st.session_state.loaded_texts_page1)),
                value=min(20, len(st.session_state.loaded_texts_page1)),
                help="Тексты для расчета метрик"
            )
        
        train_subword_button = st.button("🚀 Обучить подсловные модели", type="primary", use_container_width=True, key="train_subword_btn")
        
        if train_subword_button:
            if not vocab_sizes or not min_frequencies:
                st.warning("⚠️ Выберите хотя бы один размер словаря и одну минимальную частоту")
            else:
                training_texts = st.session_state.loaded_texts_page1[:training_sample_size]
                test_texts = st.session_state.loaded_texts_page1[training_sample_size:training_sample_size + test_sample_size]
                
                if len(test_texts) == 0:
                    test_texts = training_texts[:test_sample_size]
                
                st.info(f"📚 Обучение на {len(training_texts)} текстах, тестирование на {len(test_texts)} текстах")
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    trainer = SubwordModelTrainer(training_texts)
                    
                    total_models = len(vocab_sizes) * len(min_frequencies) * 3
                    current_model = 0
                    
                    results = []
                    
                    for vocab_size in vocab_sizes:
                        for min_freq in min_frequencies:
                            # BPE
                            current_model += 1
                            status_text.text(f"🔄 Обучение BPE (vocab={vocab_size}, min_freq={min_freq})... ({current_model}/{total_models})")
                            progress_bar.progress(current_model / total_models)
                            
                            bpe_tokenizer = trainer.train_bpe(vocab_size, min_freq)
                            if bpe_tokenizer:
                                frag = trainer.calculate_fragmentation_rate(bpe_tokenizer, test_texts)
                                comp = trainer.calculate_compression_ratio(bpe_tokenizer, test_texts)
                                recon = trainer.calculate_reconstruction_efficiency(bpe_tokenizer, test_texts[:10])
                                results.append({
                                    'Модель': 'BPE',
                                    'Размер словаря': vocab_size,
                                    'Мин. частота': min_freq,
                                    'Фрагментация (%)': round(frag, 2),
                                    'Коэф. сжатия': round(comp, 3),
                                    'Реконструкция (%)': round(recon, 2)
                                })
                            
                            # WordPiece
                            current_model += 1
                            status_text.text(f"🔄 Обучение WordPiece (vocab={vocab_size}, min_freq={min_freq})... ({current_model}/{total_models})")
                            progress_bar.progress(current_model / total_models)
                            
                            wp_tokenizer = trainer.train_wordpiece(vocab_size, min_freq)
                            if wp_tokenizer:
                                frag = trainer.calculate_fragmentation_rate(wp_tokenizer, test_texts)
                                comp = trainer.calculate_compression_ratio(wp_tokenizer, test_texts)
                                recon = trainer.calculate_reconstruction_efficiency(wp_tokenizer, test_texts[:10])
                                results.append({
                                    'Модель': 'WordPiece',
                                    'Размер словаря': vocab_size,
                                    'Мин. частота': min_freq,
                                    'Фрагментация (%)': round(frag, 2),
                                    'Коэф. сжатия': round(comp, 3),
                                    'Реконструкция (%)': round(recon, 2)
                                })
                            
                            # Unigram
                            current_model += 1
                            status_text.text(f"🔄 Обучение Unigram (vocab={vocab_size}, min_freq={min_freq})... ({current_model}/{total_models})")
                            progress_bar.progress(current_model / total_models)
                            
                            unigram_tokenizer = trainer.train_unigram(vocab_size, min_freq)
                            if unigram_tokenizer:
                                frag = trainer.calculate_fragmentation_rate(unigram_tokenizer, test_texts)
                                comp = trainer.calculate_compression_ratio(unigram_tokenizer, test_texts)
                                recon = trainer.calculate_reconstruction_efficiency(unigram_tokenizer, test_texts[:10])
                                results.append({
                                    'Модель': 'Unigram',
                                    'Размер словаря': vocab_size,
                                    'Мин. частота': min_freq,
                                    'Фрагментация (%)': round(frag, 2),
                                    'Коэф. сжатия': round(comp, 3),
                                    'Реконструкция (%)': round(recon, 2)
                                })
                    
                    progress_bar.empty()
                    status_text.empty()
                    
                    if results:
                        st.success(f"✅ Обучение завершено! Обучено {len(results)} моделей")
                        
                        # Сохранение результатов в session state
                        st.session_state.subword_results = results
                        results_df = pd.DataFrame(results)
                        
                        # Отображение результатов
                        st.subheader("📊 Результаты сравнения моделей")
                        st.dataframe(results_df, use_container_width=True, hide_index=True)
                        
                        # Визуализация
                        st.subheader("📈 Визуализация метрик")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # График фрагментации
                            fig_frag = px.line(
                                results_df,
                                x='Размер словаря',
                                y='Фрагментация (%)',
                                color='Модель',
                                markers=True,
                                title='Процент фрагментации слов (меньше → лучше)',
                                labels={'Фрагментация (%)': 'Фрагментация (%)', 'Размер словаря': 'Размер словаря'}
                            )
                            fig_frag.update_layout(height=400)
                            st.plotly_chart(fig_frag, use_container_width=True)
                            
                            # График коэффициента сжатия
                            fig_comp = px.line(
                                results_df,
                                x='Размер словаря',
                                y='Коэф. сжатия',
                                color='Модель',
                                markers=True,
                                title='Коэффициент сжатия (больше → лучше)',
                                labels={'Коэф. сжатия': 'Коэффициент сжатия', 'Размер словаря': 'Размер словаря'}
                            )
                            fig_comp.update_layout(height=400)
                            st.plotly_chart(fig_comp, use_container_width=True)
                        
                        with col2:
                            # График реконструкции
                            fig_recon = px.bar(
                                results_df,
                                x='Размер словаря',
                                y='Реконструкция (%)',
                                color='Модель',
                                barmode='group',
                                title='Эффективность реконструкции (больше → лучше)',
                                labels={'Реконструкция (%)': 'Реконструкция (%)', 'Размер словаря': 'Размер словаря'}
                            )
                            fig_recon.update_layout(height=400)
                            st.plotly_chart(fig_recon, use_container_width=True)
                            
                            # Сводная таблица лучших результатов
                            st.subheader("🏆 Лучшие результаты по метрикам")
                            
                            best_frag = results_df.loc[results_df['Фрагментация (%)'].idxmin()]
                            best_comp = results_df.loc[results_df['Коэф. сжатия'].idxmax()]
                            best_recon = results_df.loc[results_df['Реконструкция (%)'].idxmax()]
                            
                            summary_data = {
                                'Метрика': ['Лучшая фрагментация (меньше)', 'Лучший коэффициент сжатия (больше)', 'Лучшая реконструкция (больше)'],
                                'Модель': [best_frag['Модель'], best_comp['Модель'], best_recon['Модель']],
                                'Размер словаря': [best_frag['Размер словаря'], best_comp['Размер словаря'], best_recon['Размер словаря']],
                                'Мин. частота': [best_frag['Мин. частота'], best_comp['Мин. частота'], best_recon['Мин. частота']],
                                'Значение': [
                                    f"{best_frag['Фрагментация (%)']}%",
                                    f"{best_comp['Коэф. сжатия']}x",
                                    f"{best_recon['Реконструкция (%)']}%"
                                ]
                            }
                            summary_df = pd.DataFrame(summary_data)
                            st.dataframe(summary_df, use_container_width=True, hide_index=True)
                        
                        # Сравнительная таблица по моделям
                        st.subheader("📋 Сравнение моделей")
                        
                        comparison_cols = st.columns(3)
                        
                        for idx, model_name in enumerate(['BPE', 'WordPiece', 'Unigram']):
                            with comparison_cols[idx]:
                                model_data = results_df[results_df['Модель'] == model_name]
                                if not model_data.empty:
                                    st.metric(
                                        f"Средняя фрагментация ({model_name})",
                                        f"{model_data['Фрагментация (%)'].mean():.2f}%"
                                    )
                                    st.metric(
                                        f"Средний коэффициент сжатия ({model_name})",
                                        f"{model_data['Коэф. сжатия'].mean():.3f}x"
                                    )
                                    st.metric(
                                        f"Средняя реконструкция ({model_name})",
                                        f"{model_data['Реконструкция (%)'].mean():.2f}%"
                                    )
                    else:
                        st.error("❌ Не удалось обучить модели. Проверьте данные и параметры.")
                
                except Exception as e:
                    progress_bar.empty()
                    status_text.empty()
                    st.error(f"❌ Ошибка при обучении: {e}")
    else:
        st.info("👆 Загрузите тексты для обучения подсловных моделей")


def page2_vectorization():
    """Вторая страница: Загрузка текстов и классические векторизаторы"""
    st.header("📊 Классические методы векторизации")
    st.markdown("Интерактивный инструмент для векторизации текста с помощью классических методов")
    
    if 'loaded_texts_page2' not in st.session_state:
        st.session_state.loaded_texts_page2 = []
    
    if 'vectorizer' not in st.session_state:
        st.session_state.vectorizer = None
    
    # Боковая панель для загрузки данных
    with st.sidebar:
        st.header("📁 Загрузка данных")
        uploaded_file = st.file_uploader(
            "Выберите JSONL файл", 
            type=['jsonl'],
            help="Файл должен содержать тексты. Каждая строка - отдельный JSON объект.",
            key="uploader_page2"
        )
        
        if uploaded_file is not None:
            if st.button("🔄 Загрузить тексты", use_container_width=True, key="load_btn_page2"):
                with st.spinner("Загружаю файл..."):
                    texts = load_texts_from_jsonl(uploaded_file)
                    if texts:
                        st.session_state.loaded_texts_page2 = texts
                        st.session_state.vectorizer = None  # Сброс векторизатора
                        st.success(f"✅ Загружено {len(texts)} текстов")
                    else:
                        st.error("❌ Не удалось загрузить тексты из файла")
        
        # Использование корпуса по умолчанию
        if st.button("📂 Использовать корпус по умолчанию", use_container_width=True, key="use_default_corpus"):
            try:
                vectorizer = ClassicalVectorizers()
                st.session_state.vectorizer = vectorizer
                st.session_state.loaded_texts_page2 = vectorizer.texts
                st.success(f"✅ Загружено {len(vectorizer.texts)} текстов из корпуса")
            except Exception as e:
                st.error(f"❌ Ошибка загрузки корпуса: {e}")
    
    # Основная область
    if st.session_state.loaded_texts_page2:
        st.info(f"📚 Загружено {len(st.session_state.loaded_texts_page2)} текстов")
        
        # Инициализация векторизатора
        if st.session_state.vectorizer is None:
            try:
                st.session_state.vectorizer = ClassicalVectorizers(texts=st.session_state.loaded_texts_page2)
            except Exception as e:
                st.error(f"Ошибка инициализации векторизатора: {e}")
                return
        
        # Выбор метода векторизации
        st.markdown("---")
        st.subheader("🔧 Выбор метода векторизации")
        
        method = st.selectbox(
            "Выберите метод:",
            ["One-Hot Encoding", "Bag of Words", "TF-IDF"],
            key="vectorization_method"
        )
        
        # Общие параметры
        col1, col2 = st.columns(2)
        with col1:
            ngram_min = st.slider("Минимальный размер n-граммы", 1, 3, 1, key="ngram_min")
            ngram_max = st.slider("Максимальный размер n-граммы", 1, 3, 1, key="ngram_max")
            max_features = st.number_input("Максимальное количество признаков", min_value=100, max_value=50000, value=5000, step=500, key="max_features")
        
        with col2:
            if method == "Bag of Words":
                weighting = st.selectbox(
                    "Схема взвешивания:",
                    ["count", "binary", "freq", "log"],
                    key="weighting"
                )
            elif method == "TF-IDF":
                smooth_idf = st.checkbox("Smooth IDF", value=True, key="smooth_idf")
                sublinear_tf = st.checkbox("Sublinear TF", value=False, key="sublinear_tf")
                norm_type = st.selectbox("Нормализация:", ["l2", "l1", "None"], key="norm_type")
        
        # Кнопка выполнения
        if st.button("🚀 Выполнить векторизацию", type="primary", use_container_width=True, key="run_vectorization"):
            with st.spinner("Выполняю векторизацию..."):
                try:
                    ngram_range = (ngram_min, ngram_max)
                    
                    if method == "One-Hot Encoding":
                        matrix, features = st.session_state.vectorizer.one_hot_encoding(
                            ngram_range=ngram_range,
                            max_features=max_features
                        )
                        stats = st.session_state.vectorizer._analyze_matrix(matrix, "One-Hot Encoding", verbose=False)
                        
                    elif method == "Bag of Words":
                        matrix, features, stats = st.session_state.vectorizer.bag_of_words(
                            ngram_range=ngram_range,
                            max_features=max_features,
                            weighting=weighting
                        )
                        
                    elif method == "TF-IDF":
                        norm = None if norm_type == "None" else norm_type
                        matrix, features, stats = st.session_state.vectorizer.tfidf_vectorization(
                            ngram_range=ngram_range,
                            max_features=max_features,
                            smooth_idf=smooth_idf,
                            sublinear_tf=sublinear_tf,
                            norm=norm
                        )
                    
                    # Сохранение результатов
                    st.session_state.vectorization_matrix = matrix
                    st.session_state.vectorization_features = features
                    st.session_state.vectorization_stats = stats
                    st.session_state.current_vectorization_method = method
                    
                    st.success("✅ Векторизация завершена!")
                    
                except Exception as e:
                    st.error(f"❌ Ошибка векторизации: {e}")
        
        # Отображение результатов
        if 'vectorization_stats' in st.session_state:
            st.markdown("---")
            st.subheader("📊 Результаты векторизации")
            
            stats = st.session_state.vectorization_stats
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Документов", stats['n_documents'])
            with col2:
                st.metric("Признаков", stats['n_features'])
            with col3:
                st.metric("Разреженность", f"{stats['sparsity']:.2%}")
            with col4:
                st.metric("Плотность", f"{stats['density']:.2%}")
            
            # Дополнительная статистика
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Среднее значение", f"{stats['mean_value']:.6f}")
            with col2:
                st.metric("Стд. отклонение", f"{stats['std_value']:.6f}")
            with col3:
                st.metric("Формат", "Sparse" if stats['is_sparse'] else "Dense")
            
            # Топ признаки
            st.markdown("---")
            st.subheader("🏆 Топ-20 признаков")
            top_features_df = st.session_state.vectorizer.get_top_features(
                st.session_state.vectorization_matrix,
                st.session_state.vectorization_features,
                top_n=20
            )
            st.dataframe(top_features_df, use_container_width=True, hide_index=True)
            
            # Сравнительные анализы
            st.markdown("---")
            st.subheader("📈 Сравнительный анализ")
            
            analysis_type = st.selectbox(
                "Выберите тип анализа:",
                ["Сравнение n-грамм", "Сравнение схем взвешивания (BoW)", "Сравнение параметров TF-IDF"],
                key="analysis_type"
            )
            
            if st.button("🔍 Выполнить анализ", key="run_analysis"):
                with st.spinner("Выполняю анализ..."):
                    try:
                        if analysis_type == "Сравнение n-грамм":
                            comparison_df = st.session_state.vectorizer.compare_ngram_ranges(
                                ngram_ranges=[(1, 1), (2, 2), (1, 2), (1, 3)],
                                method='tfidf',
                                max_features=max_features
                            )
                        elif analysis_type == "Сравнение схем взвешивания (BoW)":
                            comparison_df = st.session_state.vectorizer.compare_weighting_schemes(
                                ngram_range=(1, 1),
                                max_features=max_features
                            )
                        elif analysis_type == "Сравнение параметров TF-IDF":
                            comparison_df = st.session_state.vectorizer.compare_tfidf_params(
                                ngram_range=(1, 1),
                                max_features=max_features
                            )
                        
                        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
                        
                    except Exception as e:
                        st.error(f"❌ Ошибка анализа: {e}")
            
            # Модуль SVD (LSA) анализа
            st.markdown("---")
            st.header("🔍 SVD (LSA) - Анализ скрытых семантических тем")
            st.markdown("""
            **Latent Semantic Analysis (LSA)** использует сингулярное разложение матриц для выявления скрытых семантических тем в текстах.
            
            **Возможности:**
            - Снижение размерности с контролем сохраняемой дисперсии
            - Визуализация компонент и их интерпретация
            - Анализ зависимости качества представлений от числа компонент
            """)
            
            # Параметры SVD
            with st.expander("⚙️ Параметры SVD анализа", expanded=True):
                col1, col2 = st.columns(2)
                
                with col1:
                    n_components = st.slider(
                        "Количество компонент (тем):",
                        min_value=2,
                        max_value=min(100, st.session_state.vectorization_stats['n_features'] - 1),
                        value=min(50, st.session_state.vectorization_stats['n_features'] - 1),
                        help="Количество скрытых семантических тем для извлечения"
                    )
                    
                    variance_threshold = st.slider(
                        "Минимальная сохраняемая дисперсия (%):",
                        min_value=10,
                        max_value=100,
                        value=80,
                        help="Минимальный процент дисперсии, который должен быть сохранен"
                    )
                
                with col2:
                    visualization_method = st.selectbox(
                        "Метод визуализации:",
                        ["t-SNE", "PCA (первые 2 компоненты SVD)"],
                        help="Метод для визуализации документов в 2D пространстве"
                    )
                    
                    top_words_per_topic = st.slider(
                        "Количество слов для интерпретации темы:",
                        min_value=5,
                        max_value=30,
                        value=10,
                        help="Количество наиболее важных слов для каждой темы"
                    )
            
            # Кнопка выполнения SVD
            if st.button("🚀 Выполнить SVD анализ", type="primary", use_container_width=True, key="run_svd"):
                with st.spinner("Выполняю SVD анализ..."):
                    try:
                        matrix = st.session_state.vectorization_matrix
                        features = st.session_state.vectorization_features
                        
                        # Конвертация в dense если нужно
                        if issparse(matrix):
                            matrix_dense = matrix.toarray()
                        else:
                            matrix_dense = matrix
                        
                        # Выполнение SVD
                        svd = TruncatedSVD(n_components=n_components, random_state=42)
                        matrix_reduced = svd.fit_transform(matrix)
                        
                        # Вычисление объясненной дисперсии
                        explained_variance = svd.explained_variance_ratio_
                        cumulative_variance = np.cumsum(explained_variance)
                        total_variance_explained = cumulative_variance[-1] * 100
                        
                        # Сохранение результатов
                        st.session_state.svd_model = svd
                        st.session_state.svd_matrix = matrix_reduced
                        st.session_state.svd_explained_variance = explained_variance
                        st.session_state.svd_cumulative_variance = cumulative_variance
                        st.session_state.svd_n_components = n_components
                        
                        st.success(f"✅ SVD анализ завершен! Сохранено {total_variance_explained:.2f}% дисперсии")
                        
                    except Exception as e:
                        st.error(f"❌ Ошибка SVD анализа: {e}")
            
            # Отображение результатов SVD
            if 'svd_matrix' in st.session_state:
                st.markdown("---")
                st.subheader("📊 Результаты SVD анализа")
                
                # Метрики
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Количество компонент", st.session_state.svd_n_components)
                with col2:
                    st.metric("Объясненная дисперсия", f"{st.session_state.svd_cumulative_variance[-1]*100:.2f}%")
                with col3:
                    original_dim = st.session_state.vectorization_stats['n_features']
                    reduction = (1 - st.session_state.svd_n_components / original_dim) * 100
                    st.metric("Снижение размерности", f"{reduction:.1f}%")
                with col4:
                    st.metric("Новая размерность", f"{st.session_state.svd_matrix.shape[1]}")
                
                # График объясненной дисперсии
                st.markdown("---")
                st.subheader("📈 Анализ объясненной дисперсии")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # График кумулятивной дисперсии
                    variance_df = pd.DataFrame({
                        'Компонента': range(1, len(st.session_state.svd_cumulative_variance) + 1),
                        'Кумулятивная дисперсия (%)': st.session_state.svd_cumulative_variance * 100,
                        'Объясненная дисперсия (%)': st.session_state.svd_explained_variance * 100
                    })
                    
                    fig_variance = go.Figure()
                    fig_variance.add_trace(go.Scatter(
                        x=variance_df['Компонента'],
                        y=variance_df['Кумулятивная дисперсия (%)'],
                        mode='lines+markers',
                        name='Кумулятивная дисперсия',
                        line=dict(color='blue', width=2)
                    ))
                    fig_variance.add_trace(go.Scatter(
                        x=variance_df['Компонента'],
                        y=variance_df['Объясненная дисперсия (%)'],
                        mode='lines+markers',
                        name='Объясненная дисперсия',
                        line=dict(color='red', width=2)
                    ))
                    fig_variance.add_hline(
                        y=variance_threshold,
                        line_dash="dash",
                        line_color="green",
                        annotation_text=f"Порог: {variance_threshold}%"
                    )
                    fig_variance.update_layout(
                        title='Объясненная дисперсия по компонентам',
                        xaxis_title='Номер компоненты',
                        yaxis_title='Дисперсия (%)',
                        height=400,
                        hovermode='x unified'
                    )
                    st.plotly_chart(fig_variance, use_container_width=True)
                
                with col2:
                    # Анализ зависимости качества от числа компонент
                    st.subheader("🔍 Анализ зависимости качества от числа компонент")
                    
                    # Вычисление метрик для разного числа компонент
                    n_components_range = list(range(2, min(51, st.session_state.vectorization_stats['n_features']), 5))
                    if len(n_components_range) == 0:
                        n_components_range = [2, 5, 10, 20, 30, 40, 50]
                    
                    quality_metrics = []
                    matrix_for_analysis = st.session_state.vectorization_matrix
                    for n_comp in n_components_range:
                        if n_comp >= st.session_state.vectorization_stats['n_features']:
                            continue
                        try:
                            svd_temp = TruncatedSVD(n_components=n_comp, random_state=42)
                            svd_temp.fit(matrix_for_analysis)
                            var_explained = svd_temp.explained_variance_ratio_.sum() * 100
                            quality_metrics.append({
                                'n_components': n_comp,
                                'variance_explained': var_explained
                            })
                        except:
                            continue
                    
                    if quality_metrics:
                        quality_df = pd.DataFrame(quality_metrics)
                        fig_quality = px.line(
                            quality_df,
                            x='n_components',
                            y='variance_explained',
                            markers=True,
                            title='Зависимость объясненной дисперсии от числа компонент',
                            labels={'n_components': 'Количество компонент', 'variance_explained': 'Объясненная дисперсия (%)'}
                        )
                        fig_quality.add_hline(
                            y=variance_threshold,
                            line_dash="dash",
                            line_color="green",
                            annotation_text=f"Порог: {variance_threshold}%"
                        )
                        fig_quality.update_layout(height=400)
                        st.plotly_chart(fig_quality, use_container_width=True)
                        
                        # Рекомендация оптимального числа компонент
                        optimal_n = quality_df[quality_df['variance_explained'] >= variance_threshold]['n_components'].min()
                        if pd.notna(optimal_n):
                            st.info(f"💡 **Рекомендация:** Для сохранения {variance_threshold}% дисперсии рекомендуется использовать {int(optimal_n)} компонент")
                
                # Визуализация компонент
                st.markdown("---")
                st.subheader("🎨 Визуализация документов в пространстве тем")
                
                if visualization_method == "t-SNE":
                    with st.spinner("Вычисляю t-SNE проекцию (это может занять некоторое время)..."):
                        # Используем первые 50 компонент для t-SNE (если больше)
                        n_components_for_tsne = min(50, st.session_state.svd_matrix.shape[1])
                        matrix_for_tsne = st.session_state.svd_matrix[:, :n_components_for_tsne]
                        
                        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(matrix_for_tsne) - 1))
                        matrix_2d = tsne.fit_transform(matrix_for_tsne)
                else:
                    # Используем первые 2 компоненты SVD
                    matrix_2d = st.session_state.svd_matrix[:, :2]
                
                # Создание DataFrame для визуализации
                viz_df = pd.DataFrame({
                    'x': matrix_2d[:, 0],
                    'y': matrix_2d[:, 1],
                    'Документ': [f"Док {i+1}" for i in range(len(matrix_2d))]
                })
                
                # Визуализация
                fig_scatter = px.scatter(
                    viz_df,
                    x='x',
                    y='y',
                    hover_name='Документ',
                    title=f'Визуализация документов ({visualization_method})',
                    labels={'x': 'Компонента 1', 'y': 'Компонента 2'},
                    color_discrete_sequence=['#1f77b4']
                )
                fig_scatter.update_traces(marker=dict(size=5))
                fig_scatter.update_layout(height=500)
                st.plotly_chart(fig_scatter, use_container_width=True)
                
                # Интерпретация тем
                st.markdown("---")
                st.subheader("📝 Интерпретация скрытых тем")
                st.markdown("Топ слова для каждой темы (компоненты SVD):")
                
                # Получение компонент (V^T в SVD)
                components = st.session_state.svd_model.components_
                features = st.session_state.vectorization_features
                
                # Создание таблицы с интерпретацией тем
                topics_data = []
                for topic_idx in range(min(st.session_state.svd_n_components, 20)):  # Показываем до 20 тем
                    # Получаем индексы топ слов для этой темы
                    top_indices = np.argsort(np.abs(components[topic_idx]))[::-1][:top_words_per_topic]
                    top_words = [features[i] for i in top_indices]
                    top_weights = components[topic_idx][top_indices]
                    
                    topics_data.append({
                        'Тема': f"Тема {topic_idx + 1}",
                        'Топ слова': ', '.join(top_words),
                        'Объясненная дисперсия': f"{st.session_state.svd_explained_variance[topic_idx]*100:.2f}%"
                    })
                
                topics_df = pd.DataFrame(topics_data)
                st.dataframe(topics_df, use_container_width=True, hide_index=True)
                
                # Детальная визуализация топ слов для каждой темы
                st.markdown("---")
                st.subheader("📊 Детальная интерпретация тем")
                
                selected_topic = st.selectbox(
                    "Выберите тему для детального анализа:",
                    range(min(st.session_state.svd_n_components, 20)),
                    format_func=lambda x: f"Тема {x+1} (дисперсия: {st.session_state.svd_explained_variance[x]*100:.2f}%)"
                )
                
                # Получаем топ слова для выбранной темы
                topic_weights = components[selected_topic]
                top_indices = np.argsort(np.abs(topic_weights))[::-1][:top_words_per_topic]
                features_for_topic = st.session_state.vectorization_features
                top_words = [features_for_topic[i] for i in top_indices]
                top_weights = topic_weights[top_indices]
                
                # График весов слов
                words_df = pd.DataFrame({
                    'Слово': top_words,
                    'Вес': top_weights
                })
                words_df = words_df.sort_values('Вес', ascending=True)
                
                fig_words = px.bar(
                    words_df,
                    x='Вес',
                    y='Слово',
                    orientation='h',
                    title=f'Топ слова для темы {selected_topic + 1}',
                    labels={'Вес': 'Вес компоненты', 'Слово': 'Слово'},
                    color='Вес',
                    color_continuous_scale='RdBu'
                )
                fig_words.update_layout(height=400)
                st.plotly_chart(fig_words, use_container_width=True)
                
                # Матрица корреляций между темами
                st.markdown("---")
                st.subheader("🔗 Корреляция между темами")
                
                if st.checkbox("Показать матрицу корреляций", key="show_correlation"):
                    # Вычисляем корреляцию между компонентами
                    topic_correlations = np.corrcoef(st.session_state.svd_matrix.T)
                    
                    fig_corr = px.imshow(
                        topic_correlations,
                        labels=dict(x="Тема", y="Тема", color="Корреляция"),
                        x=[f"Тема {i+1}" for i in range(len(topic_correlations))],
                        y=[f"Тема {i+1}" for i in range(len(topic_correlations))],
                        color_continuous_scale='RdBu',
                        aspect="auto",
                        title="Матрица корреляций между темами"
                    )
                    fig_corr.update_layout(height=600)
                    st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("👆 Загрузите тексты или используйте корпус по умолчанию для начала работы")
    
    # Эксперимент по векторизации
    st.markdown("---")
    st.header("📈 Визуализация эксперимента по векторизации")
    st.markdown("Интерактивная визуализация результатов сравнения методов векторизации")
    
    import os
    
    # Проверяем наличие файла с результатами
    metrics_file = "vectorization_metrics.csv"
    
    if not os.path.exists(metrics_file):
        st.warning(f"⚠️ Файл {metrics_file} не найден. Запустите эксперимент сначала.")
        st.info("💡 Для запуска эксперимента выполните: `python vectorization_experiment.py`")
        
        # Предлагаем запустить эксперимент прямо из интерфейса
        if st.button("🚀 Запустить эксперимент", type="primary", use_container_width=True, key="run_experiment_btn"):
            with st.spinner("Запускаю эксперимент... Это может занять некоторое время."):
                import subprocess
                try:
                    result = subprocess.run(
                        ["python", "vectorization_experiment.py"],
                        capture_output=True,
                        text=True,
                        timeout=300
                    )
                    if result.returncode == 0:
                        st.success("✅ Эксперимент успешно завершён!")
                        st.rerun()
                    else:
                        st.error(f"❌ Ошибка при выполнении эксперимента:\n{result.stderr}")
                except subprocess.TimeoutExpired:
                    st.error("⏱️ Эксперимент превысил время ожидания. Попробуйте запустить его вручную.")
                except Exception as e:
                    st.error(f"❌ Ошибка: {e}")
    else:
        # Загружаем данные
        try:
            df = pd.read_csv(metrics_file, encoding='utf-8-sig')
            
            if df.empty:
                st.warning("⚠️ Файл с результатами пуст.")
            else:
                st.success(f"✅ Загружено {len(df)} записей из {metrics_file}")
                
                # Основная визуализация
                st.markdown("---")
                
                # Общая статистика
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Методов", len(df['Метод'].unique()))
                with col2:
                    st.metric("N-грамм", len(df['N-граммы'].unique()))
                with col3:
                    st.metric("Средняя разреженность", f"{df['Разреженность'].mean():.2%}")
                with col4:
                    st.metric("Средняя согласованность", f"{df['Семантическая согласованность'].mean():.4f}")
                
                # Таблица результатов
                st.markdown("---")
                st.subheader("📊 Сводная таблица результатов")
                st.dataframe(df, use_container_width=True, hide_index=True)
                
                # Визуализации
                st.markdown("---")
                st.subheader("📈 Графики сравнения методов")
                
                # Выбор типа визуализации
                viz_type = st.selectbox(
                    "Выберите тип визуализации:",
                    [
                        "Сравнение методов по метрикам",
                        "Сравнение n-грамм",
                        "Разреженность матриц",
                        "Семантическая согласованность",
                        "Вычислительная эффективность",
                        "Комплексное сравнение"
                    ],
                    key="viz_type_exp"
                )
                
                if viz_type == "Сравнение методов по метрикам":
                    st.markdown("### Сравнение методов векторизации")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Разреженность по методам
                        fig_sparsity = px.box(
                            df,
                            x='Метод',
                            y='Разреженность',
                            color='Метод',
                            title='Разреженность матриц по методам',
                            labels={'Разреженность': 'Разреженность', 'Метод': 'Метод'}
                        )
                        fig_sparsity.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_sparsity, use_container_width=True)
                        
                        # Время обработки
                        fig_time = px.bar(
                            df.groupby('Метод')['Время обработки (сек)'].mean().reset_index(),
                            x='Метод',
                            y='Время обработки (сек)',
                            color='Метод',
                            title='Среднее время обработки по методам',
                            labels={'Время обработки (сек)': 'Время (сек)', 'Метод': 'Метод'}
                        )
                        fig_time.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_time, use_container_width=True)
                    
                    with col2:
                        # Семантическая согласованность
                        fig_consistency = px.box(
                            df,
                            x='Метод',
                            y='Семантическая согласованность',
                            color='Метод',
                            title='Семантическая согласованность по методам',
                            labels={'Семантическая согласованность': 'Согласованность', 'Метод': 'Метод'}
                        )
                        fig_consistency.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_consistency, use_container_width=True)
                        
                        # Использование памяти
                        fig_memory = px.bar(
                            df.groupby('Метод')['Память (МБ)'].mean().reset_index(),
                            x='Метод',
                            y='Память (МБ)',
                            color='Метод',
                            title='Среднее использование памяти по методам',
                            labels={'Память (МБ)': 'Память (МБ)', 'Метод': 'Метод'}
                        )
                        fig_memory.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_memory, use_container_width=True)
                
                elif viz_type == "Сравнение n-грамм":
                    st.markdown("### Сравнение различных n-грамм")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Разреженность по n-граммам
                        fig_ngram_sparsity = px.box(
                            df,
                            x='N-граммы',
                            y='Разреженность',
                            color='N-граммы',
                            title='Разреженность по типам n-грамм',
                            labels={'Разреженность': 'Разреженность', 'N-граммы': 'N-граммы'}
                        )
                        fig_ngram_sparsity.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_ngram_sparsity, use_container_width=True)
                        
                        # Время обработки по n-граммам
                        fig_ngram_time = px.bar(
                            df.groupby('N-граммы')['Время обработки (сек)'].mean().reset_index(),
                            x='N-граммы',
                            y='Время обработки (сек)',
                            color='N-граммы',
                            title='Среднее время обработки по n-граммам',
                            labels={'Время обработки (сек)': 'Время (сек)', 'N-граммы': 'N-граммы'}
                        )
                        fig_ngram_time.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_ngram_time, use_container_width=True)
                    
                    with col2:
                        # Семантическая согласованность по n-граммам
                        fig_ngram_consistency = px.box(
                            df,
                            x='N-граммы',
                            y='Семантическая согласованность',
                            color='N-граммы',
                            title='Семантическая согласованность по n-граммам',
                            labels={'Семантическая согласованность': 'Согласованность', 'N-граммы': 'N-граммы'}
                        )
                        fig_ngram_consistency.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_ngram_consistency, use_container_width=True)
                        
                        # Размерность по n-граммам
                        fig_ngram_dim = px.bar(
                            df.groupby('N-граммы')['Размерность'].mean().reset_index(),
                            x='N-граммы',
                            y='Размерность',
                            color='N-граммы',
                            title='Средняя размерность по n-граммам',
                            labels={'Размерность': 'Размерность', 'N-граммы': 'N-граммы'}
                        )
                        fig_ngram_dim.update_layout(height=400, showlegend=False)
                        st.plotly_chart(fig_ngram_dim, use_container_width=True)
                
                elif viz_type == "Разреженность матриц":
                    st.markdown("### Анализ разреженности матриц")
                    
                    # Тепловая карта разреженности
                    pivot_sparsity = df.pivot_table(
                        values='Разреженность',
                        index='Метод',
                        columns='N-граммы',
                        aggfunc='mean'
                    )
                    
                    fig_heatmap = px.imshow(
                        pivot_sparsity,
                        labels=dict(x="N-граммы", y="Метод", color="Разреженность"),
                        color_continuous_scale='YlOrRd',
                        aspect="auto",
                        title="Тепловая карта разреженности матриц"
                    )
                    fig_heatmap.update_layout(height=400)
                    st.plotly_chart(fig_heatmap, use_container_width=True)
                    
                    # Линейный график разреженности
                    fig_line_sparsity = px.line(
                        df,
                        x='N-граммы',
                        y='Разреженность',
                        color='Метод',
                        markers=True,
                        title='Зависимость разреженности от типа n-грамм',
                        labels={'Разреженность': 'Разреженность', 'N-граммы': 'N-граммы'}
                    )
                    fig_line_sparsity.update_layout(height=400)
                    st.plotly_chart(fig_line_sparsity, use_container_width=True)
                
                elif viz_type == "Семантическая согласованность":
                    st.markdown("### Анализ семантической согласованности")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Тепловая карта согласованности
                        pivot_consistency = df.pivot_table(
                            values='Семантическая согласованность',
                            index='Метод',
                            columns='N-граммы',
                            aggfunc='mean'
                        )
                        
                        fig_heatmap_cons = px.imshow(
                            pivot_consistency,
                            labels=dict(x="N-граммы", y="Метод", color="Согласованность"),
                            color_continuous_scale='Viridis',
                            aspect="auto",
                            title="Тепловая карта семантической согласованности"
                        )
                        fig_heatmap_cons.update_layout(height=400)
                        st.plotly_chart(fig_heatmap_cons, use_container_width=True)
                    
                    with col2:
                        # Линейный график согласованности
                        fig_line_consistency = px.line(
                            df,
                            x='N-граммы',
                            y='Семантическая согласованность',
                            color='Метод',
                            markers=True,
                            title='Зависимость согласованности от типа n-грамм',
                            labels={'Семантическая согласованность': 'Согласованность', 'N-граммы': 'N-граммы'}
                        )
                        fig_line_consistency.update_layout(height=400)
                        st.plotly_chart(fig_line_consistency, use_container_width=True)
                    
                    # Лучшие результаты
                    st.markdown("#### 🏆 Лучшие результаты по семантической согласованности")
                    best_results = df.nlargest(5, 'Семантическая согласованность')[['Метод', 'N-граммы', 'Семантическая согласованность']]
                    st.dataframe(best_results, use_container_width=True, hide_index=True)
                
                elif viz_type == "Вычислительная эффективность":
                    st.markdown("### Анализ вычислительной эффективности")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Время обработки
                        fig_time_comparison = px.scatter(
                            df,
                            x='Время обработки (сек)',
                            y='Семантическая согласованность',
                            color='Метод',
                            size='Размерность',
                            hover_data=['N-граммы'],
                            title='Время обработки vs Семантическая согласованность',
                            labels={
                                'Время обработки (сек)': 'Время (сек)',
                                'Семантическая согласованность': 'Согласованность'
                            }
                        )
                        fig_time_comparison.update_layout(height=500)
                        st.plotly_chart(fig_time_comparison, use_container_width=True)
                    
                    with col2:
                        # Использование памяти
                        fig_memory_comparison = px.scatter(
                            df,
                            x='Память (МБ)',
                            y='Семантическая согласованность',
                            color='Метод',
                            size='Размерность',
                            hover_data=['N-граммы'],
                            title='Использование памяти vs Семантическая согласованность',
                            labels={
                                'Память (МБ)': 'Память (МБ)',
                                'Семантическая согласованность': 'Согласованность'
                            }
                        )
                        fig_memory_comparison.update_layout(height=500)
                        st.plotly_chart(fig_memory_comparison, use_container_width=True)
                    
                    # Сводная таблица эффективности
                    st.markdown("#### 📊 Сводная таблица эффективности")
                    efficiency_df = df.groupby('Метод').agg({
                        'Время обработки (сек)': 'mean',
                        'Память (МБ)': 'mean',
                        'Семантическая согласованность': 'mean'
                    }).round(4)
                    efficiency_df.columns = ['Среднее время (сек)', 'Средняя память (МБ)', 'Средняя согласованность']
                    st.dataframe(efficiency_df, use_container_width=True)
                
                elif viz_type == "Комплексное сравнение":
                    st.markdown("### Комплексное сравнение всех методов")
                    
                    # Радарная диаграмма для каждого метода
                    methods = df['Метод'].unique()
                    
                    for method in methods:
                        method_df = df[df['Метод'] == method]
                        
                        st.markdown(f"#### {method}")
                        
                        # Нормализуем метрики для радарной диаграммы (0-1)
                        metrics_normalized = method_df.copy()
                        metrics_normalized['Разреженность_norm'] = metrics_normalized['Разреженность']
                        metrics_normalized['Согласованность_norm'] = (metrics_normalized['Семантическая согласованность'] - 
                                                                       metrics_normalized['Семантическая согласованность'].min()) / \
                                                                      (metrics_normalized['Семантическая согласованность'].max() - 
                                                                       metrics_normalized['Семантическая согласованность'].min() + 1e-10)
                        metrics_normalized['Скорость_norm'] = 1 - (metrics_normalized['Время обработки (сек)'] - 
                                                                   metrics_normalized['Время обработки (сек)'].min()) / \
                                                                  (metrics_normalized['Время обработки (сек)'].max() - 
                                                                   metrics_normalized['Время обработки (сек)'].min() + 1e-10)
                        
                        # Создаём сводную таблицу для визуализации
                        summary_data = []
                        for ngram in metrics_normalized['N-граммы'].unique():
                            ngram_data = metrics_normalized[metrics_normalized['N-граммы'] == ngram].iloc[0]
                            summary_data.append({
                                'N-граммы': ngram,
                                'Разреженность': ngram_data['Разреженность'],
                                'Согласованность': ngram_data['Семантическая согласованность'],
                                'Время (сек)': ngram_data['Время обработки (сек)'],
                                'Память (МБ)': ngram_data['Память (МБ)']
                            })
                        
                        summary_df = pd.DataFrame(summary_data)
                        st.dataframe(summary_df, use_container_width=True, hide_index=True)
                        
                        # График сравнения метрик
                        fig_comparison = go.Figure()
                        
                        fig_comparison.add_trace(go.Scatter(
                            x=summary_df['N-граммы'],
                            y=summary_df['Согласованность'],
                            mode='lines+markers',
                            name='Согласованность',
                            yaxis='y',
                            line=dict(color='blue')
                        ))
                        
                        fig_comparison.add_trace(go.Scatter(
                            x=summary_df['N-граммы'],
                            y=summary_df['Время (сек)'],
                            mode='lines+markers',
                            name='Время (сек)',
                            yaxis='y2',
                            line=dict(color='red')
                        ))
                        
                        fig_comparison.update_layout(
                            title=f'Сравнение метрик для {method}',
                            xaxis=dict(title='N-граммы'),
                            yaxis=dict(title='Согласованность', side='left'),
                            yaxis2=dict(title='Время (сек)', overlaying='y', side='right'),
                            height=400
                        )
                        st.plotly_chart(fig_comparison, use_container_width=True)
                
                # Экспорт результатов
                st.markdown("---")
                st.subheader("💾 Экспорт результатов")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # CSV экспорт
                    csv = df.to_csv(index=False, encoding='utf-8-sig')
                    st.download_button(
                        label="📥 Скачать CSV",
                        data=csv,
                        file_name="vectorization_metrics.csv",
                        mime="text/csv"
                    )
                
                with col2:
                    # Показать отчёт если есть
                    report_file = "vectorization_report.txt"
                    if os.path.exists(report_file):
                        with open(report_file, 'r', encoding='utf-8') as f:
                            report_content = f.read()
                        
                        st.download_button(
                            label="📄 Скачать отчёт",
                            data=report_content,
                            file_name="vectorization_report.txt",
                            mime="text/plain"
                        )
                        
                        if st.checkbox("Показать отчёт", key="show_report_checkbox"):
                            st.markdown("---")
                            st.subheader("📝 Текстовый отчёт")
                            st.text(report_content)
        
        except Exception as e:
            st.error(f"❌ Ошибка загрузки файла: {e}")


def load_embedding_model(model_path: str, model_type: str):
    """Загружает модель эмбеддингов"""
    try:
        if model_type == 'Word2Vec':
            return Word2Vec.load(model_path)
        elif model_type == 'FastText':
            return FastText.load(model_path)
        elif model_type == 'Doc2Vec':
            return Doc2Vec.load(model_path)
        else:
            return None
    except Exception as e:
        st.error(f"Ошибка загрузки модели: {e}")
        return None

def get_available_models():
    """Получает список доступных моделей"""
    models_dir = Path("embeddings_output/models")
    if not models_dir.exists():
        return []
    
    models = []
    for model_file in models_dir.glob("*.model"):
        if "Doc2Vec" in model_file.name:
            continue  # Пропускаем Doc2Vec для word-level операций
        
        model_name = model_file.stem
        if "Word2Vec" in model_name:
            model_type = "Word2Vec"
        elif "FastText" in model_name:
            model_type = "FastText"
        else:
            continue
        
        models.append({
            'name': model_name,
            'path': str(model_file),
            'type': model_type
        })
    
    return sorted(models, key=lambda x: x['name'])

def parse_vector_expression(expression: str) -> Tuple[List[str], List[str]]:
    """Парсит выражение векторной арифметики типа 'король - мужчина + женщина'"""
    # Простой парсер для выражений вида: word1 + word2 - word3 + word4
    positive = []
    negative = []
    
    # Разбиваем по + и -
    parts = re.split(r'([+-])', expression.strip())
    
    current_sign = '+'
    for part in parts:
        part = part.strip()
        if part in ['+', '-']:
            current_sign = part
        elif part:
            word = part.strip()
            if current_sign == '+':
                positive.append(word)
            else:
                negative.append(word)
    
    return positive, negative

def compute_vector_arithmetic(model, positive: List[str], negative: List[str]) -> Optional[np.ndarray]:
    """Вычисляет векторную арифметику"""
    try:
        if hasattr(model, 'wv'):
            wv = model.wv
        else:
            return None
        
        result = np.zeros(wv.vector_size)
        
        # Складываем положительные векторы
        for word in positive:
            if word in wv:
                result += wv[word]
            else:
                return None
        
        # Вычитаем отрицательные векторы
        for word in negative:
            if word in wv:
                result -= wv[word]
            else:
                return None
        
        # Нормализуем
        norm = np.linalg.norm(result)
        if norm > 0:
            result = result / norm
        
        return result
    except Exception as e:
        return None

def page3_embeddings():
    """Третья страница: Работа с эмбеддингами"""
    st.header("🔤 Работа с эмбеддингами")
    st.markdown("Интерактивный инструмент для анализа и экспериментов с векторными представлениями слов")
    
    # Инициализация session state
    if 'embedding_model' not in st.session_state:
        st.session_state.embedding_model = None
    if 'embedding_model_type' not in st.session_state:
        st.session_state.embedding_model_type = None
    if 'embedding_model_name' not in st.session_state:
        st.session_state.embedding_model_name = None
    
    # Боковая панель для загрузки модели
    with st.sidebar:
        st.header("📁 Загрузка модели")
        
        available_models = get_available_models()
        if not available_models:
            st.warning("⚠️ Модели не найдены в папке embeddings_output/models")
            st.info("💡 Обучите модели с помощью train_embeddings_experiments.py")
        else:
            model_options = [f"{m['name']} ({m['type']})" for m in available_models]
            selected_model_idx = st.selectbox(
                "Выберите модель:",
                range(len(model_options)),
                format_func=lambda x: model_options[x],
                key="model_selector"
            )
            
            if st.button("🔄 Загрузить модель", use_container_width=True, key="load_embedding_model_btn"):
                selected_model = available_models[selected_model_idx]
                with st.spinner("Загружаю модель..."):
                    model = load_embedding_model(selected_model['path'], selected_model['type'])
                    if model:
                        st.session_state.embedding_model = model
                        st.session_state.embedding_model_type = selected_model['type']
                        st.session_state.embedding_model_name = selected_model['name']
                        st.success(f"✅ Модель загружена: {selected_model['name']}")
                    else:
                        st.error("❌ Не удалось загрузить модель")
        
        if st.session_state.embedding_model:
            st.markdown("---")
            st.subheader("📊 Информация о модели")
            st.write(f"**Тип:** {st.session_state.embedding_model_type}")
            st.write(f"**Название:** {st.session_state.embedding_model_name}")
            if hasattr(st.session_state.embedding_model, 'wv'):
                vocab_size = len(st.session_state.embedding_model.wv)
                vector_size = st.session_state.embedding_model.wv.vector_size
                st.write(f"**Размер словаря:** {vocab_size:,}")
                st.write(f"**Размерность векторов:** {vector_size}")
    
    # Основная область
    if not st.session_state.embedding_model:
        st.info("👆 Загрузите модель эмбеддингов из боковой панели для начала работы")
        return
    
    # Вкладки для разных функций
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔢 Векторная арифметика",
        "📊 Семантическое сходство",
        "📈 Семантические оси",
        "📄 Генерация отчёта"
    ])
    
    with tab1:
        st.subheader("🔢 Интерактивная векторная арифметика")
        st.markdown("""
        Выполняйте векторные операции над словами. Например:
        - `король - мужчина + женщина` → должна получиться "королева"
        - `москва - россия + франция` → должна получиться "париж"
        """)
        
        # Поле ввода выражения
        expression = st.text_input(
            "Введите выражение:",
            value="король - мужчина + женщина",
            help="Формат: слово1 + слово2 - слово3 + слово4 ...",
            key="vector_expression"
        )
        
        if st.button("🚀 Вычислить", type="primary", key="compute_arithmetic"):
            if expression:
                positive, negative = parse_vector_expression(expression)
                
                if not positive and not negative:
                    st.error("❌ Введите хотя бы одно слово")
                else:
                    with st.spinner("Вычисляю..."):
                        # Показываем промежуточные векторы
                        st.markdown("### 📊 Промежуточные векторы")
                        
                        model = st.session_state.embedding_model
                        wv = model.wv
                        
                        intermediate_vectors = {}
                        all_words_exist = True
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("#### ➕ Положительные векторы")
                            for word in positive:
                                if word in wv:
                                    vec = wv[word]
                                    intermediate_vectors[f"+{word}"] = vec
                                    st.write(f"**{word}** (размерность: {len(vec)})")
                                else:
                                    st.error(f"❌ Слово '{word}' не найдено в словаре")
                                    all_words_exist = False
                        
                        with col2:
                            st.markdown("#### ➖ Отрицательные векторы")
                            for word in negative:
                                if word in wv:
                                    vec = wv[word]
                                    intermediate_vectors[f"-{word}"] = -vec
                                    st.write(f"**{word}** (размерность: {len(vec)})")
                                else:
                                    st.error(f"❌ Слово '{word}' не найдено в словаре")
                                    all_words_exist = False
                        
                        if all_words_exist:
                            # Вычисляем результат
                            result_vector = compute_vector_arithmetic(model, positive, negative)
                            
                            if result_vector is not None:
                                st.markdown("---")
                                st.markdown("### 🎯 Результат")
                                
                                # Находим ближайшие слова
                                top_n = st.slider("Количество ближайших соседей:", 5, 50, 10, key="top_n_arithmetic")
                                
                                try:
                                    similar_words = wv.most_similar(positive=positive, negative=negative, topn=top_n)
                                    
                                    # Таблица результатов
                                    results_data = []
                                    for i, (word, similarity) in enumerate(similar_words, 1):
                                        results_data.append({
                                            'Ранг': i,
                                            'Слово': word,
                                            'Косинусное сходство': f"{similarity:.4f}"
                                        })
                                    
                                    results_df = pd.DataFrame(results_data)
                                    st.dataframe(results_df, use_container_width=True, hide_index=True)
                                    
                                    # Визуализация топ-10
                                    if len(similar_words) >= 10:
                                        top_10 = similar_words[:10]
                                        words_list = [w for w, _ in top_10]
                                        scores_list = [s for _, s in top_10]
                                        
                                        fig = px.bar(
                                            x=scores_list,
                                            y=words_list,
                                            orientation='h',
                                            title='Топ-10 ближайших слов к результату',
                                            labels={'x': 'Косинусное сходство', 'y': 'Слово'},
                                            color=scores_list,
                                            color_continuous_scale='viridis'
                                        )
                                        fig.update_layout(height=400, showlegend=False)
                                        st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Визуализация промежуточных векторов (2D проекция)
                                    st.markdown("---")
                                    st.markdown("### 📈 Визуализация в 2D пространстве")
                                    
                                    # Собираем все векторы для визуализации
                                    viz_vectors = []
                                    viz_labels = []
                                    
                                    for word in positive:
                                        viz_vectors.append(wv[word])
                                        viz_labels.append(f"+{word}")
                                    
                                    for word in negative:
                                        viz_vectors.append(wv[word])
                                        viz_labels.append(f"-{word}")
                                    
                                    viz_vectors.append(result_vector)
                                    viz_labels.append("Результат")
                                    
                                    # Добавляем топ-5 ближайших
                                    for word, _ in similar_words[:5]:
                                        viz_vectors.append(wv[word])
                                        viz_labels.append(word)
                                    
                                    viz_vectors = np.array(viz_vectors)
                                    
                                    # PCA для 2D проекции
                                    if len(viz_vectors) > 1:
                                        pca = PCA(n_components=2, random_state=42)
                                        vectors_2d = pca.fit_transform(viz_vectors)
                                        
                                        viz_df = pd.DataFrame({
                                            'x': vectors_2d[:, 0],
                                            'y': vectors_2d[:, 1],
                                            'label': viz_labels,
                                            'type': ['Промежуточный'] * (len(positive) + len(negative)) + 
                                                   ['Результат'] + ['Ближайший'] * min(5, len(similar_words))
                                        })
                                        
                                        fig_scatter = px.scatter(
                                            viz_df,
                                            x='x',
                                            y='y',
                                            text='label',
                                            color='type',
                                            title='2D проекция векторной арифметики (PCA)',
                                            labels={'x': 'PC1', 'y': 'PC2'},
                                            color_discrete_map={
                                                'Промежуточный': 'blue',
                                                'Результат': 'red',
                                                'Ближайший': 'green'
                                            }
                                        )
                                        fig_scatter.update_traces(textposition="top center", textfont_size=10)
                                        fig_scatter.update_layout(height=500)
                                        st.plotly_chart(fig_scatter, use_container_width=True)
                                        
                                        st.caption(f"Объяснённая дисперсия: {pca.explained_variance_ratio_.sum()*100:.2f}%")
                                
                                except Exception as e:
                                    st.error(f"❌ Ошибка при поиске ближайших слов: {e}")
                            else:
                                st.error("❌ Не удалось вычислить результат")
    
    with tab2:
        st.subheader("📊 Эксперименты с семантическим сходством")
        
        # Калькулятор косинусного расстояния
        st.markdown("### 🧮 Калькулятор косинусного расстояния")
        
        col1, col2 = st.columns(2)
        with col1:
            word1 = st.text_input("Первое слово:", value="россия", key="similarity_word1")
        with col2:
            word2 = st.text_input("Второе слово:", value="москва", key="similarity_word2")
        
        if st.button("📏 Вычислить сходство", key="compute_similarity"):
            model = st.session_state.embedding_model
            wv = model.wv
            
            if word1 in wv and word2 in wv:
                vec1 = wv[word1]
                vec2 = wv[word2]
                
                # Косинусное сходство
                similarity = 1 - cosine(vec1, vec2)
                distance = cosine(vec1, vec2)
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Косинусное сходство", f"{similarity:.4f}")
                with col2:
                    st.metric("Косинусное расстояние", f"{distance:.4f}")
                with col3:
                    # Интерпретация
                    if similarity > 0.7:
                        interpretation = "Очень похожи"
                    elif similarity > 0.5:
                        interpretation = "Похожи"
                    elif similarity > 0.3:
                        interpretation = "Умеренно похожи"
                    else:
                        interpretation = "Не похожи"
                    st.metric("Интерпретация", interpretation)
                
                # Ближайшие соседи для обоих слов
                st.markdown("---")
                st.markdown("### 🔍 Ближайшие соседи")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"#### Ближайшие к '{word1}':")
                    similar1 = wv.most_similar(word1, topn=10)
                    df1 = pd.DataFrame(similar1, columns=['Слово', 'Сходство'])
                    st.dataframe(df1, use_container_width=True, hide_index=True)
                
                with col2:
                    st.markdown(f"#### Ближайшие к '{word2}':")
                    similar2 = wv.most_similar(word2, topn=10)
                    df2 = pd.DataFrame(similar2, columns=['Слово', 'Сходство'])
                    st.dataframe(df2, use_container_width=True, hide_index=True)
                
                # Общие ближайшие соседи
                words1_set = set([w for w, _ in similar1])
                words2_set = set([w for w, _ in similar2])
                common = words1_set.intersection(words2_set)
                
                if common:
                    st.markdown(f"#### 🔗 Общие ближайшие соседи ({len(common)}):")
                    st.write(", ".join(sorted(common)))
            else:
                missing = []
                if word1 not in wv:
                    missing.append(word1)
                if word2 not in wv:
                    missing.append(word2)
                st.error(f"❌ Слова не найдены в словаре: {', '.join(missing)}")
        
        # Граф семантических связей
        st.markdown("---")
        st.markdown("### 🕸️ Граф семантических связей")
        
        center_word = st.text_input("Центральное слово:", value="россия", key="graph_center")
        num_neighbors = st.slider("Количество соседей:", 5, 30, 10, key="graph_neighbors")
        link_threshold = st.slider("Порог связи между соседями:", 0.0, 1.0, 0.3, 0.05, key="graph_threshold")
        
        if st.button("🕸️ Построить граф", key="build_graph"):
            # Убеждаемся, что networkx доступен
            global nx, NETWORKX_AVAILABLE
            if not NETWORKX_AVAILABLE or nx is None:
                try:
                    import networkx as nx
                    NETWORKX_AVAILABLE = True
                except ImportError:
                    st.error("❌ networkx не установлен. Установите: `pip install networkx` и перезапустите приложение")
                    return
            
            model = st.session_state.embedding_model
            wv = model.wv
            
            if center_word in wv:
                # Получаем ближайших соседей
                neighbors = wv.most_similar(center_word, topn=num_neighbors)
                
                # Создаём граф
                G = nx.Graph()
                G.add_node(center_word, size=20, color='red')
                
                # Добавляем соседей
                for word, sim in neighbors:
                    G.add_node(word, size=10, color='blue')
                    G.add_edge(center_word, word, weight=sim)
                
                # Добавляем связи между соседями
                neighbor_words = [w for w, _ in neighbors]
                for i, word1 in enumerate(neighbor_words):
                    for word2 in neighbor_words[i+1:]:
                        if word1 in wv and word2 in wv:
                            sim = 1 - cosine(wv[word1], wv[word2])
                            if sim >= link_threshold:
                                G.add_edge(word1, word2, weight=sim)
                
                # Визуализация с помощью plotly
                pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
                
                edge_x = []
                edge_y = []
                edge_info = []
                for edge in G.edges():
                    x0, y0 = pos[edge[0]]
                    x1, y1 = pos[edge[1]]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
                    edge_info.append(G[edge[0]][edge[1]].get('weight', 0))
                
                node_x = []
                node_y = []
                node_text = []
                node_sizes = []
                node_colors = []
                for node in G.nodes():
                    x, y = pos[node]
                    node_x.append(x)
                    node_y.append(y)
                    node_text.append(node)
                    node_sizes.append(G.nodes[node].get('size', 10) * 2)
                    node_colors.append(G.nodes[node].get('color', 'gray'))
                
                # Создаём граф
                fig = go.Figure()
                
                # Рёбра
                fig.add_trace(go.Scatter(
                    x=edge_x, y=edge_y,
                    line=dict(width=0.5, color='#888'),
                    hoverinfo='none',
                    mode='lines'
                ))
                
                # Узлы
                fig.add_trace(go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers+text',
                    name='nodes',
                    marker=dict(
                        size=node_sizes,
                        color=node_colors,
                        line=dict(width=2, color='white')
                    ),
                    text=node_text,
                    textposition="middle center",
                    textfont=dict(size=10, color='white'),
                    hoverinfo='text'
                ))
                
                fig.update_layout(
                    title=f'Граф семантических связей для "{center_word}"',
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=20, l=5, r=5, t=40),
                    annotations=[dict(
                        text="Размер узла = близость к центральному слову",
                        showarrow=False,
                        xref="paper", yref="paper",
                        x=0.005, y=-0.002,
                        xanchor="left", yanchor="bottom",
                        font=dict(size=12, color="#888")
                    )],
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    height=600
                )
                
                st.plotly_chart(fig, use_container_width=True)
                
                # Статистика графа
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Узлов", G.number_of_nodes())
                with col2:
                    st.metric("Рёбер", G.number_of_edges())
                with col3:
                    if G.number_of_nodes() > 0:
                        density = 2 * G.number_of_edges() / (G.number_of_nodes() * (G.number_of_nodes() - 1))
                        st.metric("Плотность", f"{density:.3f}")
                with col4:
                    if center_word in G:
                        degree = G.degree(center_word)
                        st.metric("Степень центра", degree)
            else:
                st.error(f"❌ Слово '{center_word}' не найдено в словаре")
        
        # Анализ распределения расстояний
        st.markdown("---")
        st.markdown("### 📊 Анализ распределения расстояний в пространстве")
        
        sample_words = st.text_input(
            "Слова для анализа (через запятую):",
            value="россия, москва, париж, лондон, берлин",
            key="distance_analysis_words"
        )
        
        if st.button("📊 Анализировать распределение", key="analyze_distances"):
            model = st.session_state.embedding_model
            wv = model.wv
            
            words_list = [w.strip() for w in sample_words.split(',')]
            words_list = [w for w in words_list if w in wv]
            
            if len(words_list) >= 2:
                # Вычисляем попарные расстояния
                distances = []
                pairs = []
                
                for i, word1 in enumerate(words_list):
                    for word2 in words_list[i+1:]:
                        dist = cosine(wv[word1], wv[word2])
                        distances.append(dist)
                        pairs.append(f"{word1}-{word2}")
                
                # Визуализация
                fig = px.histogram(
                    x=distances,
                    nbins=20,
                    title='Распределение косинусных расстояний',
                    labels={'x': 'Косинусное расстояние', 'y': 'Количество пар'},
                    color_discrete_sequence=['#1f77b4']
                )
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
                # Статистика
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Среднее расстояние", f"{np.mean(distances):.4f}")
                with col2:
                    st.metric("Медианное расстояние", f"{np.median(distances):.4f}")
                with col3:
                    st.metric("Мин. расстояние", f"{np.min(distances):.4f}")
                with col4:
                    st.metric("Макс. расстояние", f"{np.max(distances):.4f}")
                
                # Топ ближайших и дальних пар
                distances_with_pairs = list(zip(distances, pairs))
                distances_with_pairs.sort()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### 🔗 Ближайшие пары:")
                    closest_df = pd.DataFrame(
                        distances_with_pairs[:5],
                        columns=['Расстояние', 'Пара']
                    )
                    st.dataframe(closest_df, use_container_width=True, hide_index=True)
                
                with col2:
                    st.markdown("#### 🔀 Дальние пары:")
                    farthest_df = pd.DataFrame(
                        distances_with_pairs[-5:],
                        columns=['Расстояние', 'Пара']
                    )
                    st.dataframe(farthest_df, use_container_width=True, hide_index=True)
            else:
                st.warning("⚠️ Нужно минимум 2 слова для анализа")
    
    with tab3:
        st.subheader("📈 Визуализация семантических осей")
        st.markdown("""
        Семантические оси позволяют анализировать смещения модели по различным измерениям.
        Например, ось "мужчина-женщина" показывает гендерные ассоциации.
        """)
        
        # Выбор пары слов для определения оси
        col1, col2 = st.columns(2)
        with col1:
            axis_word1 = st.text_input("Первое слово оси:", value="мужчина", key="axis_word1")
        with col2:
            axis_word2 = st.text_input("Второе слово оси:", value="женщина", key="axis_word2")
        
        # Слова для проекции
        words_to_project = st.text_area(
            "Слова для проекции на ось (по одному на строку):",
            value="король\nкоролева\nпринц\nпринцесса\nактёр\nактриса",
            height=100,
            key="words_to_project"
        )
        
        if st.button("📈 Построить проекцию", key="build_projection"):
            model = st.session_state.embedding_model
            wv = model.wv
            
            if axis_word1 in wv and axis_word2 in wv:
                # Вычисляем ось
                axis_vector = wv[axis_word2] - wv[axis_word1]
                axis_norm = np.linalg.norm(axis_vector)
                
                if axis_norm > 0:
                    axis_vector = axis_vector / axis_norm
                    
                    # Проектируем слова
                    words_list = [w.strip() for w in words_to_project.split('\n') if w.strip()]
                    projections = []
                    valid_words = []
                    
                    for word in words_list:
                        if word in wv:
                            word_vec = wv[word]
                            # Проекция на ось
                            projection = np.dot(word_vec - wv[axis_word1], axis_vector)
                            projections.append(projection)
                            valid_words.append(word)
                    
                    if projections:
                        # Визуализация проекций
                        fig = px.bar(
                            x=valid_words,
                            y=projections,
                            title=f'Проекция слов на ось "{axis_word1} → {axis_word2}"',
                            labels={'x': 'Слово', 'y': 'Позиция на оси'},
                            color=projections,
                            color_continuous_scale='RdBu'
                        )
                        fig.add_hline(y=0, line_dash="dash", line_color="gray")
                        fig.update_layout(height=500, showlegend=False)
                        fig.update_xaxes(tickangle=-45)
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Интерпретация
                        st.markdown("### 📊 Интерпретация")
                        st.write(f"**Ось:** {axis_word1} (отрицательные значения) ↔ {axis_word2} (положительные значения)")
                        st.write(f"**Ноль:** соответствует позиции '{axis_word1}' на оси")
                        
                        # Сортировка по проекции
                        sorted_data = sorted(zip(valid_words, projections), key=lambda x: x[1])
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"#### Ближе к '{axis_word1}':")
                            closer_to_1 = [w for w, p in sorted_data if p < 0]
                            if closer_to_1:
                                for w, p in sorted([(w, p) for w, p in sorted_data if p < 0], key=lambda x: x[1]):
                                    st.write(f"- **{w}**: {p:.3f}")
                            else:
                                st.write("Нет слов")
                        
                        with col2:
                            st.markdown(f"#### Ближе к '{axis_word2}':")
                            closer_to_2 = [w for w, p in sorted_data if p > 0]
                            if closer_to_2:
                                for w, p in sorted([(w, p) for w, p in sorted_data if p > 0], key=lambda x: x[1], reverse=True):
                                    st.write(f"- **{w}**: {p:.3f}")
                            else:
                                st.write("Нет слов")
                        
                        # Анализ смещения
                        st.markdown("---")
                        st.markdown("### ⚖️ Анализ смещения модели")
                        
                        positive_count = sum(1 for p in projections if p > 0)
                        negative_count = sum(1 for p in projections if p < 0)
                        neutral_count = sum(1 for p in projections if abs(p) < 0.1)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Ближе к первому слову", negative_count)
                        with col2:
                            st.metric("Ближе ко второму слову", positive_count)
                        with col3:
                            st.metric("Нейтральные", neutral_count)
                        
                        # 2D визуализация
                        if len(valid_words) >= 2:
                            st.markdown("---")
                            st.markdown("### 🎨 2D визуализация")
                            
                            # Получаем векторы слов
                            word_vectors = np.array([wv[w] for w in valid_words])
                            
                            # PCA для 2D
                            pca = PCA(n_components=2, random_state=42)
                            vectors_2d = pca.fit_transform(word_vectors)
                            
                            # Вектор оси в 2D
                            axis_vec_2d = pca.transform([axis_vector])[0]
                            
                            viz_df = pd.DataFrame({
                                'x': vectors_2d[:, 0],
                                'y': vectors_2d[:, 1],
                                'word': valid_words,
                                'projection': projections
                            })
                            
                            fig_scatter = px.scatter(
                                viz_df,
                                x='x',
                                y='y',
                                text='word',
                                color='projection',
                                title='2D проекция слов с семантической осью',
                                labels={'x': 'PC1', 'y': 'PC2'},
                                color_continuous_scale='RdBu'
                            )
                            
                            # Добавляем ось
                            center_x = vectors_2d[:, 0].mean()
                            center_y = vectors_2d[:, 1].mean()
                            
                            # Масштабируем вектор оси для визуализации
                            scale = np.max(np.abs(vectors_2d)) * 0.5
                            axis_x = [center_x - axis_vec_2d[0] * scale, center_x + axis_vec_2d[0] * scale]
                            axis_y = [center_y - axis_vec_2d[1] * scale, center_y + axis_vec_2d[1] * scale]
                            
                            fig_scatter.add_trace(go.Scatter(
                                x=axis_x,
                                y=axis_y,
                                mode='lines',
                                name='Ось',
                                line=dict(color='black', width=2, dash='dash')
                            ))
                            
                            fig_scatter.add_annotation(
                                x=axis_x[1],
                                y=axis_y[1],
                                text=f"{axis_word1} → {axis_word2}",
                                showarrow=True,
                                arrowhead=2
                            )
                            
                            fig_scatter.update_traces(textposition="top center", textfont_size=10)
                            fig_scatter.update_layout(height=600)
                            st.plotly_chart(fig_scatter, use_container_width=True)
                    else:
                        st.warning("⚠️ Ни одно из слов не найдено в словаре")
                else:
                    st.error("❌ Не удалось вычислить ось")
            else:
                missing = []
                if axis_word1 not in wv:
                    missing.append(axis_word1)
                if axis_word2 not in wv:
                    missing.append(axis_word2)
                st.error(f"❌ Слова не найдены в словаре: {', '.join(missing)}")
    
    with tab4:
        st.subheader("📄 Генерация динамического отчёта")
        st.markdown("Создайте комплексный отчёт с результатами анализа эмбеддингов")
        
        # Параметры отчёта
        st.markdown("### ⚙️ Параметры отчёта")
        
        col1, col2 = st.columns(2)
        with col1:
            report_analogies = st.text_area(
                "Аналогии для тестирования (по одной на строку, формат: слово1:слово2::слово3:слово4):",
                value="король:мужчина::королева:женщина\nмосква:россия::париж:франция",
                height=100,
                key="report_analogies"
            )
            num_similar_words = st.slider("Количество похожих слов для анализа:", 5, 50, 20, key="report_similar")
        
        with col2:
            test_words = st.text_area(
                "Слова для анализа сходства (через запятую):",
                value="россия, москва, париж, лондон, берлин, вена, мадрид",
                key="report_test_words"
            )
            include_visualizations = st.checkbox("Включить визуализации", value=True, key="report_viz")
        
        if st.button("📊 Сгенерировать отчёт", type="primary", key="generate_report"):
            model = st.session_state.embedding_model
            wv = model.wv
            
            report_sections = []
            
            # Заголовок
            report_sections.append("# Отчёт по анализу эмбеддингов\n")
            report_sections.append(f"**Модель:** {st.session_state.embedding_model_name}")
            report_sections.append(f"**Тип:** {st.session_state.embedding_model_type}")
            report_sections.append(f"**Дата:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            report_sections.append("---\n")
            
            # 1. Статистика модели
            report_sections.append("## 1. Статистика модели\n")
            vocab_size = len(wv)
            vector_size = wv.vector_size
            report_sections.append(f"- **Размер словаря:** {vocab_size:,}")
            report_sections.append(f"- **Размерность векторов:** {vector_size}\n")
            
            # 2. Результаты векторной арифметики
            if report_analogies:
                report_sections.append("## 2. Результаты векторной арифметики\n")
                
                analogy_lines = [l.strip() for l in report_analogies.split('\n') if l.strip()]
                correct_count = 0
                total_count = 0
                
                for line in analogy_lines:
                    if '::' in line:
                        parts = line.split('::')
                        if len(parts) == 2:
                            a_b = parts[0].split(':')
                            c_d = parts[1].split(':')
                            if len(a_b) == 2 and len(c_d) == 2:
                                a, b = a_b[0].strip(), a_b[1].strip()
                                c, expected_d = c_d[0].strip(), c_d[1].strip()
                                
                                if all(w in wv for w in [a, b, c, expected_d]):
                                    total_count += 1
                                    try:
                                        result = wv.most_similar(positive=[b, c], negative=[a], topn=5)
                                        predicted = result[0][0]
                                        similarity = result[0][1]
                                        
                                        if predicted == expected_d:
                                            correct_count += 1
                                            status = "✅"
                                        else:
                                            status = "❌"
                                        
                                        report_sections.append(f"**{a} : {b} :: {c} : {expected_d}**")
                                        report_sections.append(f"- Ожидалось: {expected_d}")
                                        report_sections.append(f"- Получено: {predicted} (сходство: {similarity:.4f}) {status}")
                                        report_sections.append(f"- Топ-5: {', '.join([w for w, _ in result])}\n")
                                    except:
                                        report_sections.append(f"**{a} : {b} :: {c} : {expected_d}** - Ошибка вычисления\n")
                
                if total_count > 0:
                    accuracy = correct_count / total_count
                    report_sections.append(f"**Точность аналогий:** {accuracy:.2%} ({correct_count}/{total_count})\n")
            
            # 3. Анализ семантического сходства
            if test_words:
                report_sections.append("## 3. Анализ семантического сходства\n")
                
                words_list = [w.strip() for w in test_words.split(',') if w.strip() and w.strip() in wv]
                
                if len(words_list) >= 2:
                    # Вычисляем попарные расстояния
                    similarity_matrix = []
                    for word1 in words_list:
                        row = []
                        for word2 in words_list:
                            if word1 == word2:
                                row.append(1.0)
                            else:
                                sim = 1 - cosine(wv[word1], wv[word2])
                                row.append(sim)
                        similarity_matrix.append(row)
                    
                    # Создаём heatmap
                    if include_visualizations:
                        fig_heatmap = px.imshow(
                            similarity_matrix,
                            labels=dict(x="Слово", y="Слово", color="Сходство"),
                            x=words_list,
                            y=words_list,
                            color_continuous_scale='viridis',
                            aspect="auto",
                            title="Heatmap семантических близостей"
                        )
                        fig_heatmap.update_layout(height=600)
                        st.plotly_chart(fig_heatmap, use_container_width=True)
                    
                    report_sections.append("### Матрица сходства\n")
                    report_sections.append("| " + " | ".join(words_list) + " |")
                    report_sections.append("|" + "|".join(["---"] * (len(words_list) + 1)) + "|")
                    for i, word1 in enumerate(words_list):
                        row = [word1] + [f"{similarity_matrix[i][j]:.3f}" for j in range(len(words_list))]
                        report_sections.append("| " + " | ".join(row) + " |")
                    report_sections.append("\n")
                    
                    # Статистика
                    similarities_flat = [similarity_matrix[i][j] for i in range(len(words_list)) 
                                         for j in range(len(words_list)) if i != j]
                    report_sections.append(f"- **Среднее сходство:** {np.mean(similarities_flat):.4f}")
                    report_sections.append(f"- **Медианное сходство:** {np.median(similarities_flat):.4f}")
                    report_sections.append(f"- **Мин. сходство:** {np.min(similarities_flat):.4f}")
                    report_sections.append(f"- **Макс. сходство:** {np.max(similarities_flat):.4f}\n")
            
            # 4. 2D/3D проекции
            if test_words and include_visualizations:
                report_sections.append("## 4. Визуализация в 2D пространстве\n")
                
                words_list = [w.strip() for w in test_words.split(',') if w.strip() and w.strip() in wv]
                
                if len(words_list) >= 2:
                    word_vectors = np.array([wv[w] for w in words_list])
                    
                    # PCA для 2D
                    pca = PCA(n_components=2, random_state=42)
                    vectors_2d = pca.fit_transform(word_vectors)
                    
                    fig_2d = px.scatter(
                        x=vectors_2d[:, 0],
                        y=vectors_2d[:, 1],
                        text=words_list,
                        title='2D проекция слов (PCA)',
                        labels={'x': 'PC1', 'y': 'PC2'}
                    )
                    fig_2d.update_traces(textposition="top center", textfont_size=12, marker_size=10)
                    fig_2d.update_layout(height=500)
                    st.plotly_chart(fig_2d, use_container_width=True)
                    
                    report_sections.append(f"**Объяснённая дисперсия:** {pca.explained_variance_ratio_.sum()*100:.2f}%\n")
                    
                    # Выделение кластеров (простой метод - ближайшие соседи)
                    report_sections.append("### Семантические кластеры\n")
                    for word in words_list[:min(5, len(words_list))]:
                        similar = wv.most_similar(word, topn=num_similar_words)
                        cluster_words = [w for w, _ in similar if w in words_list]
                        if cluster_words:
                            report_sections.append(f"- **{word}:** {', '.join(cluster_words)}\n")
            
            # Отображаем отчёт
            report_text = "\n".join(report_sections)
            
            st.markdown("---")
            st.markdown("## 📄 Сгенерированный отчёт")
            st.markdown(report_text)
            
            # Кнопка скачивания
            st.download_button(
                label="📥 Скачать отчёт (Markdown)",
                data=report_text,
                file_name=f"embeddings_report_{time.strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown"
            )


# ============================================================================
# Вспомогательные функции для интерпретации и визуализации моделей
# ============================================================================

def get_feature_importance(model, feature_names, model_type='auto'):
    """Извлекает важность признаков для различных типов моделей"""
    importances = None
    
    if model_type == 'auto':
        # Автоматическое определение типа модели
        model_name = type(model).__name__.lower()
        if 'logistic' in model_name or 'linear' in model_name or 'svm' in model_name:
            model_type = 'linear'
        elif 'tree' in model_name or 'forest' in model_name or 'gradient' in model_name:
            model_type = 'tree'
        else:
            model_type = 'linear'  # По умолчанию
    
    if model_type == 'linear':
        # Для линейных моделей используем абсолютные значения весов
        if hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0] if model.coef_.ndim > 1 else model.coef_)
        elif hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
    elif model_type == 'tree':
        # Для tree-based моделей используем встроенную важность
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0] if model.coef_.ndim > 1 else model.coef_)
    
    if importances is None:
        return None
    
    # Создаем DataFrame с важностью признаков
    importance_df = pd.DataFrame({
        'feature': feature_names[:len(importances)],
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df

def get_tfidf_top_words(feature_names, model, class_idx=0, top_n=20):
    """Извлекает самые значимые слова для класса из модели"""
    if not hasattr(model, 'coef_'):
        return None
    
    coef = model.coef_[class_idx] if model.coef_.ndim > 1 else model.coef_
    
    # Убеждаемся, что размеры совпадают
    if len(coef) != len(feature_names):
        feature_names = feature_names[:len(coef)]
    
    # Сортируем по важности
    top_indices = np.argsort(np.abs(coef))[-top_n:][::-1]
    top_words = [(feature_names[i], coef[i]) for i in top_indices]
    
    return pd.DataFrame(top_words, columns=['word', 'importance'])

def analyze_classification_errors(y_true, y_pred, texts, labels=None):
    """Анализирует ошибки классификации и возвращает проблемные примеры"""
    errors = []
    for idx, (true_label, pred_label, text) in enumerate(zip(y_true, y_pred, texts)):
        if true_label != pred_label:
            errors.append({
                'index': idx,
                'true_label': labels[true_label] if labels else true_label,
                'predicted_label': labels[pred_label] if labels else pred_label,
                'text': text[:200] + '...' if len(text) > 200 else text
            })
    return pd.DataFrame(errors)

def visualize_embeddings_tsne(embeddings, labels, n_components=2, perplexity=30, random_state=42):
    """Визуализация эмбеддингов с помощью t-SNE"""
    if len(embeddings) < 4:
        return None
    
    # Ограничиваем perplexity размером выборки
    perplexity = min(perplexity, len(embeddings) - 1)
    
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state, n_iter=1000)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    return embeddings_2d

def visualize_embeddings_umap(embeddings, labels, n_components=2, n_neighbors=15, min_dist=0.1, random_state=42):
    """Визуализация эмбеддингов с помощью UMAP"""
    if not UMAP_AVAILABLE:
        return None
    
    if len(embeddings) < n_neighbors + 1:
        n_neighbors = max(1, len(embeddings) - 1)
    
    reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, 
                       min_dist=min_dist, random_state=random_state)
    embeddings_2d = reducer.fit_transform(embeddings)
    
    return embeddings_2d

def page4_classification_comparison():
    """Четвертая страница: Сравнительный анализ методов классификации текстов"""
    st.header("📊 Сравнительный анализ методов классификации текстов")
    st.markdown("Интерактивный инструмент для классификации текстов, анализа моделей и сравнения их качества")
    
    if 'loaded_texts_page4' not in st.session_state:
        st.session_state.loaded_texts_page4 = []
    
    if 'comparison_results' not in st.session_state:
        st.session_state.comparison_results = None
    
    # Боковая панель для загрузки данных
    with st.sidebar:
        st.header("📁 Загрузка данных")
        uploaded_file = st.file_uploader(
            "Выберите JSONL файл", 
            type=['jsonl'],
            help="Файл должен содержать тексты. Каждая строка - отдельный JSON объект.",
            key="uploader_page4"
        )
        
        if uploaded_file is not None:
            if st.button("🔄 Загрузить тексты", use_container_width=True, key="load_btn_page4"):
                with st.spinner("Загружаю файл..."):
                    data = load_data_from_jsonl(uploaded_file)
                    if data:
                        texts = [item['text'] for item in data]
                        st.session_state.loaded_texts_page4 = texts
                        st.session_state.loaded_data_page4 = data  # Сохраняем полные данные с mood и category
                        st.session_state.comparison_results = None
                        st.success(f"✅ Загружено {len(texts)} текстов")
                    else:
                        st.error("❌ Не удалось загрузить тексты из файла")
        
        # Использование корпуса по умолчанию
        if st.button("📂 Использовать корпус по умолчанию", use_container_width=True, key="use_default_corpus_page4"):
            try:
                # Пытаемся загрузить из файла с mood и category
                default_file = "ria_ru_corpus_with_mood.jsonl"
                data = []
                texts = []
                try:
                    with open(default_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            if line.strip():
                                article = json.loads(line.strip())
                                text_content = article.get('text') or article.get('content') or article.get('body') or article.get('title')
                                if text_content:
                                    data.append({
                                        'text': text_content.strip(),
                                        'mood': article.get('mood'),
                                        'category': article.get('category')
                                    })
                                    texts.append(text_content.strip())
                    st.session_state.loaded_texts_page4 = texts
                    st.session_state.loaded_data_page4 = data
                    st.session_state.comparison_results = None
                    st.success(f"✅ Загружено {len(texts)} текстов из корпуса")
                except FileNotFoundError:
                    # Если файл не найден, используем ClassicalVectorizers
                    vectorizer = ClassicalVectorizers()
                    st.session_state.loaded_texts_page4 = vectorizer.texts
                    st.session_state.loaded_data_page4 = []
                    st.session_state.comparison_results = None
                    st.success(f"✅ Загружено {len(vectorizer.texts)} текстов из корпуса")
            except Exception as e:
                st.error(f"❌ Ошибка загрузки корпуса: {e}")
        
        st.markdown("---")
        st.subheader("⚙️ Параметры сравнения")
        
        max_texts = st.slider(
            "Максимальное количество текстов для анализа:",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            key="max_texts_page4"
        )
        
        max_features = st.number_input(
            "Максимальное количество признаков:",
            min_value=100,
            max_value=50000,
            value=5000,
            step=500,
            key="max_features_page4"
        )
    
    # Основная область
    if not st.session_state.loaded_texts_page4:
        st.info("👆 Загрузите тексты из боковой панели для начала работы")
        return
    
    texts = st.session_state.loaded_texts_page4[:max_texts]
    st.info(f"📚 Анализирую {len(texts)} текстов")
    
    # Инициализация session state для моделей
    if 'trained_models_page4' not in st.session_state:
        st.session_state.trained_models_page4 = {}
    if 'vectorizers_page4' not in st.session_state:
        st.session_state.vectorizers_page4 = {}
    if 'labels_page4' not in st.session_state:
        st.session_state.labels_page4 = None
    if 'current_vectorization_method' not in st.session_state:
        st.session_state.current_vectorization_method = "TF-IDF"
    if 'model_comparison_results' not in st.session_state:
        st.session_state.model_comparison_results = None
    if 'task_type_page4' not in st.session_state:
        st.session_state.task_type_page4 = "binary"
    if 'loaded_data_page4' not in st.session_state:
        st.session_state.loaded_data_page4 = []
    
    # ============================================================================
    # Раздел 1: Интерактивная классификация
    # ============================================================================
    st.markdown("---")
    st.header("🎯 Интерактивная классификация текстов")
    st.markdown("Классификация произвольных текстов с помощью обученных моделей")
    
    # Настройки в боковой панели для обучения моделей
    with st.sidebar:
        st.markdown("---")
        st.subheader("🎯 Настройки обучения моделей")
        
        # Выбор типа задачи
        task_type = st.selectbox(
            "Тип задачи:",
            ["Бинарная", "Многоклассовая", "Многометочная"],
            key="task_type_select"
        )
        st.session_state.task_type_page4 = task_type.lower()
        
        # Выбор типа модели (только классические ML модели)
        model_category = "Классическая ML"
        
        # Выбор конкретной модели
        model_name = st.selectbox(
            "Модель:",
            ["Logistic Regression", "Random Forest", "Decision Tree", "Gradient Boosting", "SVM"],
            key="classic_model_select"
        )
        
        # Выбор метода векторизации для обучения
        vectorization_method = st.selectbox(
            "Метод векторизации:",
            ["TF-IDF", "Bag of Words", "One-Hot Encoding"],
            key="vec_method_train"
        )
        
        # Параметры для обучения
        max_features_interp = st.number_input(
            "Максимальное количество признаков:",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100,
            key="max_features_train"
        )
        
        # Кнопка обучения модели
        st.markdown("---")
        if st.button("🚀 Обучить модель", use_container_width=True, key="train_model_sidebar"):
            with st.spinner("Обучаю модель..."):
                try:
                    # Получаем тексты
                    texts = st.session_state.get('loaded_texts_page4', [])
                    if not texts:
                        st.error("❌ Необходимо загрузить тексты для обучения")
                        st.stop()
                    
                    # Получаем данные с mood и category
                    data = st.session_state.get('loaded_data_page4', [])
                    
                    # Если данных нет, пытаемся загрузить из файла по умолчанию
                    if not data and texts:
                        # Пытаемся загрузить из файла по умолчанию
                        try:
                            default_file = "ria_ru_corpus_with_mood.jsonl"
                            with open(default_file, 'r', encoding='utf-8') as f:
                                data = []
                                for line in f:
                                    if line.strip():
                                        article = json.loads(line.strip())
                                        text_content = article.get('text') or article.get('content') or article.get('body') or article.get('title')
                                        if text_content:
                                            data.append({
                                                'text': text_content.strip(),
                                                'mood': article.get('mood'),
                                                'category': article.get('category')
                                            })
                                # Фильтруем только те записи, которые есть в loaded_texts_page4
                                texts_set = set(st.session_state.loaded_texts_page4)
                                data = [d for d in data if d['text'] in texts_set]
                        except:
                            pass
                    
                    # Убеждаемся, что количество данных соответствует количеству текстов
                    if len(data) != len(texts):
                        # Пытаемся сопоставить данные с текстами по содержимому
                        data_dict = {d['text']: d for d in data}
                        matched_data = [data_dict.get(text, {'text': text, 'mood': None, 'category': None}) for text in texts]
                        data = matched_data
                    
                    # Создаем метки в зависимости от типа задачи
                    if task_type == "Бинарная":
                        # Бинарная классификация использует mood
                        if data and any(d.get('mood') for d in data):
                            from sklearn.preprocessing import LabelEncoder
                            le = LabelEncoder()
                            mood_labels = [d.get('mood', 'unknown') for d in data]
                            # Заполняем пропуски
                            mood_labels = [m if m else 'unknown' for m in mood_labels]
                            labels = le.fit_transform(mood_labels)
                            st.session_state.mood_encoder_page4 = le
                        else:
                            st.warning("⚠️ Поле 'mood' не найдено в данных. Используются метки на основе длины текста.")
                            text_lengths = [len(text.split()) for text in texts]
                            median_length = np.median(text_lengths)
                            labels = np.array([0 if len(text.split()) < median_length else 1 for text in texts])
                    elif task_type == "Многоклассовая":
                        # Многоклассовая классификация использует category
                        if data and any(d.get('category') for d in data):
                            from sklearn.preprocessing import LabelEncoder
                            le = LabelEncoder()
                            category_labels = [d.get('category', 'unknown') for d in data]
                            # Заполняем пропуски
                            category_labels = [c if c else 'unknown' for c in category_labels]
                            labels = le.fit_transform(category_labels)
                            st.session_state.category_encoder_page4 = le
                        else:
                            st.warning("⚠️ Поле 'category' не найдено в данных. Используются метки на основе длины текста.")
                            text_lengths = [len(text.split()) for text in texts]
                            q33 = np.percentile(text_lengths, 33)
                            q66 = np.percentile(text_lengths, 66)
                            labels = np.array([
                                0 if len(text.split()) < q33 else (1 if len(text.split()) < q66 else 2)
                                for text in texts
                            ])
                    else:  # Многометочная
                        # Многометочная классификация использует и mood, и category
                        if data and any(d.get('mood') for d in data) and any(d.get('category') for d in data):
                            from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
                            
                            # Получаем уникальные значения mood и category
                            mood_labels = [d.get('mood', 'unknown') for d in data]
                            mood_labels = [m if m else 'unknown' for m in mood_labels]
                            unique_moods = sorted(list(set(mood_labels)))
                            
                            category_labels = [d.get('category', 'unknown') for d in data]
                            category_labels = [c if c else 'unknown' for c in category_labels]
                            unique_categories = sorted(list(set(category_labels)))
                            
                            # Создаем многометочные метки: каждая метка - это список активных классов
                            # Для mood: бинарные метки для каждого уникального значения
                            # Для category: бинарные метки для каждого уникального значения
                            multi_labels = []
                            for i in range(len(texts)):
                                labels_list = []
                                # Добавляем метки для mood
                                labels_list.append(f"mood_{mood_labels[i]}")
                                # Добавляем метки для category
                                labels_list.append(f"category_{category_labels[i]}")
                                multi_labels.append(labels_list)
                            
                            # Используем MultiLabelBinarizer для создания бинарной матрицы
                            mlb = MultiLabelBinarizer()
                            labels = mlb.fit_transform(multi_labels)
                            st.session_state.multilabel_binarizer_page4 = mlb
                        else:
                            st.warning("⚠️ Поля 'mood' и/или 'category' не найдены в данных. Используются метки на основе длины текста.")
                            text_lengths = [len(text.split()) for text in texts]
                            median_length = np.median(text_lengths)
                            labels = np.array([
                                [1 if len(text.split()) < median_length else 0,
                                 1 if len(text) > np.median([len(t) for t in texts]) else 0]
                                for text in texts
                            ])
                    
                    st.session_state.labels_page4 = labels
                    
                    # Векторизация для классических ML моделей
                    vectorizer = ClassicalVectorizers(texts=texts)
                    max_feat = st.session_state.get('max_features_train', 1000)
                    if vectorization_method == "TF-IDF":
                        X, features, _ = vectorizer.tfidf_vectorization(
                            ngram_range=(1, 2),
                            max_features=max_feat
                        )
                    elif vectorization_method == "Bag of Words":
                        X, features, _ = vectorizer.bag_of_words(
                            ngram_range=(1, 1),
                            max_features=max_feat
                        )
                    else:
                        X, features = vectorizer.one_hot_encoding(
                            ngram_range=(1, 1),
                            max_features=max_feat
                        )
                    
                    # Преобразуем sparse в dense если нужно
                    if issparse(X):
                        X = X.toarray()
                    
                    st.session_state.vectorizers_page4[vectorization_method] = {
                        'vectorizer': vectorizer,
                        'features': features,
                        'X': X
                    }
                    st.session_state.current_vectorization_method = vectorization_method
                    
                    # Обучение модели
                    from sklearn.model_selection import train_test_split
                    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
                    
                    # Определяем, является ли задача многометочной (2D метки)
                    is_multilabel = len(labels.shape) > 1 and labels.shape[1] > 1
                    
                    # Обучение классической ML модели
                    if model_category == "Классическая ML":
                        if model_name == "Logistic Regression":
                            base_model = LogisticRegression(max_iter=1000, random_state=42)
                        elif model_name == "Random Forest":
                            base_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                        elif model_name == "Decision Tree":
                            base_model = DecisionTreeClassifier(random_state=42, max_depth=10)
                        elif model_name == "Gradient Boosting":
                            base_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
                        else:  # SVM
                            from sklearn.svm import SVC
                            base_model = SVC(probability=True, random_state=42)
                        
                        # Для многометочной классификации оборачиваем модель
                        if is_multilabel:
                            from sklearn.multioutput import MultiOutputClassifier
                            # RandomForest и DecisionTree поддерживают многовыходные задачи напрямую
                            if model_name in ["Random Forest", "Decision Tree"]:
                                model = base_model
                            else:
                                model = MultiOutputClassifier(base_model, n_jobs=-1)
                        else:
                            model = base_model
                        
                        model.fit(X_train, y_train)
                        accuracy = model.score(X_test, y_test)
                        model_key = f"{model_category}_{model_name}_{vectorization_method}"
                        st.session_state.trained_models_page4[model_key] = model
                        st.success(f"✅ Модель обучена! Точность: {accuracy:.3f}")
                        
                        # Автоматическое отображение метрик и кривых
                        y_pred = model.predict(X_test)
                        
                        from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
                        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)
                        
                        # Для многометочной используем 'samples' average
                        avg_method = 'samples' if is_multilabel else 'weighted'
                        
                        with metrics_col1:
                            if is_multilabel:
                                acc = accuracy_score(y_test, y_pred)
                            else:
                                acc = accuracy
                            st.metric("Accuracy", f"{acc:.4f}")
                        with metrics_col2:
                            prec = precision_score(y_test, y_pred, average=avg_method, zero_division=0)
                            st.metric("Precision", f"{prec:.4f}")
                        with metrics_col3:
                            rec = recall_score(y_test, y_pred, average=avg_method, zero_division=0)
                            st.metric("Recall", f"{rec:.4f}")
                        with metrics_col4:
                            f1 = f1_score(y_test, y_pred, average=avg_method, zero_division=0)
                            st.metric("F1-score", f"{f1:.4f}")
                        
                        # ROC/PR кривые только для бинарной классификации (не многометочной)
                        is_binary = not is_multilabel and len(np.unique(labels)) == 2
                        if hasattr(model, 'predict_proba') and is_binary:
                            from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
                            
                            y_proba = model.predict_proba(X_test)[:, 1]
                            fpr, tpr, _ = roc_curve(y_test, y_proba)
                            roc_auc = auc(fpr, tpr)
                            precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
                            ap = average_precision_score(y_test, y_proba)
                            
                            st.markdown("#### 📈 ROC и Precision-Recall кривые")
                            roc_col, pr_col = st.columns(2)
                            
                            with roc_col:
                                fig_roc = go.Figure()
                                fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f'ROC (AUC = {roc_auc:.3f})', line=dict(color='blue', width=2)))
                                fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Случайный', line=dict(dash='dash', color='gray')))
                                fig_roc.update_layout(title=f'ROC-кривая (AUC = {roc_auc:.3f})', xaxis_title='FPR', yaxis_title='TPR', height=350)
                                st.plotly_chart(fig_roc, use_container_width=True)
                            
                            with pr_col:
                                fig_pr = go.Figure()
                                fig_pr.add_trace(go.Scatter(x=recall_curve, y=precision_curve, mode='lines', name=f'PR (AP = {ap:.3f})', line=dict(color='green', width=2)))
                                fig_pr.update_layout(title=f'Precision-Recall кривая (AP = {ap:.3f})', xaxis_title='Recall', yaxis_title='Precision', height=350)
                                st.plotly_chart(fig_pr, use_container_width=True)
                            
                            st.info(f"📊 ROC-AUC: {roc_auc:.4f} | Average Precision: {ap:.4f}")
                    
                except Exception as e:
                    st.error(f"❌ Ошибка при обучении: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        
        # Загрузка моделей из папки models
        st.markdown("---")
        st.subheader("📥 Загрузка моделей из папки models")
        
        try:
            # Импортируем с обработкой ошибок совместимости NumPy
            try:
                from load_trained_models import TrainedModelLoader
            except (AttributeError, TypeError) as import_error:
                if 'np.float' in str(import_error) or 'numpy.float' in str(import_error):
                    # Применяем monkey-patch для совместимости перед импортом
                    # Используем глобальный np, который уже импортирован в начале файла
                    if not hasattr(np, 'float'):
                        np.float = np.float64
                    if not hasattr(np, 'int'):
                        np.int = np.int_
                    if not hasattr(np, 'complex'):
                        np.complex = np.complex128
                    if not hasattr(np, 'bool'):
                        np.bool = np.bool_
                    # Пытаемся импортировать снова
                    from load_trained_models import TrainedModelLoader
                else:
                    raise
            
            # Инициализация загрузчика моделей
            if 'model_loader_page4' not in st.session_state:
                try:
                    st.session_state.model_loader_page4 = TrainedModelLoader(models_dir="models")
                except (AttributeError, TypeError) as init_error:
                    if 'np.float' in str(init_error) or 'numpy.float' in str(init_error):
                        # Применяем monkey-patch для совместимости
                        # Используем глобальный np, который уже импортирован в начале файла
                        if not hasattr(np, 'float'):
                            np.float = np.float64
                        if not hasattr(np, 'int'):
                            np.int = np.int_
                        if not hasattr(np, 'complex'):
                            np.complex = np.complex128
                        if not hasattr(np, 'bool'):
                            np.bool = np.bool_
                        # Пытаемся инициализировать снова
                        st.session_state.model_loader_page4 = TrainedModelLoader(models_dir="models")
                    else:
                        raise
            
            loader = st.session_state.model_loader_page4
            
            # Получаем список доступных моделей
            models_by_type = loader.list_available_models()
            total_models = sum(len(models) for models in models_by_type.values())
            
            if total_models == 0:
                st.info("📭 В папке `models` не найдено сохраненных моделей")
            else:
                st.success(f"✅ Найдено {total_models} моделей")
                
                # Собираем все модели в один список с указанием типа
                all_models_list = []
                for model_type, models in models_by_type.items():
                    for model_name in models:
                        all_models_list.append(f"{model_name} ({model_type})")
                
                if all_models_list:
                    # Выбор модели для загрузки
                    selected_model_display = st.selectbox(
                        "Выберите модель для загрузки:",
                        options=[""] + all_models_list,
                        key="select_model_to_load"
                    )
                    
                    if selected_model_display and selected_model_display != "":
                        # Извлекаем имя модели (до скобки)
                        model_name = selected_model_display.split(' (')[0]
                        model_type = selected_model_display.split('(')[1].rstrip(')')
                        
                        # Кнопка загрузки модели
                        if st.button("📥 Загрузить модель", use_container_width=True, key="load_model_btn"):
                            with st.spinner(f"Загружаю модель {model_name}..."):
                                try:
                                    # Загружаем модель
                                    model_data = loader.load_model(model_name)
                                    
                                    # Сохраняем модель в session_state
                                    # Для классических моделей сохраняем модель и векторизатор
                                    if model_type == 'classical':
                                        model = model_data['model']
                                        vectorizer = model_data.get('vectorizer')
                                        
                                        if vectorizer is None:
                                            st.warning("⚠️ Векторизатор не найден. Модель может не работать корректно.")
                                        
                                        # Создаем ключ для модели
                                        model_key = f"Loaded_{model_name}"
                                        # Сохраняем модель с метаданными для использования в классификации
                                        st.session_state.trained_models_page4[model_key] = {
                                            'type': 'loaded_classical',
                                            'model': model,
                                            'model_name': model_name,
                                            'loader': loader,
                                            'vectorizer': vectorizer,
                                            'metadata': model_data.get('metadata', {})
                                        }
                                        
                                        # Сохраняем векторизатор если есть
                                        if vectorizer is not None:
                                            # Определяем тип векторизации по метаданным или по умолчанию
                                            vec_method = "TF-IDF"  # По умолчанию
                                            if 'vectorization_method' in model_data.get('metadata', {}):
                                                vec_method = model_data['metadata']['vectorization_method']
                                            
                                            st.session_state.vectorizers_page4[vec_method] = {
                                                'vectorizer': vectorizer,
                                                'features': None,
                                                'X': None  # Будет заполнено при использовании
                                            }
                                        
                                        st.success(f"✅ Модель {model_name} успешно загружена!")
                                        
                                    elif model_type == 'bert':
                                        # BERT модели - сохраняем для использования в классификации
                                        model_key = f"Loaded_{model_name}"
                                        st.session_state.trained_models_page4[model_key] = {
                                            'type': 'loaded_bert',
                                            'model_name': model_name,
                                            'loader': loader,
                                            'metadata': model_data.get('metadata', {})
                                        }
                                        st.success(f"✅ BERT модель {model_name} успешно загружена!")
                                        
                                    elif model_type == 'neural':
                                        # Нейронные модели - сохраняем для использования в классификации
                                        model_key = f"Loaded_{model_name}"
                                        st.session_state.trained_models_page4[model_key] = {
                                            'type': 'loaded_neural',
                                            'model_name': model_name,
                                            'loader': loader,
                                            'metadata': model_data.get('metadata', {})
                                        }
                                        st.success(f"✅ Нейронная модель {model_name} успешно загружена!")
                                    
                                except Exception as e:
                                    st.error(f"❌ Ошибка при загрузке модели: {e}")
                                    import traceback
                                    st.code(traceback.format_exc())
        except ImportError:
            st.warning("⚠️ Модуль load_trained_models не найден")
        except Exception as e:
            st.warning(f"⚠️ Ошибка при инициализации загрузчика моделей: {e}")
    
    # Интерфейс интерактивной классификации
    if st.session_state.trained_models_page4:
        st.markdown("### 📝 Классификация текста")
        
        # Поле ввода для тестового текста
        test_text = st.text_area(
            "Введите текст для классификации:",
            height=150,
            key="test_text_input",
            placeholder="Введите текст здесь..."
        )
        
        if test_text:
            col1, col2 = st.columns(2)
            
            with col1:
                # Выбор модели для классификации
                available_models = list(st.session_state.trained_models_page4.keys())
                selected_model_key = st.selectbox(
                    "Выберите модель:",
                    available_models,
                    key="select_model_for_classification"
                )
            
            with col2:
                # Кнопка классификации
                classify_button = st.button("🔍 Классифицировать", type="primary", use_container_width=True, key="classify_button")
            
            if classify_button:
                with st.spinner("Классифицирую текст..."):
                    try:
                        model_data = st.session_state.trained_models_page4[selected_model_key]
                        
                        # Проверяем, является ли модель загруженной
                        if isinstance(model_data, dict) and 'type' in model_data and model_data['type'].startswith('loaded_'):
                            # Загруженная модель - используем TrainedModelLoader
                            loader = model_data['loader']
                            model_name = model_data['model_name']
                            
                            # Используем predict_text для классификации
                            result = loader.predict_text(model_name, test_text, return_proba=True)
                            
                            # Отображение результатов
                            st.markdown("### 📊 Результаты классификации")
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                prediction = result['prediction']
                                if isinstance(prediction, (list, np.ndarray)):
                                    if len(prediction) > 0 and isinstance(prediction[0], (list, np.ndarray)):
                                        # Многометочная классификация
                                        pred_str = ", ".join([str(p) for p in prediction[0] if p == 1]) if len(prediction) > 0 else "Нет меток"
                                    else:
                                        pred_str = ", ".join([str(p) for p in prediction])
                                else:
                                    pred_str = str(prediction)
                                st.metric("Предсказание", pred_str)
                            
                            with col2:
                                probabilities = result.get('probabilities')
                                if probabilities is not None:
                                    if isinstance(probabilities, list):
                                        max_prob = max(probabilities) if probabilities else 0.0
                                    else:
                                        max_prob = float(probabilities)
                                    st.metric("Уверенность", f"{max_prob:.3f}")
                                else:
                                    st.metric("Уверенность", "N/A")
                            
                            # Таблица вероятностей
                            if probabilities is not None:
                                st.markdown("#### Вероятности для каждого класса:")
                                if isinstance(probabilities, list):
                                    prob_df = pd.DataFrame({
                                        'Класс': [f"Класс {i}" for i in range(len(probabilities))],
                                        'Вероятность': probabilities
                                    })
                                    st.dataframe(prob_df, use_container_width=True)
                                    
                                    # Визуализация вероятностей
                                    fig = px.bar(
                                        prob_df,
                                        x='Класс',
                                        y='Вероятность',
                                        title='Вероятности классов',
                                        color='Вероятность',
                                        color_continuous_scale='Blues'
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                            
                            # Дополнительная информация
                            st.markdown("#### Дополнительная информация:")
                            st.write(f"**Тип задачи:** {result.get('task_type', 'N/A')}")
                            st.write(f"**Тип модели:** {result.get('model_type', 'N/A')}")
                        
                        # Классическая ML модель (sklearn) - обученная в интерфейсе
                        else:
                            model = model_data
                            
                            # Определяем метод векторизации из ключа модели
                            vec_method = None
                            for method in ["TF-IDF", "Bag of Words", "One-Hot Encoding"]:
                                if method in selected_model_key:
                                    vec_method = method
                                    break
                            
                            if vec_method is None:
                                vec_method = st.session_state.current_vectorization_method
                            
                            vec_data = st.session_state.vectorizers_page4.get(vec_method)
                            if vec_data is None:
                                st.error("⚠️ Векторизатор не найден")
                            else:
                                # Векторизуем тестовый текст
                                temp_vectorizer = ClassicalVectorizers(texts=[test_text])
                                
                                max_feat = st.session_state.get('max_features_interp', 1000)
                                if vec_method == "TF-IDF":
                                    X_test_vec, _, _ = temp_vectorizer.tfidf_vectorization(
                                        ngram_range=(1, 2),
                                        max_features=max_feat
                                    )
                                elif vec_method == "Bag of Words":
                                    X_test_vec, _, _ = temp_vectorizer.bag_of_words(
                                        ngram_range=(1, 1),
                                        max_features=max_feat
                                    )
                                else:
                                    X_test_vec, _ = temp_vectorizer.one_hot_encoding(
                                        ngram_range=(1, 1),
                                        max_features=max_feat
                                    )
                                
                                if issparse(X_test_vec):
                                    X_test_vec = X_test_vec.toarray()
                                
                                # Выравниваем размерность
                                if X_test_vec.shape[1] != vec_data['X'].shape[1]:
                                    X_aligned = np.zeros((1, vec_data['X'].shape[1]))
                                    min_dim = min(X_test_vec.shape[1], vec_data['X'].shape[1])
                                    X_aligned[0, :min_dim] = X_test_vec[0, :min_dim]
                                    X_test_vec = X_aligned
                                
                                # Предсказание
                                prediction = model.predict(X_test_vec)[0]
                                probabilities = model.predict_proba(X_test_vec)[0]
                                
                                # Отображение результатов
                                st.markdown("### 📊 Результаты классификации")
                                
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("Предсказанный класс", f"Класс {prediction}")
                                
                                with col2:
                                    max_prob = np.max(probabilities)
                                    st.metric("Уверенность", f"{max_prob:.3f}")
                                
                                # Таблица вероятностей
                                st.markdown("#### Вероятности для каждого класса:")
                                prob_df = pd.DataFrame({
                                    'Класс': [f"Класс {i}" for i in range(len(probabilities))],
                                    'Вероятность': probabilities
                                })
                                st.dataframe(prob_df, use_container_width=True)
                                
                                # Визуализация вероятностей
                                fig = px.bar(
                                    prob_df,
                                    x='Класс',
                                    y='Вероятность',
                                    title='Вероятности классов',
                                    color='Вероятность',
                                    color_continuous_scale='Blues'
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            
                            # Сравнение предсказаний разных моделей
                            if len(st.session_state.trained_models_page4) > 1:
                                st.markdown("### 🔄 Сравнение предсказаний разных моделей")
                                
                                comparison_results = []
                                for model_key, model_obj in st.session_state.trained_models_page4.items():
                                    try:
                                        # Проверяем, является ли модель загруженной
                                        if isinstance(model_obj, dict) and 'type' in model_obj and model_obj['type'].startswith('loaded_'):
                                            # Загруженная модель - используем TrainedModelLoader
                                            loader = model_obj['loader']
                                            model_name = model_obj['model_name']
                                            result = loader.predict_text(model_name, test_text, return_proba=True)
                                            
                                            prediction = result['prediction']
                                            probabilities = result.get('probabilities')
                                            
                                            if isinstance(prediction, (list, np.ndarray)):
                                                if len(prediction) > 0 and isinstance(prediction[0], (list, np.ndarray)):
                                                    pred_str = ", ".join([str(p) for p in prediction[0] if p == 1]) if len(prediction) > 0 else "Нет меток"
                                                else:
                                                    pred_str = ", ".join([str(p) for p in prediction])
                                            else:
                                                pred_str = str(prediction)
                                            
                                            max_prob = "N/A"
                                            if probabilities is not None:
                                                if isinstance(probabilities, list):
                                                    max_prob = f"{max(probabilities):.3f}" if probabilities else "0.000"
                                                else:
                                                    max_prob = f"{float(probabilities):.3f}"
                                            
                                            comparison_results.append({
                                                'Модель': model_key,
                                                'Предсказание': pred_str,
                                                'Макс. вероятность': max_prob,
                                                'Все вероятности': probabilities
                                            })
                                        else:
                                            # Классическая ML модель (sklearn) - обученная в интерфейсе
                                            # Определяем метод векторизации
                                            vec_method_comp = None
                                            for method in ["TF-IDF", "Bag of Words", "One-Hot Encoding"]:
                                                if method in model_key:
                                                    vec_method_comp = method
                                                    break
                                            
                                            if vec_method_comp is None:
                                                continue
                                            
                                            vec_data_comp = st.session_state.vectorizers_page4.get(vec_method_comp)
                                            if vec_data_comp is None:
                                                continue
                                            
                                            # Векторизуем
                                            temp_vec = ClassicalVectorizers(texts=[test_text])
                                            max_feat_comp = st.session_state.get('max_features_interp', 1000)
                                            if vec_method_comp == "TF-IDF":
                                                X_vec, _, _ = temp_vec.tfidf_vectorization(
                                                    ngram_range=(1, 2),
                                                    max_features=max_feat_comp
                                                )
                                            elif vec_method_comp == "Bag of Words":
                                                X_vec, _, _ = temp_vec.bag_of_words(
                                                    ngram_range=(1, 1),
                                                    max_features=max_feat_comp
                                                )
                                            else:
                                                X_vec, _ = temp_vec.one_hot_encoding(
                                                    ngram_range=(1, 1),
                                                    max_features=max_feat_comp
                                                )
                                            
                                            if issparse(X_vec):
                                                X_vec = X_vec.toarray()
                                            
                                            # Выравниваем размерность
                                            if X_vec.shape[1] != vec_data_comp['X'].shape[1]:
                                                X_aligned = np.zeros((1, vec_data_comp['X'].shape[1]))
                                                min_dim = min(X_vec.shape[1], vec_data_comp['X'].shape[1])
                                                X_aligned[0, :min_dim] = X_vec[0, :min_dim]
                                                X_vec = X_aligned
                                            
                                            pred = model_obj.predict(X_vec)[0]
                                            probs = model_obj.predict_proba(X_vec)[0]
                                            
                                            comparison_results.append({
                                                'Модель': model_key,
                                                'Предсказание': f"Класс {pred}",
                                                'Макс. вероятность': f"{np.max(probs):.3f}",
                                                'Все вероятности': probs
                                            })
                                    except Exception as e:
                                        continue
                                
                                if comparison_results:
                                    comp_df = pd.DataFrame([
                                        {
                                            'Модель': r['Модель'],
                                            'Предсказание': r['Предсказание'],
                                            'Макс. вероятность': r['Макс. вероятность']
                                        }
                                        for r in comparison_results
                                    ])
                                    st.dataframe(comp_df, use_container_width=True)
                    
                    except Exception as e:
                        st.error(f"❌ Ошибка при классификации: {e}")
                        import traceback
                        st.code(traceback.format_exc())
    else:
        st.info("👆 Обучите модель в боковой панели или загрузите модель из папки `models` для начала классификации")
    
    # ============================================================================
    # Раздел 2: Интерпретация и визуализация моделей
    # ============================================================================
    st.markdown("---")
    st.header("🔍 Интерпретация и визуализация моделей")
    st.markdown("Инструменты для анализа работы классификаторов и понимания их решений")
    
    if not st.session_state.trained_models_page4:
        st.info("👆 Обучите модель в боковой панели для начала интерпретации")
        
        # Выбор метода векторизации для обучения
        vectorization_method = st.selectbox(
            "Метод векторизации:",
            ["TF-IDF", "Bag of Words", "One-Hot Encoding"],
            key="vec_method_interp"
        )
        
        # Параметры для обучения
        max_features_interp = st.number_input(
            "Максимальное количество признаков:",
            min_value=100,
            max_value=10000,
            value=1000,
            step=100,
            key="max_features_interp"
        )
        
        # Выбор типа модели
        model_type_interp = st.selectbox(
            "Тип модели:",
            ["Logistic Regression", "Random Forest", "Decision Tree", "Gradient Boosting"],
            key="model_type_interp"
        )
        
        # Кнопка обучения модели
        if st.button("🚀 Обучить модель", use_container_width=True, key="train_model_interp"):
            with st.spinner("Обучаю модель..."):
                try:
                    # Создаем простые метки на основе длины текста (для демонстрации)
                    # В реальном сценарии метки должны быть предоставлены пользователем
                    text_lengths = [len(text.split()) for text in texts]
                    median_length = np.median(text_lengths)
                    labels = np.array([0 if len(text.split()) < median_length else 1 for text in texts])
                    st.session_state.labels_page4 = labels
                    
                    # Векторизация
                    vectorizer = ClassicalVectorizers(texts=texts)
                    if vectorization_method == "TF-IDF":
                        X, features, _ = vectorizer.tfidf_vectorization(
                            ngram_range=(1, 2),
                            max_features=max_features_interp
                        )
                    elif vectorization_method == "Bag of Words":
                        X, features, _ = vectorizer.bag_of_words(
                            ngram_range=(1, 1),
                            max_features=max_features_interp
                        )
                    else:
                        X, features = vectorizer.one_hot_encoding(
                            ngram_range=(1, 1),
                            max_features=max_features_interp
                        )
                    
                    # Преобразуем sparse в dense если нужно
                    if issparse(X):
                        X = X.toarray()
                    
                    st.session_state.vectorizers_page4[vectorization_method] = {
                        'vectorizer': vectorizer,
                        'features': features,
                        'X': X
                    }
                    st.session_state.current_vectorization_method = vectorization_method
                    
                    # Обучение модели
                    if model_type_interp == "Logistic Regression":
                        model = LogisticRegression(max_iter=1000, random_state=42)
                    elif model_type_interp == "Random Forest":
                        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
                    elif model_type_interp == "Decision Tree":
                        model = DecisionTreeClassifier(random_state=42, max_depth=10)
                    else:  # Gradient Boosting
                        model = GradientBoostingClassifier(n_estimators=100, random_state=42)
                    
                    model.fit(X, labels)
                    st.session_state.trained_models_page4[model_type_interp] = model
                    
                    # Оценка качества
                    from sklearn.model_selection import train_test_split
                    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)
                    model.fit(X_train, y_train)
                    accuracy = model.score(X_test, y_test)
                    
                    st.success(f"✅ Модель обучена! Точность: {accuracy:.3f}")
                    
                except Exception as e:
                    st.error(f"❌ Ошибка при обучении: {e}")
                    import traceback
                    st.code(traceback.format_exc())
    
    # Основной интерфейс интерпретации
    if not st.session_state.trained_models_page4:
        st.info("👆 Обучите модель в боковой панели для начала интерпретации")
        return
    
    # Выбор активной модели
    available_models = list(st.session_state.trained_models_page4.keys())
    if available_models:
        selected_model_name = st.selectbox(
            "Выберите модель для интерпретации:",
            available_models,
            key="select_model_interp"
        )
        model_data = st.session_state.trained_models_page4[selected_model_name]
        
        # Извлекаем модель и тип: может быть словарь (загруженная) или объект модели (обученная)
        if isinstance(model_data, dict):
            model = model_data.get('model')
            model_type = model_data.get('type', 'unknown')
        else:
            model = model_data
            model_type = 'trained_classical'  # Обученная классическая модель
        
        # Векторизатор нужен только для классических моделей
        if model_type in ['loaded_classical', 'trained_classical']:
            current_vec_method = st.session_state.current_vectorization_method
            vec_data = st.session_state.vectorizers_page4.get(current_vec_method)
            
            if vec_data is None:
                st.warning("⚠️ Векторизатор не найден. Переобучите модель.")
                return
            
            X = vec_data['X']
            features = vec_data['features']
        else:
            # Для нейронных и BERT моделей векторизатор не нужен
            X = None
            features = None
        
        labels = st.session_state.labels_page4
        
        # Вкладки для разных типов интерпретации
        interp_tabs = st.tabs([
            "📊 Важность признаков",
            "🔍 SHAP / LIME",
            "👁️ Визуализация внимания",
            "❌ Анализ ошибок",
            "🗺️ Визуализация эмбеддингов"
        ])
        
        # ========== Вкладка 1: Важность признаков ==========
        with interp_tabs[0]:
            st.subheader("📊 Важность признаков")
            
            col1, col2 = st.columns(2)
            with col1:
                top_n_features = st.slider(
                    "Количество топ признаков:",
                    min_value=10,
                    max_value=100,
                    value=20,
                    step=5,
                    key="top_n_features"
                )
            
            with col2:
                show_by_class = st.checkbox("Показать по классам", value=False, key="show_by_class")
            
            # Извлечение важности признаков (только для классических моделей)
            if model_type in ['loaded_classical', 'trained_classical'] and features is not None:
                # Определение типа модели
                model_obj = model
                model_type_ml = 'linear' if 'Logistic' in selected_model_name else 'tree'
                
                # Извлечение важности признаков
                importance_df = get_feature_importance(model_obj, features, model_type_ml)
            else:
                st.info("ℹ️ Важность признаков доступна только для классических моделей с векторизатором")
                importance_df = None
            
            if importance_df is not None:
                # Для TF-IDF можно показать топ слова
                current_vec_method = st.session_state.current_vectorization_method
                if current_vec_method == "TF-IDF" and model_type in ['loaded_classical', 'trained_classical']:
                    model_obj = model
                    st.markdown("#### 🏆 Топ значимые слова")
                    
                    if show_by_class and hasattr(model_obj, 'coef_') and model_obj.coef_.ndim > 1:
                        # Показываем для каждого класса
                        num_classes = model_obj.coef_.shape[0]
                        for class_idx in range(num_classes):
                            st.markdown(f"**Класс {class_idx}:**")
                            top_words = get_tfidf_top_words(
                                features, 
                                model_obj, 
                                class_idx=class_idx, 
                                top_n=top_n_features
                            )
                            if top_words is not None:
                                st.dataframe(top_words, use_container_width=True)
                    else:
                        # Общая важность
                        top_words = get_tfidf_top_words(
                            features, 
                            model_obj, 
                            class_idx=0, 
                            top_n=top_n_features
                        )
                        if top_words is not None:
                            st.dataframe(top_words, use_container_width=True)
                            
                            # Визуализация
                            fig = px.bar(
                                top_words.head(top_n_features),
                                x='importance',
                                y='word',
                                orientation='h',
                                title=f'Топ {top_n_features} значимых слов',
                                labels={'importance': 'Важность', 'word': 'Слово'}
                            )
                            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=600)
                            st.plotly_chart(fig, use_container_width=True)
                
                # Общая важность признаков
                st.markdown("#### 📈 Важность всех признаков")
                top_features = importance_df.head(top_n_features)
                
                fig = px.bar(
                    top_features,
                    x='importance',
                    y='feature',
                    orientation='h',
                    title=f'Топ {top_n_features} признаков по важности',
                    labels={'importance': 'Важность', 'feature': 'Признак'}
                )
                fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=600)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(importance_df.head(top_n_features), use_container_width=True)
        
        # ========== Вкладка 2: SHAP / LIME ==========
        with interp_tabs[1]:
            st.subheader("🔍 SHAP / LIME - Локальная интерпретация")
            
            interpretation_method = st.radio(
                "Метод интерпретации:",
                ["SHAP", "LIME"],
                key="interp_method"
            )
            
            # Выбор примера для анализа
            example_idx = st.number_input(
                "Индекс примера для анализа:",
                min_value=0,
                max_value=len(texts) - 1,
                value=0,
                step=1,
                key="example_idx"
            )
            
            if st.button("🔍 Анализировать пример", key="analyze_example"):
                with st.spinner("Вычисляю интерпретацию..."):
                    try:
                        if interpretation_method == "SHAP" and SHAP_AVAILABLE:
                            # SHAP анализ
                            st.markdown("#### SHAP значения")
                            
                            # Для больших данных используем выборку
                            sample_size = min(100, len(X))
                            sample_indices = np.random.choice(len(X), sample_size, replace=False)
                            X_sample = X[sample_indices]
                            
                            # Создаем SHAP explainer
                            # Определяем тип модели по объекту модели
                            is_tree_model = hasattr(model, 'feature_importances_') or hasattr(model, 'tree_') or 'Tree' in type(model).__name__ or 'Forest' in type(model).__name__ or 'Boosting' in type(model).__name__
                            
                            if is_tree_model:
                                explainer = shap.TreeExplainer(model)
                                shap_values = explainer.shap_values(X[example_idx:example_idx+1])
                            else:
                                explainer = shap.LinearExplainer(model, X_sample)
                                shap_values = explainer.shap_values(X[example_idx:example_idx+1])
                            
                            # Визуализация
                            if isinstance(shap_values, list):
                                shap_values = shap_values[0]
                            
                            # Топ признаков с наибольшим влиянием
                            top_indices = np.argsort(np.abs(shap_values[0]))[-top_n_features:][::-1]
                            top_shap = pd.DataFrame({
                                'feature': [features[i] for i in top_indices],
                                'shap_value': shap_values[0][top_indices]
                            })
                            
                            st.dataframe(top_shap, use_container_width=True)
                            
                            # График
                            fig = px.bar(
                                top_shap,
                                x='shap_value',
                                y='feature',
                                orientation='h',
                                title='SHAP значения для примера',
                                color='shap_value',
                                color_continuous_scale='RdBu',
                                labels={'shap_value': 'SHAP значение', 'feature': 'Признак'}
                            )
                            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=600)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Показываем текст примера
                            st.markdown("#### 📝 Анализируемый текст:")
                            st.text_area("", texts[example_idx], height=150, key="example_text_shap", disabled=True)
                            
                        elif interpretation_method == "LIME" and LIME_AVAILABLE:
                            # LIME анализ
                            st.markdown("#### LIME объяснение")
                            
                            # Создаем LIME explainer для текста
                            class TextPredictor:
                                def __init__(self, model, original_vectorizer, features, vec_method, max_features):
                                    self.model = model
                                    self.original_vectorizer = original_vectorizer
                                    self.features = features
                                    self.vec_method = vec_method
                                    self.max_features = max_features
                                
                                def predict_proba(self, texts):
                                    # Создаем новый векторизатор для новых текстов
                                    if isinstance(texts, str):
                                        texts = [texts]
                                    
                                    temp_vectorizer = ClassicalVectorizers(texts=texts)
                                    
                                    if self.vec_method == "TF-IDF":
                                        X_vec, _, _ = temp_vectorizer.tfidf_vectorization(
                                            ngram_range=(1, 2),
                                            max_features=self.max_features
                                        )
                                    elif self.vec_method == "Bag of Words":
                                        X_vec, _, _ = temp_vectorizer.bag_of_words(
                                            ngram_range=(1, 1),
                                            max_features=self.max_features
                                        )
                                    else:
                                        X_vec, _ = temp_vectorizer.one_hot_encoding(
                                            ngram_range=(1, 1),
                                            max_features=self.max_features
                                        )
                                    
                                    if issparse(X_vec):
                                        X_vec = X_vec.toarray()
                                    
                                    # Убеждаемся, что размерность совпадает
                                    if X_vec.shape[1] != len(self.features):
                                        # Создаем матрицу с правильной размерностью
                                        X_aligned = np.zeros((X_vec.shape[0], len(self.features)))
                                        # Простое выравнивание (в реальности нужен более сложный подход)
                                        min_dim = min(X_vec.shape[1], len(self.features))
                                        X_aligned[:, :min_dim] = X_vec[:, :min_dim]
                                        X_vec = X_aligned
                                    
                                    return self.model.predict_proba(X_vec)
                            
                            max_feat_lime = st.session_state.get('max_features_interp', 1000)
                            predictor = TextPredictor(
                                model, 
                                vec_data['vectorizer'], 
                                features, 
                                current_vec_method,
                                max_feat_lime
                            )
                            # Определяем количество классов с учетом многометочной классификации
                            if len(labels.shape) > 1 and labels.shape[1] > 1:
                                n_classes_lime = labels.shape[1]
                            else:
                                n_classes_lime = len(np.unique(labels))
                            explainer = LimeTextExplainer(class_names=[f'Класс {i}' for i in range(n_classes_lime)])
                            
                            explanation = explainer.explain_instance(
                                texts[example_idx],
                                predictor.predict_proba,
                                num_features=top_n_features
                            )
                            
                            # Показываем объяснение
                            st.markdown("#### 📝 Анализируемый текст:")
                            st.text_area("", texts[example_idx], height=150, key="example_text_lime", disabled=True)
                            
                            # Визуализация LIME
                            explanation_list = explanation.as_list()
                            lime_df = pd.DataFrame(explanation_list, columns=['feature', 'weight'])
                            lime_df = lime_df.sort_values('weight', key=abs, ascending=False)
                            
                            st.dataframe(lime_df, use_container_width=True)
                            
                            # График
                            fig = px.bar(
                                lime_df,
                                x='weight',
                                y='feature',
                                orientation='h',
                                title='LIME веса для примера',
                                color='weight',
                                color_continuous_scale='RdBu',
                                labels={'weight': 'Вес', 'feature': 'Признак'}
                            )
                            fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=600)
                            st.plotly_chart(fig, use_container_width=True)
                            
                        else:
                            st.warning(f"⚠️ {interpretation_method} не доступен. Установите необходимые библиотеки.")
                            
                    except Exception as e:
                        st.error(f"❌ Ошибка при интерпретации: {e}")
                        import traceback
                        st.code(traceback.format_exc())
        
        # ========== Вкладка 3: Визуализация внимания ==========
        with interp_tabs[2]:
            st.subheader("👁️ Визуализация внимания и влияния признаков")
            
            # Проверяем тип модели
            is_bert_model = model_type in ['loaded_bert'] or 'bert' in selected_model_name.lower()
            is_neural_model = model_type in ['loaded_neural'] or any(x in selected_model_name.lower() for x in ['lstm', 'gru', 'cnn', 'rnn', 'attention'])
            is_classical_model = not is_bert_model and not is_neural_model
            
            if is_bert_model:
                st.info("🤖 **BERT/Transformer модель**")
                st.markdown("""
                Для визуализации attention в трансформерных моделях доступны следующие опции:
                - **Attention Heatmap**: тепловая карта внимания между токенами
                - **Token Importance**: важность каждого токена для классификации
                """)
                
                # Ввод текста для анализа attention
                attention_text = st.text_area(
                    "Введите текст для анализа attention:",
                    value=texts[0][:500] if texts else "",
                    height=100,
                    key="attention_text_input"
                )
                
                if st.button("🔍 Анализировать attention", key="analyze_attention_bert"):
                    with st.spinner("Извлекаю attention карты..."):
                        try:
                            if MODEL_INTERPRETER_AVAILABLE:
                                interpreter = ModelInterpreter()
                                
                                # Получаем модель и токенизатор из loader
                                loader = model_data.get('loader') if isinstance(model_data, dict) else None
                                model_name_loaded = model_data.get('model_name') if isinstance(model_data, dict) else None
                                
                                if loader and model_name_loaded:
                                    model_result = loader.load_model(model_name_loaded)
                                    bert_model = model_result.get('model')
                                    tokenizer = model_result.get('tokenizer')
                                    
                                    if bert_model and tokenizer:
                                        attention_results = interpreter.extract_transformer_attention(
                                            bert_model, tokenizer, [attention_text]
                                        )
                                        
                                        if attention_results:
                                            result = attention_results[0]
                                            tokens = result['tokens']
                                            importance = result['token_importance']
                                            
                                            # Визуализация важности токенов
                                            st.markdown("#### 📊 Важность токенов")
                                            
                                            # Ограничиваем количество токенов для отображения
                                            max_tokens = min(50, len(tokens))
                                            
                                            fig = px.bar(
                                                x=tokens[:max_tokens],
                                                y=importance[:max_tokens],
                                                title="Важность токенов (сумма attention)",
                                                labels={'x': 'Токен', 'y': 'Важность'}
                                            )
                                            fig.update_layout(xaxis_tickangle=-45, height=400)
                                            st.plotly_chart(fig, use_container_width=True)
                                            
                                            # HTML визуализация с подсветкой
                                            st.markdown("#### 🎨 Визуализация текста с подсветкой важности")
                                            html_viz = interpreter.visualize_word_influence(
                                                attention_text, tokens[:max_tokens], importance[:max_tokens],
                                                title="Влияние токенов на классификацию"
                                            )
                                            st.markdown(html_viz, unsafe_allow_html=True)
                                    else:
                                        st.warning("⚠️ Не удалось загрузить модель или токенизатор")
                                else:
                                    st.warning("⚠️ Loader или имя модели не найдены")
                            else:
                                st.warning("⚠️ Модуль model_interpretation не доступен")
                        except Exception as e:
                            st.error(f"❌ Ошибка при извлечении attention: {e}")
                            import traceback
                            st.code(traceback.format_exc())
            
            elif is_neural_model:
                st.info("🧠 **Нейросетевая модель (RNN/CNN)**")
                st.markdown("""
                Для моделей с механизмом внимания (BiRNN+Attention) доступна визуализация весов attention.
                Используйте консольные скрипты для полного анализа.
                """)
            
            else:
                st.info("📊 **Классическая ML модель**")
                st.markdown("Для классических моделей отображается тепловая карта вклада признаков в предсказание.")
            
            # Для классических моделей показываем альтернативную визуализацию
            if is_classical_model:
                if hasattr(model, 'feature_importances_') or hasattr(model, 'coef_'):
                    st.markdown("#### 🔥 Тепловая карта влияния слов на классификацию")
                    st.info("💡 Для классических моделей отображается тепловая карта, показывающая вклад каждого признака (слова) в предсказание для разных примеров.")
                
                # Создаем heatmap для нескольких примеров
                num_examples = st.slider(
                    "Количество примеров:",
                    min_value=5,
                    max_value=min(50, len(texts)),
                    value=10,
                    step=5,
                    key="num_examples_heatmap"
                )
                
                if st.button("📊 Построить heatmap", key="build_heatmap"):
                    with st.spinner("Строю heatmap..."):
                        try:
                            # Получаем важность признаков для каждого примера
                            # Для простоты используем веса модели, взвешенные значениями признаков
                            sample_indices = np.random.choice(len(X), num_examples, replace=False)
                            X_sample = X[sample_indices]
                            
                            if hasattr(model, 'coef_'):
                                coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
                                # Вычисляем вклад каждого признака для каждого примера
                                contributions = X_sample * coef
                            else:
                                importances = model.feature_importances_
                                contributions = X_sample * importances
                            
                            # Берем топ признаков
                            top_feature_indices = np.argsort(np.abs(contributions).mean(axis=0))[-top_n_features:][::-1]
                            contributions_top = contributions[:, top_feature_indices]
                            feature_names_top = [features[i] for i in top_feature_indices]
                            
                            # Создаем heatmap
                            fig = px.imshow(
                                contributions_top.T,
                                labels=dict(x="Пример", y="Признак", color="Вклад"),
                                x=[f"Пример {i+1}" for i in range(num_examples)],
                                y=feature_names_top,
                                aspect="auto",
                                color_continuous_scale="RdBu",
                                title="Heatmap вклада признаков в предсказания"
                            )
                            fig.update_layout(height=800)
                            st.plotly_chart(fig, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"❌ Ошибка при построении heatmap: {e}")
        
        # ========== Вкладка 4: Анализ ошибок ==========
        with interp_tabs[3]:
            st.subheader("❌ Анализ ошибок классификации")
            
            # Проверяем доступность данных для классических моделей
            if X is None or labels is None:
                st.warning("⚠️ Данные недоступны для анализа ошибок. Убедитесь, что модель обучена и данные векторизованы.")
                return
            
            # Предсказания модели
            y_pred = model.predict(X)
            y_true = labels
            
            # Метрики
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Точность", f"{accuracy_score(y_true, y_pred):.3f}")
            with col2:
                st.metric("Precision", f"{precision_score(y_true, y_pred, average='weighted'):.3f}")
            with col3:
                st.metric("Recall", f"{recall_score(y_true, y_pred, average='weighted'):.3f}")
            with col4:
                st.metric("F1-score", f"{f1_score(y_true, y_pred, average='weighted'):.3f}")
            
            # Матрица ошибок (только для не-многометочных задач)
            is_multilabel_cm = len(labels.shape) > 1 and labels.shape[1] > 1
            if not is_multilabel_cm:
                st.markdown("#### 📊 Матрица ошибок")
                cm = confusion_matrix(y_true, y_pred)
                n_classes_cm = len(np.unique(labels))
                fig = px.imshow(
                    cm,
                    labels=dict(x="Предсказанный", y="Истинный", color="Количество"),
                    x=[f"Класс {i}" for i in range(n_classes_cm)],
                    y=[f"Класс {i}" for i in range(n_classes_cm)],
                    color_continuous_scale="Blues",
                    title="Матрица ошибок"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("📊 Матрица ошибок недоступна для многометочной классификации")
            
            # Примеры ошибок
            st.markdown("#### 🔍 Примеры ошибок классификации")
            errors_df = analyze_classification_errors(y_true, y_pred, texts)
            
            if not errors_df.empty:
                num_errors_to_show = st.slider(
                    "Количество примеров ошибок:",
                    min_value=5,
                    max_value=min(50, len(errors_df)),
                    value=10,
                    step=5,
                    key="num_errors"
                )
                
                st.dataframe(errors_df.head(num_errors_to_show), use_container_width=True)
                
                # Анализ типов ошибок
                st.markdown("#### 📈 Статистика ошибок")
                error_stats = errors_df.groupby(['true_label', 'predicted_label']).size().reset_index(name='count')
                error_stats = error_stats.sort_values('count', ascending=False)
                
                fig = px.bar(
                    error_stats,
                    x='count',
                    y='true_label',
                    color='predicted_label',
                    orientation='h',
                    title='Распределение ошибок по классам',
                    labels={'count': 'Количество ошибок', 'true_label': 'Истинный класс'}
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.success("🎉 Нет ошибок классификации!")
            
            # ===== ROC и Precision-Recall кривые =====
            st.markdown("---")
            st.markdown("#### 📈 ROC и Precision-Recall кривые")
            
            # Проверяем тип классификации
            is_multilabel_roc = len(labels.shape) > 1 and labels.shape[1] > 1
            if is_multilabel_roc:
                n_classes = labels.shape[1]
            else:
                n_classes = len(np.unique(labels))
            has_proba = hasattr(model, 'predict_proba')
            
            if is_multilabel_roc:
                st.info("ℹ️ ROC/PR кривые для многометочной классификации недоступны в данной версии.")
            elif not has_proba:
                st.info("ℹ️ Модель не поддерживает predict_proba. ROC/PR кривые недоступны.")
            elif n_classes > 2:
                st.info("ℹ️ Для многоклассовой классификации ROC/PR кривые строятся по классам (One-vs-Rest).")
                
                if st.button("📊 Построить ROC/PR кривые (One-vs-Rest)", key="build_roc_pr_multiclass"):
                    with st.spinner("Вычисляю кривые..."):
                        try:
                            from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
                            from sklearn.preprocessing import label_binarize
                            
                            y_pred_proba = model.predict_proba(X)
                            y_true_bin = label_binarize(labels, classes=range(n_classes))
                            
                            # ROC кривые
                            col_roc, col_pr = st.columns(2)
                            
                            with col_roc:
                                fig_roc = go.Figure()
                                for i in range(n_classes):
                                    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
                                    roc_auc = auc(fpr, tpr)
                                    fig_roc.add_trace(go.Scatter(
                                        x=fpr, y=tpr, mode='lines',
                                        name=f'Класс {i} (AUC = {roc_auc:.3f})'
                                    ))
                                fig_roc.add_trace(go.Scatter(
                                    x=[0, 1], y=[0, 1], mode='lines',
                                    name='Случайный', line=dict(dash='dash', color='gray')
                                ))
                                fig_roc.update_layout(
                                    title='ROC-кривые (One-vs-Rest)',
                                    xaxis_title='False Positive Rate',
                                    yaxis_title='True Positive Rate', height=450
                                )
                                st.plotly_chart(fig_roc, use_container_width=True)
                            
                            with col_pr:
                                fig_pr = go.Figure()
                                for i in range(n_classes):
                                    precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_pred_proba[:, i])
                                    ap = average_precision_score(y_true_bin[:, i], y_pred_proba[:, i])
                                    fig_pr.add_trace(go.Scatter(
                                        x=recall, y=precision, mode='lines',
                                        name=f'Класс {i} (AP = {ap:.3f})'
                                    ))
                                fig_pr.update_layout(
                                    title='Precision-Recall кривые',
                                    xaxis_title='Recall',
                                    yaxis_title='Precision', height=450
                                )
                                st.plotly_chart(fig_pr, use_container_width=True)
                                
                        except Exception as e:
                            st.error(f"❌ Ошибка при построении кривых: {e}")
            else:
                # Бинарная классификация
                if st.button("📊 Построить ROC и Precision-Recall кривые", key="build_roc_pr_binary"):
                    with st.spinner("Вычисляю кривые..."):
                        try:
                            from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
                            
                            y_pred_proba = model.predict_proba(X)
                            y_score = y_pred_proba[:, 1]
                            
                            col_roc, col_pr = st.columns(2)
                            
                            with col_roc:
                                fpr, tpr, thresholds = roc_curve(labels, y_score)
                                roc_auc = auc(fpr, tpr)
                                
                                fig_roc = go.Figure()
                                fig_roc.add_trace(go.Scatter(
                                    x=fpr, y=tpr, mode='lines',
                                    name=f'ROC (AUC = {roc_auc:.3f})',
                                    line=dict(color='blue', width=2)
                                ))
                                fig_roc.add_trace(go.Scatter(
                                    x=[0, 1], y=[0, 1], mode='lines',
                                    name='Случайный классификатор',
                                    line=dict(dash='dash', color='gray')
                                ))
                                fig_roc.update_layout(
                                    title=f'ROC-кривая (AUC = {roc_auc:.3f})',
                                    xaxis_title='False Positive Rate',
                                    yaxis_title='True Positive Rate',
                                    height=450
                                )
                                st.plotly_chart(fig_roc, use_container_width=True)
                                
                                # Таблица порогов
                                with st.expander("📋 Пороги классификации"):
                                    threshold_df = pd.DataFrame({
                                        'Порог': thresholds[::max(1, len(thresholds)//20)],
                                        'FPR': fpr[::max(1, len(fpr)//20)],
                                        'TPR': tpr[::max(1, len(tpr)//20)]
                                    })
                                    st.dataframe(threshold_df, use_container_width=True)
                            
                            with col_pr:
                                precision, recall, pr_thresholds = precision_recall_curve(labels, y_score)
                                ap = average_precision_score(labels, y_score)
                                
                                fig_pr = go.Figure()
                                fig_pr.add_trace(go.Scatter(
                                    x=recall, y=precision, mode='lines',
                                    name=f'PR (AP = {ap:.3f})',
                                    line=dict(color='green', width=2)
                                ))
                                fig_pr.update_layout(
                                    title=f'Precision-Recall кривая (AP = {ap:.3f})',
                                    xaxis_title='Recall',
                                    yaxis_title='Precision',
                                    height=450
                                )
                                st.plotly_chart(fig_pr, use_container_width=True)
                                
                                # Метрики
                                st.metric("ROC-AUC", f"{roc_auc:.4f}")
                                st.metric("Average Precision", f"{ap:.4f}")
                                
                        except Exception as e:
                            st.error(f"❌ Ошибка при построении кривых: {e}")
                            import traceback
                            st.code(traceback.format_exc())
        
        # ========== Вкладка 5: Визуализация эмбеддингов ==========
        with interp_tabs[4]:
            st.subheader("🗺️ Визуализация эмбеддингов")
            
            projection_method = st.selectbox(
                "Метод проекции:",
                ["t-SNE", "UMAP", "PCA"],
                key="projection_method"
            )
            
            col1, col2 = st.columns(2)
            with col1:
                perplexity = st.slider(
                    "Perplexity (t-SNE):",
                    min_value=5,
                    max_value=50,
                    value=30,
                    step=5,
                    key="tsne_perplexity"
                ) if projection_method == "t-SNE" else None
                
                n_neighbors = st.slider(
                    "N neighbors (UMAP):",
                    min_value=5,
                    max_value=50,
                    value=15,
                    step=5,
                    key="umap_neighbors"
                ) if projection_method == "UMAP" else None
            
            with col2:
                min_dist = st.slider(
                    "Min distance (UMAP):",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.1,
                    step=0.05,
                    key="umap_min_dist"
                ) if projection_method == "UMAP" else None
            
            if st.button("🗺️ Построить проекцию", key="build_projection"):
                with st.spinner("Строю проекцию..."):
                    try:
                        # Используем векторизованные данные как эмбеддинги
                        embeddings = X
                        
                        if projection_method == "t-SNE":
                            embeddings_2d = visualize_embeddings_tsne(
                                embeddings, 
                                labels, 
                                perplexity=perplexity
                            )
                        elif projection_method == "UMAP":
                            embeddings_2d = visualize_embeddings_umap(
                                embeddings,
                                labels,
                                n_neighbors=n_neighbors,
                                min_dist=min_dist
                            )
                        else:  # PCA
                            pca = PCA(n_components=2, random_state=42)
                            embeddings_2d = pca.fit_transform(embeddings)
                        
                        if embeddings_2d is not None:
                            # Проверяем тип меток для визуализации
                            is_multilabel_viz = len(labels.shape) > 1 and labels.shape[1] > 1
                            
                            if is_multilabel_viz:
                                # Для многометочной - создаем строковое представление меток
                                label_strs = [str(l.tolist()) for l in labels]
                            else:
                                label_strs = [f'Класс {l}' for l in labels]
                            
                            # Создаем DataFrame для визуализации
                            viz_df = pd.DataFrame({
                                'x': embeddings_2d[:, 0],
                                'y': embeddings_2d[:, 1],
                                'label': label_strs,
                                'text': [text[:50] + '...' if len(text) > 50 else text for text in texts]
                            })
                            
                            # Визуализация
                            fig = px.scatter(
                                viz_df,
                                x='x',
                                y='y',
                                color='label',
                                hover_data=['text'],
                                title=f'2D проекция эмбеддингов ({projection_method})',
                                labels={'x': f'{projection_method} 1', 'y': f'{projection_method} 2'}
                            )
                            fig.update_traces(marker_size=5)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Анализ кластеризации (только для не-многометочных задач)
                            if not is_multilabel_viz:
                                st.markdown("#### 📊 Анализ кластеризации")
                                
                                # Вычисляем средние расстояния внутри классов и между классами
                                from scipy.spatial.distance import cdist
                                
                                unique_labels = np.unique(labels)
                                cluster_stats = []
                                
                                for label in unique_labels:
                                    mask = labels == label
                                    cluster_points = embeddings_2d[mask]
                                    
                                    # Среднее расстояние внутри кластера
                                    if len(cluster_points) > 1:
                                        intra_distances = cdist(cluster_points, cluster_points)
                                        intra_mean = np.mean(intra_distances[np.triu_indices_from(intra_distances, k=1)])
                                    else:
                                        intra_mean = 0
                                    
                                    cluster_stats.append({
                                        'Класс': f'Класс {label}',
                                        'Размер кластера': len(cluster_points),
                                        'Среднее внутрикластерное расстояние': f'{intra_mean:.3f}'
                                    })
                                
                                st.dataframe(pd.DataFrame(cluster_stats), use_container_width=True)
                            else:
                                st.info("📊 Анализ кластеризации недоступен для многометочной классификации")
                        else:
                            st.error("❌ Не удалось построить проекцию")
                            
                    except Exception as e:
                        st.error(f"❌ Ошибка при построении проекции: {e}")
                        import traceback
                        st.code(traceback.format_exc())
    
    # ============================================================================
    # Раздел 3: Сравнение моделей
    # ============================================================================
    st.markdown("---")
    st.header("📊 Сравнение моделей")
    st.markdown("Сравнение качества различных моделей классификации")
    
    if not st.session_state.trained_models_page4:
        st.info("👆 Обучите несколько моделей для сравнения")
    else:
        if len(st.session_state.trained_models_page4) < 2:
            st.info("👆 Обучите минимум 2 модели для сравнения")
        else:
            # Кнопка запуска сравнения
            if st.button("🚀 Сравнить модели", type="primary", use_container_width=True, key="compare_models_button"):
                with st.spinner("Вычисляю метрики для всех моделей..."):
                    try:
                        from sklearn.metrics import (
                            accuracy_score, precision_score, recall_score, f1_score,
                            roc_curve, auc, precision_recall_curve, classification_report
                        )
                        from sklearn.model_selection import train_test_split
                        
                        comparison_results = []
                        roc_data = []
                        pr_data = []
                        
                        labels = st.session_state.labels_page4
                        if labels is None:
                            st.error("⚠️ Метки не найдены. Переобучите модели.")
                        else:
                            for model_key, model in st.session_state.trained_models_page4.items():
                                try:
                                    # Определяем метод векторизации
                                    vec_method = None
                                    for method in ["TF-IDF", "Bag of Words", "One-Hot Encoding"]:
                                        if method in model_key:
                                            vec_method = method
                                            break
                                    
                                    if vec_method is None:
                                        continue
                                    
                                    vec_data = st.session_state.vectorizers_page4.get(vec_method)
                                    if vec_data is None:
                                        continue
                                    
                                    X = vec_data['X']
                                    
                                    # Разделение на train/test
                                    X_train, X_test, y_train, y_test = train_test_split(
                                        X, labels, test_size=0.2, random_state=42
                                    )
                                    
                                    # Переобучение на train
                                    model.fit(X_train, y_train)
                                    
                                    # Предсказания
                                    y_pred = model.predict(X_test)
                                    
                                    # Проверяем, является ли задача многометочной
                                    is_multilabel_task = len(labels.shape) > 1 and labels.shape[1] > 1
                                    
                                    # Получаем вероятности если возможно
                                    try:
                                        if hasattr(model, 'predict_proba'):
                                            y_pred_proba = model.predict_proba(X_test)
                                        else:
                                            y_pred_proba = None
                                    except:
                                        y_pred_proba = None
                                    
                                    # Метрики - используем правильный average для многометочной
                                    avg_method = 'samples' if is_multilabel_task else 'weighted'
                                    accuracy = accuracy_score(y_test, y_pred)
                                    precision = precision_score(y_test, y_pred, average=avg_method, zero_division=0)
                                    recall = recall_score(y_test, y_pred, average=avg_method, zero_division=0)
                                    f1 = f1_score(y_test, y_pred, average=avg_method, zero_division=0)
                                    
                                    comparison_results.append({
                                        'Модель': model_key,
                                        'Векторизация': vec_method,
                                        'Точность (Accuracy)': round(accuracy, 4),
                                        'Precision': round(precision, 4),
                                        'Recall': round(recall, 4),
                                        'F1-score': round(f1, 4)
                                    })
                                    
                                    # ROC и Precision-Recall кривые (только для бинарной классификации, не многометочной)
                                    is_binary_task = not is_multilabel_task and len(np.unique(labels)) == 2
                                    if is_binary_task and y_pred_proba is not None:
                                        # ROC
                                        fpr, tpr, _ = roc_curve(y_test, y_pred_proba[:, 1])
                                        roc_auc = auc(fpr, tpr)
                                        roc_data.append({
                                            'model': model_key,
                                            'fpr': fpr,
                                            'tpr': tpr,
                                            'auc': roc_auc
                                        })
                                        
                                        # Precision-Recall
                                        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_pred_proba[:, 1])
                                        pr_auc = auc(recall_vals, precision_vals)
                                        pr_data.append({
                                            'model': model_key,
                                            'precision': precision_vals,
                                            'recall': recall_vals,
                                            'auc': pr_auc
                                        })
                                    
                                except Exception as e:
                                    st.warning(f"⚠️ Ошибка при оценке модели {model_key}: {e}")
                                    continue
                            
                            if comparison_results:
                                st.session_state.model_comparison_results = pd.DataFrame(comparison_results)
                                
                                # Таблица сравнения метрик
                                st.markdown("### 📋 Таблица сравнения метрик качества")
                                st.dataframe(
                                    st.session_state.model_comparison_results,
                                    use_container_width=True
                                )
                                
                                # Визуализация метрик
                                st.markdown("### 📈 Визуализация метрик")
                                
                                metrics_to_plot = ['Точность (Accuracy)', 'Precision', 'Recall', 'F1-score']
                                fig_metrics = go.Figure()
                                
                                for metric in metrics_to_plot:
                                    fig_metrics.add_trace(go.Bar(
                                        name=metric,
                                        x=st.session_state.model_comparison_results['Модель'],
                                        y=st.session_state.model_comparison_results[metric]
                                    ))
                                
                                fig_metrics.update_layout(
                                    title='Сравнение метрик качества моделей',
                                    xaxis=dict(tickangle=-45),
                                    barmode='group',
                                    height=500
                                )
                                st.plotly_chart(fig_metrics, use_container_width=True)
                                
                                # ROC-кривые
                                if roc_data:
                                    st.markdown("### 📊 ROC-кривые")
                                    fig_roc = go.Figure()
                                    
                                    for roc_item in roc_data:
                                        fig_roc.add_trace(go.Scatter(
                                            x=roc_item['fpr'],
                                            y=roc_item['tpr'],
                                            mode='lines',
                                            name=f"{roc_item['model']} (AUC = {roc_item['auc']:.3f})"
                                        ))
                                    
                                    # Диагональная линия
                                    fig_roc.add_trace(go.Scatter(
                                        x=[0, 1],
                                        y=[0, 1],
                                        mode='lines',
                                        name='Случайный классификатор',
                                        line=dict(dash='dash', color='gray')
                                    ))
                                    
                                    fig_roc.update_layout(
                                        title='ROC-кривые',
                                        xaxis_title='False Positive Rate',
                                        yaxis_title='True Positive Rate',
                                        height=500
                                    )
                                    st.plotly_chart(fig_roc, use_container_width=True)
                                
                                # Precision-Recall кривые
                                if pr_data:
                                    st.markdown("### 📊 Precision-Recall кривые")
                                    fig_pr = go.Figure()
                                    
                                    for pr_item in pr_data:
                                        fig_pr.add_trace(go.Scatter(
                                            x=pr_item['recall'],
                                            y=pr_item['precision'],
                                            mode='lines',
                                            name=f"{pr_item['model']} (AUC = {pr_item['auc']:.3f})"
                                        ))
                                    
                                    fig_pr.update_layout(
                                        title='Precision-Recall кривые',
                                        xaxis_title='Recall',
                                        yaxis_title='Precision',
                                        height=500
                                    )
                                    st.plotly_chart(fig_pr, use_container_width=True)
                                
                                # Сводная таблица результатов по всем пайплайнам
                                st.markdown("### 📋 Сводная таблица результатов по всем пайплайнам")
                                
                                # Добавляем информацию о векторизации в таблицу
                                summary_df = st.session_state.model_comparison_results.copy()
                                summary_df['Пайплайн'] = summary_df['Модель'] + " + " + summary_df['Векторизация']
                                
                                # Сортируем по F1-score
                                summary_df = summary_df.sort_values('F1-score', ascending=False)
                                
                                st.dataframe(
                                    summary_df[['Пайплайн', 'Точность (Accuracy)', 'Precision', 'Recall', 'F1-score']],
                                    use_container_width=True
                                )
                                
                                # Кнопка скачивания
                                csv = summary_df.to_csv(index=False, encoding='utf-8-sig')
                                st.download_button(
                                    label="📥 Скачать результаты сравнения (CSV)",
                                    data=csv,
                                    file_name=f"model_comparison_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                                    mime="text/csv",
                                    key="download_model_comparison"
                                )
                            else:
                                st.warning("⚠️ Не удалось вычислить метрики ни для одной модели")
                    
                    except Exception as e:
                        st.error(f"❌ Ошибка при сравнении моделей: {e}")
                        import traceback
                        st.code(traceback.format_exc())
            
            # Показываем сохраненные результаты, если они есть
            if st.session_state.model_comparison_results is not None:
                st.markdown("### 📊 Сохраненные результаты сравнения")
                st.dataframe(st.session_state.model_comparison_results, use_container_width=True)
    
    # ============================================================================
    # Раздел 4: Загрузка и сравнение сохраненных моделей из папки models
    # ============================================================================
    st.markdown("---")
    st.header("📦 Загрузка и сравнение сохраненных моделей")
    st.markdown("Загрузка обученных моделей из папки `models` и их сравнение на тестовых данных")
    
    try:
        from load_trained_models import TrainedModelLoader
        
        # Инициализация загрузчика моделей
        if 'model_loader' not in st.session_state:
            st.session_state.model_loader = TrainedModelLoader(models_dir="models")
        
        loader = st.session_state.model_loader
        
        # Получаем список доступных моделей
        models_by_type = loader.list_available_models()
        total_models = sum(len(models) for models in models_by_type.values())
        
        if total_models == 0:
            st.info("📭 В папке `models` не найдено сохраненных моделей")
            st.markdown("""
            **Для использования этого раздела:**
            1. Обучите модели с помощью `train_bert.py`, `train_neural.py` или других скриптов
            2. Модели автоматически сохраняются в папку `models`
            3. После этого они появятся здесь для загрузки и сравнения
            """)
        else:
            st.success(f"✅ Найдено {total_models} сохраненных моделей")
            
            # Показываем модели по типам
            with st.expander("📋 Список доступных моделей", expanded=False):
                for model_type, models in models_by_type.items():
                    if models:
                        st.markdown(f"**{model_type.upper()} модели ({len(models)}):**")
                        for model_name in models:
                            st.text(f"  • {model_name}")
            
            # Загрузка тестовых данных для сравнения
            st.markdown("### 📊 Настройка тестовых данных")
            
            col1, col2 = st.columns(2)
            
            with col1:
                use_loaded_texts = st.checkbox(
                    "Использовать загруженные тексты",
                    value=True,
                    key="use_loaded_texts_models"
                )
            
            with col2:
                max_test_samples = st.number_input(
                    "Максимальное количество тестовых примеров:",
                    min_value=10,
                    max_value=1000,
                    value=100,
                    step=10,
                    key="max_test_samples_models"
                )
            
            # Получаем тексты и метки для тестирования
            test_texts = None
            test_labels = None
            
            if use_loaded_texts and st.session_state.loaded_texts_page4:
                test_texts = st.session_state.loaded_texts_page4[:max_test_samples]
                
                # Пытаемся получить метки из загруженных данных
                loaded_data = st.session_state.get('loaded_data_page4', [])
                if loaded_data:
                    # Создаем словарь для быстрого поиска
                    data_dict = {item.get('text', ''): item for item in loaded_data}
                    
                    # Получаем метки для текстов
                    labels_list = []
                    for text in test_texts:
                        item = data_dict.get(text, {})
                        mood = item.get('mood')
                        if mood:
                            # Преобразуем mood в бинарную метку
                            labels_list.append(1 if mood == 'positive' else 0)
                        else:
                            labels_list.append(None)
                    
                    # Фильтруем только те, где есть метки
                    if any(l is not None for l in labels_list):
                        filtered_texts = []
                        filtered_labels = []
                        for text, label in zip(test_texts, labels_list):
                            if label is not None:
                                filtered_texts.append(text)
                                filtered_labels.append(label)
                        
                        if filtered_texts:
                            test_texts = filtered_texts
                            test_labels = np.array(filtered_labels)
            
            # Выбор моделей для сравнения
            st.markdown("### 🎯 Выбор моделей для сравнения")
            
            # Фильтруем только модели, которые могут работать с текстами напрямую
            comparable_models = []
            for model_type, models in models_by_type.items():
                for model_name in models:
                    # BERT модели всегда могут работать с текстами
                    if model_type == 'bert':
                        comparable_models.append((model_name, model_type))
                    # Нейронные модели могут работать с текстами (используют word_to_idx)
                    elif model_type == 'neural':
                        comparable_models.append((model_name, model_type))
                    # Классические модели могут работать, если есть векторизатор
                    elif model_type == 'classical':
                        comparable_models.append((model_name, model_type))
            
            if not comparable_models:
                st.warning("⚠️ Не найдено моделей, которые могут работать с текстами напрямую")
                st.info("💡 Нейронные PyTorch модели требуют предобработки текстов (word_to_idx)")
            else:
                # Мультиселект для выбора моделей
                model_options = [f"{name} ({type})" for name, type in comparable_models]
                selected_models_display = st.multiselect(
                    "Выберите модели для сравнения:",
                    options=model_options,
                    default=model_options[:min(5, len(model_options))],
                    key="selected_models_comparison"
                )
                
                # Извлекаем имена моделей из выбранных опций
                selected_models = []
                for display_name in selected_models_display:
                    # Извлекаем имя модели (до скобки)
                    model_name = display_name.split(' (')[0]
                    selected_models.append(model_name)
                
                # Кнопка запуска сравнения
                if st.button("🚀 Сравнить выбранные модели", type="primary", use_container_width=True, key="compare_saved_models"):
                    if not test_texts:
                        st.error("❌ Необходимо загрузить тексты для тестирования")
                    elif test_labels is None or len(test_labels) == 0:
                        st.warning("⚠️ Не найдено меток для тестирования. Загрузите данные с полем 'mood'")
                    elif not selected_models:
                        st.warning("⚠️ Выберите хотя бы одну модель для сравнения")
                    else:
                        with st.spinner("Загружаю модели и вычисляю метрики..."):
                            try:
                                comparison_df = loader.compare_models(
                                    model_names=selected_models,
                                    texts=test_texts,
                                    labels=test_labels if test_labels is not None else None,
                                    return_dataframe=True
                                )
                                
                                if comparison_df is not None and len(comparison_df) > 0:
                                    st.success(f"✅ Сравнение завершено для {len(comparison_df)} моделей")
                                    
                                    # Сохраняем результаты в session state
                                    st.session_state.saved_models_comparison = comparison_df
                                    
                                    # Таблица сравнения
                                    st.markdown("### 📋 Результаты сравнения")
                                    st.dataframe(comparison_df, use_container_width=True)
                                    
                                    # Визуализация метрик
                                    st.markdown("### 📈 Визуализация метрик")
                                    
                                    # Подготовка данных для визуализации
                                    metrics_cols = ['accuracy', 'precision', 'recall', 'f1']
                                    available_metrics = [col for col in metrics_cols if col in comparison_df.columns]
                                    
                                    if available_metrics:
                                        fig_metrics = go.Figure()
                                        
                                        for metric in available_metrics:
                                            fig_metrics.add_trace(go.Bar(
                                                name=metric.upper(),
                                                x=comparison_df['model'],
                                                y=comparison_df[metric],
                                                text=[f"{v:.3f}" for v in comparison_df[metric]],
                                                textposition='auto'
                                            ))
                                        
                                        fig_metrics.update_layout(
                                            title='Сравнение метрик качества моделей',
                                            xaxis=dict(tickangle=-45),
                                            yaxis=dict(title='Значение метрики'),
                                            barmode='group',
                                            height=500,
                                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                                        )
                                        st.plotly_chart(fig_metrics, use_container_width=True)
                                        
                                        # Сортировка по F1-score
                                        if 'f1' in comparison_df.columns:
                                            st.markdown("### 🏆 Рейтинг моделей (по F1-score)")
                                            sorted_df = comparison_df.sort_values('f1', ascending=False)
                                            st.dataframe(
                                                sorted_df[['model', 'model_type', 'task_type'] + available_metrics],
                                                use_container_width=True
                                            )
                                    
                                    # Кнопка скачивания
                                    csv = comparison_df.to_csv(index=False, encoding='utf-8-sig')
                                    st.download_button(
                                        label="📥 Скачать результаты сравнения (CSV)",
                                        data=csv,
                                        file_name=f"saved_models_comparison_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                                        mime="text/csv",
                                        key="download_saved_models_comparison"
                                    )
                                else:
                                    st.warning("⚠️ Не удалось сравнить модели. Проверьте, что модели могут работать с текстами.")
                                    
                            except Exception as e:
                                st.error(f"❌ Ошибка при сравнении моделей: {e}")
                                import traceback
                                with st.expander("🔍 Детали ошибки"):
                                    st.code(traceback.format_exc())
                
                # Показываем сохраненные результаты, если они есть
                if 'saved_models_comparison' in st.session_state and st.session_state.saved_models_comparison is not None:
                    st.markdown("### 📊 Предыдущие результаты сравнения")
                    st.dataframe(st.session_state.saved_models_comparison, use_container_width=True)
            
            # ============================================================================
            # Раздел 5: Совместное сравнение классических и нейросетевых моделей
            # ============================================================================
            st.markdown("---")
            st.header("🔄 Сравнение классических и нейросетевых моделей")
            st.markdown("Выберите модели обоих типов для совместного сравнения метрик качества")
            
            # Инициализация session state для совместного сравнения
            if 'combined_comparison_results' not in st.session_state:
                st.session_state.combined_comparison_results = None
            
            # Получаем доступные модели по типам
            classical_models_for_comparison = []
            neural_models_for_comparison = []
            
            # Классические модели (обученные в интерфейсе)
            if st.session_state.trained_models_page4:
                for model_key, model_data in st.session_state.trained_models_page4.items():
                    if isinstance(model_data, dict):
                        model_type = model_data.get('type', '')
                        if 'classical' in model_type.lower() or 'loaded_classical' in model_type:
                            classical_models_for_comparison.append(('trained', model_key, model_data))
                    else:
                        # Обычная sklearn модель
                        classical_models_for_comparison.append(('trained', model_key, model_data))
            
            # Модели из папки models
            for model_type, models in models_by_type.items():
                for model_name in models:
                    if model_type == 'classical':
                        classical_models_for_comparison.append(('saved', model_name, model_type))
                    elif model_type in ['bert', 'neural']:
                        neural_models_for_comparison.append(('saved', model_name, model_type))
            
            # Нейросетевые модели (загруженные)
            if st.session_state.trained_models_page4:
                for model_key, model_data in st.session_state.trained_models_page4.items():
                    if isinstance(model_data, dict):
                        model_type = model_data.get('type', '')
                        if 'bert' in model_type.lower() or 'neural' in model_type.lower():
                            neural_models_for_comparison.append(('loaded', model_key, model_data))
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 📋 Классические модели")
                if classical_models_for_comparison:
                    classical_options = [f"{m[1]} ({m[0]})" for m in classical_models_for_comparison]
                    selected_classical = st.multiselect(
                        "Выберите классические модели:",
                        options=classical_options,
                        default=classical_options[:min(3, len(classical_options))],
                        key="selected_classical_combined"
                    )
                else:
                    st.info("📭 Нет доступных классических моделей")
                    selected_classical = []
            
            with col2:
                st.markdown("#### 🧠 Нейросетевые модели")
                if neural_models_for_comparison:
                    neural_options = [f"{m[1]} ({m[0]})" for m in neural_models_for_comparison]
                    selected_neural = st.multiselect(
                        "Выберите нейросетевые модели:",
                        options=neural_options,
                        default=neural_options[:min(3, len(neural_options))],
                        key="selected_neural_combined"
                    )
                else:
                    st.info("📭 Нет доступных нейросетевых моделей")
                    selected_neural = []
            
            # Кнопка сравнения
            all_selected = selected_classical + selected_neural
            
            if len(all_selected) >= 2:
                if st.button("📊 Сравнить выбранные модели", type="primary", use_container_width=True, key="compare_combined_btn"):
                    with st.spinner("Загружаю модели и вычисляю метрики..."):
                        try:
                            combined_results = []
                            
                            # Получаем тестовые данные
                            test_texts = st.session_state.loaded_texts_page4[:max_test_samples] if st.session_state.loaded_texts_page4 else []
                            
                            # Получаем метки
                            loaded_data = st.session_state.get('loaded_data_page4', [])
                            test_labels = None
                            if loaded_data:
                                data_dict = {item.get('text', ''): item for item in loaded_data}
                                labels_list = []
                                valid_texts = []
                                for text in test_texts:
                                    item = data_dict.get(text, {})
                                    mood = item.get('mood')
                                    if mood:
                                        labels_list.append(1 if mood == 'positive' else 0)
                                        valid_texts.append(text)
                                
                                if labels_list:
                                    test_texts = valid_texts
                                    test_labels = np.array(labels_list)
                            
                            if not test_texts:
                                st.error("❌ Необходимо загрузить тексты для тестирования")
                            elif test_labels is None:
                                st.warning("⚠️ Не найдено меток для тестирования")
                            else:
                                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                                
                                # Обрабатываем классические модели
                                for model_info in selected_classical:
                                    model_name = model_info.split(' (')[0]
                                    source = model_info.split('(')[1].rstrip(')')
                                    
                                    try:
                                        if source == 'saved':
                                            # Модель из папки models
                                            result = loader.compare_models(
                                                model_names=[model_name],
                                                texts=test_texts,
                                                labels=test_labels,
                                                return_dataframe=True
                                            )
                                            if result is not None and len(result) > 0:
                                                row = result.iloc[0].to_dict()
                                                row['Категория'] = 'Классическая'
                                                row['Источник'] = 'Сохранённая'
                                                combined_results.append(row)
                                        else:
                                            # Обученная модель
                                            model_data = st.session_state.trained_models_page4.get(model_name)
                                            if model_data is not None:
                                                # Используем существующий векторизатор
                                                vec_method = st.session_state.current_vectorization_method
                                                vec_data = st.session_state.vectorizers_page4.get(vec_method)
                                                
                                                if vec_data and 'vectorizer' in vec_data:
                                                    vectorizer = vec_data['vectorizer']
                                                    if hasattr(vectorizer, 'tfidf_vectorizer') and vectorizer.tfidf_vectorizer:
                                                        X_test = vectorizer.tfidf_vectorizer.transform(test_texts)
                                                    elif hasattr(vectorizer, 'bow_vectorizer') and vectorizer.bow_vectorizer:
                                                        X_test = vectorizer.bow_vectorizer.transform(test_texts)
                                                    else:
                                                        continue
                                                    
                                                    if issparse(X_test):
                                                        X_test = X_test.toarray()
                                                    
                                                    model = model_data if not isinstance(model_data, dict) else model_data.get('model')
                                                    if model is not None and hasattr(model, 'predict'):
                                                        y_pred = model.predict(X_test)
                                                        y_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                                                        
                                                        combined_results.append({
                                                            'model': model_name,
                                                            'model_type': 'classical',
                                                            'Категория': 'Классическая',
                                                            'Источник': 'Обученная',
                                                            'accuracy': accuracy_score(test_labels, y_pred),
                                                            'precision': precision_score(test_labels, y_pred, average='weighted', zero_division=0),
                                                            'recall': recall_score(test_labels, y_pred, average='weighted', zero_division=0),
                                                            'f1': f1_score(test_labels, y_pred, average='weighted', zero_division=0)
                                                        })
                                    except Exception as e:
                                        st.warning(f"⚠️ Ошибка при обработке {model_name}: {e}")
                                
                                # Обрабатываем нейросетевые модели
                                for model_info in selected_neural:
                                    model_name = model_info.split(' (')[0]
                                    source = model_info.split('(')[1].rstrip(')')
                                    
                                    try:
                                        if source == 'saved':
                                            # Модель из папки models
                                            result = loader.compare_models(
                                                model_names=[model_name],
                                                texts=test_texts,
                                                labels=test_labels,
                                                return_dataframe=True
                                            )
                                            if result is not None and len(result) > 0:
                                                row = result.iloc[0].to_dict()
                                                row['Категория'] = 'Нейросетевая'
                                                row['Источник'] = 'Сохранённая'
                                                combined_results.append(row)
                                        else:
                                            # Загруженная модель
                                            model_data = st.session_state.trained_models_page4.get(model_name)
                                            if model_data is not None and isinstance(model_data, dict):
                                                model_loader_local = model_data.get('loader')
                                                model_name_local = model_data.get('model_name', model_name)
                                                
                                                if model_loader_local:
                                                    result = model_loader_local.compare_models(
                                                        model_names=[model_name_local],
                                                        texts=test_texts,
                                                        labels=test_labels,
                                                        return_dataframe=True
                                                    )
                                                    if result is not None and len(result) > 0:
                                                        row = result.iloc[0].to_dict()
                                                        row['Категория'] = 'Нейросетевая'
                                                        row['Источник'] = 'Загруженная'
                                                        combined_results.append(row)
                                    except Exception as e:
                                        st.warning(f"⚠️ Ошибка при обработке {model_name}: {e}")
                                
                                if combined_results:
                                    combined_df = pd.DataFrame(combined_results)
                                    st.session_state.combined_comparison_results = combined_df
                                    
                                    st.success(f"✅ Сравнение завершено для {len(combined_df)} моделей")
                                    
                                    # Таблица результатов
                                    st.markdown("### 📋 Результаты сравнения")
                                    
                                    # Форматируем таблицу
                                    display_cols = ['model', 'Категория', 'Источник']
                                    metric_cols = ['accuracy', 'precision', 'recall', 'f1']
                                    available_metric_cols = [c for c in metric_cols if c in combined_df.columns]
                                    display_cols.extend(available_metric_cols)
                                    
                                    display_df = combined_df[display_cols].copy()
                                    display_df.columns = ['Модель', 'Категория', 'Источник'] + [c.upper() for c in available_metric_cols]
                                    
                                    # Сортировка по F1
                                    if 'F1' in display_df.columns:
                                        display_df = display_df.sort_values('F1', ascending=False)
                                    
                                    st.dataframe(display_df, use_container_width=True)
                                    
                                    # Визуализация сравнения
                                    st.markdown("### 📈 Визуализация сравнения")
                                    
                                    # Группированный барплот
                                    if available_metric_cols:
                                        fig = go.Figure()
                                        
                                        # Добавляем данные по категориям
                                        colors = {'Классическая': '#1f77b4', 'Нейросетевая': '#ff7f0e'}
                                        
                                        for metric in available_metric_cols:
                                            fig.add_trace(go.Bar(
                                                name=metric.upper(),
                                                x=combined_df['model'],
                                                y=combined_df[metric],
                                                text=[f"{v:.3f}" for v in combined_df[metric]],
                                                textposition='auto',
                                                marker_color=[colors.get(cat, '#2ca02c') for cat in combined_df['Категория']]
                                            ))
                                        
                                        fig.update_layout(
                                            title='Сравнение метрик: Классические vs Нейросетевые модели',
                                            xaxis=dict(tickangle=-45, title='Модель'),
                                            yaxis=dict(title='Значение метрики', range=[0, 1]),
                                            barmode='group',
                                            height=500,
                                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                                        )
                                        st.plotly_chart(fig, use_container_width=True)
                                    
                                    # Сравнение по категориям
                                    st.markdown("### 📊 Средние метрики по категориям")
                                    
                                    if available_metric_cols:
                                        category_means = combined_df.groupby('Категория')[available_metric_cols].mean()
                                        
                                        col1, col2 = st.columns(2)
                                        
                                        with col1:
                                            st.markdown("**Классические модели:**")
                                            if 'Классическая' in category_means.index:
                                                classic_metrics = category_means.loc['Классическая']
                                                for metric in available_metric_cols:
                                                    st.metric(metric.upper(), f"{classic_metrics[metric]:.4f}")
                                            else:
                                                st.info("Нет классических моделей в сравнении")
                                        
                                        with col2:
                                            st.markdown("**Нейросетевые модели:**")
                                            if 'Нейросетевая' in category_means.index:
                                                neural_metrics = category_means.loc['Нейросетевая']
                                                for metric in available_metric_cols:
                                                    st.metric(metric.upper(), f"{neural_metrics[metric]:.4f}")
                                            else:
                                                st.info("Нет нейросетевых моделей в сравнении")
                                    
                                    # Лучшая модель
                                    st.markdown("### 🏆 Лучшие модели")
                                    
                                    if 'f1' in combined_df.columns:
                                        best_overall = combined_df.loc[combined_df['f1'].idxmax()]
                                        st.success(f"**Лучшая модель общая:** {best_overall['model']} ({best_overall['Категория']}) - F1: {best_overall['f1']:.4f}")
                                        
                                        classical_df = combined_df[combined_df['Категория'] == 'Классическая']
                                        neural_df = combined_df[combined_df['Категория'] == 'Нейросетевая']
                                        
                                        if not classical_df.empty:
                                            best_classical = classical_df.loc[classical_df['f1'].idxmax()]
                                            st.info(f"**Лучшая классическая:** {best_classical['model']} - F1: {best_classical['f1']:.4f}")
                                        
                                        if not neural_df.empty:
                                            best_neural = neural_df.loc[neural_df['f1'].idxmax()]
                                            st.info(f"**Лучшая нейросетевая:** {best_neural['model']} - F1: {best_neural['f1']:.4f}")
                                    
                                    # Кнопка скачивания
                                    csv = combined_df.to_csv(index=False, encoding='utf-8-sig')
                                    st.download_button(
                                        label="📥 Скачать результаты сравнения (CSV)",
                                        data=csv,
                                        file_name=f"combined_comparison_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                                        mime="text/csv",
                                        key="download_combined_comparison"
                                    )
                                else:
                                    st.warning("⚠️ Не удалось получить результаты ни для одной модели")
                        
                        except Exception as e:
                            st.error(f"❌ Ошибка при сравнении моделей: {e}")
                            import traceback
                            with st.expander("🔍 Детали ошибки"):
                                st.code(traceback.format_exc())
            else:
                st.info("👆 Выберите минимум 2 модели для сравнения (можно выбрать модели разных типов)")
            
            # Показываем предыдущие результаты
            if st.session_state.combined_comparison_results is not None:
                with st.expander("📊 Предыдущие результаты совместного сравнения", expanded=False):
                    st.dataframe(st.session_state.combined_comparison_results, use_container_width=True)
            
            # Раздел для тестирования отдельных моделей
            st.markdown("---")
            st.markdown("### 🔍 Тестирование отдельной модели")
            
            # Выбор модели для тестирования
            all_models_list = []
            for model_type, models in models_by_type.items():
                all_models_list.extend([(m, model_type) for m in models])
            
            if all_models_list:
                model_options_single = [f"{name} ({type})" for name, type in all_models_list]
                selected_model_display = st.selectbox(
                    "Выберите модель для тестирования:",
                    options=model_options_single,
                    key="selected_model_single"
                )
                
                if selected_model_display:
                    selected_model_name = selected_model_display.split(' (')[0]
                    
                    # Поле для ввода текста
                    test_text = st.text_area(
                        "Введите текст для классификации:",
                        height=100,
                        key="test_text_input"
                    )
                    
                    if st.button("🔮 Классифицировать текст", key="classify_single_text"):
                        if not test_text.strip():
                            st.warning("⚠️ Введите текст для классификации")
                        else:
                            with st.spinner("Классифицирую текст..."):
                                try:
                                    result = loader.predict_text(
                                        model_name=selected_model_name,
                                        text=test_text,
                                        return_proba=True
                                    )
                                    
                                    st.success("✅ Классификация выполнена")
                                    
                                    col1, col2 = st.columns(2)
                                    
                                    with col1:
                                        st.markdown("**Предсказание:**")
                                        st.info(f"{result['prediction']}")
                                    
                                    with col2:
                                        st.markdown("**Тип задачи:**")
                                        st.info(f"{result['task_type']}")
                                    
                                    if result.get('probabilities'):
                                        st.markdown("**Вероятности:**")
                                        if isinstance(result['probabilities'], list):
                                            prob_df = pd.DataFrame({
                                                'Класс': range(len(result['probabilities'])),
                                                'Вероятность': result['probabilities']
                                            })
                                            st.dataframe(prob_df, use_container_width=True)
                                        else:
                                            st.info(f"{result['probabilities']:.4f}")
                                    
                                except Exception as e:
                                    st.error(f"❌ Ошибка при классификации: {e}")
                                    import traceback
                                    with st.expander("🔍 Детали ошибки"):
                                        st.code(traceback.format_exc())
    
    except ImportError as e:
        st.error(f"❌ Не удалось импортировать модуль load_trained_models: {e}")
        st.info("💡 Убедитесь, что файл load_trained_models.py находится в корневой директории проекта")
    except Exception as e:
        st.error(f"❌ Ошибка при работе с моделями: {e}")
        import traceback
        with st.expander("🔍 Детали ошибки"):
            st.code(traceback.format_exc())


def main():
    st.set_page_config(
        page_title="NLP Text Analyzer",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📊 NLP Анализатор текста")
    st.markdown("---")
    
    # Переключатель между страницами
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔤 Токенизация и нормализация", 
        "📊 Классические векторизаторы",
        "🔤 Эмбеддинги",
        "📊 Сравнительный анализ методов классификации"
    ])
    
    with tab1:
        page1_tokenization()
    
    with tab2:
        page2_vectorization()
    
    with tab3:
        page3_embeddings()
    
    with tab4:
        page4_classification_comparison()


if __name__ == "__main__":
    main()