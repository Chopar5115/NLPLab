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
            
            if st.button("🔄 Загрузить модель", use_container_width=True, key="load_model_btn"):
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
    tab1, tab2, tab3 = st.tabs([
        "🔤 Токенизация и нормализация", 
        "📊 Классические векторизаторы",
        "🔤 Эмбеддинги"
    ])
    
    with tab1:
        page1_tokenization()
    
    with tab2:
        page2_vectorization()
    
    with tab3:
        page3_embeddings()


if __name__ == "__main__":
    main()