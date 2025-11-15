"""
Примеры использования обученных моделей эмбеддингов
"""

import logging
from gensim.models import Word2Vec, FastText, Doc2Vec
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cosine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class EmbeddingsDemo:
    """Класс для демонстрации работы с эмбеддингами"""
    
    def __init__(self, models_dir: str = "embeddings_output/models"):
        self.models_dir = Path(models_dir)
        self.models = {}
    
    def load_model(self, model_path: str, model_type: str):
        """Загружает модель"""
        if model_type == 'Word2Vec':
            return Word2Vec.load(model_path)
        elif model_type == 'FastText':
            return FastText.load(model_path)
        elif model_type == 'Doc2Vec':
            return Doc2Vec.load(model_path)
        else:
            raise ValueError(f"Неизвестный тип модели: {model_type}")
    
    def demo_word2vec(self, model_path: str):
        """Демонстрация Word2Vec"""
        logging.info("\n" + "="*80)
        logging.info("ДЕМОНСТРАЦИЯ WORD2VEC")
        logging.info("="*80)
        
        model = self.load_model(model_path, 'Word2Vec')
        wv = model.wv
        
        # 1. Получение вектора слова
        logging.info("\n1. Получение вектора слова:")
        word = 'россия'
        if word in wv:
            vector = wv[word]
            logging.info(f"   Вектор слова '{word}': размерность {len(vector)}")
            logging.info(f"   Первые 10 компонент: {vector[:10]}")
        
        # 2. Поиск похожих слов
        logging.info("\n2. Поиск похожих слов:")
        for word in ['россия', 'президент', 'экономика']:
            if word in wv:
                similar = wv.most_similar(word, topn=5)
                logging.info(f"   Похожие на '{word}':")
                for similar_word, score in similar:
                    logging.info(f"      {similar_word}: {score:.4f}")
        
        # 3. Аналогии
        logging.info("\n3. Решение аналогий:")
        analogies = [
            ('москва', 'россия', 'париж'),  # москва:россия = париж:?
            ('мужчина', 'король', 'женщина'),  # мужчина:король = женщина:?
        ]
        
        for word1, word2, word3 in analogies:
            try:
                result = wv.most_similar(positive=[word2, word3], negative=[word1], topn=3)
                logging.info(f"   {word1}:{word2} = {word3}:?")
                for word, score in result:
                    logging.info(f"      {word}: {score:.4f}")
            except:
                logging.info(f"   {word1}:{word2} = {word3}:? - не удалось решить")
        
        # 4. Вычисление сходства
        logging.info("\n4. Вычисление сходства слов:")
        pairs = [
            ('россия', 'москва'),
            ('президент', 'власть'),
            ('экономика', 'финансы'),
            ('война', 'мир')
        ]
        
        for word1, word2 in pairs:
            try:
                similarity = wv.similarity(word1, word2)
                logging.info(f"   Сходство '{word1}' и '{word2}': {similarity:.4f}")
            except:
                pass
        
        # 5. Необычное слово (odd one out)
        logging.info("\n5. Поиск лишнего слова:")
        word_groups = [
            ['москва', 'париж', 'лондон', 'компьютер'],
            ['президент', 'министр', 'депутат', 'яблоко'],
        ]
        
        for group in word_groups:
            try:
                # Фильтруем только существующие слова
                valid_group = [w for w in group if w in wv]
                if len(valid_group) >= 3:
                    odd = wv.doesnt_match(valid_group)
                    logging.info(f"   Группа: {valid_group}")
                    logging.info(f"   Лишнее слово: {odd}")
            except:
                pass
    
    def demo_fasttext(self, model_path: str):
        """Демонстрация FastText"""
        logging.info("\n" + "="*80)
        logging.info("ДЕМОНСТРАЦИЯ FASTTEXT")
        logging.info("="*80)
        
        model = self.load_model(model_path, 'FastText')
        wv = model.wv
        
        # 1. Работа с OOV словами (главное преимущество FastText)
        logging.info("\n1. Работа с out-of-vocabulary (OOV) словами:")
        
        # Обычное слово
        word_normal = 'россия'
        if word_normal in wv:
            logging.info(f"   ✓ '{word_normal}' есть в словаре")
        
        # Несуществующее, но похожее слово
        oov_words = ['российский', 'экономический', 'президентский']
        for word_oov in oov_words:
            try:
                vector = wv[word_oov]  # FastText может получить вектор для OOV слова
                logging.info(f"   ✓ Вектор для OOV слова '{word_oov}': размерность {len(vector)}")
                
                # Находим похожие слова
                similar = wv.most_similar(word_oov, topn=3)
                logging.info(f"     Похожие: {[w for w, _ in similar]}")
            except:
                logging.info(f"   ✗ Не удалось получить вектор для '{word_oov}'")
        
        # 2. Морфологические вариации
        logging.info("\n2. Морфологические вариации:")
        word_groups = [
            ['работа', 'работать', 'работник'],
            ['писать', 'письмо', 'писатель'],
        ]
        
        for group in word_groups:
            logging.info(f"   Группа: {group}")
            vectors = []
            for word in group:
                try:
                    vec = wv[word]
                    vectors.append(vec)
                except:
                    pass
            
            if len(vectors) >= 2:
                # Вычисляем попарное сходство
                similarities = []
                for i in range(len(vectors)):
                    for j in range(i + 1, len(vectors)):
                        sim = 1 - cosine(vectors[i], vectors[j])
                        similarities.append(sim)
                
                avg_sim = np.mean(similarities)
                logging.info(f"   Среднее сходство: {avg_sim:.4f}")
        
        # 3. Опечатки и редкие формы
        logging.info("\n3. Устойчивость к опечаткам:")
        word_pairs = [
            ('россия', 'расия'),  # опечатка
            ('президент', 'презедент'),
        ]
        
        for word_correct, word_typo in word_pairs:
            try:
                vec_correct = wv[word_correct]
                vec_typo = wv[word_typo]
                sim = 1 - cosine(vec_correct, vec_typo)
                logging.info(f"   Сходство '{word_correct}' и '{word_typo}': {sim:.4f}")
            except:
                pass
    
    def demo_doc2vec(self, model_path: str):
        """Демонстрация Doc2Vec"""
        logging.info("\n" + "="*80)
        logging.info("ДЕМОНСТРАЦИЯ DOC2VEC")
        logging.info("="*80)
        
        model = self.load_model(model_path, 'Doc2Vec')
        
        # 1. Получение вектора существующего документа
        logging.info("\n1. Векторы обученных документов:")
        for doc_id in range(min(3, len(model.dv))):
            vector = model.dv[doc_id]
            logging.info(f"   Документ {doc_id}: размерность {len(vector)}")
        
        # 2. Инференс для новых документов
        logging.info("\n2. Инференс для новых текстов:")
        new_texts = [
            "президент россии владимир путин подписал указ о развитии экономики страны",
            "министр обороны провел встречу с командованием вооруженных сил",
            "в москве состоялась выставка современного искусства",
        ]
        
        new_vectors = []
        for i, text in enumerate(new_texts):
            words = text.lower().split()
            vector = model.infer_vector(words)
            new_vectors.append(vector)
            logging.info(f"   Текст {i+1}: {text[:60]}...")
            logging.info(f"   Вектор: размерность {len(vector)}")
        
        # 3. Поиск похожих документов
        logging.info("\n3. Поиск похожих документов:")
        for i, (text, vector) in enumerate(zip(new_texts, new_vectors)):
            logging.info(f"   Запрос: {text[:60]}...")
            similar_docs = model.dv.most_similar([vector], topn=3)
            logging.info(f"   Похожие документы:")
            for doc_id, score in similar_docs:
                logging.info(f"      Документ {doc_id}: {score:.4f}")
        
        # 4. Сходство между новыми документами
        logging.info("\n4. Сходство между новыми текстами:")
        for i in range(len(new_vectors)):
            for j in range(i + 1, len(new_vectors)):
                sim = 1 - cosine(new_vectors[i], new_vectors[j])
                logging.info(f"   Текст {i+1} <-> Текст {j+1}: {sim:.4f}")
        
        # 5. Кластеризация документов
        logging.info("\n5. Пример кластеризации:")
        from sklearn.cluster import KMeans
        
        # Берем первые 100 документов
        n_docs = min(100, len(model.dv))
        doc_vectors = np.array([model.dv[i] for i in range(n_docs)])
        
        # Кластеризуем на 5 кластеров
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(doc_vectors)
        
        # Показываем распределение по кластерам
        from collections import Counter
        cluster_counts = Counter(clusters)
        logging.info(f"   Распределение по кластерам:")
        for cluster_id, count in sorted(cluster_counts.items()):
            logging.info(f"      Кластер {cluster_id}: {count} документов")


def main():
    """Главная функция"""
    logging.info("="*80)
    logging.info("ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ ОБУЧЕННЫХ МОДЕЛЕЙ")
    logging.info("="*80)
    
    demo = EmbeddingsDemo()
    models_dir = Path("embeddings_output/models")
    
    # Проверяем наличие моделей
    if not models_dir.exists():
        logging.error(f"Директория {models_dir} не найдена!")
        logging.error("Сначала обучите модели: python train_embeddings_experiments.py")
        return
    
    # Ищем модели
    model_files = list(models_dir.glob("*.model"))
    
    if not model_files:
        logging.error("Обученные модели не найдены!")
        logging.error("Сначала обучите модели: python train_embeddings_experiments.py")
        return
    
    logging.info(f"Найдено {len(model_files)} моделей")
    
    # Ищем по одной модели каждого типа
    w2v_model = None
    ft_model = None
    d2v_model = None
    
    for model_path in model_files:
        model_name = model_path.stem
        if 'Word2Vec' in model_name and not w2v_model:
            w2v_model = model_path
        elif 'FastText' in model_name and not ft_model:
            ft_model = model_path
        elif 'Doc2Vec' in model_name and not d2v_model:
            d2v_model = model_path
    
    # Демонстрация Word2Vec
    if w2v_model:
        logging.info(f"\nИспользуем модель: {w2v_model.name}")
        try:
            demo.demo_word2vec(str(w2v_model))
        except Exception as e:
            logging.error(f"Ошибка при демонстрации Word2Vec: {e}")
    else:
        logging.warning("Модель Word2Vec не найдена")
    
    # Демонстрация FastText
    if ft_model:
        logging.info(f"\nИспользуем модель: {ft_model.name}")
        try:
            demo.demo_fasttext(str(ft_model))
        except Exception as e:
            logging.error(f"Ошибка при демонстрации FastText: {e}")
    else:
        logging.warning("Модель FastText не найдена")
    
    # Демонстрация Doc2Vec
    if d2v_model:
        logging.info(f"\nИспользуем модель: {d2v_model.name}")
        try:
            demo.demo_doc2vec(str(d2v_model))
        except Exception as e:
            logging.error(f"Ошибка при демонстрации Doc2Vec: {e}")
    else:
        logging.warning("Модель Doc2Vec не найдена")
    
    logging.info("\n" + "="*80)
    logging.info("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    logging.info("="*80)


if __name__ == "__main__":
    main()

