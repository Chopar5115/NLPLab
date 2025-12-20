"""
Модуль для обучения различных архитектур нейронных сетей для классификации текстов
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path
import json
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import os

# Lazy import для transformers - загружается только при использовании DistilBERT
_TRANSFORMERS_AVAILABLE = False
try:
    from transformers import (
        DistilBertTokenizer, 
        DistilBertForSequenceClassification,
        DistilBertConfig,
        Trainer,
        TrainingArguments,
        EarlyStoppingCallback
    )
    _TRANSFORMERS_AVAILABLE = True
except (ImportError, ValueError) as e:
    # Игнорируем ошибки импорта transformers (например, проблемы с Keras 3)
    _TRANSFORMERS_AVAILABLE = False
    DistilBertTokenizer = None
    DistilBertForSequenceClassification = None
    DistilBertConfig = None
    Trainer = None
    TrainingArguments = None
    EarlyStoppingCallback = None


class TextDataset(Dataset):
    """Dataset для текстовых данных"""
    def __init__(self, texts, labels, tokenizer=None, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        if self.tokenizer:
            encoding = self.tokenizer(
                text,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                return_tensors='pt'
            )
            return {
                'input_ids': encoding['input_ids'].flatten(),
                'attention_mask': encoding['attention_mask'].flatten(),
                'labels': torch.tensor(label, dtype=torch.long)
            }
        else:
            return {
                'text': text,
                'labels': torch.tensor(label, dtype=torch.long)
            }


class MLP(nn.Module):
    """Многослойный персептрон на усредненных/суммированных эмбеддингах"""
    def __init__(self, input_dim, hidden_dims=[512, 256, 128], num_classes=2, dropout=0.3):
        super(MLP, self).__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class EmbeddingPoolingMLP(nn.Module):
    """
    MLP поверх pooled эмбеддингов токенов (mean/sum по последовательности).
    Это соответствует "MLP на усредненных/суммированных эмбеддингах", но эмбеддинги
    обучаются end-to-end (или могут быть подгружены как pretrained весами Embedding).
    """
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dims: List[int] = [512, 256],
        pooling: str = "mean",  # "mean" | "sum"
        num_classes: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ):
        super().__init__()
        if pooling not in ("mean", "sum"):
            raise ValueError("pooling must be 'mean' or 'sum'")

        self.pooling = pooling
        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)

        layers: List[nn.Module] = []
        prev_dim = embedding_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len) token ids
        emb = self.embedding(x)  # (batch, seq_len, emb_dim)
        mask = (x != self.padding_idx).float().unsqueeze(-1)  # (batch, seq_len, 1)
        emb = emb * mask
        summed = emb.sum(dim=1)  # (batch, emb_dim)
        if self.pooling == "sum":
            pooled = summed
        else:
            denom = mask.sum(dim=1).clamp(min=1.0)  # avoid division by zero
            pooled = summed / denom
        return self.network(pooled)


class TextCNN(nn.Module):
    """CNN для текста с 1D-свертками (архитектура Kim CNN)"""
    def __init__(self, vocab_size, embedding_dim=128, num_filters=100, 
                 filter_sizes=[3, 4, 5], num_classes=2, dropout=0.5):
        super(TextCNN, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x):
        # x shape: (batch, seq_len)
        x = self.embedding(x)  # (batch, seq_len, embedding_dim)
        x = x.permute(0, 2, 1)  # (batch, embedding_dim, seq_len)
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = torch.relu(conv(x))  # (batch, num_filters, conv_seq_len)
            pooled = torch.max_pool1d(conv_out, kernel_size=conv_out.size(2))  # (batch, num_filters, 1)
            conv_outputs.append(pooled.squeeze(2))  # (batch, num_filters)
        
        x = torch.cat(conv_outputs, dim=1)  # (batch, len(filter_sizes) * num_filters)
        x = self.dropout(x)
        x = self.fc(x)
        return x


class LSTMClassifier(nn.Module):
    """LSTM для учета долгосрочных зависимостей"""
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, 
                 num_layers=2, num_classes=2, dropout=0.3, bidirectional=False):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        self.bidirectional = bidirectional
        hidden_size = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.embedding(x)  # (batch, seq_len, embedding_dim)
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Используем последний скрытый слой
        if self.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        
        hidden = self.dropout(hidden)
        output = self.fc(hidden)
        return output


class GRUClassifier(nn.Module):
    """GRU для учета долгосрочных зависимостей"""
    def __init__(self, vocab_size, embedding_dim=128, hidden_dim=256, 
                 num_layers=2, num_classes=2, dropout=0.3, bidirectional=False):
        super(GRUClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.gru = nn.GRU(
            embedding_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        self.bidirectional = bidirectional
        hidden_size = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(hidden_size, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.embedding(x)  # (batch, seq_len, embedding_dim)
        gru_out, hidden = self.gru(x)
        
        # Используем последний скрытый слой
        if self.bidirectional:
            hidden = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            hidden = hidden[-1]
        
        hidden = self.dropout(hidden)
        output = self.fc(hidden)
        return output


class CNNLSTMClassifier(nn.Module):
    """Гибридная архитектура: CNN + LSTM"""
    def __init__(self, vocab_size, embedding_dim=128, num_filters=100,
                 filter_sizes=[3, 4, 5], lstm_hidden=256, num_layers=2,
                 num_classes=2, dropout=0.3):
        super(CNNLSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # CNN часть
        self.convs = nn.ModuleList([
            nn.Conv1d(embedding_dim, num_filters, kernel_size=fs)
            for fs in filter_sizes
        ])
        
        # LSTM часть
        self.lstm = nn.LSTM(
            len(filter_sizes) * num_filters,
            lstm_hidden,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Linear(lstm_hidden, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.embedding(x)  # (batch, seq_len, embedding_dim)
        x = x.permute(0, 2, 1)  # (batch, embedding_dim, seq_len)
        
        # CNN
        conv_outputs = []
        for conv in self.convs:
            conv_out = torch.relu(conv(x))  # (batch, num_filters, conv_seq_len)
            conv_outputs.append(conv_out)
        
        # Объединяем выходы CNN
        x = torch.cat(conv_outputs, dim=1)  # (batch, len(filter_sizes) * num_filters, seq_len)
        x = x.permute(0, 2, 1)  # (batch, seq_len, len(filter_sizes) * num_filters)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(x)
        hidden = hidden[-1]  # Используем последний скрытый слой
        hidden = self.dropout(hidden)
        output = self.fc(hidden)
        return output


class BiRNNAttentionClassifier(nn.Module):
    """BiRNN + Attention с mask по PAD-токенам."""
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        num_classes: int = 1,
        dropout: float = 0.3,
        rnn_type: str = "lstm",  # "lstm" | "gru"
        padding_idx: int = 0,
    ):
        super().__init__()
        if rnn_type not in ("lstm", "gru"):
            raise ValueError("rnn_type must be 'lstm' or 'gru'")

        self.padding_idx = padding_idx
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.dropout = nn.Dropout(dropout)

        rnn_cls = nn.LSTM if rnn_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq_len, embedding_dim)
        rnn_out, _ = self.rnn(emb)  # (batch, seq_len, hidden_dim*2)

        # attention scores
        scores = self.attn(rnn_out).squeeze(-1)  # (batch, seq_len)
        mask = (x != self.padding_idx)  # (batch, seq_len) bool
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)  # (batch, seq_len)

        context = torch.sum(rnn_out * weights.unsqueeze(-1), dim=1)  # (batch, hidden_dim*2)
        context = self.dropout(context)
        return self.fc(context)


class NeuralModelTrainer:
    """Класс для обучения нейронных сетей"""
    
    def __init__(self, device=None):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)

    @staticmethod
    def _infer_task_type(y: Any) -> str:
        """Определяет тип задачи по форме y."""
        if isinstance(y, np.ndarray) and y.ndim == 2:
            return "multilabel"
        try:
            unique = np.unique(y)
            if len(unique) == 2:
                return "binary"
        except Exception:
            pass
        return "multiclass"

    @staticmethod
    def _compute_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray],
        task_type: str,
    ) -> Dict[str, Any]:
        """Метрики под binary/multiclass/multilabel (устойчиво к ошибкам ROC-AUC)."""
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            roc_auc_score,
            hamming_loss,
            jaccard_score,
            zero_one_loss,
        )

        metrics: Dict[str, Any] = {}
        if task_type == "binary":
            metrics["accuracy"] = accuracy_score(y_true, y_pred)
            metrics["precision"] = precision_score(y_true, y_pred, average="binary", zero_division=0)
            metrics["recall"] = recall_score(y_true, y_pred, average="binary", zero_division=0)
            metrics["f1"] = f1_score(y_true, y_pred, average="binary", zero_division=0)
            if y_pred_proba is not None:
                try:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba)
                except Exception:
                    metrics["roc_auc"] = None
            return metrics

        if task_type == "multilabel":
            # y_true/y_pred: (n_samples, n_labels)
            metrics["subset_accuracy"] = accuracy_score(y_true, y_pred)  # exact match
            metrics["hamming_loss"] = hamming_loss(y_true, y_pred)
            try:
                metrics["jaccard_micro"] = jaccard_score(y_true, y_pred, average="micro", zero_division=0)
                metrics["jaccard_macro"] = jaccard_score(y_true, y_pred, average="macro", zero_division=0)
            except Exception:
                metrics["jaccard_micro"] = None
                metrics["jaccard_macro"] = None
            metrics["zero_one_loss"] = zero_one_loss(y_true, y_pred)
            metrics["precision_micro"] = precision_score(y_true, y_pred, average="micro", zero_division=0)
            metrics["recall_micro"] = recall_score(y_true, y_pred, average="micro", zero_division=0)
            metrics["f1_micro"] = f1_score(y_true, y_pred, average="micro", zero_division=0)
            metrics["precision_macro"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
            metrics["recall_macro"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
            metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
            if y_pred_proba is not None:
                try:
                    metrics["roc_auc_macro"] = roc_auc_score(y_true, y_pred_proba, average="macro")
                except Exception:
                    metrics["roc_auc_macro"] = None
            return metrics

        # multiclass
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision_weighted"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["recall_weighted"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
        metrics["f1_micro"] = f1_score(y_true, y_pred, average="micro", zero_division=0)
        if y_pred_proba is not None:
            try:
                n_classes = y_pred_proba.shape[1]
                if n_classes == 2:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba[:, 1])
                else:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="weighted")
            except Exception:
                metrics["roc_auc"] = None
        return metrics
    
    def create_vocab(self, texts, max_vocab_size=10000):
        """Создает словарь из текстов"""
        word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        word_counts = {}
        
        for text in texts:
            words = str(text).lower().split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
        
        # Сортируем по частоте и берем топ слов
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        for word, count in sorted_words[:max_vocab_size-2]:
            if word not in word_to_idx:
                word_to_idx[word] = len(word_to_idx)
        
        return word_to_idx
    
    def texts_to_sequences(self, texts, word_to_idx, max_length=512):
        """Преобразует тексты в последовательности индексов"""
        sequences = []
        for text in texts:
            words = str(text).lower().split()
            seq = [word_to_idx.get(word, word_to_idx['<UNK>']) for word in words[:max_length]]
            # Padding
            if len(seq) < max_length:
                seq.extend([word_to_idx['<PAD>']] * (max_length - len(seq)))
            sequences.append(seq)
        return np.array(sequences)
    
    def train_model(self, model, X_train, y_train, X_val, y_val, 
                   epochs=10, batch_size=32, learning_rate=0.001, 
                   model_name="model", patience=3,
                   task_type: Optional[str] = None,
                   threshold: float = 0.5,
                   word_to_idx: Optional[Dict[str, int]] = None,
                   vocab_size: Optional[int] = None,
                   config: Optional[Dict[str, Any]] = None,
                   monitor: Optional[str] = None):
        """Обучает модель"""
        model = model.to(self.device)
        
        # Определяем тип данных: MLP использует Float, остальные (CNN/LSTM/GRU) используют Long
        is_mlp = isinstance(model, MLP)
        input_dtype = torch.float32 if is_mlp else torch.long
        
        # Преобразуем данные в нужный тип (обрабатываем sparse матрицы)
        try:
            from scipy.sparse import issparse
            if issparse(X_train):
                X_train = X_train.toarray()
            if issparse(X_val):
                X_val = X_val.toarray()
        except ImportError:
            pass
        
        if isinstance(X_train, np.ndarray):
            X_train_tensor = torch.from_numpy(X_train).to(input_dtype)
        else:
            X_train_tensor = torch.tensor(X_train, dtype=input_dtype)
        
        if isinstance(X_val, np.ndarray):
            X_val_tensor = torch.from_numpy(X_val).to(input_dtype)
        else:
            X_val_tensor = torch.tensor(X_val, dtype=input_dtype)
        
        # Тип задачи
        task_type = task_type or self._infer_task_type(y_train)

        # labels tensor
        if task_type == "multilabel":
            y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
            y_val_tensor = torch.tensor(y_val, dtype=torch.float32)
        elif task_type == "binary":
            y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
            y_val_tensor = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
        else:
            y_train_tensor = torch.LongTensor(y_train)
            y_val_tensor = torch.LongTensor(y_val)

        # Создаем DataLoader
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = torch.utils.data.TensorDataset(X_val_tensor, y_val_tensor)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Loss и optimizer
        if task_type in ("binary", "multilabel"):
            criterion = nn.BCEWithLogitsLoss()
        else:
            criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Мониторинг: по умолчанию accuracy для multiclass, f1 для binary, f1_micro для multilabel
        if monitor is None:
            # Для multiclass чаще полезнее f1_weighted (особенно при дисбалансе классов),
            # для binary — f1, для multilabel — f1_micro.
            monitor = "f1_weighted" if task_type == "multiclass" else ("f1" if task_type == "binary" else "f1_micro")

        best_val_score = -1.0
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], f'val_{monitor}': []}
        
        for epoch in range(epochs):
            # Training
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            # Validation
            model.eval()
            val_loss = 0
            all_y_true = []
            all_y_pred = []
            all_y_proba = []
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()

                    if task_type == "multiclass":
                        probs = torch.softmax(outputs, dim=1)
                        predicted = torch.argmax(probs, dim=1)
                        all_y_true.append(batch_y.detach().cpu().numpy())
                        all_y_pred.append(predicted.detach().cpu().numpy())
                        all_y_proba.append(probs.detach().cpu().numpy())
                    else:
                        probs = torch.sigmoid(outputs)
                        predicted = (probs >= threshold).to(torch.int32)
                        if task_type == "binary":
                            all_y_true.append(batch_y.detach().cpu().numpy().reshape(-1))
                            all_y_pred.append(predicted.detach().cpu().numpy().reshape(-1))
                            all_y_proba.append(probs.detach().cpu().numpy().reshape(-1))
                        else:
                            all_y_true.append(batch_y.detach().cpu().numpy())
                            all_y_pred.append(predicted.detach().cpu().numpy())
                            all_y_proba.append(probs.detach().cpu().numpy())

            y_true_np = np.concatenate(all_y_true, axis=0) if all_y_true else np.array([])
            y_pred_np = np.concatenate(all_y_pred, axis=0) if all_y_pred else np.array([])
            y_proba_np = np.concatenate(all_y_proba, axis=0) if all_y_proba else None

            metrics = self._compute_metrics(y_true_np, y_pred_np, y_proba_np, task_type=task_type)
            val_score = float(metrics.get(monitor, metrics.get(f"{monitor}_micro", -1.0)) or -1.0)
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history[f'val_{monitor}'].append(val_score)
            
            # Early stopping
            if val_score > best_val_score:
                best_val_score = val_score
                patience_counter = 0
                # Сохраняем лучшую модель
                if task_type == "multilabel":
                    num_classes = int(y_train.shape[1])
                elif task_type == "binary":
                    num_classes = 1
                else:
                    num_classes = int(len(np.unique(y_train)))

                save_config = dict(config or {})
                save_config.update({"task_type": task_type, "threshold": threshold, "monitor": monitor})
                self.save_model(
                    model,
                    model_name,
                    word_to_idx=word_to_idx,
                    vocab_size=vocab_size,
                    num_classes=num_classes,
                    history=history,
                    config=save_config,
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break
        
        return model, history
    
    def save_model(self, model, model_name, word_to_idx=None, vocab_size=None, 
                   num_classes=2, history=None, config=None):
        """Сохраняет модель и метаданные"""
        model_path = self.models_dir / f"{model_name}.pth"
        metadata_path = self.models_dir / f"{model_name}_metadata.json"
        
        # Сохраняем веса модели
        torch.save(model.state_dict(), model_path)
        
        # Сохраняем метаданные
        metadata = {
            'model_name': model_name,
            'model_type': type(model).__name__,
            'num_classes': num_classes,
            'vocab_size': vocab_size,
            'word_to_idx': word_to_idx,
            'history': history,
            'config': config
        }
        
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        return model_path, metadata_path
    
    def load_model(self, model_name, model_class, **model_kwargs):
        """Загружает модель из файла"""
        model_path = self.models_dir / f"{model_name}.pth"
        metadata_path = self.models_dir / f"{model_name}_metadata.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Модель {model_name} не найдена")
        
        # Загружаем метаданные
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # Создаем модель
        if 'vocab_size' in metadata and metadata['vocab_size']:
            model_kwargs['vocab_size'] = metadata['vocab_size']
        if 'num_classes' in metadata:
            model_kwargs['num_classes'] = metadata['num_classes']
        
        model = model_class(**model_kwargs)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()
        
        return model, metadata
    
    def predict(self, model, X, batch_size=32, task_type: Optional[str] = None, threshold: float = 0.5):
        """Предсказывает метки для данных (binary/multiclass/multilabel)."""
        model.eval()
        predictions = []
        
        # Определяем тип данных: MLP использует Float, остальные (CNN/LSTM/GRU) используют Long
        is_mlp = isinstance(model, MLP)
        input_dtype = torch.float32 if is_mlp else torch.long
        
        # Преобразуем данные в нужный тип (обрабатываем sparse матрицы)
        try:
            from scipy.sparse import issparse
            if issparse(X):
                X = X.toarray()
        except ImportError:
            pass
        
        if isinstance(X, np.ndarray):
            X_tensor = torch.from_numpy(X).to(input_dtype)
        else:
            X_tensor = torch.tensor(X, dtype=input_dtype)
        
        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch_X, in loader:
                batch_X = batch_X.to(self.device)
                outputs = model(batch_X)
                if task_type == "multiclass":
                    predicted = torch.argmax(outputs, dim=1)
                    predictions.append(predicted.detach().cpu().numpy())
                elif task_type == "multilabel":
                    probs = torch.sigmoid(outputs)
                    predicted = (probs >= threshold).to(torch.int32)
                    predictions.append(predicted.detach().cpu().numpy())
                elif task_type == "binary":
                    probs = torch.sigmoid(outputs).view(-1)
                    predicted = (probs >= threshold).to(torch.int32)
                    predictions.append(predicted.detach().cpu().numpy())
                else:
                    # fallback эвристика
                    if outputs.dim() == 2 and outputs.size(1) == 1:
                        probs = torch.sigmoid(outputs).view(-1)
                        predicted = (probs >= threshold).to(torch.int32)
                        predictions.append(predicted.detach().cpu().numpy())
                    else:
                        predicted = torch.argmax(outputs, dim=1)
                        predictions.append(predicted.detach().cpu().numpy())
        
        if not predictions:
            return np.array([])
        return np.concatenate(predictions, axis=0)
    
    def predict_proba(self, model, X, batch_size=32, task_type: Optional[str] = None):
        """Предсказывает вероятности (multiclass=softmax, binary/multilabel=sigmoid)."""
        model.eval()
        probabilities = []
        
        # Определяем тип данных: MLP использует Float, остальные (CNN/LSTM/GRU) используют Long
        is_mlp = isinstance(model, MLP)
        input_dtype = torch.float32 if is_mlp else torch.long
        
        # Преобразуем данные в нужный тип (обрабатываем sparse матрицы)
        try:
            from scipy.sparse import issparse
            if issparse(X):
                X = X.toarray()
        except ImportError:
            pass
        
        if isinstance(X, np.ndarray):
            X_tensor = torch.from_numpy(X).to(input_dtype)
        else:
            X_tensor = torch.tensor(X, dtype=input_dtype)
        
        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch_X, in loader:
                batch_X = batch_X.to(self.device)
                outputs = model(batch_X)
                if task_type == "multiclass":
                    probs = torch.softmax(outputs, dim=1)
                    probabilities.append(probs.detach().cpu().numpy())
                elif task_type == "multilabel":
                    probs = torch.sigmoid(outputs)
                    probabilities.append(probs.detach().cpu().numpy())
                elif task_type == "binary":
                    probs = torch.sigmoid(outputs).view(-1)
                    probabilities.append(probs.detach().cpu().numpy())
                else:
                    # fallback эвристика
                    if outputs.dim() == 2 and outputs.size(1) == 1:
                        probs = torch.sigmoid(outputs).view(-1)
                        probabilities.append(probs.detach().cpu().numpy())
                    else:
                        probs = torch.softmax(outputs, dim=1)
                        probabilities.append(probs.detach().cpu().numpy())
        
        if not probabilities:
            return np.array([])
        return np.concatenate(probabilities, axis=0)


class DistilBERTTrainer:
    """Класс для обучения и fine-tuning DistilBERT"""
    
    def __init__(self, model_name="distilbert-base-multilingual-cased", device=None):
        if not _TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "Transformers не доступен. Возможные причины:\n"
                "1. Установите tf-keras: pip install tf-keras\n"
                "2. Или обновите transformers: pip install --upgrade transformers\n"
                "3. Или используйте только PyTorch модели (MLP, CNN, LSTM, GRU)"
            )
        self.model_name = model_name
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)
        self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    
    def train_model(self, texts, labels, epochs=3, batch_size=16, learning_rate=2e-5,
                   model_name="distilbert", validation_split=0.2, patience=3):
        """Обучает DistilBERT модель"""
        from sklearn.model_selection import train_test_split
        
        # Разделяем на train/val
        X_train, X_val, y_train, y_val = train_test_split(
            texts, labels, test_size=validation_split, random_state=42
        )
        
        # Создаем datasets
        train_dataset = TextDataset(X_train, y_train, self.tokenizer)
        val_dataset = TextDataset(X_val, y_val, self.tokenizer)
        
        # Загружаем модель
        num_labels = len(np.unique(labels))
        config = DistilBertConfig.from_pretrained(self.model_name, num_labels=num_labels)
        model = DistilBertForSequenceClassification.from_pretrained(
            self.model_name, config=config
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.models_dir / f"{model_name}_checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            logging_dir=str(self.models_dir / f"{model_name}_logs"),
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            greater_is_better=True,
        )
        
        # Метрики
        def compute_metrics(eval_pred):
            predictions, labels = eval_pred
            predictions = np.argmax(predictions, axis=1)
            return {
                'accuracy': accuracy_score(labels, predictions),
                'f1': f1_score(labels, predictions, average='weighted'),
                'precision': precision_score(labels, predictions, average='weighted'),
                'recall': recall_score(labels, predictions, average='weighted')
            }
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)]
        )
        
        # Обучение
        trainer.train()
        
        # Сохраняем модель
        model_path = self.models_dir / f"{model_name}"
        model.save_pretrained(str(model_path))
        self.tokenizer.save_pretrained(str(model_path))
        
        # Оцениваем на валидации
        eval_results = trainer.evaluate()
        
        return model, eval_results
    
    def load_model(self, model_name):
        """Загружает обученную модель"""
        model_path = self.models_dir / model_name
        if not model_path.exists():
            raise FileNotFoundError(f"Модель {model_name} не найдена")
        
        model = DistilBertForSequenceClassification.from_pretrained(str(model_path))
        tokenizer = DistilBertTokenizer.from_pretrained(str(model_path))
        
        return model, tokenizer
    
    def predict(self, model, tokenizer, texts, batch_size=16):
        """Предсказывает классы"""
        model.eval()
        predictions = []
        
        dataset = TextDataset(texts, [0] * len(texts), tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                _, predicted = torch.max(outputs.logits, 1)
                predictions.extend(predicted.cpu().numpy())
        
        return np.array(predictions)
    
    def predict_proba(self, model, tokenizer, texts, batch_size=16):
        """Предсказывает вероятности"""
        model.eval()
        probabilities = []
        
        dataset = TextDataset(texts, [0] * len(texts), tokenizer)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        with torch.no_grad():
            for batch in loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=1)
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(probabilities)

