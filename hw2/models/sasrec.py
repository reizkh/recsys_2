"""SASRec для последовательностей положительных взаимодействий (семинар 11 курса).

Архитектура и схема обучения адаптированы из `seminars/11_transformers/models.py`
репозитория girafe-ai/recsys (ветка 26f): одно-головое внимание с маской будущего,
сдвинутые цели и бинарная кросс-энтропия со случайными негативами.
"""

import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import config


class SASRecBlock(nn.Module):
    def __init__(self, hidden_dim, dropout):
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.key = nn.Linear(hidden_dim, hidden_dim)
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.attention_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, padding_mask):
        normalized = self.attention_norm(x)
        q, k, v = self.query(normalized), self.key(x), self.value(x)
        scores = q @ k.transpose(-1, -2) / math.sqrt(x.size(-1))
        future = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).triu(1)
        blocked = future[None] | padding_mask[:, None, :]
        scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
        weights = self.attention_dropout(scores.softmax(dim=-1))
        attended = (weights @ v).masked_fill(padding_mask[:, :, None], 0)
        x = normalized + attended
        normalized = self.ffn_norm(x)
        x = normalized + self.ffn(normalized)
        return x.masked_fill(padding_mask[:, :, None], 0)


class SASRec(nn.Module):
    def __init__(self, num_items, max_history=None, hidden_dim=None, num_layers=None, dropout=0.2):
        super().__init__()
        max_history = max_history or config.SASREC_MAX_HISTORY
        hidden_dim = hidden_dim or config.SASREC_DIM
        num_layers = num_layers or config.SASREC_LAYERS
        self.num_items = num_items
        self.max_history = max_history
        self.item_embedding = nn.Embedding(num_items + 1, hidden_dim, padding_idx=0)
        self.position_embedding = nn.Embedding(max_history, hidden_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([SASRecBlock(hidden_dim, dropout) for _ in range(num_layers)])
        self.output_norm = nn.LayerNorm(hidden_dim, eps=1e-8)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.xavier_uniform_(module.weight)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.item_embedding.weight[0].zero_()

    def forward(self, input_ids):
        length = input_ids.size(1)
        positions = torch.arange(self.max_history - length, self.max_history, device=input_ids.device)
        padding_mask = input_ids == 0
        x = self.item_embedding(input_ids) * math.sqrt(self.item_embedding.embedding_dim)
        x = self.input_dropout(x + self.position_embedding(positions))
        x = x.masked_fill(padding_mask[:, :, None], 0)
        for block in self.blocks:
            x = block(x, padding_mask)
        return self.output_norm(x).masked_fill(padding_mask[:, :, None], 0)

    def item_logits(self, hidden):
        logits = F.linear(hidden, self.item_embedding.weight)
        logits[..., 0] = -torch.inf
        return logits

    def loss(self, input_ids, targets, negatives):
        selected = targets > 0
        hidden = self(input_ids)[selected]
        positive_scores = (hidden * self.item_embedding(targets[selected])).sum(dim=-1)
        negative_scores = (hidden[:, None, :] * self.item_embedding(negatives[selected])).sum(dim=-1)
        return (F.softplus(-positive_scores) + F.softplus(negative_scores).mean(dim=-1)).mean()


def build_sequences(data, min_items=2):
    """Положительные объекты истории пользователя в порядке появления в архиве."""
    by_user = {}
    keep = (data["split"] == 0) & (data["rating"] == 1)
    for user, item in zip(data["user_idx"][keep], data["item_idx"][keep]):
        by_user.setdefault(int(user), []).append(int(item))
    sequences = {user: np.asarray(items, dtype=np.int64) for user, items in by_user.items()}
    return {user: seq for user, seq in sequences.items() if len(seq) >= min_items}


def _pad_left(sequences):
    length = max(len(seq) for seq in sequences)
    batch = np.zeros((len(sequences), length), dtype=np.int64)
    for row, seq in enumerate(sequences):
        batch[row, length - len(seq):] = seq + 1
    return batch


def _training_batches(sequences, batch_size, rng, negative_pool, negative_count):
    order = rng.permutation(len(sequences))
    for start in range(0, len(order), batch_size):
        chunk = [sequences[index] for index in order[start:start + batch_size]]
        inputs, targets, negatives = [], [], []
        for seq in chunk:
            seq = seq[-config.SASREC_MAX_HISTORY:]
            inputs.append(seq[:-1])
            targets.append(seq[1:])
        padded_inputs = _pad_left(inputs)
        padded_targets = np.zeros_like(padded_inputs)
        negative_rows = np.zeros((*padded_inputs.shape, negative_count), dtype=np.int64)
        for row, (target, input_row) in enumerate(zip(targets, inputs)):
            offset = padded_inputs.shape[1] - len(target)
            padded_targets[row, offset:] = target + 1
            negatives_draw = rng.choice(negative_pool, size=(len(target), negative_count))
            negative_rows[row, offset:] = negatives_draw + 1
        yield (
            torch.from_numpy(padded_inputs),
            torch.from_numpy(padded_targets),
            torch.from_numpy(negative_rows),
        )


@torch.inference_mode()
def _validate(model, validation_sequences, k=10):
    model.eval()
    hits, ndcg, count = 0.0, 0.0, 0
    items = list(validation_sequences.items())
    for start in range(0, len(items), 128):
        batch = items[start:start + 128]
        histories, targets = [], []
        for _, seq in batch:
            histories.append(seq[:-1][-config.SASREC_MAX_HISTORY:])
            targets.append(seq[-1])
        inputs = torch.from_numpy(_pad_left(histories))
        logits = model.item_logits(model(inputs)[:, -1])
        top = logits.topk(k, dim=1).indices
        target_tensor = torch.tensor(targets) + 1
        matches = top == target_tensor[:, None]
        hits += float(matches.any(dim=1).sum())
        discounts = torch.log2(torch.arange(k) + 2)
        ndcg += float((matches / discounts).sum())
        count += len(batch)
    return hits / count, ndcg / count


def train_sasrec(data, epochs=None, seed=None, verbose=True):
    """Обучает SASRec на исторической части и возвращает эмбеддинги объектов."""
    epochs = epochs or config.SASREC_EPOCHS
    seed = config.SEED if seed is None else seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(12)
    rng = np.random.default_rng(seed)

    sequences = build_sequences(data)
    users = sorted(sequences)
    internal_train, internal_valid = [], {}
    for position, user in enumerate(users):
        seq = sequences[user]
        if len(seq) >= 5 and position % 8 == 0:
            internal_valid[user] = seq
            internal_train.append(seq[:-1])
        else:
            internal_train.append(seq)
    pool = np.unique(np.concatenate(internal_train))
    model = SASRec(num_items=int(data["catalog_size"][0]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_ndcg, best_state, best_epoch = -1.0, None, 0
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, batches = 0.0, 0
        for inputs, targets, negatives in _training_batches(
            internal_train, config.SASREC_BATCH, rng, pool, negative_count=8
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(inputs, targets, negatives)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
        hit, ndcg = _validate(model, internal_valid)
        if ndcg > best_ndcg:
            best_ndcg, best_epoch = ndcg, epoch
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
            print(
                f"epoch {epoch:02d}/{epochs} loss {total_loss / batches:.4f} "
                f"valid_hit@10 {hit:.4f} valid_ndcg@10 {ndcg:.4f} "
                f"({perf_counter() - started:.0f}s)"
            )
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        weights = model.item_embedding.weight.detach().cpu().numpy()[1:].astype(np.float32)
    norms = np.linalg.norm(weights, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    embeddings = weights / norms
    allowed_mask = np.zeros(len(embeddings), dtype=bool)
    allowed_mask[pool] = True
    return {
        "embeddings": embeddings,
        "allowed_mask": allowed_mask,
        "best_epoch": best_epoch,
        "best_valid_ndcg": best_ndcg,
        "catalog_size": int(data["catalog_size"][0]),
        "train_users": len(internal_train),
        "valid_users": len(internal_valid),
    }


def load_sasrec(data, epochs=None):
    """Кэшированное обучение SASRec: сохраняет эмбеддинги и метаданные."""
    cache = config.CACHE_DIR / "sasrec.npz"
    if not cache.exists():
        result = train_sasrec(data, epochs=epochs)
        np.savez(
            cache,
            embeddings=result["embeddings"],
            allowed_mask=result["allowed_mask"],
            best_epoch=np.asarray([result["best_epoch"]]),
            best_valid_ndcg=np.asarray([result["best_valid_ndcg"]]),
            train_users=np.asarray([result["train_users"]]),
            valid_users=np.asarray([result["valid_users"]]),
        )
    loaded = np.load(cache)
    return {
        "embeddings": loaded["embeddings"],
        "allowed_mask": loaded["allowed_mask"],
        "best_epoch": int(loaded["best_epoch"][0]),
        "best_valid_ndcg": float(loaded["best_valid_ndcg"][0]),
        "train_users": int(loaded["train_users"][0]),
        "valid_users": int(loaded["valid_users"][0]),
    }
