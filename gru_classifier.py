"""Pure-NumPy Embedding -> GRU (32 units) -> Dense (4, softmax) classifier.

Implements the exact deep learning pipeline from the assignment brief:
  1. Vocabulary built strictly from training text (<PAD>=0, <OOV>=1).
  2. Tokenize and pad/truncate sequences to 40 tokens.
  3. Embedding -> GRU (32 units) -> Dense(4, softmax) trained with
     sparse categorical cross-entropy and Adam for 5-10 epochs.
"""

from collections import Counter
import json
import numpy as np

from text_utils import MAX_SEQUENCE_LENGTH, tokenize

PAD_ID = 0
OOV_ID = 1


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def build_vocabulary(texts: list[str], min_freq: int = 1) -> dict[str, int]:
    """Build word-to-index mapping from training texts only."""
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))

    vocab = {"<PAD>": PAD_ID, "<OOV>": OOV_ID}
    # Sort by descending frequency then alphabetically for reproducible IDs.
    for word, freq in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode_and_pad(
    texts: list[str], vocab: dict[str, int], max_len: int = MAX_SEQUENCE_LENGTH
) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw messages to integer ID arrays padded/truncated to max_len."""
    num_samples = len(texts)
    sequences = np.full((num_samples, max_len), PAD_ID, dtype=np.int32)
    lengths = np.zeros(num_samples, dtype=np.int32)

    for i, text in enumerate(texts):
        tokens = tokenize(text)[:max_len]
        if tokens:
            for t, token in enumerate(tokens):
                sequences[i, t] = vocab.get(token, OOV_ID)
            lengths[i] = len(tokens)
        else:
            # Ensure at least one step runs for empty/punctuation-only input
            sequences[i, 0] = OOV_ID
            lengths[i] = 1
    return sequences, lengths


class NumpyGRUClassifier:
    """Minimal, readable GRU text classifier trained with BPTT and Adam."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        num_classes: int = 4,
        max_len: int = MAX_SEQUENCE_LENGTH,
        seed: int = 42,
    ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.max_len = max_len
        self.vocab: dict[str, int] = {}

        rng = np.random.default_rng(seed)

        # Xavier / Glorot style initialization for stable convergence.
        e_scale = 0.2
        E = rng.uniform(-e_scale, e_scale, (vocab_size, embed_dim))
        E[PAD_ID] = 0.0

        def init_w(in_dim: int, out_dim: int) -> np.ndarray:
            limit = np.sqrt(6.0 / (in_dim + out_dim))
            return rng.uniform(-limit, limit, (in_dim, out_dim))

        def init_orth(dim: int) -> np.ndarray:
            mat = rng.normal(0.0, 1.0, (dim, dim))
            q, _ = np.linalg.qr(mat)
            return q

        self.params = {
            "E": E,
            # Update gate (z), reset gate (r), candidate state (h)
            "Wz": init_w(embed_dim, hidden_dim),
            "Uz": init_orth(hidden_dim),
            "bz": np.zeros(hidden_dim),
            "Wr": init_w(embed_dim, hidden_dim),
            "Ur": init_orth(hidden_dim),
            "br": np.zeros(hidden_dim),
            "Wh": init_w(embed_dim, hidden_dim),
            "Uh": init_orth(hidden_dim),
            "bh": np.zeros(hidden_dim),
            # Output classification layer
            "Wo": init_w(hidden_dim, num_classes),
            "bo": np.zeros(num_classes),
        }

        # Adam optimizer state
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def _forward(self, X: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, dict]:
        """Run forward pass through Embedding -> GRU -> Dense(softmax)."""
        batch_size, seq_len = X.shape
        H = self.hidden_dim
        p = self.params

        emb = p["E"][X]  # (B, T, D)
        h_all = np.zeros((batch_size, seq_len + 1, H))
        z_all = np.zeros((batch_size, seq_len, H))
        r_all = np.zeros((batch_size, seq_len, H))
        cand_all = np.zeros((batch_size, seq_len, H))

        for t in range(seq_len):
            x_t = emb[:, t, :]
            h_prev = h_all[:, t, :]

            z_t = sigmoid(x_t @ p["Wz"] + h_prev @ p["Uz"] + p["bz"])
            r_t = sigmoid(x_t @ p["Wr"] + h_prev @ p["Ur"] + p["br"])
            cand_t = np.tanh(x_t @ p["Wh"] + (r_t * h_prev) @ p["Uh"] + p["bh"])
            h_t = (1.0 - z_t) * h_prev + z_t * cand_t

            # Keep previous state unchanged past the actual sequence length (padding mask)
            mask = (t < lengths).astype(np.float64)[:, None]
            h_all[:, t + 1, :] = mask * h_t + (1.0 - mask) * h_prev
            z_all[:, t, :] = z_t
            r_all[:, t, :] = r_t
            cand_all[:, t, :] = cand_t

        h_final = h_all[:, seq_len, :]
        logits = h_final @ p["Wo"] + p["bo"]
        probs = softmax(logits)

        cache = {
            "X": X,
            "lengths": lengths,
            "emb": emb,
            "h_all": h_all,
            "z_all": z_all,
            "r_all": r_all,
            "cand_all": cand_all,
            "h_final": h_final,
            "probs": probs,
        }
        return probs, cache

    def _backward(self, cache: dict, y: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """Compute sparse categorical cross-entropy loss and analytical BPTT gradients."""
        X = cache["X"]
        lengths = cache["lengths"]
        emb = cache["emb"]
        h_all = cache["h_all"]
        z_all = cache["z_all"]
        r_all = cache["r_all"]
        cand_all = cache["cand_all"]
        h_final = cache["h_final"]
        probs = cache["probs"]

        batch_size, seq_len = X.shape
        p = self.params

        # Sparse categorical cross-entropy loss
        correct_probs = np.clip(probs[np.arange(batch_size), y], 1e-12, 1.0)
        loss = float(-np.mean(np.log(correct_probs)))

        grads = {k: np.zeros_like(v) for k, v in p.items()}

        # Dense + softmax gradient
        dlogits = probs.copy()
        dlogits[np.arange(batch_size), y] -= 1.0
        dlogits /= batch_size

        grads["Wo"] = h_final.T @ dlogits
        grads["bo"] = np.sum(dlogits, axis=0)
        dh_next = dlogits @ p["Wo"].T

        # Backpropagation through time across GRU steps
        for t in reversed(range(seq_len)):
            mask = (t < lengths).astype(np.float64)[:, None]
            x_t = emb[:, t, :]
            h_prev = h_all[:, t, :]
            z_t = z_all[:, t, :]
            r_t = r_all[:, t, :]
            cand_t = cand_all[:, t, :]

            dh = dh_next * mask
            dh_passthrough = dh_next * (1.0 - mask)

            dcand = dh * z_t * (1.0 - cand_t ** 2)
            dz = dh * (cand_t - h_prev) * z_t * (1.0 - z_t)
            d_r_hprev = dcand @ p["Uh"].T
            dr = d_r_hprev * h_prev * r_t * (1.0 - r_t)

            grads["Wh"] += x_t.T @ dcand
            grads["Uh"] += (r_t * h_prev).T @ dcand
            grads["bh"] += np.sum(dcand, axis=0)

            grads["Wz"] += x_t.T @ dz
            grads["Uz"] += h_prev.T @ dz
            grads["bz"] += np.sum(dz, axis=0)

            grads["Wr"] += x_t.T @ dr
            grads["Ur"] += h_prev.T @ dr
            grads["br"] += np.sum(dr, axis=0)

            dx_t = dcand @ p["Wh"].T + dz @ p["Wz"].T + dr @ p["Wr"].T
            np.add.at(grads["E"], X[:, t], dx_t * mask)

            dh_prev = (
                dh * (1.0 - z_t)
                + d_r_hprev * r_t
                + dz @ p["Uz"].T
                + dr @ p["Ur"].T
                + dh_passthrough
            )
            dh_next = dh_prev

        grads["E"][PAD_ID] = 0.0
        return loss, grads

    def _adam_step(
        self,
        grads: dict[str, np.ndarray],
        lr: float,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_norm: float = 5.0,
    ) -> None:
        """Apply gradient clipping and one Adam update step."""
        total_sq = sum(float(np.sum(g * g)) for g in grads.values())
        norm = np.sqrt(total_sq)
        if norm > max_norm:
            scale = max_norm / (norm + 1e-12)
            for k in grads:
                grads[k] *= scale

        self._t += 1
        for k, g in grads.items():
            if weight_decay > 0 and k.startswith(("W", "U")):
                g = g + weight_decay * self.params[k]
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g * g)
            m_hat = self._m[k] / (1.0 - beta1 ** self._t)
            v_hat = self._v[k] / (1.0 - beta2 ** self._t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        self.params["E"][PAD_ID] = 0.0

    def compute_loss_and_acc(
        self, X: np.ndarray, lengths: np.ndarray, y: np.ndarray
    ) -> tuple[float, float, np.ndarray]:
        """Evaluate sparse categorical cross-entropy loss, accuracy, and probabilities."""
        probs, _ = self._forward(X, lengths)
        correct_probs = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
        loss = float(-np.mean(np.log(correct_probs)))
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))
        return loss, acc, probs

    def fit(
        self,
        train_texts: list[str],
        y_train: np.ndarray,
        val_texts: list[str],
        y_val: np.ndarray,
        epochs: int = 10,
        batch_size: int = 16,
        lr: float = 0.015,
        seed: int = 42,
    ) -> dict[str, list[float]]:
        """Train the GRU model while tracking training and validation metrics."""
        rng = np.random.default_rng(seed)
        X_train, len_train = encode_and_pad(train_texts, self.vocab, self.max_len)
        X_val, len_val = encode_and_pad(val_texts, self.vocab, self.max_len)

        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
        }

        num_samples = len(X_train)
        for epoch in range(1, epochs + 1):
            order = rng.permutation(num_samples)
            for start in range(0, num_samples, batch_size):
                batch_idx = order[start : start + batch_size]
                _, cache = self._forward(X_train[batch_idx], len_train[batch_idx])
                _, grads = self._backward(cache, y_train[batch_idx])
                self._adam_step(grads, lr=lr)

            # Decay learning rate gently in later epochs
            if epoch == 7:
                lr *= 0.5

            tr_loss, tr_acc, _ = self.compute_loss_and_acc(X_train, len_train, y_train)
            va_loss, va_acc, _ = self.compute_loss_and_acc(X_val, len_val, y_val)

            history["epoch"].append(epoch)
            history["train_loss"].append(round(tr_loss, 4))
            history["val_loss"].append(round(va_loss, 4))
            history["train_acc"].append(round(tr_acc, 4))
            history["val_acc"].append(round(va_acc, 4))

        return history

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Predict class probabilities for a list of raw student queries."""
        X, lengths = encode_and_pad(texts, self.vocab, self.max_len)
        probs, _ = self._forward(X, lengths)
        return probs

    def predict(self, texts: list[str]) -> np.ndarray:
        """Predict integer class indices for a list of raw student queries."""
        return np.argmax(self.predict_proba(texts), axis=1)

    def save(self, path: str) -> None:
        """Save trained weights, hyperparameters, and vocabulary to an .npz file."""
        meta = {
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "max_len": self.max_len,
            "vocab": self.vocab,
        }
        np.savez_compressed(path, meta_json=json.dumps(meta), **self.params)

    @classmethod
    def load(cls, path: str) -> "NumpyGRUClassifier":
        """Load a saved GRU classifier from disk."""
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        model = cls(
            vocab_size=meta["vocab_size"],
            embed_dim=meta["embed_dim"],
            hidden_dim=meta["hidden_dim"],
            num_classes=meta["num_classes"],
            max_len=meta["max_len"],
        )
        model.vocab = meta["vocab"]
        for key in model.params:
            model.params[key] = data[key].astype(np.float64)
        return model
