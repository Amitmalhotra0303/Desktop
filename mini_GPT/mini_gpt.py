import torch
import torch.nn as nn
from torch.nn import functional as F

# --------------------------
# Hyperparameters
# --------------------------
BATCH_SIZE = 64            # How many sequences to process in parallel
BLOCK_SIZE = 128           # Maximum context length for predictions
MAX_ITERS = 2000           # Number of training iterations
EVAL_INTERVAL = 200        # How often to run evaluation
LEARNING_RATE = 3e-4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
EVAL_ITERS = 50            # Number of evaluation batches
EMBED_DIM = 300            # Embedding dimension
NUM_HEADS = 6              # Number of attention heads
NUM_LAYERS = 6             # Number of Transformer blocks
DROPOUT = 0.2

torch.manual_seed(1337)

# --------------------------
# Load dataset
# --------------------------
with open('indian_recipes_input.txt', 'r', encoding='utf-8') as f:
    text_data = f.read()

# Create vocabulary
unique_chars = sorted(list(set(text_data)))
vocab_size = len(unique_chars)

# Mappings from char to index and vice versa
char_to_idx = {ch: i for i, ch in enumerate(unique_chars)}
idx_to_char = {i: ch for i, ch in enumerate(unique_chars)}

encode = lambda s: [char_to_idx[c] for c in s]       # String → List[int]
decode = lambda l: ''.join([idx_to_char[i] for i in l])  # List[int] → String

# Convert entire dataset to torch tensor
data_tensor = torch.tensor(encode(text_data), dtype=torch.long)

# Train/Validation split
split_idx = int(0.9 * len(data_tensor))
train_data = data_tensor[:split_idx]
val_data = data_tensor[split_idx:]

# --------------------------
# Data loading
# --------------------------
def get_batch(split):
    """Generates a random batch of input-target sequences."""
    data_source = train_data if split == "train" else val_data
    start_indices = torch.randint(len(data_source) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([data_source[i:i + BLOCK_SIZE] for i in start_indices])
    y = torch.stack([data_source[i + 1:i + BLOCK_SIZE + 1] for i in start_indices])
    return x.to(DEVICE), y.to(DEVICE)

@torch.no_grad()
def estimate_loss():
    """Computes average loss on train and validation sets."""
    results = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        results[split] = losses.mean()
    model.train()
    return results

# --------------------------
# Transformer Components
# --------------------------
class SelfAttentionHead(nn.Module):
    """Single self-attention head."""

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(EMBED_DIM, head_size, bias=False)
        self.query = nn.Linear(EMBED_DIM, head_size, bias=False)
        self.value = nn.Linear(EMBED_DIM, head_size, bias=False)

        # Causal mask to prevent attending to future tokens
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)        # (B, T, head_size)
        q = self.query(x)      # (B, T, head_size)

        # Attention scores
        weights = q @ k.transpose(-2, -1) * (C ** -0.5)
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        # Weighted sum of values
        v = self.value(x)
        out = weights @ v
        return out

class MultiHeadAttention(nn.Module):
    """Multiple self-attention heads in parallel."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([SelfAttentionHead(head_size) for _ in range(num_heads)])
        self.projection = nn.Linear(head_size * num_heads, EMBED_DIM)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.projection(out)
        return self.dropout(out)

class FeedForward(nn.Module):
    """Simple MLP layer for transforming embeddings."""

    def __init__(self, emb_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.ReLU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    """Transformer block = Multi-head attention + FeedForward."""

    def __init__(self, emb_dim, num_heads):
        super().__init__()
        head_size = emb_dim // num_heads
        self.attn = MultiHeadAttention(num_heads, head_size)
        self.ff = FeedForward(emb_dim)
        self.ln1 = nn.LayerNorm(emb_dim)
        self.ln2 = nn.LayerNorm(emb_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

# --------------------------
# GPT Model
# --------------------------
class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Token & position embeddings
        self.token_embedding = nn.Embedding(vocab_size, EMBED_DIM)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, EMBED_DIM)

        # Transformer blocks
        self.blocks = nn.Sequential(*[TransformerBlock(EMBED_DIM, NUM_HEADS) for _ in range(NUM_LAYERS)])
        self.ln_final = nn.LayerNorm(EMBED_DIM)
        self.lm_head = nn.Linear(EMBED_DIM, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights for stability."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        tok_emb = self.token_embedding(idx)                    # (B, T, C)
        pos_emb = self.position_embedding(torch.arange(T, device=DEVICE))  # (T, C)
        x = tok_emb + pos_emb                                   # Combine token & position info
        x = self.blocks(x)                                      # Pass through Transformer
        x = self.ln_final(x)
        logits = self.lm_head(x)                                # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Flatten for cross-entropy loss
            logits = logits.view(B * T, vocab_size)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        """Generate new text tokens given a context."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]         # Crop to last BLOCK_SIZE tokens
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]               # Focus on last time step
            probs = F.softmax(logits, dim=-1)       # Probabilities
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1) # Append to sequence
        return idx

# --------------------------
# Training
# --------------------------
model = GPTLanguageModel().to(DEVICE)
print(f"Model has {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

for iter in range(MAX_ITERS):

    if iter % EVAL_INTERVAL == 0 or iter == MAX_ITERS - 1:
        losses = estimate_loss()
        print(f"Step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    xb, yb = get_batch('train')
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# --------------------------
# Text Generation
# --------------------------
context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
generated_text = decode(model.generate(context, max_new_tokens=500)[0].tolist())
print(generated_text)
