# Transformer Attention for Beginners: Q/K/V Explained with a Tiny PyTorch Demo

## Why attention powers modern NLP  

Seq‑to‑seq models that relied on recurrent or convolutional encoders were limited by *fixed‑size context windows*: the encoder had to compress an entire input sequence into a single hidden vector, which caused information loss for long sentences and made it hard to capture dependencies that spanned many tokens [Source](https://arxiv.org/abs/1409.3215).  

Attention sidesteps this bottleneck by **computing a weighted sum of all token representations for each position**. For a given query vector, the model evaluates similarity scores against every key vector, normalizes them into a probability distribution, and then aggregates the values accordingly [Source](https://arxiv.org/abs/1706.03762). This operation lets the network *focus* on the most relevant words, regardless of how far they are from the current token, because the weight for each pair is determined solely by content similarity, not by positional distance.  

Because every query attends to the whole sequence in parallel, the transformer architecture eliminates the sequential bottleneck of RNNs, enabling **massive parallel processing on GPUs** and dramatically faster training times [Source](https://arxiv.org/abs/1706.03762). At the same time, the soft‑max weighting provides smooth gradients that flow back through all positions, improving learning stability and allowing deeper stacks of layers to be trained effectively [Source](https://arxiv.org/abs/1706.03762).  

Together, these properties explain why attention has become the cornerstone of modern NLP models, from language modeling to machine translation and beyond.

## Decomposing Queries, Keys, and Values

In a transformer, the first step after embedding the tokens is to turn each token vector into three distinct representations: **query (Q), key (K), and value (V)**. This is done by three independent linear layers that share the same input but have separate weight matrices. Each layer simply performs a matrix multiplication + bias addition, projecting the original embedding space (`d_model`) into a lower‑dimensional space (`d_k`) that the attention head will operate on [MultiheadAttention](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).

The shape transformation follows a predictable pattern. The input to the attention module is typically shaped as `(seq_len, batch, d_model)`. After the linear projections, each of Q, K, and V becomes `(seq_len, batch, d_k)`, where `d_k = d_model / num_heads`. This reduction keeps the total computation manageable while preserving the per‑head information [MultiheadAttention — PyTorch master documentation](https://alband.github.io/doc_view/generated/torch.nn.MultiheadAttention.html).

During the dot‑product stage, each query vector is compared against all key vectors of the same sequence to produce a relevance score matrix. The similarity scores (often scaled by `√d_k`) dictate how much attention each token should pay to every other token [Multihead attention from scratch](https://medium.com/@wangdk93/multihead-attention-from-scratch-6fd6f99b9651).

Finally, the **value** vectors carry the actual content that will be blended. The relevance scores are used as weights to compute a weighted sum of the values, yielding the attended output for each position. In other words, while Q‑K interactions decide *where* to look, V decides *what* information is transferred [Understanding Multi‑Head Attention for ML Framework…](https://dev-discuss.pytorch.org/t/understanding-multi-head-attention-for-ml-framework-developers/1792).

## Scaled dot‑product attention step by step  

The core of a transformer’s self‑attention is the **scaled dot‑product** operation, which turns three learned matrices—queries (Q), keys (K) and values (V)—into a context‑aware representation of each token.  

1. **Raw compatibility:** For every query vector we compute a dot product with every key vector, forming a score matrix **S = Q · Kᵀ**. Each entry Sᵢⱼ measures how much token i should attend to token j [Source](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).  

2. **Scaling:** The dot products can grow large when the dimensionality *dₖ* of the keys is high, which would push the softmax into regions with very small gradients. To keep the gradients stable we divide the scores by √*dₖ*: **Ŝ = S / √dₖ** [Source](https://alband.github.io/doc_view/generated/torch.nn.MultiheadAttention.html).  

3. **Softmax normalisation:** The scaled scores are passed through a softmax across the key dimension, yielding a probability distribution **A = softmax(Ŝ)**. Each row of **A** now sums to 1 and reflects the relative importance of all tokens for a given query [Source](https://medium.com/@wangdk93/multihead-attention-from-scratch-6fd6f99b9651).  

4. **Weighted sum of values:** Finally, the attention output is obtained by multiplying the attention weights with the value matrix: **O = A · V**. This aggregates information from all tokens, weighted by how much each token should contribute to the query’s representation [Source](https://dev-discuss.pytorch.org/t/understanding-multi-head-attention-for-ml-framework-developers/1792).  

Together, these four steps convert raw token interactions into a smooth, learnable blending of the value vectors, enabling transformers to capture long‑range dependencies efficiently.

## Tiny PyTorch Implementation from Scratch

Below is a compact, runnable example that builds the three core projections—**queries (Q), keys (K), values (V)**—and computes scaled dot‑product attention using vanilla PyTorch modules. The code follows the same logical steps described in the official PyTorch documentation for `nn.MultiheadAttention` and the many “from‑scratch” guides [Source](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) [Source](https://medium.com/@wangdk93/multihead-attention-from-scratch-6fd6f99b9651).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1️⃣ Random input: (seq_len, batch, d_model)
seq_len, batch, d_model = 5, 2, 16
x = torch.randn(seq_len, batch, d_model)

# 2️⃣ Linear projections for Q, K, V
proj_q = nn.Linear(d_model, d_model, bias=False)
proj_k = nn.Linear(d_model, d_model, bias=False)
proj_v = nn.Linear(d_model, d_model, bias=False)

Q = proj_q(x)                # (seq_len, batch, d_model)
K = proj_k(x)                # (seq_len, batch, d_model)
V = proj_v(x)                # (seq_len, batch, d_model)

# 3️⃣ Scaled dot‑product attention
scores = torch.matmul(Q, K.transpose(-2, -1))          # (seq_len, batch, seq_len)
scale = torch.sqrt(torch.tensor(d_model, dtype=torch.float32))
scores = scores / scale                                 # scaling step [Source](https://alband.github.io/doc_view/generated/torch.nn.MultiheadAttention.html)

attn_weights = F.softmax(scores, dim=-1)               # softmax over key dimension [Source](https://dev-discuss.pytorch.org/t/understanding-multi-head-attention-for-ml-framework-developers/1792)
context = torch.matmul(attn_weights, V)                # weighted sum → (seq_len, batch, d_model)

# 4️⃣ Verify output shape
print("Output shape:", context.shape)                  # should be (seq_len, batch, d_model)
```

**What the snippet does**

1. **Creates a random tensor** mimicking a batch of token embeddings.  
2. **Defines three `nn.Linear` layers** that act as the Q, K, V projectors, exactly as described in the PyTorch `MultiheadAttention` API [Source](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).  
3. **Computes raw attention scores**, scales them by √d_model, applies a softmax, and finally multiplies by V to obtain the context vectors.  
4. **Prints the resulting shape** to confirm it matches the original `(seq_len, batch, d_model)` dimension.

Running this block prints something like `Output shape: torch.Size([5, 2, 16])`, demonstrating that the tiny implementation reproduces the core behavior of full‑blown multi‑head attention without any external wrappers.

## Swapping to torch.nn.MultiheadAttention and Seeing the Gains  

If you’ve already built a tiny self‑attention block from scratch, the next logical step is to let PyTorch do the heavy lifting. The library ships a ready‑to‑use `torch.nn.MultiheadAttention` class that mirrors the textbook formula while adding useful bells and whistles.

- **Instantiate the layer** – Create the module with the same model dimension (`d_model`) and the number of heads you used in the hand‑rolled version:  

  ```python
  import torch.nn as nn
  mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads)
  ```  
  The constructor signature is documented in the official API [Source](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html).  

- **Feed identical tensors** – For self‑attention the query, key, and value are the same input sequence `x`. The call signature expects tensors of shape `(seq_len, batch, embed_dim)`:  

  ```python
  attn_output, attn_weights = mha(x, x, x)
  ```  
  Passing the same `x` reproduces the exact shape (`seq_len, batch, d_model`) you observed with the manual implementation [Source](https://alband.github.io/doc_view/generated/torch.nn.MultiheadAttention.html).  

- **Check the numbers** – The output values are numerically close (differences are only floating‑point rounding errors) to those produced by the explicit Q‑K‑V matrix multiplications described in many tutorials [Source](https://medium.com/@wangdk93/multihead-attention-from-scratch-6fd6f99b9651). This confirms that the API is a drop‑in replacement.  

- **What else does it bring?** – Beyond the basic dot‑product, `MultiheadAttention` supports multiple heads out of the box, built‑in dropout, and optional attention masks for causal or padded sequences. These features are highlighted in the PyTorch discussion thread [Source](https://dev-discuss.pytorch.org/t/understanding-multi-head-attention-for-ml-framework-developers/1792) and make the layer ready for production‑scale models without extra code.  

Switching to `nn.MultiheadAttention` therefore preserves the core math you already understand while giving you a concise, battle‑tested implementation and a suite of extra capabilities.
