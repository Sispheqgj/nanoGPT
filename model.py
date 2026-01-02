"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False

    中文说明：
    - 作用：对最后一维进行层归一化（Layer Normalization），并且支持可选的 bias（偏置）参数。
    - 为什么存在：PyTorch 自带的 LayerNorm 总是包含 bias，此处通过自定义实现来允许关闭 bias（有助于某些实现优化或保持与原论文一致）。
    - 输入/输出：接受形状 (..., C) 的张量，返回同形状的归一化张量。
    - 数值稳定性：使用 eps=1e-5 来避免除零。
    """

    def __init__(self, ndim, bias):
        super().__init__()
        # 可学习的缩放参数 gamma
        self.weight = nn.Parameter(torch.ones(ndim))
        # 可选的偏置参数 beta（当 bias=False 时为 None）
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        # 直接调用底层的 F.layer_norm，传入 weight 和 bias
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


import math
import torch
import torch.nn as nn
from torch.nn import functional as F

class LoRALinear(nn.Module):
    """
    LoRA (Low-Rank Adaptation) 的线性层封装。

    说明（中文）：
    - 目的：在不修改主模型权重（通常保持冻结）的前提下，通过并行的低秩分支（A 和 B 矩阵）来学习任务特定的微调参数。
    - 好处：只训练很少量的参数（A、B），大幅降低微调时的显存/算力与存储开销，便于快速迭代与分发小权重（lora-only checkpoint）。
    - 设计：封装一个原有的 nn.Linear（`self.linear`），并且新增 `lora_A` (in_features, r) 与 `lora_B` (r, out_features) 两个可训练矩阵，最终输出为
        original(x) + scaling * x @ A @ B
    - 初始化：A 使用 Kaiming 初始化，B 初始化为 0，保证训练开始时 LoRA 分支对模型输出没有影响。
    """

    def __init__(self, linear_layer, rank=8, lora_alpha=16):
        """
        linear_layer: 原本的 nn.Linear 层 (被冻结的主路)
        rank: LoRA 的秩 (r)，比如 8
        lora_alpha: 缩放因子
        """
        super().__init__()
        self.linear = linear_layer # 存下原来的层，但他不参与更新
        self.r = rank
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / rank

        # 1. 两个低秩矩阵 A (降维) 和 B (升维)
        # 假设输入维度是 fan_in，输出是 fan_out
        self.lora_A = nn.Parameter(torch.zeros((linear_layer.in_features, rank)))
        self.lora_B = nn.Parameter(torch.zeros((rank, linear_layer.out_features)))

        # 2. 初始化策略 (面试必考点)
        self.reset_parameters()

    def reset_parameters(self):
        # A 矩阵：使用 Kaiming 初始化 (高斯分布)，保证信息流动
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B 矩阵：必须全为 0！
        # 理由：确保训练刚开始时，B*A=0，LoRA 分支输出为 0。
        # 这样模型的总输出 = 原模型输出 + 0，保证一开始完全继承预训练能力。
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        # 3. 前向传播：原路径 + LoRA路径
        # 原路径 (Frozen)
        original_output = self.linear(x)
        
        # LoRA 路径 (Trainable): x @ A @ B * scaling
        # 注意矩阵乘法顺序，x是 (B, T, C)
        lora_output = (x @ self.lora_A @ self.lora_B) * self.scaling
        
        return original_output + lora_output


# class CausalSelfAttention(nn.Module):

#     def __init__(self, config):
#         super().__init__()
#         assert config.n_embd % config.n_head == 0
#         # key, query, value projections for all heads, but in a batch
#         self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
#         # output projection
#         self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
#         # regularization
#         self.attn_dropout = nn.Dropout(config.dropout)
#         self.resid_dropout = nn.Dropout(config.dropout)
#         self.n_head = config.n_head
#         self.n_embd = config.n_embd
#         self.dropout = config.dropout
#         # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
#         self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
#         if not self.flash:
#             print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
#             # causal mask to ensure that attention is only applied to the left in the input sequence
#             self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
#                                         .view(1, 1, config.block_size, config.block_size))

#     def forward(self, x):
#         B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

#         # calculate query, key, values for all heads in batch and move head forward to be the batch dim
#         q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
#         k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
#         q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
#         v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

#         # 原来的实现
#         # # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
#         # if self.flash:
#         #     # efficient attention using Flash Attention CUDA kernels
#         #     y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
#         # else:
#         #     # manual implementation of attention
#         #     att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
#         #     att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
#         #     att = F.softmax(att, dim=-1)
#         #     att = self.attn_dropout(att)
#         #     y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
#         # y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

#         # # output projection
#         # y = self.resid_dropout(self.c_proj(y))


#         y = torch.nn.functional.scaled_dot_product_attention(
#             q, k, v, 
#             attn_mask=None, 
#             dropout_p=self.dropout if self.training else 0, 
#             is_causal=True
#         )
#         # ------------------------------------------

#         y = y.transpose(1, 2).contiguous().view(B, T, C)
#         y = self.c_proj(y)
#         return y


class CausalSelfAttention(nn.Module):
    """
    因果自注意力（Causal Self-Attention）模块。

    中文说明：
    - 这是 Transformer 中的多头自注意力的因果（自回归）版本，用于语言模型，保证位置 i 只能关注到 <= i 的位置。
    - 内部实现包括一次性的线性投影得到 QKV（合并为一个线性层输出 3*n_embd），
        然后 reshape 成 (B, nh, T, hs) 进行 scaled dot-product attention，再做输出投影。
    - 支持 Flash Attention（若 PyTorch 提供 scaled_dot_product_attention），否则使用手工实现并维护一个因果 mask。
    """
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # --- 修改后的代码 (手术开始) ---
        # 1. 先创建原始的 Linear 层
        linear_layer = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        
        # 2. 判断是否开启 LoRA (我们需要在 Config 里加个开关)
        if config.use_lora:
            # 这里的 rank=8 可以做成配置项
            self.c_attn = LoRALinear(linear_layer, rank=config.lora_rank, lora_alpha=config.lora_alpha)
        else:
            self.c_attn = linear_layer
        # ----------------------------
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # 原来的实现
        # # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        # if self.flash:
        #     # efficient attention using Flash Attention CUDA kernels
        #     y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        # else:
        #     # manual implementation of attention
        #     att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        #     att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        #     att = F.softmax(att, dim=-1)
        #     att = self.attn_dropout(att)
        #     y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        # y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # # output projection
        # y = self.resid_dropout(self.c_proj(y))


        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, 
            attn_mask=None, 
            dropout_p=self.dropout if self.training else 0, 
            is_causal=True
        )
        # ------------------------------------------

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        return y




class MLP(nn.Module):
    """
    Transformer 中的前馈网络（Feed-Forward Network，FFN）。

    中文说明：
    - 结构：Linear(n_embd -> 4*n_embd) -> GELU -> Linear(4*n_embd -> n_embd) -> Dropout。
    - 作用：为每个位置提供非线性变换，扩展和压缩特征维度以增强表达能力。
    - 输入/输出：输入 (B, T, n_embd)，输出同形状 (B, T, n_embd)。
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x

class Block(nn.Module):
    """
    单个 Transformer 块（包含一个自注意力子层和一个前馈子层）。

    中文说明：
    - 子层顺序：LayerNorm -> Self-Attention -> 残差连接 -> LayerNorm -> MLP -> 残差连接。
    - 每个子层使用残差连接（x = x + sublayer(LayerNorm(x)))，保持梯度稳定与信息流动。
    - 输入/输出：接受 (B, T, n_embd) 并返回相同形状的张量。
    """

    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    """
    GPT 模型的配置容器（简单的 dataclass）。

    字段说明（中文）：
    - block_size: 模型的上下文窗口大小（最大序列长度）。
    - vocab_size: 词表大小（GPT-2 通常为 50257，项目中默认取 50304 做对齐）。
    - n_layer: Transformer 层数。
    - n_head: 每层的注意力头数。
    - n_embd: token 嵌入/隐藏维度大小。
    - dropout: dropout 比率，用于正则化。
    - bias: 是否在 Linear/LayerNorm 中使用 bias。
    """
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    # --- LoRA Config ---
    use_lora: bool = True  # 默认关闭，需要微调时手动开启
    lora_rank: int = 8      # 秩
    lora_alpha: int = 16    # 缩放系数

class GPT(nn.Module):
    """
    最终封装的 GPT 语言模型类。

    中文说明：
    - 由 token embedding、position embedding、若干 Transformer Block（自注意力+MLP）和一个线性输出层组成。
    - 使用权重绑定（weight tying）：token embedding 的权重被复用到 lm_head。
    - 提供了 model surgery（crop_block_size）、从 HuggingFace GPT-2 预训练模型加载（from_pretrained）等实用方法。
    - forward(idx, targets=None) 返回 (logits, loss)：当 targets 提供时计算交叉熵损失，否则只返回最后一个位置的 logits（用于采样/生成）。
    """

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            wpe = nn.Embedding(config.block_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
