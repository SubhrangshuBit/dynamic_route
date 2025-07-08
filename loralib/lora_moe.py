import torch
import torch.nn as nn
import torch.nn.functional as F

class Router(nn.Module):
    def __init__(self, num_experts, strategy='arrow', k=1, hidden_size=768):
        super().__init__()
        self.k = k
        self.strategy = strategy
        self.num_experts = num_experts
        self.W = None  # Will be set by set_arrow_weights
        self.gate = nn.Linear(hidden_size, num_experts)
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    def set_arrow_weights(self, lora_experts, param_name='q_proj'):
        """
        For each expert, compute SVD(A @ B.T), take first right singular vector as router weight.
        Sets self.W: (num_experts, hidden_dim)
        """
        W = []
        # Determine hidden_size from gate or from expert weights
        hidden_size = self.gate.in_features if hasattr(self, 'gate') else None
        for expert in lora_experts:
            A = getattr(getattr(expert, param_name), 'w_lora_A')  # (r, out)
            B = getattr(getattr(expert, param_name), 'w_lora_B')  # (out, r)
            M = torch.matmul(A, B)  # (r, r)
            try:
                u, s, v = torch.svd(M)
            except Exception:
                u, s, v = torch.linalg.svd(M)
            v1 = v[:, 0]  # (r,)
            # Project v1 to hidden_dim if needed (pad or linear proj)
            if hidden_size is not None and v1.shape[0] != hidden_size:
                if v1.shape[0] < hidden_size:
                    v1 = F.pad(v1, (0, hidden_size - v1.shape[0]))
                else:
                    v1 = v1[:hidden_size]
            W.append(v1)
        self.W = torch.stack(W, dim=0).to(self.device)  # (num_experts, hidden_dim)

    def forward(self, x):
        # x: (batch, seq_len, hidden_dim)
        if self.strategy == 'arrow':
            # Arrow Routing: logits = abs(W h)
            logits = torch.einsum('eh,bsh->bse', self.W, x)  # (batch, seq_len, num_experts)
            logits = logits.abs()
            k = min(self.k, self.num_experts)
            topk = logits.topk(k, dim=-1)
            mask = torch.full_like(logits, float('-inf'))
            mask.scatter_(-1, topk.indices, topk.values)
            probs = torch.softmax(mask, dim=-1)
            return probs  # (batch, seq_len, num_experts)
        else:
            raise ValueError("Unknown routing strategy")

class MultiLoRALayer(nn.Module):
    def __init__(self, base_layer, lora_experts, router: Router):
        super().__init__()
        self.base_layer = base_layer  # e.g., nn.MultiheadAttention
        self.lora_experts = nn.ModuleList(lora_experts)
        self.router = router
        self.router.set_arrow_weights(lora_experts)

    def forward(self, query, key, value, attn_mask=None, **kwargs):
        # Arrow Routing: use router to get routing mask for each token
        q = query.transpose(0, 1)  # (batch, seq_len, hidden_dim)
        routing_mask = self.router(q)  # (batch, seq_len, num_experts)
        # Get LoRA weights for all experts
        lora_As = [getattr(getattr(expert, 'q_proj'), 'w_lora_A') for expert in self.lora_experts]  # (num_experts, r, out)
        lora_Bs = [getattr(getattr(expert, 'q_proj'), 'w_lora_B') for expert in self.lora_experts]  # (num_experts, out, r)
        lora_As = torch.stack(lora_As, dim=0)
        lora_Bs = torch.stack(lora_Bs, dim=0)
        batch, seq_len, num_experts = routing_mask.shape
        r = lora_As.shape[1]
        out_dim = lora_As.shape[2]
        device = lora_As.device
        dtype = lora_As.dtype
        dynamic_As = torch.zeros((batch, seq_len, r, out_dim), device=device, dtype=dtype)
        dynamic_Bs = torch.zeros((batch, seq_len, out_dim, r), device=device, dtype=dtype)
        for b in range(batch):
            for s in range(seq_len):
                weights = routing_mask[b, s]  # (num_experts,)
                dynamic_As[b, s] = (lora_As * weights.view(-1, 1, 1)).sum(dim=0)
                dynamic_Bs[b, s] = (lora_Bs * weights.view(-1, 1, 1)).sum(dim=0)
        # Now apply dynamic LoRA to q
        alpha = getattr(getattr(self.lora_experts[0], 'q_proj'), 'lora_alpha')
        r_val = getattr(getattr(self.lora_experts[0], 'q_proj'), 'r')
        q_out = torch.zeros_like(q)
        for b in range(batch):
            for s in range(seq_len):
                q_vec = q[b, s]  # (hidden_dim,)
                A = dynamic_As[b, s]  # (r, out_dim)
                B = dynamic_Bs[b, s]  # (out_dim, r)
                lora_out = (q_vec @ A.t()) @ B.t() * (alpha / r_val)
                q_out[b, s] = q_vec + lora_out
        # Transpose back to (seq_len, batch, hidden_dim)
        q_out = q_out.transpose(0, 1)
        # Use original key and value for now
        base_out, _ = self.base_layer(q_out, key, value, attn_mask=attn_mask, **kwargs)
        return base_out, None
