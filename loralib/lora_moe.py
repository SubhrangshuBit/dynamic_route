import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional

class Router(nn.Module):
    """
    Routes tokens to LoRA experts using Arrow or other strategies.
    """
    def __init__(self, 
                 num_experts: int, 
                 strategy: str = 'arrow', 
                 k: int = 1, 
                 hidden_size: int = 768
            ) -> None:
        super().__init__()
        self.k = k
        self.strategy = strategy
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.W: Optional[torch.Tensor] = None  # Routing weights, set by routing algo
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def set_arrow_weights(self, 
                          lora_experts: List[nn.Module], 
                          param_name: str = 'q_proj'
                        ) -> None:
        """
        Routing weight initialization
        Arrow
        -----
        For each expert, compute SVD(A @ B.T), take first right singular vector as router weight.
        Sets self.W: (num_experts, hidden_dim)
        """
        W = []
        for expert in lora_experts:

            # Get weights of expert
            A = getattr(getattr(expert, param_name), 'w_lora_A')  # (r, out)
            B = getattr(getattr(expert, param_name), 'w_lora_B')  # (out, r)
            M = torch.matmul(B, A)  # (out, out)
            try:
                _, _, v = torch.svd(M)
            except Exception:
                _, _, v = torch.linalg.svd(M)
            
            # First right singular vector
            v1 = v[:, 0]  # (out,)
            
            # Project v1 to hidden_dim if needed (pad or truncate)
            if v1.shape[0] != self.hidden_size:
                if v1.shape[0] < self.hidden_size:
                    v1 = F.pad(v1, (0, self.hidden_size - v1.shape[0]))
                else:
                    v1 = v1[:self.hidden_size]
            W.append(v1)
        self.W = torch.stack(W, dim=0).to(self.device)  # (num_experts, hidden_dim)

    def forward(self, 
                x: torch.Tensor
            ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_dim)
        Returns:
            probs: (batch, seq_len, num_experts)
        """
        if self.strategy == 'arrow':
            # Arrow Routing: logits = abs(Wh)
            logits = torch.einsum('eh,bsh->bse', self.W, x).abs()  # (batch, seq_len, num_experts)
            k = min(self.k, self.num_experts)
            topk = logits.topk(k, dim=-1)
            mask = torch.full_like(logits, float('-inf'))
            mask.scatter_(-1, topk.indices, topk.values)
            probs = torch.softmax(mask, dim=-1)
            return probs
        elif self.strategy == "ot":
            import ot
            # x: (batch, seq_len, hidden_dim), self.W: (num_experts, hidden_dim)
            batch, seq_len, hidden_dim = x.shape
            tokens = x.reshape(-1, hidden_dim).detach().cpu().numpy()  # (batch*seq_len, hidden_dim)
            experts = self.W.detach().cpu().numpy()  # (num_experts, hidden_dim)
            a = np.ones(tokens.shape[0]) / tokens.shape[0]
            b_weights = np.ones(self.num_experts) / self.num_experts
            # Compute pairwise distances between all tokens and all experts
            # This uses Euclidean distance, but you can use ot.dist for other metrics
            dists = ot.dist(tokens, experts, metric='cosine')  # (batch*seq_len, num_experts)
            # For each token, compute Wasserstein distance to each expert (vectorized)
            # Use negative distances as logits
            logits = -torch.tensor(dists, device=x.device, dtype=x.dtype)  # (batch*seq_len, num_experts)
            # Softmax over experts for each token
            probs = torch.softmax(logits, dim=-1)
            probs = probs.view(batch, seq_len, self.num_experts)
            return probs
        elif self.strategy == 'uniform':
            # For uniform routing, assign equal probability to each expert for every token.
            batch, seq_len, hidden_dim = x.shape
            probs = torch.full((batch, seq_len, self.num_experts), 
                               1.0 / self.num_experts,
                               device=x.device, 
                               dtype=x.dtype
                            )
            # print(probs)
            return probs
        else:
            raise ValueError(f"Unknown routing strategy: {self.strategy}")

class MultiLoRALayer(nn.Module):
    """
    Wraps a base attention layer with multiple LoRA experts and a Router for token-level routing.
    """
    def __init__(self, 
                 base_layer: nn.MultiheadAttention,
                 lora_experts: List[nn.Module], 
                 router: Router=None,
                 **kwargs,
            ):
        super().__init__()

        self.base_layer = base_layer
        self.head_dim = self.base_layer.head_dim
        self.num_heads = self.base_layer.num_heads
        self.batch_first = self.base_layer.batch_first
        self.enabled_lora_modules = kwargs.get("params", [])
        
        # Expert modules
        assert len(lora_experts) > 0, "No experts."     
        self.lora_experts = nn.ModuleList(lora_experts)
        
        # Routing function
        self.router = router
        self.router.set_arrow_weights(self.lora_experts)
        
        # Ensure q_proj, k_proj, v_proj, proj are available and initialized as in base layer
        # If not present, create and initialize from base_layer
        # Initialize parameters
        for proj_name in ['q_proj', 'k_proj', 'v_proj', 'proj']:

            # Check if already projections are separately attributed
            if not hasattr(self.base_layer, proj_name):
                # nn.MultiheadAttention style
                if hasattr(self.base_layer, 'in_proj_weight') and hasattr(self.base_layer, 'in_proj_bias'):
                    embed_dim = self.base_layer.embed_dim
                    bias = self.base_layer.in_proj_bias is not None

                    # Initialize q_proj
                    if proj_name == 'q_proj':
                        proj = nn.Linear(embed_dim, embed_dim, bias=bias)
                        with torch.no_grad():
                            proj.weight.copy_(self.base_layer.in_proj_weight[:embed_dim, :])
                            if bias:
                                proj.bias.copy_(self.base_layer.in_proj_bias[:embed_dim])
                    
                    # Initialize k_proj
                    elif proj_name == 'k_proj':
                        proj = nn.Linear(embed_dim, embed_dim, bias=bias)
                        with torch.no_grad():
                            proj.weight.copy_(self.base_layer.in_proj_weight[embed_dim:2*embed_dim, :])
                            if bias:
                                proj.bias.copy_(self.base_layer.in_proj_bias[embed_dim:2*embed_dim])
                    
                    # Initialize v_proj
                    elif proj_name == 'v_proj':
                        proj = nn.Linear(embed_dim, embed_dim, bias=bias)
                        with torch.no_grad():
                            proj.weight.copy_(self.base_layer.in_proj_weight[2*embed_dim:, :])
                            if bias:
                                proj.bias.copy_(self.base_layer.in_proj_bias[2*embed_dim:])
                    
                    # Initialize out_proj
                    elif proj_name == 'proj' and hasattr(self.base_layer, 'out_proj'):
                        proj = nn.Linear(embed_dim, embed_dim, bias=self.base_layer.out_proj.bias is not None)
                        with torch.no_grad():
                            proj.weight.copy_(self.base_layer.out_proj.weight)
                            if proj.bias is not None:
                                proj.bias.copy_(self.base_layer.out_proj.bias)
                    else:
                        continue
                    setattr(self.base_layer, proj_name, proj)
                    # Now q_proj, k_proj, v_proj, proj are available on self.base_layer
        
        self.scaled_dot_product_attention = F.scaled_dot_product_attention

    def forward_module(self, 
                       query: torch.Tensor, 
                       key: torch.Tensor, 
                       value: torch.Tensor, 
                       key_padding_mask: Optional[torch.Tensor] = None,
                       need_weights: bool = True,
                       attn_mask: Optional[torch.Tensor] = None,
                       average_attn_weights: bool = True,
                       is_causal: bool = False,
                       **kwargs
                    ):
        """
        Forward proxy for MultiLoRA.
        Args:
            query: (seq_len, batch, hidden_dim)
            key: (seq_len, batch, hidden_dim)
            value: (seq_len, batch, hidden_dim)
            attn_mask: (seq_len, batch)
            **kwargs: as per base_layer
        Returns:
            out: output of base_layer with routed LoRA applied to query, key, and value
        """
        if attn_mask is not None and is_causal:
            raise AssertionError("Only allow causal mask or attn_mask")
        is_batched = query.dim() == 3
        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=query.dtype
        )
        if self.batch_first and is_batched:
            if key is value:
                if query is key:
                    query = key = value = query.transpose(1, 0)
                else:
                    query, key = [x.transpose(1, 0) for x in (query, key)]
                    value = key
            else:
                query, key, value = [x.transpose(1, 0) for x in (query, key, value)]
        tgt_len, bsz, embed_dim = query.shape
        src_len, _, _ = key.shape

        # Routing mask
        routing_mask = self.router(query.transpose(0, 1))  # (batch, seq_len, num_experts)
        routing_mask = routing_mask.transpose(0, 1)  # (seq_len, batch, num_experts)
        # routing_mask = torch.zeros_like(routing_mask)

        # Merge LoRA weights based on routing
        def merge_proj(proj_name, x):
            lora_As = torch.stack([getattr(getattr(expert, proj_name), 'w_lora_A') for expert in self.lora_experts], dim=0)
            lora_Bs = torch.stack([getattr(getattr(expert, proj_name), 'w_lora_B') for expert in self.lora_experts], dim=0)
            # Get scaling for each expert
            alpha = torch.tensor([float(getattr(getattr(expert, proj_name), 'lora_alpha')) for expert in self.lora_experts], device=x.device)
            r_val = torch.tensor([float(getattr(getattr(expert, proj_name), 'r')) for expert in self.lora_experts], device=x.device)
            scaling = (alpha / r_val.sqrt()).view(1, 1, -1, 1, 1)  # (1, 1, num_experts, 1, 1)
            weights = routing_mask.unsqueeze(-1).unsqueeze(-1)  # (seq_len, batch, num_experts, 1, 1)
            # Apply scaling to each expert's A and B before summing
            dynamic_As = (weights * scaling * lora_As.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (seq_len, batch, r, out_dim)
            dynamic_Bs = (weights * scaling * lora_Bs.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (seq_len, batch, out_dim, r)
            dynamic_AB = torch.matmul(dynamic_Bs, dynamic_As).transpose(-1, -2)  # (seq_len, batch, out_dim, out_dim)
            orig_output = eval(f"self.base_layer.{proj_name}").forward(x)
            x_proj = torch.einsum('sbo,sboh->sbh', x, dynamic_AB)  # (seq_len, batch, out_dim)
            return orig_output + x_proj

        if "q" in self.enabled_lora_modules:
            q = merge_proj('q_proj', query)
        else:
            q = self.base_layer.q_proj(query)

        if "k" in self.enabled_lora_modules:
            k = merge_proj('k_proj', key)
        else:
            k = self.base_layer.k_proj(key)

        if "v" in self.enabled_lora_modules:
            v = merge_proj('v_proj', value)
        else:
            v = self.base_layer.v_proj(value)

        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=F._none_or_dtype(key_padding_mask),
            other_name="key_padding_mask",
            target_type=q.dtype,
            check_other=False,
        )

        if attn_mask is not None:
            if attn_mask.dim() == 2:
                correct_2d_size = (tgt_len, src_len)
                if attn_mask.shape != correct_2d_size:
                    raise RuntimeError(
                        f"The shape of the 2D attn_mask is {attn_mask.shape}, but should be {correct_2d_size}.")
                attn_mask = attn_mask.unsqueeze(0)
            elif attn_mask.dim() == 3:
                correct_3d_size = (bsz * self.num_heads, tgt_len, src_len)
                if attn_mask.shape != correct_3d_size:
                    raise RuntimeError(
                        f"The shape of the 3D attn_mask is {attn_mask.shape}, but should be {correct_3d_size}.")
            else:
                raise RuntimeError(f"attn_mask's dimension {attn_mask.dim()} is not supported")

        if attn_mask is not None:
            if attn_mask.size(0) == 1 and attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(0)
            else:
                attn_mask = attn_mask.view(bsz, self.num_heads, -1, src_len)

        dropout_p = 0  # Not required during inference

        q = q.view(tgt_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        k = k.view(src_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        v = v.view(src_len, bsz * self.num_heads, self.head_dim).transpose(0, 1)
        src_len = k.size(1)
        q = q.view(bsz, self.num_heads, tgt_len, self.head_dim)
        k = k.view(bsz, self.num_heads, src_len, self.head_dim)
        v = v.view(bsz, self.num_heads, src_len, self.head_dim)

        attn_output = self.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p, is_causal)
        attn_output = attn_output.permute(2, 0, 1, 3).contiguous().view(bsz * tgt_len, embed_dim)
        if "o" in self.enabled_lora_modules:
            attn_output = merge_proj("proj", attn_output.view(tgt_len, bsz, embed_dim))
            attn_output = attn_output.view(tgt_len, bsz, embed_dim)
        else:
            attn_output = self.base_layer.proj(attn_output)
            attn_output = attn_output.view(tgt_len, bsz, embed_dim)

        if self.batch_first and is_batched:
            return attn_output.transpose(1, 0), None
        return attn_output, None
    
    def forward(self,
                query: torch.Tensor,
                key: torch.Tensor,
                value: torch.Tensor,
                **kwargs
            ):
        return self.forward_module(query, key, value, **kwargs)

# --- TEST: Check if routing_mask all zeros gives base layer output ---
def test_multilora_routing_mask_zero():
    import torch
    from pathlib import Path
    torch.manual_seed(42)
    # Dummy base layer
    mha = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
    # Dummy LoRA experts (same as base)
    SEED = 0
    arch = "ViT-B/16"
    dataset_mode = "DR_level"
    expert_dir = Path("./experts/{}".format(arch.replace("-", "").replace("/", "").lower()))
    lora_experts = [str(expert_file) for expert_file in expert_dir.glob(f"*/*/Noneshots/seed{SEED}/*_LoRA.pt")]
    router = Router(num_experts=2, strategy='uniform', hidden_size=8)
    mlora = MultiLoRALayer(mha, lora_experts, router, params=['q', 'k', 'v', 'o'])
    # Patch router to always return zeros
    mlora.router = lambda x: torch.zeros(x.shape[0], x.shape[1], 2)
    x = torch.randn(3, 5, 8)  # (batch, seq, embed_dim)
    out1, _ = mlora.forward_module(x.transpose(0, 1), x.transpose(0, 1), x.transpose(0, 1))
    out2, _ = mha(x.transpose(0, 1), x.transpose(0, 1), x.transpose(0, 1))
    assert torch.allclose(out1, out2, atol=1e-5), "Outputs do not match when routing_mask is all zero!"
    print("Test passed: MultiLoRALayer with all-zero routing_mask matches base layer output.")


if __name__ == "__main__":
    test_multilora_routing_mask_zero()