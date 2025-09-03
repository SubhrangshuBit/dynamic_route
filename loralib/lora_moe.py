import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import timm.models.vision_transformer as tvis
from typing import List, Optional
from .sinkhorn import SinkhornDistance
from utils.tools import _low_rank_svd

class Router(nn.Module):
    """
    Routes tokens to LoRA experts using Arrow or other strategies.
    """
    def __init__(self, 
                 num_experts: int, 
                 strategy: str = 'arrow', 
                 k: int = 3, 
                 hidden_size: int = 768
            ) -> None:
        super().__init__()
        self.k = k
        self.strategy = strategy
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.routing_map = []
        self.W: dict = {}  # Routing weights, set by routing algo
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_routing_mask(self, x):
        # Compute a new mask for each input and detach
        mask = self.forward(x)
        return mask.detach()
    
    def set_arrow_weights(self, 
                          lora_experts: List[nn.Module],
                        #   base_wt: torch.Tensor, # Experiment-3
                          param_name: str = 'q_proj'
                        ) -> None:
        """
        Representative module vector initialization
        For each expert, compute SVD(A @ B.T), take first right singular vector as router weight.
        Parameters:
        ----------
        lora_experts: List[nn.Module]
            List of low-rank expert modules
        param_name: str (default=q_proj)
            Name of the projection weight within each low-rank module
        
        Returns:
        -------
        self.W: (num_experts, hidden_dim)
            Representative vectors for each lora module projection
        """
        W = []
        for expert in lora_experts:

            # Get projection weights of expert
            for name, params in expert.named_parameters():
                if "w_lora_A" in name:
                    A = params.data.to(torch.float32)  # (r, out)
                elif "w_lora_B" in name:
                    B = params.data.to(torch.float32)  # (out, r)
                else:
                    continue

            # Singular value decomposition
            # --- Experiment-3 --- #
            # assert M.size() == base_wt.size()
            # M = torch.matmul(B, A) + base_wt
            # -------------------- #
            M = torch.matmul(B, A)  # (out, out)
            _, s, v = torch.linalg.svd(M.to(torch.float32))
            # _, s, v = _low_rank_svd(A=A, B=B)

            # Weight representative vector
            # v1 = torch.sum(s*v, dim=1)/torch.sum(s)  # (out,)
            v1 = v[:, 0]  # (out,)
            
            # Project v1 to hidden_dim if needed (pad or truncate)
            if v1.shape[0] != self.hidden_size:
                if v1.shape[0] < self.hidden_size:
                    v1 = F.pad(v1, (0, self.hidden_size - v1.shape[0]))
                else:
                    v1 = v1[:self.hidden_size]
            W.append(v1)
        self.W[param_name] = torch.stack(W, dim=0).to(self.device)  # (num_experts, hidden_dim)

    
    def get_arrow_weights(self, param_name: str = 'q_proj'):
        return self.W[param_name]
    

    def forward(self, 
                x: torch.Tensor,
                routing_vectors: torch.Tensor=None,
            ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_dim)
        Returns:
            probs: (batch, seq_len, num_experts)
        """
        # --- Routing mechanism: Arrow --- #
        if self.strategy == 'arrow':
            # Arrow Routing: logits = abs(Wh)
            logits = torch.einsum('eh,bsh->bse', routing_vectors, x).abs()  # (batch, seq_len, num_experts)
            k = min(self.k, self.num_experts)
            topk = logits.topk(k, dim=-1)
            mask = torch.full_like(logits, float('-inf'))
            mask.scatter_(-1, topk.indices, topk.values)
            probs = torch.softmax(mask, dim=-1)
            self.routing_map += probs.detach().cpu()
            return probs
        
        # --- Routing mechanism: Optimal Transport --- #
        elif self.strategy == "ot":
            # x: (batch, seq_len, hidden_dim), routing_vectors: (num_experts, hidden_dim)
            batch, seq_len, _ = x.shape
            sinkhorn_dist = SinkhornDistance(eps=0.1, max_iter=100, device=x.device)
            dist, P, C = sinkhorn_dist(x, routing_vectors)
            # print("Sinkhorn distance: {:.3f} of shape {}".format(dist.item(), dist.size()))
            # print("Coupling matrix: {} of shape {}".format(P, P.size()))
            # Use coupling matrix as the probabilities
            probs = torch.tensor(P, device=x.device, dtype=x.dtype) # (batch, seq_len, num_experts)
            self.routing_map += probs.detach().cpu()
            return probs
        
        # --- Routing mechanism: Uniform --- #
        elif self.strategy == 'uniform':
            batch, seq_len, _ = x.shape
            probs = torch.full((batch, seq_len, self.num_experts),
                               1.0 / self.num_experts,
                               device=x.device, 
                               dtype=x.dtype
                            )
            self.routing_map += probs.detach().cpu()
            return probs
        
        # --- Routing mechanism: Zeros --- #
        elif self.strategy.lower() == "zeroshot":
            batch, seq_len, hidden_dim = x.shape
            probs = torch.zeros((batch, seq_len, self.num_experts),
                               device=x.device, 
                               dtype=x.dtype
                            )
            self.routing_map += probs.detach().cpu()
            return probs
        
        # --- Routing mechanism: Ones --- #
        elif self.strategy.lower() == "oneshot":
            batch, seq_len, hidden_dim = x.shape
            probs = torch.ones((batch, seq_len, self.num_experts),
                               device=x.device, 
                               dtype=x.dtype
                            )
            self.routing_map += probs.detach().cpu()
            return probs
        else:
            probs = None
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
        if isinstance(base_layer, nn.MultiheadAttention):
            self.batch_first = self.base_layer.batch_first
        elif isinstance(base_layer, tvis.Attention):
            self.batch_first = True
        else:
            raise ValueError("Not implemented")
        self.enabled_lora_modules = kwargs.get("params", [])
        
        # Expert modules
        assert len(lora_experts) > 0, "No experts."     
        self.lora_experts = nn.ModuleList(lora_experts)

        # Routing function
        self.router = router
                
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

            # Cache the routing vectors
            self.router.set_arrow_weights(self.lora_experts, param_name=proj_name)
        
        self.scaled_dot_product_attention = F.scaled_dot_product_attention

    def forward_module_mha(self, 
                       query: torch.Tensor, 
                       key: torch.Tensor, 
                       value: torch.Tensor, 
                       key_padding_mask: Optional[torch.Tensor] = None,
                       attn_mask: Optional[torch.Tensor] = None,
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
        key_padding_mask = F._canonical_mask(mask=key_padding_mask,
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


        # --- Experiment - 2: One adapter for all network --- #
        # if routing_mask is None:
        #     routing_mask = self.router.get_routing_mask(query.transpose(1, 0))
        # --------------------------------------------------- #
        # --- Experiment - 3: SVD(Base layer + Projection layer) --- #
        # base_layer_weight = getattr(getattr(self.base_layer, proj_name), "weight").to(x.device)
        # self.router.set_arrow_weights(self.lora_experts, base_layer_weight, param_name=proj_name)
        # ---------------------------------------------------------- #
        # --- Experiment - 1: One adapter for all tokens --- #
        # def select_one_expert_for_all_tokens(weights):
        #     # Step 1: Aggregate the weights across seq_len (dim=1)
        #     expert_scores = weights.sum(dim=1)  # shape: (batch, num_experts)
        #     # Step 2: Choose the expert with max aggregated weight for each batch
        #     best_expert = expert_scores.argmax(dim=-1)  # shape: (batch,)
        #     # Step 3: Create binary mask
        #     batch_size, seq_len, num_experts = weights.shape
        #     binary_mask = torch.zeros_like(weights, dtype=torch.int)
        #     for b in range(batch_size):
        #         binary_mask[b, :, best_expert[b]] = 1
        #     return binary_mask
        # bin_routing_mask = select_one_expert_for_all_tokens(routing_mask)
        # weights = bin_routing_mask.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)  # (seq_len, batch, num_experts, 1, 1) 
        # ---------------------------------------------------------- #

        # Merge LoRA weights based on routing
        def merge_proj(proj_name, x):
            # Generate the routing mask
            if self.router.strategy in ["arrow", "ot"]:
                routing_vectors = self.router.get_arrow_weights(param_name=proj_name)
            else:
                routing_vectors = None
            routing_mask = self.router.forward(x.transpose(0, 1), routing_vectors)  # (batch, seq_len, num_experts)
            weights = routing_mask.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)  # (seq_len, batch, num_experts, 1, 1) 

            # Low-rank adapters of each projection layer (W_q, W_k, W_v or W_out)            
            lora_As = torch.stack([getattr(getattr(expert, proj_name), 'w_lora_A') for expert in self.lora_experts], dim=0)
            lora_Bs = torch.stack([getattr(getattr(expert, proj_name), 'w_lora_B') for expert in self.lora_experts], dim=0)
            
            # Get scaling for each expert
            alpha = torch.tensor([float(getattr(getattr(expert, proj_name), 'lora_alpha')) for expert in self.lora_experts], device=x.device)
            r_val = torch.tensor([float(getattr(getattr(expert, proj_name), 'r')) for expert in self.lora_experts], device=x.device)
            scaling = (alpha / r_val.sqrt()).view(1, 1, -1, 1, 1)  # (1, 1, num_experts, 1, 1)
            
            # Apply routing weights and scaling to each expert's A and B before summing
            dynamic_As = (weights * lora_As.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (seq_len, batch, r, out_dim)
            dynamic_Bs = (weights * lora_Bs.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (seq_len, batch, out_dim, r)
            dynamic_AB = torch.matmul(dynamic_Bs, dynamic_As).transpose(-1, -2)  # (seq_len, batch, out_dim, out_dim)
            
            # Merge the LoRA output and original output
            orig_output = eval(f"self.base_layer.{proj_name}").forward(x)
            x_proj = torch.einsum('sbo,sboh->sbh', x, dynamic_AB)  # (seq_len, batch, out_dim)
            return orig_output + x_proj

        # Query
        if "q" in self.enabled_lora_modules:
            q = merge_proj('q_proj', query)
        else:
            q = self.base_layer.q_proj(query)

        # Key
        if "k" in self.enabled_lora_modules:
            k = merge_proj('k_proj', key)
        else:
            k = self.base_layer.k_proj(key)

        # Value
        if "v" in self.enabled_lora_modules:
            v = merge_proj('v_proj', value)
        else:
            v = self.base_layer.v_proj(value)

        attn_mask = F._canonical_mask(mask=attn_mask,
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
                    raise RuntimeError(f"The shape of the 2D attn_mask is {attn_mask.shape}, but should be {correct_2d_size}.")
                attn_mask = attn_mask.unsqueeze(0)
            
            elif attn_mask.dim() == 3:
                correct_3d_size = (bsz * self.num_heads, tgt_len, src_len)
                if attn_mask.shape != correct_3d_size:
                    raise RuntimeError(f"The shape of the 3D attn_mask is {attn_mask.shape}, but should be {correct_3d_size}.")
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
    
    def forward_module_timm(self, 
                            x: torch.Tensor, 
                            attn_mask: Optional[torch.Tensor] = None, 
                            is_causal: bool = False):
        """
        Forward proxy for MultiLoRA.
        Args:
            x: 3*(seq_len, batch, hidden_dim)
            attn_mask: (seq_len, batch)
            **kwargs: as per base_layer
        Returns:
            out: output of base_layer with routed LoRA applied to query, key, and value
        """
        B, N, C = x.shape
        # --- Experiment - 2: One adapter for all network --- #
        # if routing_mask is None:
        #     routing_mask = self.router.get_routing_mask(query.transpose(1, 0))
        # --------------------------------------------------- #

        # Merge LoRA weights based on routing
        def merge_proj(proj_name, x):
            # Generate the routing mask
            if self.router.strategy in ["arrow", "ot"]:
                self.router.set_arrow_weights(self.lora_experts, param_name=proj_name)
                # --- Experiment - 3: SVD(Base layer + Projection layer) --- #
                # base_layer_weight = getattr(getattr(self.base_layer, proj_name), "weight").to(x.device)
                # self.router.set_arrow_weights(self.lora_experts, base_layer_weight, param_name=proj_name)
                # ---------------------------------------------------------- #
            routing_mask = self.router.forward(x.transpose(0, 1))  # (batch, seq_len, num_experts)
            # --- Experiment - 1: One adapter for all tokens --- #
            # def select_one_expert_for_all_tokens(weights):
            #     # Step 1: Aggregate the weights across seq_len (dim=1)
            #     expert_scores = weights.sum(dim=1)  # shape: (batch, num_experts)
            #     # Step 2: Choose the expert with max aggregated weight for each batch
            #     best_expert = expert_scores.argmax(dim=-1)  # shape: (batch,)
            #     # Step 3: Create binary mask
            #     batch_size, seq_len, num_experts = weights.shape
            #     binary_mask = torch.zeros_like(weights, dtype=torch.int)
            #     for b in range(batch_size):
            #         binary_mask[b, :, best_expert[b]] = 1
            #     return binary_mask
            # bin_routing_mask = select_one_expert_for_all_tokens(routing_mask)
            # weights = bin_routing_mask.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)  # (seq_len, batch, num_experts, 1, 1) 
            # ---------------------------------------------------------- #
            weights = routing_mask.transpose(0, 1).unsqueeze(-1).unsqueeze(-1)  # (seq_len, batch, num_experts, 1, 1) 

            # Low-rank adapters of each projection layer (W_q, W_k, W_v or W_out)            
            lora_As = torch.stack([getattr(getattr(expert, proj_name), 'w_lora_A') for expert in self.lora_experts], dim=0)
            lora_Bs = torch.stack([getattr(getattr(expert, proj_name), 'w_lora_B') for expert in self.lora_experts], dim=0)
            
            # Get scaling for each expert
            alpha = torch.tensor([float(getattr(getattr(expert, proj_name), 'lora_alpha')) for expert in self.lora_experts], device=x.device)
            r_val = torch.tensor([float(getattr(getattr(expert, proj_name), 'r')) for expert in self.lora_experts], device=x.device)
            scaling = (alpha / r_val.sqrt()).view(1, 1, -1, 1, 1)  # (1, 1, num_experts, 1, 1)
            
            # Apply routing weights and scaling to each expert's A and B before summing
            dynamic_As = (weights * lora_As.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (seq_len, batch, r, out_dim)
            dynamic_Bs = (weights * lora_Bs.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (seq_len, batch, out_dim, r)
            dynamic_AB = torch.matmul(dynamic_Bs, dynamic_As).transpose(-1, -2)  # (seq_len, batch, out_dim, out_dim)
            
            # Merge the LoRA output and original output
            orig_output = eval(f"self.base_layer.{proj_name}").forward(x)
            x_proj = torch.einsum('sbo,sboh->sbh', x, dynamic_AB)  # (seq_len, batch, out_dim)
            return orig_output + x_proj

        # Query
        if "q" in self.enabled_lora_modules:
            q = merge_proj('q_proj', x)
        else:
            q = self.base_layer.q_proj(x)

        # Key
        if "k" in self.enabled_lora_modules:
            k = merge_proj('k_proj', x)
        else:
            k = self.base_layer.k_proj(x)

        # Value
        if "v" in self.enabled_lora_modules:
            v = merge_proj('v_proj', x)
        else:
            v = self.base_layer.v_proj(x)

        # Reshape for multi-head
        q = q.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # (B, num_heads, N, head_dim)
        k = k.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        # Apply normalization if available
        if hasattr(self, 'q_norm'):
            q = self.base_layer.q_norm(q)
        if hasattr(self, 'k_norm'):
            k = self.base_layer.k_norm(k)

        # Scaled dot-product attention
        q = q * self.scale
        attn = torch.matmul(q, k.transpose(-2, -1))  # (B, num_heads, N, N)
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = attn.softmax(dim=-1)
        if hasattr(self, 'attn_drop'):
            attn = self.attn_drop(attn)
        x = torch.matmul(attn, v)  # (B, num_heads, N, head_dim)
        x = x.transpose(1, 2).reshape(B, N, C)
        if "o" in self.enabled_lora_modules:
            x = merge_proj("proj", x)
        else:
            x = self.base_layer.proj(x)
        if hasattr(self, 'proj_drop'):
            x = self.proj_drop(x)
        return x
    
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, **kwargs):
        if isinstance(self.base_layer, nn.MultiheadAttention):
            return self.forward_module_mha(query, key, value, **kwargs)
        elif isinstance(self.base_layer, tvis.Attention):
            return self.forward_module_timm(query, key, value, **kwargs)