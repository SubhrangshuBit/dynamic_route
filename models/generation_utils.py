import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer, util

def generate_caption(
    llm,
    tokenizer,
    inputs_embeds,
    attention_mask,
    max_new_tokens=50,
    temperature=1.0,
    top_k=10,
    no_repeat_ngram_size=3,
    use_semantic_early_stop=False,
    semantic_window=3,
    semantic_threshold=0.9,
):
    device = inputs_embeds.device

    generated_ids = []
    past_key_values = None
    cur_embeds = inputs_embeds  # [B, T_init, D]
    cur_attn_mask = attention_mask  # [B, T_init]
    previous_sentences = []
    hidden_state_buffer = [] if use_semantic_early_stop else None

    ###### multimodal prefill phase
    # prefill_output, kv_cache_list = llm(
    #     inputs_embeds,
    #     attention_mask=attention_mask,
    # )

    for token_idx in range(max_new_tokens):
        ic(token_idx)
        outputs = llm(
            input_ids=None,
            inputs_embeds=cur_embeds,
            attention_mask=cur_attn_mask,
            use_cache=True,
            return_dict=True
        )

        logits = outputs["logits"][:, -1, :]  # last token logits
        hidden_state_buffer.append(logits)

        stop_flags = should_stop_by_semantic_similarity(
            hidden_state_buffer,
            window=semantic_window,
            similarity_threshold=semantic_threshold,
        )

        if stop_flags.all():
            ic("Stopping early due to semantic similarity.")
            break

        # Apply no repeat n-gram filtering
        if no_repeat_ngram_size > 0:
            ic("Applying no repeat n-gram filtering")
            prev_input_ids = torch.cat(generated_ids, dim=1) if generated_ids else torch.empty((cur_embeds.size(0), 0), dtype=torch.long, device=device)
            logits = prevent_repeat_ngrams(logits, prev_input_ids, no_repeat_ngram_size)
            del prev_input_ids

        next_token = sample_next_token(logits, temperature=temperature, top_k=top_k)
        generated_ids.append(next_token.unsqueeze(0))

        if (next_token == tokenizer.eos_token_id).all():
            break

        del outputs
        del logits
        torch.cuda.empty_cache()


        # Get new embedding and concat to previous
        next_token_embed = llm.get_input_embeddings()(next_token).unsqueeze(1)  # [B, 1, D]
        # ic(next_token_embed.shape, cur_embeds.shape)
        cur_embeds = torch.cat([cur_embeds, next_token_embed], dim=1)  # [B, T_gen, D]
        # Expand attention mask
        cur_attn_mask = torch.cat([cur_attn_mask, torch.ones((cur_attn_mask.size(0), 1), dtype=cur_attn_mask.dtype, device=cur_attn_mask.device)], dim=1)


    # [B, T_gen] -> decode
    ic(len(generated_ids), generated_ids[0].shape)
    generated_ids = torch.cat(generated_ids, dim=1)
    decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    return decoded

    
def sample_next_token(logits, temperature=1.0, top_k=0):
    """
    Sample the next token from the logits.
    Args:
        logits: The logits for the next token.
        temperature: The temperature for sampling.
        top_k: The number of top tokens to consider for sampling.
    Returns:
        The sampled token id.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be greater than 0.")
    
    # Apply temperature
    logits = logits / temperature
    
    # Apply top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))  # safety
        values, indices = torch.topk(logits, top_k)
        probs = F.softmax(values, dim=-1)
        assert torch.all(probs >= 0) and torch.all(probs <= 1), "Probabilities must be in [0, 1]"
        assert not torch.isnan(probs).any(), "Probabilities must not contain NaN values"
        assert probs.sum(dim=-1).gt(0).all(), "Probabilities must sum to greater than 0"
        next_token_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        next_token = torch.gather(indices, 1, next_token_idx.unsqueeze(1)).squeeze(1)
    else:
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)

    return next_token

def prevent_repeat_ngrams(logits, input_ids, no_repeat_ngram_size):
    """
    For each sequence in the batch, ban tokens that would form repeated n-grams.
    """
    batch_size, vocab_size = logits.size()
    for b in range(batch_size):
        generated = input_ids[b].tolist()
        if len(generated) < no_repeat_ngram_size - 1:
            continue

        ngram_dict = {}
        for i in range(len(generated) - no_repeat_ngram_size + 1):
            prefix = tuple(generated[i:i + no_repeat_ngram_size - 1])
            next_token = generated[i + no_repeat_ngram_size - 1]
            if prefix not in ngram_dict:
                ngram_dict[prefix] = set()
            ngram_dict[prefix].add(next_token)

        current_prefix = tuple(generated[-(no_repeat_ngram_size - 1):])
        banned = ngram_dict.get(current_prefix, set())
        ic(banned)
        for token_id in banned:
            logits[b, token_id] = 0.0 #float('-inf')

    return logits

def compute_cosine_sim(a: torch.Tensor, b: torch.Tensor):
    """
    Compute cosine similarity between two tensors along the feature dimension.
    Assumes shape [B, D].
    """
    a_norm = F.normalize(a, dim=-1)
    b_norm = F.normalize(b, dim=-1)
    return (a_norm * b_norm).sum(dim=-1)  # shape: [B]

def should_stop_by_semantic_similarity(
    hidden_states: list,
    window: int = 3,
    similarity_threshold: float = 0.9,
):
    """
    Decides whether to stop generation early based on semantic similarity between
    the most recent `window` hidden states.

    Args:
        hidden_states (list[torch.Tensor]): list of last token hidden states (each of shape [B, D]).
        window (int): how many previous steps to consider.
        similarity_threshold (float): stop if cosine sim > threshold across `window` steps.

    Returns:
        stop_flags (torch.BoolTensor): shape [B], True for batches that should stop.
    """
    if len(hidden_states) < window + 1:
        return torch.zeros(hidden_states[0].size(0), dtype=torch.bool, device=hidden_states[0].device)

    similarities = []
    for i in range(1, window + 1):
        sim = compute_cosine_sim(hidden_states[-1], hidden_states[-1 - i])  # [B]
        similarities.append(sim)

    stacked_sims = torch.stack(similarities, dim=0)  # [window, B]
    mean_sim = stacked_sims.mean(dim=0)  # [B]
    stop_flags = mean_sim > similarity_threshold

    return stop_flags  # shape: [B]

