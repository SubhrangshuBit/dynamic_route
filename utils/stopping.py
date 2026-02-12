import torch
from transformers import StoppingCriteria

class StopOnTokenSequenceAll(StoppingCriteria):
    """
    Stopping criteria that stops generation when ALL sequences in the batch
    have generated the specified token sequence.
    """
    def __init__(self, stop_ids: list[int]):
        super().__init__()
        self.stop_ids = stop_ids
        self.n = len(stop_ids)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.size(1) < self.n:
            return False
        tail = input_ids[:, -self.n:]  # [B, n]
        stop = torch.tensor(self.stop_ids, device=tail.device).view(1, -1)
        # stop when ALL batch items match the stop sequence at the end
        return bool(torch.all(tail.eq(stop)).item())