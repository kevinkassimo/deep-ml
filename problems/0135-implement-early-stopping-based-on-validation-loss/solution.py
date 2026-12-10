from typing import Tuple

def early_stopping(val_losses: list[float], patience: int, min_delta: float) -> Tuple[int, int]:
    # Your code here
    min_loss, min_loss_index = float('inf'), -1
    if not val_losses:
        return (min_loss, min_loss_index)
    remaining_patience = patience
    for i, loss in enumerate(val_losses):
        remaining_patience -= 1
        if loss < min_loss:
            if min_loss - loss > min_delta:
                remaining_patience = patience
                min_loss, min_loss_index = loss, i
        if remaining_patience <= 0:
            return i, min_loss_index
        
    return (len(val_losses) - 1, min_loss_index)