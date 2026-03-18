import torch 
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """Class-aware contrastive loss.

    When labels are provided, same-class samples are treated as positives
    and are excluded from the negative denominator to reduce false-negative
    pressure in low-class-count settings (e.g., binary classification).
    """
    def __init__(self, temperature=0.3):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z_i, z_j, labels=None):
        B = z_i.size(0)
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)

        # Concatenate both views -> (2B, d)
        z = torch.cat([z_i, z_j], dim=0)
        logits = torch.mm(z, z.t()) / self.temperature
        mask_self = ~torch.eye(2 * B, dtype=torch.bool, device=z.device)

        if labels is None:
            # Unsupervised fallback (InfoNCE)
            all_logits = logits.masked_fill(~mask_self, float("-inf"))
            log_denom = torch.logsumexp(all_logits, dim=1)
            idx = torch.arange(B, device=z.device)
            pos_logits = torch.cat([
                logits[idx, idx + B],      # i -> i+B
                logits[idx + B, idx],      # i+B -> i
            ], dim=0)
            return -(pos_logits - log_denom).mean()

        labels = labels.view(-1)
        if labels.size(0) != B:
            raise ValueError(f"Expected {B} labels, got {labels.size(0)}")

        labels_2b = torch.cat([labels, labels], dim=0)
        same_class = labels_2b.unsqueeze(0) == labels_2b.unsqueeze(1)
        pos_mask = same_class & mask_self
        neg_mask = (~same_class) & mask_self

        # Denominator excludes same-class samples to avoid false negatives.
        neg_logits = logits.masked_fill(~neg_mask, float("-inf"))
        log_neg_denom = torch.logsumexp(neg_logits, dim=1)

        # Fallback if an anchor has no negatives in batch.
        no_neg = ~torch.isfinite(log_neg_denom)
        if no_neg.any():
            all_logits = logits.masked_fill(~mask_self, float("-inf"))
            log_neg_denom[no_neg] = torch.logsumexp(all_logits[no_neg], dim=1)

        log_prob_pos = logits - log_neg_denom.unsqueeze(1)
        pos_counts = pos_mask.sum(dim=1)
        valid = pos_counts > 0
        if not valid.any():
            return logits.new_tensor(0.0)

        loss_per_anchor = -(
            log_prob_pos.masked_fill(~pos_mask, 0.0).sum(dim=1)
            / pos_counts.clamp_min(1)
        )
        return loss_per_anchor[valid].mean()
