"""FedCLASS loss from the original PU engine. Draft extraction."""
from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F

def fedclass_official_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_logits: Optional[torch.Tensor],
    previous_active: int,
    alpha: float,
    temperature_old: float,
    temperature_new: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    对齐 skylorh/FedCLASS models/ours.py：
    - CE(logits, labels)
    - q = softmax(logits / temperature_new)
    - Z初始为softmax(logits / temperature_old)
    - Z旧类替换为softmax(old_logits / temperature_old) * (1 - q新类总质量)
    - 不对Z重新归一化
    - alpha * mean(sum(q * log(clip((q+1e-8)/(Z+1e-9)))))
    """
    ce = F.cross_entropy(logits, labels)
    kd = logits.sum() * 0.0
    z_sum_mean = 1.0
    if teacher_logits is not None and int(previous_active) > 0:
        q = F.softmax(logits / float(temperature_new), dim=1)
        z_current_old_temp = F.softmax(
            logits / float(temperature_old), dim=1
        )
        old_prob = F.softmax(
            teacher_logits[:, : int(previous_active)]
            / float(temperature_old),
            dim=1,
        ).detach()
        new_mass_q = q[:, int(previous_active):].sum(dim=1, keepdim=True)
        ratio = 1.0 - new_mass_q
        z = torch.cat(
            [
                old_prob * ratio,
                z_current_old_temp[:, int(previous_active):],
            ],
            dim=1,
        )
        ratio_term = torch.clamp(
            1e-8 + q / (1e-9 + z),
            min=1e-9,
            max=1e3,
        )
        kd = float(alpha) * torch.mean(
            torch.sum(q * torch.log(ratio_term), dim=1)
        )
        z_sum_mean = float(z.sum(dim=1).mean().detach().item())
    loss = ce + kd
    return loss, {
        "classification_loss": float(ce.detach().item()),
        "knowledge_transfer_loss": float(kd.detach().item()),
        "official_z_sum_mean_not_forced_to_one": z_sum_mean,
        "temperature_old": float(temperature_old),
        "temperature_new": float(temperature_new),
        "alpha": float(alpha),
    }
