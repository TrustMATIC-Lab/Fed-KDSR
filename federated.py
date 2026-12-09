"""PU federated coordination and client-local Stable aggregation.

The native trainer executes each stage as follows: for each communication
round, it sends the current public state to four clients, trains each client
using its own Stable path and frozen stage-entry teacher, then aggregates the
public deltas by training-pool size. Stable parameters remain client-local.
After the stage, clients train Private adapters and update replay memory.

The executed loop is in runtime/sources/fed_kdsr/native/run_pu.py and its
native run_s4 engine. The functions below expose the exact aggregation policy.
"""
from collections import OrderedDict
from typing import Any, Mapping, Optional, Sequence
import torch

CLIENT_IDS = (0, 1, 2, 3)


def update_weights(updates: Sequence[Any], owner_ids: Sequence[int]):
    """Return normalized training-pool sample counts for participating owners."""
    owners = {int(v) for v in owner_ids}
    chosen = [u for u in updates if int(u.client_id) in owners]
    total = float(sum(max(0, int(u.sample_count)) for u in chosen))
    if total <= 0:
        raise RuntimeError("No positive sample counts for aggregation")
    return {int(u.client_id): float(u.sample_count) / total for u in chosen}

def weighted_delta_for_key(
    updates: Sequence[Any],
    weights: Mapping[int, float],
    key: str,
    template: torch.Tensor,
) -> torch.Tensor:
    if not torch.is_floating_point(template):
        return torch.zeros_like(template, device="cpu")
    out = torch.zeros_like(template, dtype=torch.float64, device="cpu")
    for update in updates:
        cid = int(update.client_id)
        if cid in weights:
            out.add_(
                update.delta[key].detach().cpu().to(torch.float64),
                alpha=float(weights[cid]),
            )
    return out.to(template.dtype)


def install_local_aggregation(s4: Any) -> None:
    """Aggregate common parameters; keep Stable keys server-independent."""
    def aggregate_local(
        global_state: Mapping[str, torch.Tensor],
        updates: Sequence[Any],
        plastic_route_used: Optional[Mapping[int, int]],
        stable_route: Optional[Mapping[int, int]],
        enabled: bool,
    ):
        if {int(u.client_id) for u in updates} != set(CLIENT_IDS):
            raise RuntimeError("all four clients required")
        all_weights = s4.update_weights(updates, CLIENT_IDS)
        new_state = OrderedDict()
        stable_key_count = 0
        for key, template in global_state.items():
            key = str(key)
            if key.startswith("stable_slots."):
                new_state[key] = template.detach().cpu().clone()
                stable_key_count += 1
                continue
            if key.startswith("plastic_slots."):
                new_state[key] = template.detach().cpu().clone()
                continue
            if torch.is_floating_point(template):
                new_state[key] = template.detach().cpu() + weighted_delta_for_key(
                    updates, all_weights, key, template.detach().cpu()
                )
            else:
                new_state[key] = template.detach().cpu().clone()
        return new_state, {
            "common_samplecount_weights": dict(all_weights),
            "plastic_slot_samplecount_weights": {},
            "stable_slot_samplecount_weights": {},
            "stable_aggregation": "none_client_local",
            "stable_key_count_kept_local": int(stable_key_count),
        }

    s4.aggregate_dual_depth = aggregate_local
