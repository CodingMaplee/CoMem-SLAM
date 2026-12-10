"""Separate head initialization randomness from frozen observation sampling."""
from comem.models.current_competition_precenter_v3 import graph as original_graph


def graph(cfg,device='cuda'):
    model_cfg={**cfg,'seed':cfg['network_seed']}
    return original_graph(model_cfg,device=device)


def objective_state(state,objective):
    if objective not in ('absolute','relative','calibration'):
        raise ValueError(objective)
    cfg={**state[0],'joint_frame_weight':state[0]['fixed_weights'][objective]}
    return (cfg,*state[1:])
