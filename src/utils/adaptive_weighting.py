import torch


def adapt_weight_RBA(bclosses, weights, ETA=0.5, GAMMA=0.5):
    for key in bclosses.keys():
        if weights.get(key) is not None:
            r_norm = (
                ETA
                * torch.abs(torch.sqrt(bclosses[key]))
                / torch.max(torch.abs(torch.sqrt(bclosses[key])))
            )
            weights[key] = (weights[key] * GAMMA + r_norm * (1.0 - GAMMA)).detach()
    return weights
