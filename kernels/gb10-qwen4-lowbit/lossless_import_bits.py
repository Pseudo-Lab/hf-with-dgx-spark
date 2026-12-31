"""Compare packed bytes including length-one tensors with a step greater than one."""

import hashlib

import torch


def bits(t):
    # Flattening alone can preserve a non-unit stride on a singleton.
    return t.detach().unsqueeze(-1).view(torch.uint8).contiguous().flatten()


def checksum(t):
    return hashlib.sha256(bits(t).cpu().numpy()).hexdigest()
