"""Utilidades para tornar as execuções reproduzíveis."""

import random

import numpy as np
import torch


def set_global_seed(seed: int, *, deterministic: bool = True) -> None:
    """Configura a mesma semente nos geradores utilizados pelo projeto."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    # Falha explicitamente caso alguma operação não possua implementação
    # determinística, em vez de apenas emitir um aviso silenciosamente ignorável.
    torch.use_deterministic_algorithms(deterministic, warn_only=False)


def seed_worker(_: int) -> None:
    """Inicializa cada processo do DataLoader com uma semente derivada."""
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)

