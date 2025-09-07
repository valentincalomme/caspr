from typing import Self

import torch
from torch import nn


class DynamicModuleMixin(nn.Module):
    """Mixin used by modules that can change during their lifetime.

    Provides a `bind_optimizer` method which ensures that dynamically created parameters
    are being tracked by the optimizer and are therefore being trained as well.
    """

    __slots__ = ("__optimizer",)

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.__optimizer: torch.optim.Optimizer | None = None
        super().__init__(*args, **kwargs)

    @property
    def optimizer(self) -> torch.optim.Optimizer | None:
        return self.__optimizer

    def bind_optimizer(self, optimizer: torch.optim.Optimizer) -> Self:
        """Binds an optimizer and adds all untracked parameters."""
        optimizer.add_param_group({
            "params": list(
                set(self.parameters()).difference({
                    parameter
                    for group in optimizer.param_groups
                    for parameter in group["params"]
                })
            )
        })

        self.__optimizer = optimizer

        return self
