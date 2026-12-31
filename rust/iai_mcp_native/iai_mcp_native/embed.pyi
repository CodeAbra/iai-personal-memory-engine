# ruff: noqa: E501, F401, F403, F405

import builtins
import typing
__all__ = [
    "Embedder",
]

@typing.final
class Embedder:
    def __new__(cls, model_id: typing.Optional[builtins.str] = None, revision: typing.Optional[builtins.str] = None, pool: typing.Optional[builtins.str] = None) -> Embedder:
        ...
    def encode(self, text: builtins.str) -> builtins.list[builtins.float]:
        ...
