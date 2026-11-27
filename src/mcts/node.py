from typing import Any
from dataclasses import dataclass

@dataclass
class Node:
    """A u-MCTS node."""
    id: int = None
    value: Any  = None
    parent: 'Node' = None
    leaf: bool = True
    action: int = None  # action on the edge parent -> this node (None for the root)
