"""Abstract classes and protocols used throughout the CASPr codebase.

Best practice to import them is to follow this pattern:

```py
import caspr.abc as abc


class MyConcreteClass(abc.MyAbstracClass): ...
```
"""

from .embedder import Embedder
from .vocabulary import Vocabulary

__all__ = ["Embedder", "Vocabulary"]
