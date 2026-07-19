"""Hypothesis strategies for embedders."""

from hypothesis import strategies as st

from caspr.embedder import Embedder


def embedders(*, use_dropout: bool = True) -> st.SearchStrategy[Embedder]:
    """Sample random embedders."""

    @st.composite
    def _embedder(draw: st.DrawFn) -> Embedder:
        out_dim = draw(st.integers(min_value=1, max_value=32))
        kernel_dim = draw(st.integers(min_value=1, max_value=32))
        n_head = draw(
            st.integers(min_value=1, max_value=kernel_dim).filter(
                lambda n_head: kernel_dim % n_head == 0
            )
        )

        return Embedder(
            out_dim=out_dim,
            kernel_dim=kernel_dim,
            n_head=n_head,
            activation=draw(st.sampled_from(["gelu", "relu"])),
            feedforward_multiplier=draw(st.integers(min_value=1, max_value=8)),
            dropout=draw(st.floats(min_value=0.0, max_value=0.5))
            if use_dropout
            else 0.0,
        )

    return _embedder()
