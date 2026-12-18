"""Random-stream helpers."""


def skip_draws(rng, sizes, cap=150):
    """The full experiment also scores baselines that subsample from the trial
    generator. Repeating those draws keeps the trials identical to the paper's."""
    for n in sizes:
        if n > cap:
            rng.choice(n, cap, replace=False)
