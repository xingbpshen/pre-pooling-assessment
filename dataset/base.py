"""Common interface of the setups."""


class Setup:
    """A setup yields trials. Each trial is the recipient's fitting fold (f),
    validation fold (v), fresh evaluation fold (e) and the donor (m), as
    (Xf, yf, Xv, yv, Xe, ye, Xm, ym)."""
    name = ""
    ridge = None         # L2 penalty of the logistic model
    boot_seed = 0        # seed of the bootstrap threshold, separate from the trial seed

    def trials(self):
        raise NotImplementedError
