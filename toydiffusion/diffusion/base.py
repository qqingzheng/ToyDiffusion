class DiffusionBase:
    def __init__(self) -> None:
        if (
            not hasattr(self, "T")
            or not hasattr(self, "alphas")
            or not hasattr(self, "alphas_bar")
            or not hasattr(self, "betas")
            or not hasattr(self, "betas_bar")
        ):
            raise NotImplementedError()
