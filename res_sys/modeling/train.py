"""Train a recommender."""

from __future__ import annotations

import importlib

from res_sys.modeling.models import Model


def train(model: Model | str, **kwargs) -> None:
    target = Model(model)
    module = importlib.import_module(target.entry("train"))
    module.train(**kwargs)


def main() -> None:
    import sys

    try:
        model = Model(sys.argv[1])
    except (IndexError, ValueError):
        names = "|".join(model.value for model in Model)
        raise SystemExit(f"usage: python -m res_sys.modeling.train <{names}>") from None
    train(model)


if __name__ == "__main__":
    main()
