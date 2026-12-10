"""Recommender names shared by train, recommend, and report."""

from __future__ import annotations

from enum import StrEnum


class Model(StrEnum):
    ALS = "als"
    EASE = "ease"
    ITEM_KNN = "itemknn"
    LOGREG = "logreg"
    RDLAE = "rdlae"
    SASREC = "sasrec"
    TWO_TOWER = "two_tower"

    def entry(self, kind: str) -> str:
        return f"res_sys.modeling.{self.value}.{kind}"
