"""Sampled ranking losses for SASRec (BPR, gBCE) on top of RePlay's SampledLossBase."""

from __future__ import annotations

from collections.abc import Callable

from replay.data.nn.schema import TensorMap
from replay.nn.loss.base import SampledLossBase, mask_negative_logits
import torch


class BPRSampled(SampledLossBase):
    """Bayesian Personalized Ranking: -log σ(s+ − s−) по сэмплированным негативам."""

    def __init__(self, negative_labels_ignore_index: int = -100) -> None:
        super().__init__()
        self.negative_labels_ignore_index = negative_labels_ignore_index
        self._logits_callback = None

    @property
    def logits_callback(self) -> Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]:
        if self._logits_callback is None:
            raise AttributeError("The callback for getting logits is not defined")
        return self._logits_callback

    @logits_callback.setter
    def logits_callback(self, func: Callable | None) -> None:
        self._logits_callback = func

    def forward(
        self,
        model_embeddings: torch.Tensor,
        feature_tensors: TensorMap,  # noqa: ARG002
        positive_labels: torch.LongTensor,
        negative_labels: torch.LongTensor,
        padding_mask: torch.BoolTensor,  # noqa: ARG002
        target_padding_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        sampled = self.get_sampled_logits(
            model_embeddings, positive_labels, negative_labels, target_padding_mask
        )
        pos = sampled["positive_logits"]
        neg = sampled["negative_logits"]
        neg = mask_negative_logits(
            neg,
            sampled["negative_labels"],
            sampled["positive_labels"],
            self.negative_labels_ignore_index,
        )
        ignored = sampled["negative_labels"] == self.negative_labels_ignore_index
        # [M, K]
        pairwise = torch.nn.functional.logsigmoid(pos - neg)
        pairwise = pairwise.masked_fill(ignored, 0.0)
        valid = (~ignored).sum(dim=-1).clamp_min(1)
        return -(pairwise.sum(dim=-1) / valid).mean()


class GBCESampled(SampledLossBase):
    """gBCE (gSASRec): калиброванный BCE по негативам.

    t = α * (|I| − 1) / K,  L = −log σ(s+) − mean log(1 − σ(s−)^t)
    """

    def __init__(
        self,
        n_items: int,
        num_negatives: int,
        alpha: float = 0.75,
        log_epsilon: float = 1e-6,
        negative_labels_ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.n_items = n_items
        self.num_negatives = num_negatives
        self.alpha = alpha
        self.t = alpha * (n_items - 1) / max(num_negatives, 1)
        self.log_epsilon = log_epsilon
        self.negative_labels_ignore_index = negative_labels_ignore_index
        self._logits_callback = None

    @property
    def logits_callback(self) -> Callable[[torch.Tensor, torch.Tensor | None], torch.Tensor]:
        if self._logits_callback is None:
            raise AttributeError("The callback for getting logits is not defined")
        return self._logits_callback

    @logits_callback.setter
    def logits_callback(self, func: Callable | None) -> None:
        self._logits_callback = func

    def forward(
        self,
        model_embeddings: torch.Tensor,
        feature_tensors: TensorMap,  # noqa: ARG002
        positive_labels: torch.LongTensor,
        negative_labels: torch.LongTensor,
        padding_mask: torch.BoolTensor,  # noqa: ARG002
        target_padding_mask: torch.BoolTensor,
    ) -> torch.Tensor:
        sampled = self.get_sampled_logits(
            model_embeddings, positive_labels, negative_labels, target_padding_mask
        )
        pos = sampled["positive_logits"]
        neg = sampled["negative_logits"]
        neg = mask_negative_logits(
            neg,
            sampled["negative_labels"],
            sampled["positive_labels"],
            self.negative_labels_ignore_index,
        )
        ignored = sampled["negative_labels"] == self.negative_labels_ignore_index

        pos_loss = torch.log(torch.sigmoid(pos) + self.log_epsilon)
        neg_prob = torch.sigmoid(neg).clamp(max=1.0 - self.log_epsilon)
        neg_loss = torch.log(1.0 - neg_prob.pow(self.t) + self.log_epsilon)
        neg_loss = neg_loss.masked_fill(ignored, 0.0)
        valid = (~ignored).sum(dim=-1).clamp_min(1).unsqueeze(-1)
        neg_term = neg_loss.sum(dim=-1, keepdim=True) / valid
        return -(pos_loss + neg_term).mean()
