import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from pytorch_metric_learning import distances, losses, miners, reducers

    HAS_METRIC_LIB = True
except ImportError:
    HAS_METRIC_LIB = False
    print("pytorch-metric-learning is not installed; CustomTripletLoss will still work.")


class SimpleTripletLoss(nn.Module):
    """Small fallback triplet loss for pre-arranged anchor/positive/negative batches."""

    def __init__(self, margin=0.1):
        super(SimpleTripletLoss, self).__init__()
        self.margin = margin
        self.relu = nn.ReLU()

    def forward(self, anchor, positive, negative):
        dist_pos = (anchor - positive).pow(2).sum(1)
        dist_neg = (anchor - negative).pow(2).sum(1)
        loss = self.relu(dist_pos - dist_neg + self.margin)
        return loss.mean()


class MetricLossWrapper(nn.Module):
    """Optional batch-level metric learning loss with semi-hard triplet mining."""

    def __init__(self, margin=0.2, use_miner=True):
        super(MetricLossWrapper, self).__init__()
        self.use_miner = use_miner

        if HAS_METRIC_LIB:
            self.loss_func = losses.TripletMarginLoss(
                margin=margin,
                distance=distances.CosineSimilarity(),
                reducer=reducers.MeanReducer(),
            )
            if self.use_miner:
                self.miner = miners.TripletMarginMiner(
                    margin=margin,
                    distance=distances.CosineSimilarity(),
                    type_of_triplets="semihard",
                )
        else:
            self.loss_func = SimpleTripletLoss(margin=margin)
            self.miner = None

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: Tensor of shape (batch, dim).
            labels: Font IDs of shape (batch,).
        """
        if HAS_METRIC_LIB:
            if self.use_miner:
                hard_pairs = self.miner(embeddings, labels)
                return self.loss_func(embeddings, labels, hard_pairs)
            return self.loss_func(embeddings, labels)

        raise NotImplementedError(
            "Install pytorch-metric-learning for MetricLossWrapper, or use CustomTripletLoss."
        )


class CustomTripletLoss(nn.Module):
    """Cosine triplet loss for dataset.py triplets."""

    def __init__(self, margin=0.2):
        super(CustomTripletLoss, self).__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        sim_pos = F.cosine_similarity(anchor, positive)
        sim_neg = F.cosine_similarity(anchor, negative)
        loss = torch.clamp(sim_neg - sim_pos + self.margin, min=0.0)
        return loss.mean()


def build_loss(args=None):
    """Build the default loss for the dynamic triplet dataset."""
    margin = getattr(args, "margin", 0.2)
    print(f"Building Loss: CustomTripletLoss (cosine) | Margin: {margin}")
    return CustomTripletLoss(margin=margin)
