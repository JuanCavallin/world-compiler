"""Learn camera-conditioned object slots, then reason across the slots."""

import torch
from torch import nn


class GeometryProjector(nn.Module):
    def __init__(
        self, geometry_dim, pose_dim, language_dim, visual_dim=None, width=256, slots=32, heads=8
    ):
        super().__init__()
        self.geometry = nn.Sequential(nn.LayerNorm(geometry_dim), nn.Linear(geometry_dim, width))
        self.camera = nn.Linear(pose_dim, width)
        self.visual = nn.Linear(visual_dim, width) if visual_dim else None
        self.queries = nn.Parameter(torch.randn(1, slots, width) * 0.02)
        self.ground = nn.MultiheadAttention(width, heads, batch_first=True)
        self.relations = nn.TransformerEncoderLayer(
            width, heads, 4 * width, batch_first=True, norm_first=True, dropout=0
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, language_dim))

    def forward(self, patches, pose, visual=None, valid_views=None):
        """Inputs have shape [batch, views, tokens, channels] and [batch, views, pose_dim]."""
        if patches.ndim != 4 or pose.ndim != 3 or patches.shape[:2] != pose.shape[:2]:
            raise ValueError("Expected matching batched views and poses")
        features = self.geometry(patches)
        if self.visual is not None:
            if visual is None or visual.shape[:2] != patches.shape[:2]:
                raise ValueError("Missing or misaligned RGB embeddings")
            features = torch.cat((features, self.visual(visual)), dim=2)
        features = features + self.camera(pose).unsqueeze(2)
        mask = None
        if valid_views is not None:
            if valid_views.shape != pose.shape[:2] or not valid_views.any(dim=1).all():
                raise ValueError("Expected at least one valid view per example")
            mask = (~valid_views.bool()).repeat_interleave(features.size(2), dim=1)
        features = features.flatten(1, 2)
        queries = self.queries.expand(features.size(0), -1, -1)
        slots, _ = self.ground(
            queries, features, features, key_padding_mask=mask, need_weights=False
        )
        return self.output(self.relations(slots + queries))


def supervised_loss(model, projector, patches, pose, ids, labels, visual=None):
    """Teacher forcing with prompt and padding positions already masked in labels."""
    prefix = projector(patches, pose, visual)
    tokens = model.get_input_embeddings()(ids)
    embeddings = torch.cat((prefix.to(tokens), tokens), dim=1)
    ignore = labels.new_full(prefix.shape[:2], -100)
    return model(inputs_embeds=embeddings, labels=torch.cat((ignore, labels), dim=1)).loss
