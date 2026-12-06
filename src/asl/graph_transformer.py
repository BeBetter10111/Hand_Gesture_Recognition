"""Spatial landmark graph, hand-crop fusion and temporal attention for isolated ASL."""

from __future__ import annotations

import torch
from torch import nn

from asl.baseline_data import LANDMARK_IDS
from asl.feature_store import EMBEDDING_SIZE
from asl.landmarks import PART_SLICES

N_NODES = len(LANDMARK_IDS)
_NODE = {int(landmark): i for i, landmark in enumerate(LANDMARK_IDS)}


def _topology() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    adjacency = torch.zeros(N_NODES, N_NODES)
    parts = torch.zeros(4, N_NODES)
    wrists = torch.arange(N_NODES)

    def connect(offset: int, paths: tuple[tuple[int, ...], ...]) -> None:
        for path in paths:
            for a, b in zip(path, path[1:]):
                i, j = _NODE[offset + a], _NODE[offset + b]
                adjacency[i, j] = adjacency[j, i] = 1

    connect(0, ((0, 13, 14, 17, 291, 0, 61, 17), (61, 78, 13, 308, 291),
                (70, 105, 107, 159, 33, 145, 133, 159), (300, 334, 336, 386, 263, 374, 362, 386)))
    pose = PART_SLICES["pose"].start
    connect(pose, ((7, 0, 8), (7, 11, 12, 8), (11, 13, 15, 17, 19, 21, 15),
                   (12, 14, 16, 18, 20, 22, 16), (11, 23, 24, 12)))
    hand_paths = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                  (0, 13, 14, 15, 16), (0, 17, 18, 19, 20), (5, 9, 13, 17))
    for part, vertex, offset in (("left_hand", 15, PART_SLICES["left_hand"].start),
                                 ("right_hand", 16, PART_SLICES["right_hand"].start)):
        connect(offset, hand_paths)
        pose_wrist, hand_wrist = _NODE[pose + vertex], _NODE[offset]
        adjacency[pose_wrist, hand_wrist] = adjacency[hand_wrist, pose_wrist] = 1
        for mark in range(PART_SLICES[part].start, PART_SLICES[part].stop):
            wrists[_NODE[mark]] = hand_wrist
    for slot, part in enumerate(("face", "pose", "left_hand", "right_hand")):
        first, end = PART_SLICES[part].start, PART_SLICES[part].stop
        selected = torch.from_numpy((first <= LANDMARK_IDS) & (LANDMARK_IDS < end))
        parts[slot, selected] = 1
    return adjacency, parts, wrists


class GraphBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.update = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, nodes, adjacency, degree, visible):
        neighbors = torch.matmul(adjacency, nodes) / degree
        update = self.update(torch.cat((nodes, neighbors), dim=-1))
        return self.norm(nodes + torch.nn.functional.gelu(update)) * visible


class GraphTransformer(nn.Module):
    def __init__(self, n_classes: int, max_frames: int, *, width: int, graph_width: int,
                 layers: int, heads: int, dropout: float):
        super().__init__()
        adjacency, parts, wrists = _topology()
        self.register_buffer("adjacency", adjacency)
        self.register_buffer("parts", parts)
        self.register_buffer("wrists", wrists)
        self.node_projection = nn.Linear(10, graph_width)
        self.node_embedding = nn.Parameter(torch.zeros(N_NODES, graph_width))
        self.graph_blocks = nn.ModuleList(GraphBlock(graph_width) for _ in range(2))
        self.landmark_projection = nn.Sequential(nn.Linear(4 * graph_width + 7 * N_NODES, width), nn.LayerNorm(width))

        self.crop_projection = nn.Sequential(nn.LayerNorm(EMBEDDING_SIZE), nn.Linear(EMBEDDING_SIZE, 48),
                                             nn.GELU(), nn.Dropout(dropout))
        self.crop_fusion = nn.Linear(2 * 48 + 2, width)
        nn.init.zeros_(self.crop_fusion.weight)
        nn.init.zeros_(self.crop_fusion.bias)

        self.position = nn.Parameter(torch.empty(1, max_frames + 1, width))
        self.summary = nn.Parameter(torch.empty(1, 1, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.summary, std=0.02)
        self.temporal = nn.ModuleList(
            nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, activation="gelu",
                                       batch_first=True, norm_first=True) for _ in range(layers)
        )
        self.classifier = nn.Sequential(nn.LayerNorm(2 * width), nn.Dropout(dropout), nn.Linear(2 * width, n_classes))

    def forward(self, landmarks, frame_mask, hand_features=None, hand_mask=None):
        xyz, visible = landmarks[..., :3], landmarks[..., 3:4]
        xyz = xyz * visible
        delta = (xyz[:, 1:] - xyz[:, :-1]) * visible[:, 1:] * visible[:, :-1]
        delta = torch.cat((torch.zeros_like(xyz[:, :1]), delta), dim=1)
        local = (xyz - xyz[:, :, self.wrists]) * visible * visible[:, :, self.wrists]
        motion = torch.cat((xyz, delta, visible), dim=-1)
        nodes = (self.node_projection(torch.cat((motion, local), dim=-1)) + self.node_embedding) * visible
        degree = torch.matmul(self.adjacency, visible).clamp_min(1)
        for block in self.graph_blocks:
            nodes = block(nodes, self.adjacency, degree, visible)
        pooled = torch.matmul(self.parts, nodes) / torch.matmul(self.parts, visible).clamp_min(1)
        token = self.landmark_projection(torch.cat((pooled.flatten(2), motion.flatten(2)), dim=-1))

        if hand_features is not None:
            crop = self.crop_projection(hand_features) * hand_mask.unsqueeze(-1)
            fused = self.crop_fusion(torch.cat((crop.flatten(2), hand_mask.to(crop.dtype)), dim=-1))
            token = token + fused * hand_mask.any(dim=-1, keepdim=True)

        summary = self.summary.expand(token.shape[0], -1, -1)
        x = torch.cat((summary, token), dim=1) + self.position[:, :token.shape[1] + 1]
        mask = torch.cat((torch.ones_like(frame_mask[:, :1]), frame_mask), dim=1)
        for layer in self.temporal:
            x = layer(x, src_key_padding_mask=~mask)
        mean = (x[:, 1:] * frame_mask.unsqueeze(-1)).sum(dim=1) / frame_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return self.classifier(torch.cat((x[:, 0], mean), dim=-1))
