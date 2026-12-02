"""Checkpoint-compatible networks used by the verified publication results."""

import torch
from torch import nn


class Self_Attention(nn.Module):
    def __init__(self, hidden_size=64, num_attention_heads=4, num_neighbor=30):
        super().__init__()
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = hidden_size
        self.num_neighbor = num_neighbor
        self.dp = nn.Dropout(0)
        self.ln = nn.LayerNorm(hidden_size)

    def transpose_for_scores(self, value):
        shape = value.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        return value.view(*shape).permute(0, 2, 1, 3)

    def forward(self, q, k, v, attention_mask, attention_weight):
        q, k, v = (self.transpose_for_scores(value) for value in (q, k, v))
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        ranks = torch.argsort(torch.argsort(-attention_weight, axis=-1), axis=-1)
        attention_probs = attention_probs * (ranks < self.num_neighbor)
        attention_probs = attention_probs / (attention_probs.sum(dim=-1, keepdim=True) + 1e-5)
        outputs = torch.matmul(attention_probs, v).permute(0, 2, 1, 3).contiguous()
        outputs = outputs.view(*outputs.size()[:-2], self.all_head_size)
        return self.ln(self.dp(outputs))


class GTM(nn.Module):
    """Structure-aware backbone; parameter names retain checkpoint compatibility."""

    def __init__(self, use_msa=False):
        super().__init__()
        self.use_msa = use_msa
        self.msa_dim = 2304
        self.input_block = nn.Sequential(nn.LayerNorm(1166), nn.Linear(1166, 64), nn.LeakyReLU())
        self.hidden_block = nn.Sequential(
            nn.LayerNorm(64), nn.Dropout(0.2), nn.Linear(64, 64),
            nn.LeakyReLU(), nn.LayerNorm(64),
        )
        if use_msa:
            self.msa_mlp = nn.Sequential(
                nn.LayerNorm(2304), nn.Linear(2304, 512), nn.LeakyReLU(),
                nn.Linear(512, 64), nn.LeakyReLU(),
            )
        self.layers = nn.ModuleList([Self_Attention(), Self_Attention()])
        self.logit = nn.Linear(128 if use_msa else 64, 1)

    def forward(self, node_features, distance_matrix, masks):
        if self.use_msa:
            msa_output = self.msa_mlp(node_features[:, :, -self.msa_dim:])
            node_features = node_features[:, :, :-self.msa_dim]
        embedding = self.hidden_block(self.input_block(node_features))
        weight = 1.0 / torch.sqrt(1.0 + distance_matrix) * masks.unsqueeze(1)
        weight = weight / weight.sum(axis=-1, keepdim=True)
        attention_mask = ((1.0 - masks) * -10000).unsqueeze(1).unsqueeze(1)
        for layer in self.layers:
            embedding = layer(embedding, embedding, embedding, attention_mask, weight.unsqueeze(1))
        if self.use_msa:
            embedding = torch.cat([embedding, msa_output], dim=-1)
        return self.logit(embedding).squeeze(-1)
