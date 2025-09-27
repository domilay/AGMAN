import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch_geometric.nn import GCNConv, GATConv, TransformerConv
from torch_geometric.utils import dense_to_sparse


class GraphAttentionLayer(nn.Module):
    """Graph attention layer with structure masking"""
    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha

        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h, adj):
        """Forward pass with graph attention"""
        Wh = torch.mm(h, self.W)  # [N, out_features]
        e = self._prepare_attentional_mechanism_input(Wh)  # [N, N]

        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)
        attention = F.dropout(attention, self.dropout, training=self.training)
        h_prime = torch.matmul(attention, Wh)

        return h_prime, attention

    def _prepare_attentional_mechanism_input(self, Wh):
        N = Wh.size()[0]
        Wh_repeated_in_chunks = Wh.repeat_interleave(N, dim=0)
        Wh_repeated_alternating = Wh.repeat(N, 1)
        all_combinations_matrix = torch.cat([Wh_repeated_in_chunks, Wh_repeated_alternating], dim=1)
        return F.leaky_relu(torch.matmul(all_combinations_matrix, self.a).view(N, N), self.alpha)


class HierarchicalSTEmbedding(nn.Module):
    """Hierarchical spatio-temporal embedding"""
    def __init__(self, input_dim, hidden_dim, num_heads=8, dropout=0.1):
        super(HierarchicalSTEmbedding, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Spatial and temporal attention
        self.spatial_attention = GraphAttentionLayer(input_dim, hidden_dim, dropout)
        self.temporal_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        
        # Feature transformations
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x, adj):
        """Forward pass with hierarchical ST embedding"""
        batch_size, seq_len, num_nodes, _ = x.shape
        
        # Project to hidden dimension
        x = self.input_projection(x)
        
        # Spatial attention for each time step
        spatial_outputs = []
        spatial_attentions = []
        
        for t in range(seq_len):
            x_t = x[:, t, :, :]  # [batch_size, num_nodes, hidden_dim]
            spatial_out_list = []
            spatial_att_list = []
            
            for b in range(batch_size):
                h_spatial, att_spatial = self.spatial_attention(x_t[b], adj)
                spatial_out_list.append(h_spatial.unsqueeze(0))
                spatial_att_list.append(att_spatial.unsqueeze(0))
            
            spatial_out = torch.cat(spatial_out_list, dim=0)  # [batch_size, num_nodes, hidden_dim]
            spatial_att = torch.cat(spatial_att_list, dim=0)  # [batch_size, num_nodes, num_nodes]
            
            spatial_outputs.append(spatial_out.unsqueeze(1))
            spatial_attentions.append(spatial_att.unsqueeze(1))
        
        spatial_output = torch.cat(spatial_outputs, dim=1)  # [batch_size, seq_len, num_nodes, hidden_dim]
        spatial_attention_weights = torch.cat(spatial_attentions, dim=1)  # [batch_size, seq_len, num_nodes, num_nodes]
        
        # Residual connection and layer norm
        spatial_output = self.layer_norm1(spatial_output + x)
        
        # Temporal attention for each node
        temporal_outputs = []
        
        for n in range(num_nodes):
            node_features = spatial_output[:, :, n, :]  # [batch_size, seq_len, hidden_dim]
            temporal_out, _ = self.temporal_attention(node_features, node_features, node_features)
            temporal_outputs.append(temporal_out.unsqueeze(2))
        
        temporal_output = torch.cat(temporal_outputs, dim=2)  # [batch_size, seq_len, num_nodes, hidden_dim]
        
        # Residual connection and layer norm
        output = self.layer_norm2(temporal_output + spatial_output)
        output = self.dropout(output)
        
        return output, spatial_attention_weights.mean(dim=1)


class MultiScaleAttentionFusion(nn.Module):
    """Multi-scale attention fusion module"""
    def __init__(self, hidden_dim, num_branches=4):
        super(MultiScaleAttentionFusion, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_branches = num_branches
        
        # Learnable branch weights
        self.branch_weights = nn.Parameter(torch.ones(num_branches) / num_branches)
        
        # Attention fusion network
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_dim * num_branches, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_branches),
            nn.Softmax(dim=-1)
        )
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, branch_outputs):
        """Fuse multiple branch outputs with attention"""
        batch_size, seq_len, num_nodes, hidden_dim = branch_outputs[0].shape
        
        # Concatenate all branch outputs
        concatenated = torch.cat(branch_outputs, dim=-1)
        
        # Calculate attention weights
        attention_weights = self.attention_net(concatenated)
        
        # Weighted fusion
        fused_output = torch.zeros_like(branch_outputs[0])
        for i, branch_output in enumerate(branch_outputs):
            weight = attention_weights[..., i:i+1]  # [batch_size, seq_len, num_nodes, 1]
            fused_output += weight * branch_output
        
        # Apply learnable global weights
        branch_weights_normalized = F.softmax(self.branch_weights, dim=0)
        weighted_branches = []
        for i, branch_output in enumerate(branch_outputs):
            weighted_branches.append(branch_weights_normalized[i] * branch_output)
        
        global_weighted_output = torch.stack(weighted_branches, dim=0).sum(dim=0)
        
        # Combine local attention and global weights
        final_output = 0.5 * fused_output + 0.5 * global_weighted_output
        
        return self.output_projection(final_output), attention_weights


class AGMAN(nn.Module):
    """Adaptive Graph Multi-Attention Network"""
    def __init__(self, num_nodes, input_dim=1, hidden_dim=64, num_layers=2, 
                 num_heads=8, num_his=12, num_pred=12, dropout=0.1):
        super(AGMAN, self).__init__()
        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_his = num_his
        self.num_pred = num_pred
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        
        # Four branch encoders
        self.long_physical_encoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.long_adaptive_encoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.short_physical_encoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.short_adaptive_encoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Transform attention (encoder-decoder bridge)
        self.transform_attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        
        # Four branch decoders
        self.long_physical_decoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.long_adaptive_decoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.short_physical_decoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        self.short_adaptive_decoder = nn.ModuleList([
            HierarchicalSTEmbedding(hidden_dim, hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Multi-scale attention fusion
        self.fusion_module = MultiScaleAttentionFusion(hidden_dim, num_branches=4)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim)
        )
        
        # Store attention weights
        self.attention_weights = {}

    def forward(self, x_short, x_long, A_physical, A_adaptive):
        """Forward pass with four-branch architecture"""
        batch_size = x_short.size(0)
        
        # Input projection
        x_short = self.input_projection(x_short)
        x_long = self.input_projection(x_long)
        
        # Four-branch encoding
        branches = []
        attention_weights = []
        
        # 1. Long-term + Physical graph
        h_lp = x_long
        for layer in self.long_physical_encoder:
            h_lp, att_weights = layer(h_lp, A_physical)
            attention_weights.append(att_weights)
        
        # 2. Long-term + Adaptive graph
        h_la = x_long
        for layer in self.long_adaptive_encoder:
            h_la, att_weights = layer(h_la, A_adaptive)
            attention_weights.append(att_weights)
        
        # 3. Short-term + Physical graph
        h_sp = x_short
        for layer in self.short_physical_encoder:
            h_sp, att_weights = layer(h_sp, A_physical)
            attention_weights.append(att_weights)
        
        # 4. Short-term + Adaptive graph
        h_sa = x_short
        for layer in self.short_adaptive_encoder:
            h_sa, att_weights = layer(h_sa, A_adaptive)
            attention_weights.append(att_weights)
        
        # Transform attention (encoder-decoder bridge)
        encoded_states = [h_lp, h_la, h_sp, h_sa]
        
        # Decoder (generate predictions)
        decoded_branches = []
        
        # Generate predictions for each branch
        for i, (encoded_state, decoders, adj_matrix) in enumerate([
            (h_lp, self.long_physical_decoder, A_physical),
            (h_la, self.long_adaptive_decoder, A_adaptive),
            (h_sp, self.short_physical_decoder, A_physical),
            (h_sa, self.short_adaptive_decoder, A_adaptive)
        ]):
            decoder_input = encoded_state[:, -1:, :, :].repeat(1, self.num_pred, 1, 1)
            
            for layer in decoders:
                decoder_input, _ = layer(decoder_input, adj_matrix)
            
            decoded_branches.append(decoder_input)
        
        # Multi-scale attention fusion
        fused_output, fusion_attention = self.fusion_module(decoded_branches)
        
        # Output projection
        output = self.output_projection(fused_output)
        
        # Store attention weights for adaptive graph update
        self.attention_weights = {
            'spatial_attention': torch.stack(attention_weights).mean(dim=0),
            'fusion_attention': fusion_attention
        }
        
        return output
    
    def get_attention_weights(self):
        """Get attention weights for adaptive graph update"""
        return self.attention_weights


class AGMANLoss(nn.Module):
    """AGMAN loss function with prediction and graph regularization"""
    def __init__(self, alpha=0.01):
        super(AGMANLoss, self).__init__()
        self.alpha = alpha  # 图正则化权重
        self.mse_loss = nn.MSELoss()
    
    def forward(self, pred, target, A_adaptive, A_physical):
        """Forward pass with prediction and regularization loss"""
        # Prediction loss
        prediction_loss = self.mse_loss(pred, target)
        
        # Graph regularization loss (encourage sparsity)
        graph_reg_loss = torch.norm(A_adaptive, p=1) / (A_adaptive.size(0) * A_adaptive.size(1))
        
        total_loss = prediction_loss + self.alpha * graph_reg_loss
        
        return total_loss, prediction_loss, graph_reg_loss
