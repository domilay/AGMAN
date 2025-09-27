import pandas as pd
import torch
import json
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import os
import glob
from torch_geometric.data import Data
from torch_geometric.utils import dense_to_sparse
import torch.nn.functional as F


def load_stock_data(price_data_dir, sector_file, wiki_file, short_window=15, long_window=90):
    """Load stock price data, sector relations, and wiki relations"""
    # Load price data
    stock_data = {}
    stock_names = []
    
    csv_files = glob.glob(os.path.join(price_data_dir, "*.csv"))
    
    for file_path in csv_files:
        stock_name = os.path.basename(file_path).replace('.csv', '')
        df = pd.read_csv(file_path)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        
        stock_data[stock_name] = df[['Date', 'Close', 'Volume']].copy()
        stock_names.append(stock_name)
    
    # Load sector and wiki relations
    with open(sector_file, 'r') as f:
        sector_relations = json.load(f)
    
    with open(wiki_file, 'r') as f:
        wiki_relations = json.load(f)
    
    print(f"Loaded {len(stock_data)} stocks, {len(sector_relations)} sectors, {len(wiki_relations)} wiki relations")
    
    return stock_data, sector_relations, wiki_relations, stock_names


def build_physical_graph(stock_names, sector_relations, wiki_relations, lambda_ind=0.5, lambda_wiki=0.5):
    """Build physical graph based on sector and wiki relations"""
    N = len(stock_names)
    stock_to_idx = {name: idx for idx, name in enumerate(stock_names)}
    
    # Initialize adjacency matrices
    A_industry = torch.zeros(N, N)
    A_wiki = torch.zeros(N, N)
    
    # Build industry graph
    sector_groups = {}
    for stock, sector in sector_relations.items():
        if stock in stock_to_idx:
            if sector not in sector_groups:
                sector_groups[sector] = []
            sector_groups[sector].append(stock_to_idx[stock])
    
    for sector, stock_indices in sector_groups.items():
        for i in stock_indices:
            for j in stock_indices:
                if i != j:
                    A_industry[i, j] = 1.0
    
    # Build wiki graph
    for stock, relations in wiki_relations.items():
        if stock in stock_to_idx:
            i = stock_to_idx[stock]
            if isinstance(relations, list):
                for relation_info in relations:
                    if isinstance(relation_info, list) and len(relation_info) >= 2:
                        related_stock = relation_info[0]
                        if related_stock in stock_to_idx:
                            j = stock_to_idx[related_stock]
                            A_wiki[i, j] = 1.0
                            A_wiki[j, i] = 1.0
    
    # Row normalization
    def row_normalize(adj):
        row_sum = adj.sum(dim=1, keepdim=True)
        row_sum[row_sum == 0] = 1
        return adj / row_sum
    
    A_industry = row_normalize(A_industry)
    A_wiki = row_normalize(A_wiki)
    
    # Combine graphs
    A_physical = lambda_ind * A_industry + lambda_wiki * A_wiki
    A_physical = row_normalize(A_physical)
    
    print(f"Physical graph built: {N}x{N}, industry density: {(A_industry > 0).float().mean():.4f}, wiki density: {(A_wiki > 0).float().mean():.4f}")
    
    return A_physical


def build_adaptive_graph(stock_data, stock_names, window_size, K=10, method='correlation'):
    """Build adaptive graph based on stock price similarity"""
    N = len(stock_names)
    
    # Get stock returns data
    returns_data = []
    valid_stocks = []
    
    for stock_name in stock_names:
        if stock_name in stock_data:
            df = stock_data[stock_name].copy()
            if len(df) >= window_size + 1:
                df['returns'] = df['Close'].pct_change().fillna(0)
                recent_returns = df['returns'].tail(window_size).values
                returns_data.append(recent_returns)
                valid_stocks.append(stock_name)
    
    if len(returns_data) < 2:
        return torch.eye(N)
    
    returns_matrix = np.array(returns_data)  # [N, window_size]
    
    # Calculate similarity matrix
    if method == 'correlation':
        similarity_matrix = np.corrcoef(returns_matrix)
        similarity_matrix = np.nan_to_num(similarity_matrix, nan=0.0)
    elif method == 'cosine':
        similarity_matrix = cosine_similarity(returns_matrix)
    else:
        raise ValueError(f"Unsupported similarity method: {method}")
    
    # Build K-NN graph
    A_adaptive = torch.zeros(N, N)
    stock_to_idx = {name: idx for idx, name in enumerate(stock_names)}
    
    for i, stock_name in enumerate(valid_stocks):
        if stock_name in stock_to_idx:
            orig_idx = stock_to_idx[stock_name]
            similarities = similarity_matrix[i]
            similarities = np.maximum(similarities, 0)
            
            neighbor_indices = np.argsort(similarities)[::-1]
            neighbor_indices = neighbor_indices[neighbor_indices != i]
            
            top_k_neighbors = neighbor_indices[:K]
            top_k_similarities = similarities[top_k_neighbors]
            
            if top_k_similarities.sum() > 0:
                top_k_similarities = top_k_similarities / top_k_similarities.sum()
            
            # Fill adjacency matrix
            for j, sim in zip(top_k_neighbors, top_k_similarities):
                neighbor_stock = valid_stocks[j]
                if neighbor_stock in stock_to_idx:
                    neighbor_orig_idx = stock_to_idx[neighbor_stock]
                    A_adaptive[orig_idx, neighbor_orig_idx] = sim
    
    print(f"Adaptive graph built: {N}x{N}, density: {(A_adaptive > 0).float().mean():.4f}")
    
    return A_adaptive


def prepare_temporal_data(stock_data, stock_names, short_window=15, long_window=90, 
                         num_his=12, num_pred=12, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2):
    """Prepare temporal data with short/long-term separation"""
    # Align time series for all stocks
    all_dates = set()
    for stock_name in stock_names:
        if stock_name in stock_data:
            dates = stock_data[stock_name]['Date'].tolist()
            all_dates.update(dates)
    
    all_dates = sorted(list(all_dates))
    
    # Create aligned price matrix
    N = len(stock_names)
    T = len(all_dates)
    price_matrix = torch.zeros(T, N)
    
    for i, stock_name in enumerate(stock_names):
        if stock_name in stock_data:
            df = stock_data[stock_name]
            date_to_price = dict(zip(df['Date'], df['Close']))
            
            for t, date in enumerate(all_dates):
                if date in date_to_price:
                    price_matrix[t, i] = date_to_price[date]
                elif t > 0:
                    price_matrix[t, i] = price_matrix[t-1, i]
    
    # Data split
    train_steps = int(train_ratio * T)
    test_steps = int(test_ratio * T)
    val_steps = T - train_steps - test_steps
    
    train_data = price_matrix[:train_steps]
    val_data = price_matrix[train_steps:train_steps + val_steps]
    test_data = price_matrix[-test_steps:]
    
    # Sequence processing
    def seq2instance(data, num_his, num_pred):
        num_step, dims = data.shape
        num_sample = num_step - num_his - num_pred + 1
        if num_sample <= 0:
            return torch.zeros(1, num_his, dims), torch.zeros(1, num_pred, dims)
        
        x = torch.zeros(num_sample, num_his, dims)
        y = torch.zeros(num_sample, num_pred, dims)
        for i in range(num_sample):
            x[i] = data[i: i + num_his]
            y[i] = data[i + num_his: i + num_his + num_pred]
        return x, y
    
    # Generate short/long-term data
    result = {}
    
    for data_type, data in [('train', train_data), ('val', val_data), ('test', test_data)]:
        short_x, short_y = seq2instance(data, num_his, num_pred)
        
        long_num_his = min(num_his * 3, len(data) - num_pred)
        if long_num_his > 0:
            long_x, long_y = seq2instance(data, long_num_his, num_pred)
            if len(long_x) > len(short_x):
                long_x = long_x[-len(short_x):]
                long_y = long_y[-len(short_y):]
        else:
            long_x, long_y = short_x, short_y
        
        result[f'{data_type}_short_x'] = short_x
        result[f'{data_type}_short_y'] = short_y
        result[f'{data_type}_long_x'] = long_x
        result[f'{data_type}_long_y'] = long_y
    
    # Data normalization
    train_mean = result['train_short_x'].mean()
    train_std = result['train_short_x'].std()
    
    for key in result:
        if 'x' in key:
            result[key] = (result[key] - train_mean) / train_std
    
    result['mean'] = train_mean
    result['std'] = train_std
    
    print(f"Temporal data prepared: train {result['train_short_x'].shape}, val {result['val_short_x'].shape}, test {result['test_short_x'].shape}")
    
    return result


def update_adaptive_graph_with_attention(attention_weights, A_adaptive, stock_names, alpha=0.1):
    """Update adaptive graph with learned attention weights"""
    # Exponential moving average update
    A_new = (1 - alpha) * A_adaptive + alpha * attention_weights
    
    # Row normalization
    row_sum = A_new.sum(dim=1, keepdim=True)
    row_sum[row_sum == 0] = 1
    A_new = A_new / row_sum
    
    return A_new


def adjacency_to_edge_index(adj_matrix, threshold=1e-6):
    """Convert adjacency matrix to edge index format"""
    adj_matrix = adj_matrix * (adj_matrix > threshold).float()
    edge_index, edge_attr = dense_to_sparse(adj_matrix)
    return edge_index, edge_attr
