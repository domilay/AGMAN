import time
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import math
import numpy as np
from utils.utils_ import log_string
from utils.agman_utils import update_adaptive_graph_with_attention
from model.agman_model import AGMAN, AGMANLoss


def train_agman(model, data_dict, A_physical, A_adaptive_init, args, log, optimizer, scheduler):
    """
    AGMAN训练函数，支持动态图更新
    
    Args:
        model: AGMAN模型
        data_dict: 数据字典，包含长短期训练/验证数据
        A_physical: 静态图邻接矩阵
        A_adaptive_init: 初始动态图邻接矩阵
        args: 参数配置
        log: 日志文件
        optimizer: 优化器
        scheduler: 学习率调度器
    
    Returns:
        tuple: (训练损失列表, 验证损失列表, 最终动态图)
    """
    # 提取数据
    train_short_x = data_dict['train_short_x']
    train_short_y = data_dict['train_short_y']
    train_long_x = data_dict['train_long_x']
    train_long_y = data_dict['train_long_y']
    
    val_short_x = data_dict['val_short_x']
    val_short_y = data_dict['val_short_y']
    val_long_x = data_dict['val_long_x']
    val_long_y = data_dict['val_long_y']
    
    num_train = train_short_x.shape[0]
    num_val = val_short_x.shape[0]
    train_num_batch = math.ceil(num_train / args.batch_size)
    val_num_batch = math.ceil(num_val / args.batch_size)
    
    # 初始化动态图
    A_adaptive = A_adaptive_init.clone()
    
    # 损失函数
    criterion = AGMANLoss(alpha=getattr(args, 'graph_reg_alpha', 0.01))
    
    # 训练状态
    wait = 0
    val_loss_min = float('inf')
    best_model_wts = None
    train_total_loss = []
    val_total_loss = []
    
    log_string(log, '**** 开始训练AGMAN模型 ****')
    log_string(log, f'训练样本数: {num_train}, 验证样本数: {num_val}')
    log_string(log, f'批次大小: {args.batch_size}, 训练批次数: {train_num_batch}')
    
    # 训练循环
    for epoch in range(args.max_epoch):
        if wait >= args.patience:
            log_string(log, f'早停于第 {epoch:04d} 轮')
            break
        
        # 数据洗牌
        permutation = torch.randperm(num_train)
        train_short_x = train_short_x[permutation]
        train_short_y = train_short_y[permutation]
        train_long_x = train_long_x[permutation]
        train_long_y = train_long_y[permutation]
        
        # 训练阶段
        start_train = time.time()
        model.train()
        train_loss = 0
        train_pred_loss = 0
        train_graph_loss = 0
        
        for batch_idx in range(train_num_batch):
            start_idx = batch_idx * args.batch_size
            end_idx = min(num_train, (batch_idx + 1) * args.batch_size)
            
            # 获取批次数据
            batch_short_x = train_short_x[start_idx:end_idx]
            batch_short_y = train_short_y[start_idx:end_idx]
            batch_long_x = train_long_x[start_idx:end_idx]
            batch_long_y = train_long_y[start_idx:end_idx]
            
            # 前向传播
            optimizer.zero_grad()
            pred = model(batch_short_x, batch_long_x, A_physical, A_adaptive)
            
            # 计算损失
            total_loss, pred_loss, graph_loss = criterion(pred, batch_short_y, A_adaptive, A_physical)
            
            # 反向传播
            total_loss.backward()
            optimizer.step()
            
            # 累计损失
            batch_size = end_idx - start_idx
            train_loss += float(total_loss) * batch_size
            train_pred_loss += float(pred_loss) * batch_size
            train_graph_loss += float(graph_loss) * batch_size
            
            # 清理内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 打印训练进度
            if (batch_idx + 1) % 5 == 0:
                log_string(log, f'训练批次: {batch_idx+1}/{train_num_batch}, 轮次: {epoch+1}, '
                          f'总损失: {total_loss:.4f}, 预测损失: {pred_loss:.4f}, 图损失: {graph_loss:.4f}')
        
        # 平均训练损失
        train_loss /= num_train
        train_pred_loss /= num_train
        train_graph_loss /= num_train
        train_total_loss.append(train_loss)
        end_train = time.time()
        
        # 更新动态图（基于训练过程中学习到的注意力权重）
        attention_weights = model.get_attention_weights()
        if 'spatial_attention' in attention_weights:
            # 使用空间注意力权重更新动态图
            spatial_att = attention_weights['spatial_attention'].mean(dim=0)  # 平均batch维度
            A_adaptive = update_adaptive_graph_with_attention(
                spatial_att, A_adaptive, None, alpha=getattr(args, 'adaptive_alpha', 0.1)
            )
        
        # 验证阶段
        start_val = time.time()
        val_loss = 0
        val_pred_loss = 0
        val_graph_loss = 0
        model.eval()
        
        with torch.no_grad():
            for batch_idx in range(val_num_batch):
                start_idx = batch_idx * args.batch_size
                end_idx = min(num_val, (batch_idx + 1) * args.batch_size)
                
                # 获取批次数据
                batch_short_x = val_short_x[start_idx:end_idx]
                batch_short_y = val_short_y[start_idx:end_idx]
                batch_long_x = val_long_x[start_idx:end_idx]
                batch_long_y = val_long_y[start_idx:end_idx]
                
                # 前向传播
                pred = model(batch_short_x, batch_long_x, A_physical, A_adaptive)
                
                # 计算损失
                total_loss, pred_loss, graph_loss = criterion(pred, batch_short_y, A_adaptive, A_physical)
                
                # 累计损失
                batch_size = end_idx - start_idx
                val_loss += float(total_loss) * batch_size
                val_pred_loss += float(pred_loss) * batch_size
                val_graph_loss += float(graph_loss) * batch_size
        
        # 平均验证损失
        val_loss /= num_val
        val_pred_loss /= num_val
        val_graph_loss /= num_val
        val_total_loss.append(val_loss)
        end_val = time.time()
        
        # 学习率调度
        scheduler.step()
        
        # 日志记录
        log_string(log, f'{datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | '
                  f'轮次: {epoch+1:04d}/{args.max_epoch}, '
                  f'训练时间: {end_train - start_train:.1f}s, '
                  f'验证时间: {end_val - start_val:.1f}s')
        log_string(log, f'训练损失: {train_loss:.4f} (预测: {train_pred_loss:.4f}, 图: {train_graph_loss:.4f}), '
                  f'验证损失: {val_loss:.4f} (预测: {val_pred_loss:.4f}, 图: {val_graph_loss:.4f})')
        
        # 模型保存
        if val_loss <= val_loss_min:
            log_string(log, f'验证损失从 {val_loss_min:.4f} 降低到 {val_loss:.4f}, 保存模型到 {args.model_file}')
            wait = 0
            val_loss_min = val_loss
            best_model_wts = model.state_dict()
        else:
            wait += 1
        
        # 动态图统计
        adaptive_density = (A_adaptive > 1e-6).float().mean()
        log_string(log, f'动态图连接密度: {adaptive_density:.4f}')
    
    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    torch.save({
        'model': model,
        'model_state_dict': best_model_wts,
        'A_physical': A_physical,
        'A_adaptive': A_adaptive,
        'args': args
    }, args.model_file)
    
    log_string(log, f'训练和验证完成，模型已保存为 {args.model_file}')
    
    return train_total_loss, val_total_loss, A_adaptive


def evaluate_agman(model, data_dict, A_physical, A_adaptive, args, log, phase='test'):
    """
    AGMAN评估函数
    
    Args:
        model: 训练好的AGMAN模型
        data_dict: 数据字典
        A_physical: 静态图邻接矩阵
        A_adaptive: 动态图邻接矩阵
        args: 参数配置
        log: 日志文件
        phase: 评估阶段 ('train', 'val', 'test')
    
    Returns:
        tuple: (预测结果, 真实值, 评估指标)
    """
    # 提取对应阶段的数据
    short_x = data_dict[f'{phase}_short_x']
    short_y = data_dict[f'{phase}_short_y']
    long_x = data_dict[f'{phase}_long_x']
    long_y = data_dict[f'{phase}_long_y']
    
    num_samples = short_x.shape[0]
    num_batch = math.ceil(num_samples / args.batch_size)
    
    model.eval()
    predictions = []
    
    log_string(log, f'**** 评估{phase}集 ****')
    start_time = time.time()
    
    with torch.no_grad():
        for batch_idx in range(num_batch):
            start_idx = batch_idx * args.batch_size
            end_idx = min(num_samples, (batch_idx + 1) * args.batch_size)
            
            # 获取批次数据
            batch_short_x = short_x[start_idx:end_idx]
            batch_long_x = long_x[start_idx:end_idx]
            
            # 前向传播
            pred_batch = model(batch_short_x, batch_long_x, A_physical, A_adaptive)
            predictions.append(pred_batch.detach().clone())
    
    # 合并预测结果
    predictions = torch.cat(predictions, dim=0)
    
    # 反标准化
    mean, std = data_dict['mean'], data_dict['std']
    predictions = predictions * std + mean
    true_values = short_y * std + mean
    
    end_time = time.time()
    log_string(log, f'{phase}集评估时间: {end_time - start_time:.1f}s')
    
    # 计算评估指标
    mae, rmse, mape = calculate_metrics(predictions, true_values)
    
    log_string(log, f'{phase}集结果:')
    log_string(log, f'MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.4f}%')
    
    return predictions, true_values, {'mae': mae, 'rmse': rmse, 'mape': mape}


def calculate_metrics(pred, target):
    """
    计算评估指标
    
    Args:
        pred: 预测值
        target: 真实值
    
    Returns:
        tuple: (MAE, RMSE, MAPE)
    """
    # 避免除零
    mask = target != 0
    
    # MAE
    mae = torch.abs(pred - target).mean()
    
    # RMSE
    rmse = torch.sqrt(((pred - target) ** 2).mean())
    
    # MAPE
    mape = torch.abs((pred - target) / (target + 1e-8))[mask].mean() if mask.any() else torch.tensor(0.0)
    
    return float(mae), float(rmse), float(mape) * 100


def save_predictions(predictions, targets, file_prefix, stock_names):
    """
    保存预测结果
    
    Args:
        predictions: 预测结果
        targets: 真实值
        file_prefix: 文件前缀
        stock_names: 股票名称列表
    """
    # 转换为numpy数组
    pred_np = predictions.numpy()
    target_np = targets.numpy()
    
    # 保存为文本文件
    np.savetxt(f'./figure/{file_prefix}_pred.txt', pred_np.reshape(-1, pred_np.shape[-1]), fmt='%.6f')
    np.savetxt(f'./figure/{file_prefix}_true.txt', target_np.reshape(-1, target_np.shape[-1]), fmt='%.6f')
    
    print(f"预测结果已保存到 ./figure/{file_prefix}_pred.txt 和 ./figure/{file_prefix}_true.txt")


def plot_attention_weights(attention_weights, stock_names, save_path):
    """
    可视化注意力权重
    
    Args:
        attention_weights: 注意力权重矩阵
        stock_names: 股票名称列表
        save_path: 保存路径
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(12, 10))
    
    # 绘制热力图
    sns.heatmap(attention_weights.numpy(), 
                xticklabels=stock_names, 
                yticklabels=stock_names,
                cmap='viridis', 
                cbar=True)
    
    plt.title('AGMAN Attention Weights')
    plt.xlabel('Target Stocks')
    plt.ylabel('Source Stocks')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"注意力权重图已保存到 {save_path}")
