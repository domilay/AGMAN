#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import os

# Import AGMAN modules
from utils.utils_ import log_string, count_parameters
from utils.agman_utils import (
    load_stock_data, 
    build_physical_graph, 
    build_adaptive_graph, 
    prepare_temporal_data
)
from model.agman_model import AGMAN
from model.agman_train import train_agman, evaluate_agman, save_predictions, plot_attention_weights


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='AGMAN: Adaptive Graph Multi-Attention Network for Stock Prediction')
    
    # Data parameters
    parser.add_argument('--price_data_dir', default='./data/price_data/',
                        help='Stock price data directory')
    parser.add_argument('--sector_file', default='./data/sector_relation_sample.json',
                        help='Sector relation file path')
    parser.add_argument('--wiki_file', default='./data/wiki_relation_sample.json',
                        help='Wiki relation file path')
    
    # Model parameters
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='Hidden dimension size')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='Number of encoder/decoder layers')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Dropout ratio')
    
    # Temporal parameters
    parser.add_argument('--num_his', type=int, default=12,
                        help='Historical time steps')
    parser.add_argument('--num_pred', type=int, default=12,
                        help='Prediction time steps')
    parser.add_argument('--short_window', type=int, default=15,
                        help='Short-term window length (days)')
    parser.add_argument('--long_window', type=int, default=90,
                        help='Long-term window length (days)')
    
    # 图构建参数
    parser.add_argument('--lambda_ind', type=float, default=0.5,
                        help='行业关系权重')
    parser.add_argument('--lambda_wiki', type=float, default=0.5,
                        help='Wiki关系权重')
    parser.add_argument('--K_neighbors', type=int, default=10,
                        help='动态图K近邻数量')
    parser.add_argument('--similarity_method', default='correlation',
                        choices=['correlation', 'cosine'],
                        help='相似性计算方法')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小')
    parser.add_argument('--max_epoch', type=int, default=100,
                        help='最大训练轮数')
    parser.add_argument('--patience', type=int, default=15,
                        help='早停耐心值')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='初始学习率')
    parser.add_argument('--decay_epoch', type=int, default=20,
                        help='学习率衰减轮数')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='学习率衰减因子')
    
    # 损失函数参数
    parser.add_argument('--graph_reg_alpha', type=float, default=0.01,
                        help='图正则化权重')
    parser.add_argument('--adaptive_alpha', type=float, default=0.1,
                        help='动态图更新学习率')
    
    # 数据分割参数
    parser.add_argument('--train_ratio', type=float, default=0.7,
                        help='训练集比例')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='验证集比例')
    parser.add_argument('--test_ratio', type=float, default=0.2,
                        help='测试集比例')
    
    # 输出参数
    parser.add_argument('--model_file', default='./data/AGMAN.pkl',
                        help='模型保存路径')
    parser.add_argument('--log_file', default='./data/agman_log.txt',
                        help='日志文件路径')
    parser.add_argument('--figure_dir', default='./figure/',
                        help='图表保存文件夹')
    
    # 设备参数
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='计算设备')
    
    return parser.parse_args()


def setup_environment(args):
    """Setup runtime environment"""
    # Create necessary directories
    os.makedirs(os.path.dirname(args.model_file), exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)
    
    # Setup device
    device = torch.device(args.device)
    if device.type == 'cuda':
        print(f"Using GPU: {torch.cuda.get_device_name()}")
    else:
        print("Using CPU")
    
    return device


def plot_training_curves(train_losses, val_losses, save_path):
    """Plot training curves"""
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_losses) + 1)
    
    plt.plot(epochs, train_losses, 'b-', label='Train Loss', marker='o')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss', marker='s')
    
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('AGMAN Training Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Training curves saved to {save_path}")


def main():
    """Main function"""
    # Parse arguments
    args = parse_arguments()
    
    # Setup environment
    device = setup_environment(args)
    
    # Open log file
    log = open(args.log_file, 'w', encoding='utf-8')
    log_string(log, f"AGMAN training started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log_string(log, f"Arguments: {str(args)}")
    
    try:
        # 1. Data loading
        log_string(log, "=" * 50)
        log_string(log, "Step 1: Loading data")
        
        stock_data, sector_relations, wiki_relations, stock_names = load_stock_data(
            args.price_data_dir, args.sector_file, args.wiki_file,
            args.short_window, args.long_window
        )
        
        num_nodes = len(stock_names)
        log_string(log, f"Number of stocks: {num_nodes}")
        log_string(log, f"Stock list: {stock_names}")
        
        # 2. Build graph structures
        log_string(log, "=" * 50)
        log_string(log, "Step 2: Building graph structures")
        
        # Build physical graph
        A_physical = build_physical_graph(
            stock_names, sector_relations, wiki_relations,
            args.lambda_ind, args.lambda_wiki
        )
        
        # Build initial adaptive graph
        A_adaptive = build_adaptive_graph(
            stock_data, stock_names, args.short_window,
            args.K_neighbors, args.similarity_method
        )
        
        log_string(log, f"Physical graph shape: {A_physical.shape}")
        log_string(log, f"Adaptive graph shape: {A_adaptive.shape}")
        
        # 3. 准备时序数据
        log_string(log, "=" * 50)
        log_string(log, "步骤3: 准备时序数据")
        
        data_dict = prepare_temporal_data(
            stock_data, stock_names, args.short_window, args.long_window,
            args.num_his, args.num_pred, args.train_ratio, args.val_ratio, args.test_ratio
        )
        
        # 4. 构建模型
        log_string(log, "=" * 50)
        log_string(log, "步骤4: 构建AGMAN模型")
        
        model = AGMAN(
            num_nodes=num_nodes,
            input_dim=1,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            num_his=args.num_his,
            num_pred=args.num_pred,
            dropout=args.dropout
        ).to(device)
        
        # 移动数据到设备
        for key in data_dict:
            if isinstance(data_dict[key], torch.Tensor):
                data_dict[key] = data_dict[key].to(device)
        A_physical = A_physical.to(device)
        A_adaptive = A_adaptive.to(device)
        
        # 统计参数数量
        num_params = count_parameters(model)
        log_string(log, f'可训练参数数量: {num_params:,}')
        
        # 5. 设置优化器和调度器
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_epoch, gamma=args.gamma)
        
        # 6. 训练模型
        log_string(log, "=" * 50)
        log_string(log, "步骤5: 训练模型")
        
        start_time = time.time()
        train_losses, val_losses, final_A_adaptive = train_agman(
            model, data_dict, A_physical, A_adaptive, args, log, optimizer, scheduler
        )
        training_time = time.time() - start_time
        
        log_string(log, f'训练总时间: {training_time / 60:.1f} 分钟')
        
        # 7. 绘制训练曲线
        plot_training_curves(
            train_losses, val_losses, 
            os.path.join(args.figure_dir, 'agman_training_curve.png')
        )
        
        # 8. 模型评估
        log_string(log, "=" * 50)
        log_string(log, "步骤6: 模型评估")
        
        # 加载最佳模型
        checkpoint = torch.load(args.model_file, map_location=device)
        model = checkpoint['model']
        final_A_adaptive = checkpoint['A_adaptive']
        
        # 评估各个数据集
        for phase in ['train', 'val', 'test']:
            predictions, targets, metrics = evaluate_agman(
                model, data_dict, A_physical, final_A_adaptive, args, log, phase
            )
            
            # 保存预测结果
            save_predictions(
                predictions.cpu(), targets.cpu(), 
                phase, stock_names
            )
        
        # 9. 可视化注意力权重
        log_string(log, "=" * 50)
        log_string(log, "步骤7: 可视化分析")
        
        # 获取最终的注意力权重
        model.eval()
        with torch.no_grad():
            # 使用一个小批次数据获取注意力权重
            sample_short_x = data_dict['test_short_x'][:1]
            sample_long_x = data_dict['test_long_x'][:1]
            _ = model(sample_short_x, sample_long_x, A_physical, final_A_adaptive)
            attention_weights = model.get_attention_weights()
        
        if 'spatial_attention' in attention_weights:
            plot_attention_weights(
                attention_weights['spatial_attention'][0].cpu(),  # 取第一个样本
                stock_names,
                os.path.join(args.figure_dir, 'agman_attention_weights.png')
            )
        
        # 保存最终的动态图
        torch.save(final_A_adaptive.cpu(), os.path.join(args.figure_dir, 'final_adaptive_graph.pt'))
        log_string(log, f"最终动态图已保存到 {os.path.join(args.figure_dir, 'final_adaptive_graph.pt')}")
        
        # 10. 总结
        log_string(log, "=" * 50)
        log_string(log, "训练完成总结:")
        log_string(log, f"- 训练轮数: {len(train_losses)}")
        log_string(log, f"- 最佳验证损失: {min(val_losses):.6f}")
        log_string(log, f"- 训练时间: {training_time / 60:.1f} 分钟")
        log_string(log, f"- 模型参数: {num_params:,}")
        log_string(log, f"- 模型文件: {args.model_file}")
        
        print("\n" + "=" * 60)
        print("AGMAN training completed successfully!")
        print(f"Detailed logs: {args.log_file}")
        print(f"Model file: {args.model_file}")
        print(f"Results: {args.figure_dir}")
        print("=" * 60)
        
    except Exception as e:
        log_string(log, f"Training error: {str(e)}")
        print(f"Error: {str(e)}")
        raise e
    
    finally:
        log_string(log, f"AGMAN training ended: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        log.close()


if __name__ == '__main__':
    main()
