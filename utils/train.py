import sys
import os
# 获取当前文件所在目录（A目录）
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（project目录）
project_root = os.path.dirname(current_dir)
# 将项目根目录添加到模块搜索路径
sys.path.insert(0, project_root)
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from neural_network.FNN import nn_impvol
from torch.optim.lr_scheduler import LambdaLR
from neural_network.cheby_KAN import Cheby_KAN
from utils.function import *
from torch import optim
from tqdm import tqdm
# from kan import *

import matplotlib.pyplot as plt
import pandas as pd
import torch

torch.set_default_dtype(torch.float32)

# 设置Matplotlib的字体参数
plt.rcParams['font.family'] = 'SimHei' # 替换为你选择的字体
plt.rcParams['axes.unicode_minus'] = False # 用来正常显示负号

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime

# -------------------------- 配置部分（根据你的项目修改） --------------------------
# AutoDL 专用路径（高速存储，不会占系统盘）
BASE_DIR = "/autodl-tmp/PCKAN_loss"
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
RESULT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

# 训练总轮次（PINN/KAN建议至少1000-5000轮）
TOTAL_EPOCHS = 2000
# 只保留最近最好的N个检查点（避免磁盘满）
SAVE_BEST_N = 10
# 每多少轮打印一次进度
PRINT_INTERVAL = 10
# 每多少轮保存一次检查点（即使没有提升）
SAVE_INTERVAL = 100

# -------------------------- 科研专用检查点管理器 --------------------------
class ResearchCheckpointManager:
    def __init__(self, save_dir, save_best_n=10):
        self.save_dir = save_dir
        self.save_best_n = save_best_n
        self.best_checkpoints = []  # 存储(epoch, val_loss, path)
        self.all_losses = {
            "train_loss": [],
            "val_loss": [],
            "physics_loss": [],  # PINN特有：物理约束损失
            "boundary_loss": []  # PINN特有：边界条件损失
        }

    def save_checkpoint(self, epoch, model, optimizer, scheduler, losses):
        """保存检查点，同时记录所有损失"""
        # 记录损失
        for k, v in losses.items():
            if k in self.all_losses:
                self.all_losses[k].append(v)
        
        val_loss = losses["val_loss"]
        checkpoint_path = os.path.join(self.save_dir, f"epoch_{epoch:04d}_val_{val_loss:.6f}.pth")
        
        # 保存模型和训练状态
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "losses": losses,
            "all_losses": self.all_losses
        }, checkpoint_path)
        
        # 维护最好的N个检查点
        self.best_checkpoints.append((epoch, val_loss, checkpoint_path))
        self.best_checkpoints.sort(key=lambda x: x[1])  # 按验证损失升序排序
        
        # 删除超过数量的旧检查点
        if len(self.best_checkpoints) > self.save_best_n:
            _, _, old_path = self.best_checkpoints.pop()
            if os.path.exists(old_path):
                os.remove(old_path)
        
        return checkpoint_path

    def get_best_checkpoint(self):
        """返回最优检查点的信息"""
        if not self.best_checkpoints:
            return None
        return self.best_checkpoints[0]

    def generate_loss_curve(self, save_path):
        """生成论文级别的损失曲线（PDF格式，适合插入论文）"""
        plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams["font.size"] = 12
        plt.rcParams["axes.linewidth"] = 1.2
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 绘制所有损失曲线
        epochs = range(1, len(self.all_losses["train_loss"]) + 1)
        ax.plot(epochs, self.all_losses["train_loss"], label="Train Loss", linewidth=1.5)
        ax.plot(epochs, self.all_losses["val_loss"], label="Validation Loss", linewidth=1.5)
        
        # 如果有PINN特有的损失，也画出来
        if len(self.all_losses["physics_loss"]) > 0:
            ax.plot(epochs, self.all_losses["physics_loss"], label="Physics Loss", linewidth=1.5, linestyle="--")
        if len(self.all_losses["boundary_loss"]) > 0:
            ax.plot(epochs, self.all_losses["boundary_loss"], label="Boundary Loss", linewidth=1.5, linestyle=":")
        
        # 标记最优检查点
        best_epoch, best_val_loss, _ = self.get_best_checkpoint()
        ax.axvline(x=best_epoch, color="red", linestyle="--", linewidth=1, 
                   label=f"Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.6f})")
        
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_yscale("log")  # PINN/KAN损失用对数坐标更清晰
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_title("Training and Validation Loss Curves")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()

    def generate_final_report(self, save_path):
        """生成最终实验报告（文本格式，方便复制到论文）"""
        best_epoch, best_val_loss, best_path = self.get_best_checkpoint()
        final_epoch = len(self.all_losses["train_loss"])
        final_train_loss = self.all_losses["train_loss"][-1]
        final_val_loss = self.all_losses["val_loss"][-1]
        
        report = f"""
=====================================
        实验最终报告
=====================================
训练时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
总训练轮次: {final_epoch}
最优检查点: Epoch {best_epoch}
最优验证损失: {best_val_loss:.8f}
最终轮次训练损失: {final_train_loss:.8f}
最终轮次验证损失: {final_val_loss:.8f}
最优检查点路径: {best_path}
=====================================
"""
        
        with open(save_path, "w") as f:
            f.write(report)
        
        print(report)


def generate_param_combinations_csv(output_path='../data/train/train_params.csv'):
    """
    生成参数组合CSV文件
    
    参数:
        output_path (str): 输出CSV文件的路径，默认为'../data/train/train_params.csv'
    
    返回:
        None
    """
    import pandas as pd
    import os
    import json  # 添加json模块，用于处理列表类型参数
    from itertools import product
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 定义参数网格
    param_grid = {
        # 数据加载参数
        'batch_size': [32],  # 批次大小：增加小批次选项以获得更频繁的更新
        'num_workers': [0],  # 数据加载进程数：根据CPU核心数调整
        
        # 训练参数
        'num_epochs': [300],  # 训练轮数：增加更多选项以平衡训练时间和收敛
        
        # ANN参数
        'lr_ANN': [0.1],
        'middle_dim': [30],
        'num_layers_ANN': [5],
        
        # KAN参数
        'lr_KAN': [0.005, 0.01, 0.02],  # KAN学习率：更细致的调整
        'num_layers_KAN': [2, 3, 4],  # KAN层数
        'middle_dim_kan': [64, 96,144],  # KAN中间维度：更全面的搜索
        'dropout_p': [0.0, 0.1],  # Dropout率：包括无dropout的情况
        'weight_decay': [1e-6],  # 权重衰减：包括无正则化的情况
        
        # 模型配置
        'output_size': [1],
        's_model_name': ['Heston'],
        
        # Chebyshev多项式度数
        'degrees': [
            [3, 5, 5, 5, 5]
        ]
    }

    
    # 生成所有参数组合
    keys = param_grid.keys()
    values = param_grid.values()
    combinations = list(product(*values))
    
    # 创建DataFrame
    df = pd.DataFrame(combinations, columns=keys)
    # 保存到CSV文件
    df.to_csv(output_path, index=False)
    print(f"参数组合CSV文件已生成: {output_path}")
    print(f"共生成 {len(df)} 组参数组合")


def load_params_from_csv(csv_path='../data/train/train_params.csv'):
    """从CSV文件加载训练参数"""
    import json  # 添加json模块，用于处理列表类型参数
    
    df = pd.read_csv(csv_path)
    params_list = []
    for _, row in df.iterrows():
        params = {
            'batch_size': int(row['batch_size']),
            'num_workers': int(row['num_workers']),
            'num_epochs': int(row['num_epochs']),
            'lr_ANN': float(row['lr_ANN']),
            'middle_dim': int(row['middle_dim']),
            'num_layers_ANN': int(row['num_layers_ANN']),
            'lr_KAN': float(row['lr_KAN']),
            'num_layers_KAN': int(row['num_layers_KAN']),
            'middle_dim_kan': int(row['middle_dim_kan']),
            'dropout_p': float(row['dropout_p']),
            'weight_decay': float(row['weight_decay']),
            'output_size': int(row['output_size']),
            's_model_name': row['s_model_name'],
            'degrees': json.loads(row['degrees'].replace("'", '"'))  # 添加degrees参数处理
        }
        params_list.append(params)
    return params_list

def lr_schedule(n):
    # 调整后的学习率策略：更平缓，避免过早收敛
    a, b = 1e-4, 1e-3  # 降低最大学习率从1e-2到1e-3
    n1, n2, n3 = 0, 50, 150  # 延长学习率变化周期

    if n <= n2:
        return (a - b)/(n1 - n2) * n - (a*n2 - b*n1) / (n1 - n2)
    elif n2 < n < n3:
        return -(a - b)/(n2 - n3) * n + (a*n2 - b*n3) / (n2 - n3)
    else:
        return a


def train_test(model, train_iter, test_iter, num_epochs, learning_rate, weight_decay, device, net_name, pinn_params, save_dir, lambda_weight=0.1):
    import logging
    from datetime import datetime
    
    # 配置日志
    log_dir = f'../neural_network/train_res/{save_dir}/logs'
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = os.path.join(log_dir, f'{net_name}_{timestamp}.log')
    
    # 创建独立的logger，避免全局配置覆盖
    logger = logging.getLogger(f'{net_name}_{timestamp}')
    logger.setLevel(logging.INFO)
    
    # 清除已有的handlers
    logger.handlers.clear()
    
    # 添加文件handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # 添加控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # 创建检查点管理器
    checkpoint_dir = os.path.join(CHECKPOINT_DIR, save_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_manager = ResearchCheckpointManager(checkpoint_dir, save_best_n=SAVE_BEST_N)
    
    optim_m = optim.Adam(params=model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()
    # scheduler = MultiStepLR(optimizer=optim_m, milestones=[20, 50], gamma=0.1)
    scheduler = LambdaLR(optimizer=optim_m, lr_lambda=lr_schedule)
    model = model.to(device)

    train_loss = []
    test_loss = []
    


    for epoch in tqdm(range(num_epochs)):
        # 训练阶段
        # ============================================================
        model.train()
        epochs_train_loss = []
        for (X, Y), param in zip(train_iter, pinn_params):
            X = X.to(device)
            Y = Y.to(device)
            param = param[0].to(device)
            optim_m.zero_grad()
            Y_pred = model(X)
            loss = nn.MSELoss()(Y, Y_pred)
            # loss = loss_function(Y, Y_pred, param, lambda_weight)
            loss.backward()
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optim_m.step()
            epochs_train_loss.append(loss.detach())

        scheduler.step()
        epoch_train_loss = torch.mean(torch.stack(epochs_train_loss))
        train_loss.append(epoch_train_loss.item())
        # ============================================================

        # ============================================================
        # 测试阶段
        model.eval()
        with torch.no_grad():
            epoch_test_loss = []
            for X_test, Y_test in test_iter:
                X_test = X_test.to(device)
                Y_test = Y_test.to(device)
                Y_pred_test = model(X_test)
                test_loss_value = loss_fn(Y_test, Y_pred_test)
                epoch_test_loss.append(test_loss_value.detach())

            avg_test_loss = torch.mean(torch.stack(epoch_test_loss))
            test_loss.append(avg_test_loss.item())

        # scheduler.step(avg_test_loss)
        # ============================================================
        
        # 保存检查点
        losses = {
            'train_loss': train_loss[-1],
            'val_loss': test_loss[-1],
            'physics_loss': 0.0,  # 如果有物理约束损失，可以在这里添加
            'boundary_loss': 0.0  # 如果有边界条件损失，可以在这里添加
        }
        checkpoint_manager.save_checkpoint(epoch, model, optim_m, scheduler, losses)

        # 打印训练信息
        if epoch % PRINT_INTERVAL == 0:
            logger.info(f'Epoch {epoch}: 训练误差={train_loss[-1]:.6f}, 测试误差={test_loss[-1]:.6f}')

    # 获取最佳检查点
    best_checkpoint = checkpoint_manager.get_best_checkpoint()
    if best_checkpoint:
        best_epoch, best_val_loss, best_path = best_checkpoint
        # 加载最佳模型
        checkpoint = torch.load(best_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        logger.info(f'最佳检查点: Epoch {best_epoch}, 验证损失: {best_val_loss:.6f}')
        logger.info(f'最佳模型路径: {best_path}')
    
    # 生成损失曲线
    loss_curve_path = os.path.join(RESULT_DIR, save_dir, f'{net_name}_{timestamp}_loss_curve.pdf')
    os.makedirs(os.path.dirname(loss_curve_path), exist_ok=True)
    checkpoint_manager.generate_loss_curve(loss_curve_path)
    logger.info(f'损失曲线已保存到: {loss_curve_path}')
    
    # 生成最终报告
    report_path = os.path.join(RESULT_DIR, save_dir, f'{net_name}_{timestamp}_report.txt')
    checkpoint_manager.generate_final_report(report_path)
    logger.info(f'训练报告已保存到: {report_path}')
    
    # 保存最终模型
    net_name_fin = f'{net_name}_final_{timestamp}'
    model_save_path = f'../neural_network/train_res/{save_dir}/{net_name_fin}.pt'
    torch.save(model, model_save_path)
    logger.info(f'最终模型已保存到: {model_save_path}')

    return best_val_loss, net_name_fin


if __name__ == '__main__':
     # 检查参数文件是否存在，不存在则生成
    csv_path = '../data/train/train_params.csv'
    if not os.path.exists(csv_path):
        print(f"参数文件 {csv_path} 不存在，正在生成...")
        generate_param_combinations_csv(csv_path)
    
    # 从CSV文件加载参数
    params_list = load_params_from_csv(csv_path)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('当前设备', device)
    
    # 循环处理每组参数
    for idx, params in enumerate(params_list):
        print(f"\n开始训练第 {idx+1} 组参数...")
        
        # 从参数字典中获取参数
        batch_size = params['batch_size']
        num_workers = params['num_workers']
        num_epochs = params['num_epochs']
        
        # ANN参数
        lr_ANN = params['lr_ANN']
        middle_dim = params['middle_dim']
        num_layers_ANN = params['num_layers_ANN']
        
        # KAN参数
        lr_KAN = params['lr_KAN']
        num_layers_KAN = params['num_layers_KAN']
        middle_dim_kan = params['middle_dim_kan']
        dropout_p = params['dropout_p']
        weight_decay = params['weight_decay']
        degrees = params['degrees']  # 添加degrees参数赋值
        
        # 模型参数
        output_size = params['output_size']
        s_model_name = params['s_model_name']
        


        # cheby_kan神经网络
        # ===================================================================================================================
        train_loader, test_loader, pinn_loader, input_size = load_data(s_model_name=s_model_name, batch_size=batch_size, num_workers=num_workers, device=device)
        model = Cheby_KAN(input_size, output_size, middle_dim_kan, degrees, num_layers_KAN, dropout_p)
        loss_kan, kan_name = train_test(model, train_loader, test_loader, num_epochs, lr_KAN, weight_decay, device=device, net_name='PCKAN', pinn_params=pinn_loader, save_dir=s_model_name)
        params_list_kan = [[lr_KAN, num_layers_KAN, num_epochs, middle_dim_kan, degrees, num_epochs, loss_kan, dropout_p, weight_decay, kan_name]]
        params_pd_kan = pd.DataFrame(params_list_kan, columns=['Learning_Rate', 'Num_Layers', "train_epochs", "middle_dim", 'Degrees', 'Num_epochs', 'Loss', "dropout_p", "weight_decay", 'Net_Name'])
        params_pd_kan.to_csv('../data/train/train_params_kan_pinn.csv', mode='a', index=False)
        # ===================================================================================================================

        # 全连接
        # ==================================================================================================================
        # train_loader, test_loader, pinn_loader, input_size = load_data(s_model_name=s_model_name, batch_size=batch_size, num_workers=num_workers, device=device)
        # model = nn_impvol(input_size, output_size, middle_dim, num_layers_ANN)
        # loss_ann, ann_name = train_test(model, train_loader, test_loader, num_epochs, lr_KAN, weight_decay, device=device, net_name='ANN', pinn_params=pinn_loader, save_dir=s_model_name)
        # params_list_kan = [[lr_ANN, num_layers_ANN, num_epochs, middle_dim, num_epochs, loss_ann, dropout_p, weight_decay, ann_name]]
        # params_pd_kan = pd.DataFrame(params_list_kan, columns=['Learning_Rate', 'Num_Layers', "train_epochs", "middle_dim", 'Num_epochs', 'Loss', "dropout_p", "weight_decay", 'Net_Name'])
        # params_pd_kan.to_csv('../data/train/train_params_ann.csv', mode='a', index=False)
        # ===================================================================================================================

        # kan神经网络
        # ===================================================================================================================
        # train_input, train_label, test_input, test_label = load_data(type="normal_kan")
        # model = KAN(width=[9, 5, 5, 5, 9], grid=3, k=3, seed=42, device=device)
        # dataset = {
        #     "train_input": train_input,
        #     "train_label": train_label,
        #     "test_input": test_input,
        #     "test_label": test_label}
        # model(dataset['train_input'])
        # model.fit(dataset, opt="LBFGS", steps=200, lamb=0.001)
    # ===================================================================================================================