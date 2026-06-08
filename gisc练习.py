import os
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import scipy.ndimage as ndimage
import warnings
warnings.filterwarnings("ignore") # 忽略一些不必要的警告

# =====================================================================
# [关键参数配置区]
# =====================================================================
CONFIG = {
    # 1. 路径与数据参数
    "DATA_DIR": r"C:\Users\TANHONGXIN\Desktop\python学习\CMU_PIE_Face-PIE和POSE子集\人脸",
    "IMG_SIZE": 64,             
    
    # 2. 训练超参数
    "EPOCHS": 25,               
    "BATCH_SIZE": 16,           
    "LR": 1e-4,                 
    "SPLIT_RATIO": [0.7, 0.15, 0.15], 
    
    # 3. 物理与相机模拟参数
    "PSF_KERNEL_SIZE": 31,      
    "NOISE_LEVEL": 0.05,        
    "WIENER_K": 0.2,            
    "PHYSICS_LOSS_ALPHA": 0.1   # 物理一致性损失的权重
}

# =====================================================================
# 物理仿真工具函数 (多通道维纳滤波物理严谨版)
# =====================================================================
def generate_simulated_psf(kernel_size, num_orders=4):
    """生成多个独立的物理散斑 PSF (模拟高阶衍射)"""
    np.random.seed(42) 
    psfs = []
    for _ in range(num_orders):
        psf = np.random.rand(kernel_size, kernel_size)
        psf = ndimage.gaussian_filter(psf, sigma=1.5) 
        psf = psf / np.sum(psf) 
        psfs.append(psf)
    return torch.tensor(np.array(psfs), dtype=torch.float32).unsqueeze(1)

def simulate_wiener_filter_multichannel(y_speckles, psfs_np, K):
    """
    【严谨物理修正版】多通道联合维纳滤波
    输入 y_speckles 形状为 (4, H, W)，psfs_np 形状为 (4, kh, kw)
    """
    num_channels, sh, sw = y_speckles.shape
    _, kh, kw = psfs_np.shape
    
    pad_size = kh // 2
    # 仅在空间维度(第1,2维)进行边缘镜像填充，通道维不填充
    y_padded = np.pad(y_speckles, ((0,0), (pad_size, pad_size), (pad_size, pad_size)), mode='reflect')
    
    _, H_pad, W_pad = y_padded.shape
    psfs_padded = np.zeros_like(y_padded)
    
    start_h = (H_pad - kh) // 2
    start_w = (W_pad - kw) // 2
    psfs_padded[:, start_h:start_h+kh, start_w:start_w+kw] = psfs_np
    
    # 空间维度 ifftshift
    psfs_padded = np.fft.ifftshift(psfs_padded, axes=(1, 2))
    
    # 2D FFT
    Y_f = np.fft.fft2(y_padded, axes=(1, 2))
    H_f = np.fft.fft2(psfs_padded, axes=(1, 2))
    
    # 频域多通道加权求和
    Numerator = np.sum(np.conj(H_f) * Y_f, axis=0)       
    Denominator = np.sum(np.abs(H_f)**2, axis=0) + K     
    
    X_f = Numerator / Denominator
    x_init_padded = np.real(np.fft.ifft2(X_f))
    
    # 裁剪与归一化
    x_init = x_init_padded[pad_size:-pad_size, pad_size:-pad_size]
    x_init = (x_init - np.min(x_init)) / (np.max(x_init) - np.min(x_init) + 1e-8)
    
    return x_init

# =====================================================================
# 1. 物理前向模型定义
# =====================================================================
class GISCPhysicsLayer(nn.Module):
    def __init__(self, psf):
        super().__init__()
        self.register_buffer('psf', psf) 
        
    def forward(self, x_pred):
        y_0th = x_pred * 0.20
        y_scattered = F.conv2d(x_pred, self.psf, padding='same') * 0.20
        y_full_simulated = torch.cat([y_0th, y_scattered], dim=1)
        return y_full_simulated

# =====================================================================
# 2. 自定义人脸数据集加载器
# =====================================================================
class FaceGISCDataset(Dataset):
    def __init__(self, data_dir, config, psf_tensor):
        self.config = config
        self.img_paths = glob.glob(os.path.join(data_dir, "**", "*.*"), recursive=True)
        self.img_paths = [p for p in self.img_paths if p.lower().endswith(('.jpg', '.png', '.bmp', '.jpeg'))]
        
        if len(self.img_paths) == 0:
            raise ValueError(f"在目录 {data_dir} 下没有找到图片！")
        print(f"成功找到 {len(self.img_paths)} 张人脸图片。正在预生成多通道物理数据(请稍候)....")
        
        self.psf_tensor = psf_tensor
        self.psfs_np = psf_tensor[:, 0].numpy()
        
        self.physics_sim = GISCPhysicsLayer(psf_tensor)
        self.cached_data = []
        
        for path in self.img_paths:
            img = Image.open(path).convert('L') 
            img = img.resize((self.config["IMG_SIZE"], self.config["IMG_SIZE"]))
            x_gt_np = np.array(img, dtype=np.float32) / 255.0
            x_gt = torch.tensor(x_gt_np).unsqueeze(0) 
            
            with torch.no_grad():
                y_5ch_clean = self.physics_sim(x_gt.unsqueeze(0)).squeeze(0)
            
            noise_5ch = torch.randn_like(y_5ch_clean) * self.config["NOISE_LEVEL"]
            y_5ch_noisy = torch.clamp(y_5ch_clean + noise_5ch, 0, 1)
            
            # 抽取4个散斑通道送入多通道维纳滤波器
            y_4ch_speckles = y_5ch_noisy[1:5, :, :]
            x_init_np = simulate_wiener_filter_multichannel(y_4ch_speckles.numpy(), self.psfs_np, self.config["WIENER_K"])
            x_init = torch.tensor(x_init_np, dtype=torch.float32).unsqueeze(0) 
            
            self.cached_data.append((y_5ch_noisy, x_init, x_gt))

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        return self.cached_data[idx]

# =====================================================================
# 3. 大容量网络架构 (U-Net)
# =====================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()
        self.down1 = DoubleConv(in_channels, 64)
        self.down2 = DoubleConv(64, 128)
        self.down3 = DoubleConv(128, 256)
        self.down4 = DoubleConv(256, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(512, 256) 
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(256, 128) 
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(128, 64)  
        
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(F.max_pool2d(x1, 2))
        x3 = self.down3(F.max_pool2d(x2, 2))
        x4 = self.down4(F.max_pool2d(x3, 2)) 
        
        x = self.up3(x4)
        x = self.conv_up3(torch.cat([x, x3], dim=1))
        
        x = self.up2(x)
        x = self.conv_up2(torch.cat([x, x2], dim=1))
        
        x = self.up1(x)
        x = self.conv_up1(torch.cat([x, x1], dim=1))
        
        return torch.sigmoid(self.out_conv(x))

# =====================================================================
# 4. 可视化辅助函数
# =====================================================================
def plot_results(history, x_init, x_pred, x_gt, num_samples=5):
    epochs = range(1, len(history['train_loss']) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig('gisc_metrics.png')
    plt.close()
    
    fig2, axes = plt.subplots(3, num_samples, figsize=(15, 9))
    row_labels = ['Ground Truth', 'Multi-Wiener Initial', 'U-Net Output']
    
    for i in range(num_samples):
        imgs = [x_gt[i,0].cpu().numpy(), x_init[i,0].cpu().numpy(), x_pred[i,0].cpu().numpy()]
        for row in range(3):
            ax = axes[row, i]
            ax.imshow(imgs[row], cmap='gray')
            ax.set_xticks([]) 
            ax.set_yticks([]) 
            if i == 0:
                ax.set_ylabel(row_labels[row], fontsize=14, fontweight='bold', labelpad=15)
                
    plt.suptitle("GISC PINN Reconstruction (Multi-Channel Wiener & Smooth Plateau)", fontsize=18, fontweight='bold', y=0.95)
    plt.tight_layout()
    plt.savefig('gisc_reconstruction_3x5.png')
    
    print("\n>> 图像已保存！正在弹出窗口展示...")
    plt.show()

# =====================================================================
# 5. 主干运行程序
# =====================================================================
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    psf_tensor = generate_simulated_psf(CONFIG["PSF_KERNEL_SIZE"], num_orders=4)
    
    dataset = FaceGISCDataset(CONFIG["DATA_DIR"], CONFIG, psf_tensor)
    total_len = len(dataset)
    train_size = int(CONFIG["SPLIT_RATIO"][0] * total_len)
    val_size = int(CONFIG["SPLIT_RATIO"][1] * total_len)
    test_size = total_len - train_size - val_size
    
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=0, pin_memory=True)
    
    model = UNet(in_channels=6, out_channels=1).to(device)
    
    physics_layer = GISCPhysicsLayer(psf_tensor.to(device)).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=CONFIG["LR"])
    
    # 【按照你的策略更新】：patience=2，降速系数软化为 factor=0.7，同时保持较高的阈值灵敏度 1e-4
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        patience=2, 
        factor=0.7, 
        threshold=1e-4
    )
    
    mse_loss = nn.MSELoss()
    scaler = torch.amp.GradScaler('cuda')
    
    history = {'train_loss': [], 'val_loss': []}
    
    print("\n--- 开始混合精度训练 ---")
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        model.train()
        train_loss = 0
        for y_5ch_noisy, x_init, x_gt in train_loader:
            y_5ch_noisy, x_init, x_gt = y_5ch_noisy.to(device), x_init.to(device), x_gt.to(device)
            inputs = torch.cat([y_5ch_noisy, x_init], dim=1)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                x_pred = model(inputs)
                y_5ch_simulated = physics_layer(x_pred)
                loss = mse_loss(x_pred, x_gt) + CONFIG["PHYSICS_LOSS_ALPHA"] * mse_loss(y_5ch_simulated, y_5ch_noisy)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # 验证环节
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for y_5ch_noisy, x_init, x_gt in val_loader:
                y_5ch_noisy, x_init, x_gt = y_5ch_noisy.to(device), x_init.to(device), x_gt.to(device)
                inputs = torch.cat([y_5ch_noisy, x_init], dim=1)
                
                with torch.amp.autocast('cuda'):
                    x_pred = model(inputs)
                    y_5ch_simulated = physics_layer(x_pred)
                    loss = mse_loss(x_pred, x_gt) + CONFIG["PHYSICS_LOSS_ALPHA"] * mse_loss(y_5ch_simulated, y_5ch_noisy)
                    
                val_loss += loss.item()
                    
        avg_val_loss = val_loss / len(val_loader)
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch [{epoch:02d}/{CONFIG['EPOCHS']}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")

    # =====================================================================
    # 6. 测试集全局评估
    # =====================================================================
    print("\n--- 正在计算全量测试集指标 (Global Testing) ---")
    model.eval()
    
    total_psnr, total_ssim, count = 0, 0, 0
    plot_x_init, plot_x_pred, plot_x_gt = None, None, None
    
    with torch.no_grad():
        for y_5ch_noisy, x_init, x_gt in test_loader:
            y_5ch_noisy = y_5ch_noisy.to(device)
            x_init = x_init.to(device)
            x_gt = x_gt.to(device)
            
            inputs = torch.cat([y_5ch_noisy, x_init], dim=1)
            x_pred = model(inputs)
            
            if plot_x_init is None:
                plot_x_init, plot_x_pred, plot_x_gt = x_init.cpu(), x_pred.cpu(), x_gt.cpu()
                
            pred_np, gt_np = x_pred.cpu().numpy(), x_gt.cpu().numpy()
            
            for i in range(y_5ch_noisy.size(0)):
                total_psnr += psnr(gt_np[i,0], pred_np[i,0], data_range=1.0)
                total_ssim += ssim(gt_np[i,0], pred_np[i,0], data_range=1.0)
                count += 1
                
    print(f">> 全部测试集评估完成！共 {count} 个测试样本。")
    print(f">> 最终平均 PSNR: {total_psnr/count:.2f} dB | 最终平均 SSIM: {total_ssim/count:.4f}")
    
    num_visualize = min(5, count)
    plot_results(history, plot_x_init[:num_visualize], plot_x_pred[:num_visualize], plot_x_gt[:num_visualize], num_visualize)         