import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from tqdm import tqdm
import time
import itertools

# 核函数定义
def gaussian_kernel(distance, bandwidth):
    """高斯核函数"""
    return (1 / (bandwidth * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((distance / bandwidth)) ** 2)


# 优化后的 Mean-Shift 类
class MeanShiftOptimized:
    def __init__(self, bandwidth=1.0, max_iter=10, n_seeds=None, tolerance=1e-5):
        self.bandwidth = bandwidth
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.n_seeds = n_seeds

    def fit(self, data):
        # --- 步骤 1: 分箱 ---
        print("Optimized Step 1: Binning all data points...")
        bin_size = self.bandwidth
        data_min = np.min(data, axis=0)
        bin_indices = np.floor((data - data_min) / bin_size).astype(int)
        bins = defaultdict(list)
        for i, bin_idx in enumerate(bin_indices):
            bins[tuple(bin_idx)].append(i)
        
        # --- 步骤 2: 选择种子点并进行漂移 ---
        print(f"Optimized Step 2: Selecting seeds and performing mean shift...")
        if self.n_seeds is not None and self.n_seeds < len(data):
            seed_indices = np.random.choice(len(data), self.n_seeds, replace=False)
            print(f"Subsampling enabled: Using {self.n_seeds} random seeds out of {len(data)} points.")
        else:
            seed_indices = np.arange(len(data))
            print("Subsampling disabled: Using all points as seeds.")
        
        found_centers = []
        for i in tqdm(seed_indices, desc="Shifting seed points"):
            current_mean = data[i]
            for _ in range(self.max_iter):
                current_bin_idx = tuple(np.floor((current_mean - data_min) / bin_size).astype(int))
                neighbor_point_indices = []
                dim = data.shape[1]
                for offset in itertools.product([-1, 0, 1], repeat=dim):
                    neighbor_bin = tuple(np.array(current_bin_idx) + np.array(offset))
                    if neighbor_bin in bins:
                        neighbor_point_indices.extend(bins[neighbor_bin])
                
                if not neighbor_point_indices: break
                
                candidate_points = data[neighbor_point_indices]
                distances = np.linalg.norm(current_mean - candidate_points, axis=1)
                neighbors = candidate_points[distances < self.bandwidth]
                
                if len(neighbors) == 0: break

                old_mean = current_mean
                weights = gaussian_kernel(distances[distances < self.bandwidth], self.bandwidth)
                current_mean = np.sum(neighbors * weights[:, np.newaxis], axis=0) / np.sum(weights)

                if np.linalg.norm(current_mean - old_mean) < self.tolerance: break
            found_centers.append(current_mean)

        # --- 步骤 3: 合并聚类中心 ---
        print("Optimized Step 3: Merging cluster centers...")
        found_centers = np.array(found_centers)
        self.cluster_centers_ = []
        processed = np.zeros(len(found_centers), dtype=bool)
        for i in range(len(found_centers)):
            if not processed[i]:
                center = found_centers[i]
                distances = np.linalg.norm(center - found_centers, axis=1)
                close_indices = np.where(distances < self.bandwidth / 2)[0]
                new_center = np.mean(found_centers[close_indices], axis=0)
                self.cluster_centers_.append(new_center)
                processed[close_indices] = True
        
        self.cluster_centers_ = np.array(self.cluster_centers_)

        # --- 步骤 4: 分配标签 ---
        print("Optimized Step 4: Assigning labels to all points...")
        distances_to_centers = np.linalg.norm(data[:, np.newaxis] - self.cluster_centers_, axis=2)
        self.labels_ = np.argmin(distances_to_centers, axis=1)


# 图像分割主函数
def segment_image_final(image_path, **kwargs):
    color_bw = kwargs.get('color_bandwidth', 50)
    spatial_bw = kwargs.get('spatial_bandwidth', 50)
    max_iter = kwargs.get('max_iter', 8)
    scale_factor = kwargs.get('scale_factor', 0.4)
    n_seeds = kwargs.get('n_seeds', 2000)
    
    # 建立保存目录
    save_dir = "sole_result"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
        print(f"Created directory: {save_dir}")

    try:
        img = Image.open(image_path).convert('RGB')
    except FileNotFoundError:
        print(f"错误: 无法找到图片文件 '{image_path}'")
        return

    original_size = img.size
    new_size = (int(original_size[0] * scale_factor), int(original_size[1] * scale_factor))
    img_resized = img.resize(new_size, Image.Resampling.LANCZOS)
    
    img_rgb_data = np.array(img_resized)
    h, w, _ = img_rgb_data.shape
    
    print(f"图像缩放至 {w}x{h}，总像素点: {h*w}")
    print("构建特征向量...")
    yy, xx = np.mgrid[0:h, 0:w]
    features = np.hstack((
        img_rgb_data.reshape(-1, 3), 
        yy.reshape(-1, 1), 
        xx.reshape(-1, 1)
    )).astype(float)
            
    features[:, :3] /= color_bw
    features[:, 3:] /= spatial_bw
    
    print("\n--- 使用分箱 + 子采样优化的 MeanShift ---")
    ms = MeanShiftOptimized(bandwidth=1.0, max_iter=max_iter, n_seeds=n_seeds)

    start_time = time.time()
    ms.fit(features)
    end_time = time.time()
    print(f"聚类耗时: {end_time - start_time:.2f} 秒")
    
    # 图像重建
    labels = ms.labels_
    centers_rgb = (ms.cluster_centers_[:, :3] * color_bw).astype(np.uint8)
    segmented_colors = centers_rgb[labels]
    segmented_image_data = segmented_colors.reshape(h, w, 3)

    segmented_image = Image.fromarray(segmented_image_data, 'RGB')
    segmented_image = segmented_image.resize(original_size, Image.Resampling.NEAREST)

    # 保存结果图
    base_name = os.path.basename(image_path)
    file_name_without_ext = os.path.splitext(base_name)[0]
    # 构造保存文件名，包含带宽参数以便区分实验
    save_filename = f"seg_{file_name_without_ext}_c{color_bw}_s{spatial_bw}.png"
    save_path = os.path.join(save_dir, save_filename)
    segmented_image.save(save_path)
    print(f"Result saved to: {save_path}")

    # 显示
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title('Original Image')
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(segmented_image)
    plt.title(f'Segmented (Optimized: {n_seeds} seeds)')
    plt.axis('off')
    plt.show()


# 程序入口
def main():
    image_file = 'test_img/000000010785.jpg' 
    if not os.path.exists(image_file):
        print(f"未找到图片 '{image_file}'。")
        return

    params = {
        'color_bandwidth': 90,
        'spatial_bandwidth': 90,
        'max_iter': 8,
        'scale_factor': 0.5,
        'n_seeds': 2000      
    }

    segment_image_final(image_file, **params)
    
if __name__ == "__main__":
    main()