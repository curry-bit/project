import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from tqdm import tqdm  # 导入tqdm库

# Mean-Shift 算法的核心实现 
def gaussian_kernel(distance, bandwidth):
    """高斯核函数"""
    return (1 / (bandwidth * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((distance / bandwidth)) ** 2)

class MeanShift:
    """手动实现的Mean-Shift聚类算法"""
    def __init__(self, bandwidth=30, max_iter=100, tolerance=1e-5):
        self.bandwidth = bandwidth
        self.max_iter = max_iter
        self.tolerance = tolerance

    def fit(self, data):
        """训练Mean-Shift模型"""
        points = np.copy(data)
        self.cluster_centers_ = []


        for point in tqdm(points, desc="Finding Cluster Centers"):
            current_mean = point
            
            for _ in range(self.max_iter):
                distances = np.linalg.norm(current_mean - points, axis=1)
                neighbors_mask = distances < self.bandwidth
                
                if not np.any(neighbors_mask):
                    break

                neighbors = points[neighbors_mask]
                
                numerator = np.zeros_like(current_mean, dtype=float)
                denominator = 0
                for neighbor in neighbors:
                    distance = np.linalg.norm(current_mean - neighbor)
                    weight = gaussian_kernel(distance, self.bandwidth)
                    numerator += weight * neighbor
                    denominator += weight
                
                new_mean = numerator / denominator
                
                if np.linalg.norm(new_mean - current_mean) < self.tolerance:
                    break
                
                current_mean = new_mean
            
            self.cluster_centers_.append(current_mean)

        self.cluster_centers_ = np.array(self.cluster_centers_)
        final_centers = []
        processed_indices = [False] * len(self.cluster_centers_)

        for i in range(len(self.cluster_centers_)):
            if not processed_indices[i]:
                center1 = self.cluster_centers_[i]
                similar_indices = [i]
                for j in range(i + 1, len(self.cluster_centers_)):
                    center2 = self.cluster_centers_[j]
                    if np.linalg.norm(center1 - center2) < self.bandwidth / 2:
                        similar_indices.append(j)
                
                new_center = np.mean(self.cluster_centers_[similar_indices], axis=0)
                final_centers.append(new_center)
                
                for idx in similar_indices:
                    processed_indices[idx] = True
        
        self.cluster_centers_ = np.array(final_centers)

        self.labels_ = np.zeros(len(data), dtype=int)
        for i, datum in enumerate(data):
            distances_to_centers = np.linalg.norm(datum - self.cluster_centers_, axis=1)
            self.labels_[i] = np.argmin(distances_to_centers)


# 图像分割应用函数
def segment_image(image_path, color_bandwidth=25, spatial_bandwidth=25, max_iter=10, scale_factor=0.4):
    """
    使用Mean-Shift算法进行图像分割 (在RGB空间中操作)
    """
    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"错误: 无法找到图片文件 '{image_path}'")
        return

    img = img.convert('RGB')
    original_size = img.size
    new_size = (int(original_size[0] * scale_factor), int(original_size[1] * scale_factor))
    img_resized = img.resize(new_size, Image.Resampling.LANCZOS)
    
    img_rgb_data = np.array(img_resized)
    h, w, _ = img_rgb_data.shape
    
    # 使用 NumPy 向量化操作构建特征矩阵
    print("正在构建特征向量 (已优化)...")
    # 创建坐标网格
    yy, xx = np.mgrid[0:h, 0:w]
    # 将 RGB 数据和坐标数据合并成特征矩阵
    features = np.hstack((
        img_rgb_data.reshape(-1, 3), 
        yy.reshape(-1, 1), 
        xx.reshape(-1, 1)
    ))
            
    # 特征归一化
    features_normalized = np.copy(features).astype(float)
    features_normalized[:, :3] /= color_bandwidth
    features_normalized[:, 3:] /= spatial_bandwidth
    
    # 使用 Mean-Shift 进行聚类
    print("开始进行 Mean-Shift 聚类...")
    ms = MeanShift(bandwidth=1.0, max_iter=max_iter) # 带宽为 1.0，因为特征已被归一化
    ms.fit(features_normalized)
    print(f"聚类完成，找到 {len(ms.cluster_centers_)} 个聚类中心。")
    
    labels = ms.labels_
    centers_normalized = ms.cluster_centers_
    
    # 将归一化的聚类中心转换回原始的RGB颜色值
    centers_rgb = (centers_normalized[:, :3] * color_bandwidth).astype(np.uint8)
    
    
    print("正在构建分割图像...")
    # 直接用标签作为索引，从中心颜色数组中取出每个像素对应的颜色
    segmented_colors = centers_rgb[labels]
    # 将一维的颜色数组重塑为图像的二维形状
    segmented_image_data = segmented_colors.reshape(h, w, 3)

    segmented_image = Image.fromarray(segmented_image_data, 'RGB')
    segmented_image = segmented_image.resize(original_size, Image.Resampling.NEAREST)

    # 显示结果
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title('Original Image')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(segmented_image)
    plt.title('Segmented Image (Mean-Shift in RGB)')
    plt.axis('off')
    
    plt.show()

# 主函数入口 (Main Execution Block)
def create_test_image(filename="test_image.png"):
    """创建一个简单的测试图像"""
    if os.path.exists(filename):
        print(f"测试图片 '{filename}' 已存在。")
        return filename
    img_array = np.zeros((100, 150, 3), dtype=np.uint8)
    img_array[10:40, 10:50, 0] = 220
    img_array[50:80, 20:70, 1] = 200
    img_array[10:70, 90:140, 2] = 230
    img_array[img_array == 0] = 50
    img = Image.fromarray(img_array)
    img.save(filename)
    print(f"测试图片 '{filename}' 已生成。")
    return filename

def main():
    """主执行函数"""
    image_file = 'test_img/000000000263.jpg' 
    if not os.path.exists(image_file):
        print(f"未找到指定图片 '{image_file}'，将自动生成并使用测试图片。")
        image_file = create_test_image()

    segment_image(
        image_path=image_file,
        color_bandwidth=45,
        spatial_bandwidth=45,
        max_iter=8, 
        scale_factor=0.2
    )

if __name__ == "__main__":
    main()