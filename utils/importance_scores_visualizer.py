import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

def visualize_importance(file_path):
    print(f"dang load file: {file_path} ...")
    try:
        # Load dữ liệu, ép về CPU để tránh lỗi nếu máy không có GPU
        data = torch.load(file_path, map_location=torch.device('cpu'))
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file .pth")
        return

    # 1. CHUẨN BỊ DỮ LIỆU
    # -------------------
    all_scores_flat = [] # Dùng cho Histogram
    heatmap_data = []    # Dùng cho Heatmap
    layer_names = []
    
    # Duyệt qua từng layer trong file
    for key, value in data.items():
        # Chỉ xử lý nếu là Tensor (bỏ qua các biến meta nếu có)
        if isinstance(value, torch.Tensor):
            # Chuyển về numpy array 1 chiều
            scores = value.detach().cpu().numpy().flatten()
            
            # Gom dữ liệu
            all_scores_flat.extend(scores)
            heatmap_data.append(scores)
            
            # Rút gọn tên layer cho dễ hiển thị trên biểu đồ
            # Ví dụ: stages.0.0.conv.0.0.weight -> s.0.0...weight
            short_name = key.replace('stages', 's').replace('.weight', '')
            layer_names.append(short_name)

    # Xử lý dữ liệu cho Heatmap (Padding)
    # Vì các layer có số lượng kênh khác nhau (vd: 64, 128, 256...), 
    # ta cần tạo ma trận với độ rộng bằng layer lớn nhất, các ô thiếu điền NaN.
    max_len = max(len(x) for x in heatmap_data)
    padded_matrix = np.full((len(heatmap_data), max_len), np.nan)
    
    for i, row in enumerate(heatmap_data):
        padded_matrix[i, :len(row)] = row

    # 2. VẼ BIỂU ĐỒ
    # -------------
    fig, axes = plt.subplots(1, 2, figsize=(20, 10), gridspec_kw={'width_ratios': [1, 2]})
    
    # --- Biểu đồ 1: Histogram (Phân phối điểm số) ---
    sns.histplot(all_scores_flat, bins=50, kde=True, color='teal', ax=axes[0])
    axes[0].set_title('Histogram: Phân phối Importance Scores')
    axes[0].set_xlabel('Giá trị điểm số (Score Value)')
    axes[0].set_ylabel('Số lượng (Frequency)')
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)
    
    # --- Biểu đồ 2: Heatmap (Điểm số theo Layer) ---
    # Tạo DataFrame để dễ vẽ bằng Seaborn
    df_heatmap = pd.DataFrame(padded_matrix, index=layer_names)
    
    # Vẽ heatmap (dùng màu 'viridis' hoặc 'magma', NaN sẽ màu trắng)
    sns.heatmap(df_heatmap, cmap='viridis', ax=axes[1], 
                cbar_kws={'label': 'Importance Score'}, 
                yticklabels=True, xticklabels=False) # Tắt nhãn trục X vì quá nhiều kênh
    
    axes[1].set_title('Heatmap: Độ quan trọng của từng kênh trong Layer')
    axes[1].set_ylabel('Tên Layer')
    axes[1].set_xlabel('Channels / Filters (Index)')

    plt.tight_layout()
    save_path = "results/figures/importance_score.png"
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Architecture graph saved to {save_path}")
    plt.show()

# --- CHẠY SCRIPT ---
if __name__ == "__main__":
    # Thay tên file nếu cần
    file_name = 'results/models/importance_scores.pth'
    visualize_importance(file_name)