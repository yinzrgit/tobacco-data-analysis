#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
参数可视化分析脚本
基于方差排序结果对参数进行周期性、趋势、抖动、分布和单调性分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
import os
from scipy import stats
from scipy.signal import find_peaks
from sklearn.linear_model import LinearRegression
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

# 设置支持中文的字体
import matplotlib.font_manager as fm

# 尝试找到系统中可用的中文字体
available_fonts = [f.name for f in fm.fontManager.ttflist]
chinese_fonts = ['DejaVu Sans', 'Liberation Sans', 'Arial', 'Helvetica']

for font in chinese_fonts:
    if font in available_fonts:
        plt.rcParams['font.family'] = font
        break

# 确保负号正常显示
plt.rcParams['axes.unicode_minus'] = False

def load_data():
    """加载数据文件"""
    print("正在加载数据...")
    
    # 加载合并数据
    data_file = "/home/dke3508/code/my_tobacco/merged_results/merged_all_features_20250722_135319.csv"
    df = pd.read_csv(data_file)
    
    # 转换时间列
    df['collectionTime'] = pd.to_datetime(df['collectionTime'])
    df = df.sort_values('collectionTime').reset_index(drop=True)
    
    print(f"数据加载完成：{len(df)}行数据，{len(df.columns)}列")
    return df

def get_all_parameters(df):
    """获取所有数值型参数"""
    print("正在获取所有数值型参数...")
    
    # 获取数据文件中的所有列名（排除前3列基础列）
    data_columns = df.columns[3:].tolist()
    
    # 筛选数值型参数
    numeric_params = []
    for col in data_columns:
        try:
            # 检查是否为数值型列
            if pd.api.types.is_numeric_dtype(df[col]):
                # 检查是否有足够的非空数据
                non_null_data = df[col].dropna()
                non_null_count = non_null_data.shape[0]
                
                if non_null_count > 100:  # 至少要有100个有效数据点
                    # 检查数据是否有变化（不是常数）
                    if non_null_data.std() > 0:  # 标准差大于0，说明有变化
                        # 检查数据范围是否合理
                        data_range = non_null_data.max() - non_null_data.min()
                        if data_range > 0:
                            numeric_params.append(col)
        except Exception as e:
            print(f"  Warning: Error checking parameter {col}: {str(e)}")
            continue
    
    print(f"找到 {len(numeric_params)} 个有效的数值型参数可供分析")
    if len(numeric_params) > 10:
        print(f"前10个参数: {numeric_params[:10]}")
    else:
        print(f"所有参数: {numeric_params}")
    
    return numeric_params

def analyze_parameter_characteristics(df, param_name, param_col):
    """分析单个参数的特征"""
    data = df[param_col].dropna()
    time_data = df['collectionTime'][data.index]
    
    if len(data) < 10:
        return None
    
    characteristics = {}
    
    # 1. 基础统计
    characteristics['mean'] = data.mean()
    characteristics['std'] = data.std()
    characteristics['cv'] = characteristics['std'] / characteristics['mean'] if characteristics['mean'] != 0 else 0
    characteristics['range'] = data.max() - data.min()
    
    # 2. 趋势分析（线性回归）
    try:
        X = np.arange(len(data)).reshape(-1, 1)
        y = data.values
        reg = LinearRegression().fit(X, y)
        characteristics['trend_slope'] = reg.coef_[0]
        characteristics['trend_r2'] = reg.score(X, y)
        characteristics['trend_direction'] = 'increasing' if reg.coef_[0] > 0 else 'decreasing' if reg.coef_[0] < 0 else 'stable'
    except:
        characteristics['trend_slope'] = 0
        characteristics['trend_r2'] = 0
        characteristics['trend_direction'] = 'unknown'
    
    # 3. 周期性分析（简单峰值检测）
    try:
        # 标准化数据
        data_norm = (data - data.mean()) / data.std()
        peaks, _ = find_peaks(data_norm, height=0.5, distance=len(data)//20)
        troughs, _ = find_peaks(-data_norm, height=0.5, distance=len(data)//20)
        
        characteristics['n_peaks'] = len(peaks)
        characteristics['n_troughs'] = len(troughs)
        characteristics['periodicity_score'] = (len(peaks) + len(troughs)) / len(data) * 1000  # 每千个点的峰谷数
    except:
        characteristics['n_peaks'] = 0
        characteristics['n_troughs'] = 0
        characteristics['periodicity_score'] = 0
    
    # 4. 分布分析
    try:
        # 正态性检验
        _, p_value = stats.normaltest(data)
        characteristics['is_normal'] = p_value > 0.05
        characteristics['normality_p'] = p_value
        
        # 偏度和峰度
        characteristics['skewness'] = stats.skew(data)
        characteristics['kurtosis'] = stats.kurtosis(data)
    except:
        characteristics['is_normal'] = False
        characteristics['normality_p'] = 0
        characteristics['skewness'] = 0
        characteristics['kurtosis'] = 0
    
    # 5. 抖动分析（变化率）
    try:
        diff = np.diff(data)
        characteristics['volatility'] = np.std(diff)
        characteristics['mean_change'] = np.mean(np.abs(diff))
        characteristics['max_jump'] = np.max(np.abs(diff))
    except:
        characteristics['volatility'] = 0
        characteristics['mean_change'] = 0
        characteristics['max_jump'] = 0
    
    return characteristics

def create_parameter_visualization(df, param_name, param_col, characteristics, output_dir):
    """为单个参数创建综合可视化"""
    data = df[param_col].dropna()
    time_data = df['collectionTime'][data.index]
    
    if len(data) < 10:
        return
    
    # 创建6子图布局
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    # 使用英文标题避免中文显示问题
    safe_param_name = param_name.encode('ascii', 'ignore').decode('ascii') if param_name else 'Parameter'
    if not safe_param_name:
        safe_param_name = 'Parameter_Analysis'
    fig.suptitle(f'Parameter Analysis: {safe_param_name}', fontsize=16, fontweight='bold')
    
    # 1. 时间序列图（趋势分析）
    axes[0, 0].plot(time_data, data, alpha=0.7, linewidth=1)
    
    # 添加趋势线
    X = np.arange(len(data)).reshape(-1, 1)
    reg = LinearRegression().fit(X, data.values)
    trend_line = reg.predict(X)
    axes[0, 0].plot(time_data, trend_line, 'r--', linewidth=2, 
                   label=f'Trend: {characteristics["trend_direction"]}')
    
    axes[0, 0].set_title(f'Time Series Trend (R²={characteristics["trend_r2"]:.3f})')
    axes[0, 0].set_xlabel('Time')
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 格式化x轴时间显示
    axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. 分布直方图
    axes[0, 1].hist(data, bins=30, alpha=0.7, density=True, color='skyblue', edgecolor='black')
    
    # 添加正态分布曲线对比
    if characteristics['is_normal']:
        x_norm = np.linspace(data.min(), data.max(), 100)
        y_norm = stats.norm.pdf(x_norm, data.mean(), data.std())
        axes[0, 1].plot(x_norm, y_norm, 'r-', linewidth=2, label='Normal Distribution')
        axes[0, 1].legend()
    
    axes[0, 1].set_title(f'Data Distribution (Normality p={characteristics["normality_p"]:.3f})')
    axes[0, 1].set_xlabel('Value')
    axes[0, 1].set_ylabel('Density')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Q-Q图（正态性检验）
    stats.probplot(data, dist="norm", plot=axes[0, 2])
    axes[0, 2].set_title('Q-Q Plot (Normality Test)')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 抖动分析（变化率）
    diff = np.diff(data)
    axes[1, 0].plot(time_data[1:], diff, alpha=0.7, linewidth=1, color='orange')
    axes[1, 0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
    axes[1, 0].set_title(f'Change Rate Analysis (Volatility={characteristics["volatility"]:.3f})')
    axes[1, 0].set_xlabel('Time')
    axes[1, 0].set_ylabel('Change Amount')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # 5. 周期性分析（移动平均和峰值）
    # 计算移动平均
    window = min(100, len(data) // 10)
    if window > 1:
        moving_avg = data.rolling(window=window, center=True).mean()
        axes[1, 1].plot(time_data, data, alpha=0.5, linewidth=1, label='Original Data')
        axes[1, 1].plot(time_data, moving_avg, linewidth=2, label=f'Moving Avg({window})')
        
        # 标记峰值
        data_norm = (data - data.mean()) / data.std()
        peaks, _ = find_peaks(data_norm, height=0.5, distance=len(data)//20)
        if len(peaks) > 0:
            axes[1, 1].scatter(time_data.iloc[peaks], data.iloc[peaks], 
                             color='red', s=50, label=f'Peaks({len(peaks)})', zorder=5)
    else:
        axes[1, 1].plot(time_data, data, alpha=0.7, linewidth=1)
    
    axes[1, 1].set_title(f'Periodicity Analysis (Score={characteristics["periodicity_score"]:.2f})')
    axes[1, 1].set_xlabel('Time')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    # 6. 统计摘要
    axes[1, 2].axis('off')
    summary_text = f"""
Statistical Summary:
────────────────────
Mean: {characteristics['mean']:.3f}
Std Dev: {characteristics['std']:.3f}
CV: {characteristics['cv']:.3f}
Range: {characteristics['range']:.3f}

Trend Analysis:
────────────────────
Direction: {characteristics['trend_direction']}
Slope: {characteristics['trend_slope']:.6f}
R-squared: {characteristics['trend_r2']:.3f}

Distribution:
────────────────────
Normal: {'Yes' if characteristics['is_normal'] else 'No'}
Skewness: {characteristics['skewness']:.3f}
Kurtosis: {characteristics['kurtosis']:.3f}

Volatility:
────────────────────
Volatility: {characteristics['volatility']:.3f}
Mean Change: {characteristics['mean_change']:.3f}
Max Jump: {characteristics['max_jump']:.3f}
Peak Count: {characteristics['n_peaks']}
"""
    
    axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    
    # 保存图片
    # 创建安全的文件名（处理中文字符）
    import re
    safe_name = re.sub(r'[^\w\-_\.]', '_', param_name)  # 替换特殊字符
    safe_name = safe_name.replace('/', '_').replace('\\', '_').replace(':', '_')
    filename = f"{safe_name}_Analysis.png"
    filepath = os.path.join(output_dir, filename)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {filename}")

def create_summary_report(all_characteristics, output_dir):
    """创建汇总报告"""
    print("正在生成汇总报告...")
    
    # 转换为DataFrame
    df_summary = pd.DataFrame(all_characteristics).T
    
    # 创建汇总可视化
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Parameter Analysis Summary Report', fontsize=16, fontweight='bold')
    
    # 1. 变异系数分布
    cv_data = df_summary['cv'].dropna()
    axes[0, 0].hist(cv_data, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Coefficient of Variation Distribution')
    axes[0, 0].set_xlabel('Coefficient of Variation')
    axes[0, 0].set_ylabel('Parameter Count')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 趋势方向统计
    trend_counts = df_summary['trend_direction'].value_counts()
    axes[0, 1].pie(trend_counts.values, labels=trend_counts.index, autopct='%1.1f%%')
    axes[0, 1].set_title('Trend Direction Distribution')
    
    # 3. R²分布
    r2_data = df_summary['trend_r2'].dropna()
    axes[0, 2].hist(r2_data, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 2].set_title('Trend Fit (R²) Distribution')
    axes[0, 2].set_xlabel('R²')
    axes[0, 2].set_ylabel('Parameter Count')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 4. 周期性得分
    period_data = df_summary['periodicity_score'].dropna()
    axes[1, 0].hist(period_data, bins=20, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 0].set_title('Periodicity Score Distribution')
    axes[1, 0].set_xlabel('Periodicity Score')
    axes[1, 0].set_ylabel('Parameter Count')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 5. 正态性统计
    normal_counts = df_summary['is_normal'].value_counts()
    labels = ['Non-Normal' if not x else 'Normal' for x in normal_counts.index]
    axes[1, 1].pie(normal_counts.values, labels=labels, autopct='%1.1f%%')
    axes[1, 1].set_title('Data Distribution Normality')
    
    # 6. 波动性分析
    volatility_data = df_summary['volatility'].dropna()
    axes[1, 2].hist(volatility_data, bins=20, alpha=0.7, color='pink', edgecolor='black')
    axes[1, 2].set_title('Volatility Distribution')
    axes[1, 2].set_xlabel('Volatility')
    axes[1, 2].set_ylabel('Parameter Count')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存汇总图
    summary_path = os.path.join(output_dir, "Parameter_Analysis_Summary_Report.png")
    plt.savefig(summary_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 保存汇总数据
    csv_path = os.path.join(output_dir, "Parameter_Features_Summary.csv")
    df_summary.to_csv(csv_path, encoding='utf-8-sig', index=True)
    
    print(f"Summary report saved: {summary_path}")
    print(f"Summary data saved: {csv_path}")

def main():
    """主函数"""
    print("=== Parameter Visualization Analysis Started ===")
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"All_Parameters_Analysis_Results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    df = load_data()
    
    # 获取所有数值型参数
    all_params = get_all_parameters(df)
    
    if not all_params:
        print("Error: No numeric parameters found!")
        return
    
    # 分析所有参数
    print(f"Starting analysis of all {len(all_params)} parameters...")
    all_characteristics = {}
    successful_count = 0
    
    # 为了避免内存问题，每处理10个参数清理一次内存
    batch_size = 10
    
    for i, param_name in enumerate(all_params):
        print(f"Analyzing ({i+1}/{len(all_params)}): {param_name}")
        
        try:
            characteristics = analyze_parameter_characteristics(df, param_name, param_name)
            
            if characteristics:
                all_characteristics[param_name] = characteristics
                create_parameter_visualization(df, param_name, param_name, characteristics, output_dir)
                successful_count += 1
            else:
                print(f"  Skipped parameter {param_name}: Insufficient data")
                
        except Exception as e:
            print(f"  Error analyzing parameter {param_name}: {str(e)}")
            continue
        
        # 每处理batch_size个参数，显示进度
        if (i + 1) % batch_size == 0:
            print(f"  Progress: {i+1}/{len(all_params)} parameters processed, {successful_count} successful")
    
    print(f"Parameter analysis completed: {successful_count}/{len(all_params)} successful")
    
    # 生成汇总报告
    if all_characteristics:
        create_summary_report(all_characteristics, output_dir)
    
    print(f"\n=== Analysis Complete ===")
    print(f"Total parameters found: {len(all_params)}")
    print(f"Successfully analyzed parameters: {successful_count}")
    print(f"Results saved in directory: {output_dir}")
    print("Analysis includes:")
    print("  - Individual parameter analysis charts (trend, distribution, periodicity, volatility)")
    print("  - Parameter features summary table (CSV)")
    print("  - Overall analysis summary report")

if __name__ == "__main__":
    main()
