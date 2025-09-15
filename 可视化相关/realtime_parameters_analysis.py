#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时参数全面可视化分析脚本
对merged_all_features_20250722_135319.csv文件中的所有参数进行可视化分析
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
import re

warnings.filterwarnings('ignore')

# 设置字体和显示
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10
plt.rcParams['figure.max_open_warning'] = 0  # 避免打开太多图形的警告

def load_data():
    """加载数据文件"""
    print("Loading data...")
    
    # 加载实时参数数据
    data_file = "/home/dke3508/code/my_tobacco/merged_results/merged_all_features_20250722_135319.csv"
    df = pd.read_csv(data_file)
    
    # 转换时间列
    df['collectionTime'] = pd.to_datetime(df['collectionTime'])
    df = df.sort_values('collectionTime').reset_index(drop=True)
    
    print(f"Data loaded: {len(df)} rows, {len(df.columns)} columns")
    print(f"Time range: {df['collectionTime'].min()} to {df['collectionTime'].max()}")
    
    return df

def get_analyzable_parameters(df):
    """获取可分析的参数列表"""
    # 排除基础信息列
    exclude_columns = ['equipmentCode', 'equipmentName', 'collectionTime']
    
    # 获取所有数值参数
    numeric_columns = []
    for col in df.columns:
        if col not in exclude_columns:
            try:
                # 检查是否为数值类型且有足够的非空值
                if df[col].dtype in ['int64', 'float64'] or pd.api.types.is_numeric_dtype(df[col]):
                    non_null_count = df[col].notna().sum()
                    unique_count = df[col].nunique()
                    
                    # 过滤条件：至少100个非空值，至少5个不同值
                    if non_null_count >= 100 and unique_count >= 5:
                        numeric_columns.append(col)
            except:
                continue
    
    print(f"Found {len(numeric_columns)} analyzable parameters")
    return numeric_columns

def analyze_parameter_characteristics(df, param_name):
    """分析单个参数的特征"""
    data = df[param_name].dropna()
    time_data = df['collectionTime'][data.index]
    
    if len(data) < 10:
        return None
    
    characteristics = {}
    
    try:
        # 1. 基础统计
        characteristics['mean'] = data.mean()
        characteristics['std'] = data.std()
        characteristics['cv'] = characteristics['std'] / abs(characteristics['mean']) if characteristics['mean'] != 0 else 0
        characteristics['range'] = data.max() - data.min()
        characteristics['variance'] = data.var()
        
        # 2. 趋势分析（线性回归）
        X = np.arange(len(data)).reshape(-1, 1)
        y = data.values
        reg = LinearRegression().fit(X, y)
        characteristics['trend_slope'] = reg.coef_[0]
        characteristics['trend_r2'] = reg.score(X, y)
        characteristics['trend_direction'] = 'increasing' if reg.coef_[0] > 0 else 'decreasing' if reg.coef_[0] < 0 else 'stable'
        
        # 3. 周期性分析（简单峰值检测）
        if len(data) > 20 and characteristics['std'] > 0:
            data_norm = (data - data.mean()) / data.std()
            peaks, _ = find_peaks(data_norm, height=0.5, distance=max(1, len(data)//50))
            troughs, _ = find_peaks(-data_norm, height=0.5, distance=max(1, len(data)//50))
            
            characteristics['n_peaks'] = len(peaks)
            characteristics['n_troughs'] = len(troughs)
            characteristics['periodicity_score'] = (len(peaks) + len(troughs)) / len(data) * 1000
        else:
            characteristics['n_peaks'] = 0
            characteristics['n_troughs'] = 0
            characteristics['periodicity_score'] = 0
        
        # 4. 分布分析
        if len(data) > 8:  # normaltest需要至少8个样本
            _, p_value = stats.normaltest(data)
            characteristics['is_normal'] = p_value > 0.05
            characteristics['normality_p'] = p_value
        else:
            characteristics['is_normal'] = False
            characteristics['normality_p'] = 0
            
        characteristics['skewness'] = stats.skew(data)
        characteristics['kurtosis'] = stats.kurtosis(data)
        
        # 5. 抖动分析（变化率）
        if len(data) > 1:
            diff = np.diff(data)
            characteristics['volatility'] = np.std(diff)
            characteristics['mean_change'] = np.mean(np.abs(diff))
            characteristics['max_jump'] = np.max(np.abs(diff))
        else:
            characteristics['volatility'] = 0
            characteristics['mean_change'] = 0
            characteristics['max_jump'] = 0
            
    except Exception as e:
        print(f"  Warning: Error in characteristics calculation for {param_name}: {str(e)}")
        return None
    
    return characteristics

def create_parameter_visualization(df, param_name, characteristics, output_dir):
    """为单个参数创建综合可视化"""
    data = df[param_name].dropna()
    time_data = df['collectionTime'][data.index]
    
    if len(data) < 10:
        return False
    
    try:
        # 创建6子图布局
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 创建安全的标题
        safe_param_name = re.sub(r'[^\w\s\-_\(\)]', '_', param_name)
        fig.suptitle(f'Parameter Analysis: {safe_param_name}', fontsize=16, fontweight='bold')
        
        # 1. 时间序列图（趋势分析）
        axes[0, 0].plot(time_data, data, alpha=0.7, linewidth=1, color='blue')
        
        # 添加趋势线
        if len(data) > 1:
            X = np.arange(len(data)).reshape(-1, 1)
            reg = LinearRegression().fit(X, data.values)
            trend_line = reg.predict(X)
            axes[0, 0].plot(time_data, trend_line, 'r--', linewidth=2, 
                           label=f'Trend: {characteristics["trend_direction"]}')
            axes[0, 0].legend()
        
        axes[0, 0].set_title(f'Time Series Trend (R²={characteristics["trend_r2"]:.3f})')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. 分布直方图
        axes[0, 1].hist(data, bins=min(30, max(10, len(data)//20)), alpha=0.7, density=True, 
                       color='skyblue', edgecolor='black')
        
        # 添加正态分布曲线对比
        if characteristics['is_normal'] and characteristics['std'] > 0:
            x_norm = np.linspace(data.min(), data.max(), 100)
            y_norm = stats.norm.pdf(x_norm, data.mean(), data.std())
            axes[0, 1].plot(x_norm, y_norm, 'r-', linewidth=2, label='Normal Distribution')
            axes[0, 1].legend()
        
        axes[0, 1].set_title(f'Data Distribution (Normality p={characteristics["normality_p"]:.3f})')
        axes[0, 1].set_xlabel('Value')
        axes[0, 1].set_ylabel('Density')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Q-Q图（正态性检验）
        try:
            stats.probplot(data, dist="norm", plot=axes[0, 2])
            axes[0, 2].set_title('Q-Q Plot (Normality Test)')
            axes[0, 2].grid(True, alpha=0.3)
        except:
            axes[0, 2].text(0.5, 0.5, 'Q-Q Plot\nNot Available', 
                           transform=axes[0, 2].transAxes, ha='center', va='center')
            axes[0, 2].set_title('Q-Q Plot (Normality Test)')
        
        # 4. 抖动分析（变化率）
        if len(data) > 1:
            diff = np.diff(data)
            axes[1, 0].plot(time_data[1:], diff, alpha=0.7, linewidth=1, color='orange')
            axes[1, 0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        axes[1, 0].set_title(f'Change Rate Analysis (Volatility={characteristics["volatility"]:.3f})')
        axes[1, 0].set_xlabel('Time')
        axes[1, 0].set_ylabel('Change Amount')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. 周期性分析（移动平均和峰值）
        window = min(100, max(5, len(data) // 10))
        if window > 1 and len(data) > window:
            moving_avg = data.rolling(window=window, center=True).mean()
            axes[1, 1].plot(time_data, data, alpha=0.5, linewidth=1, label='Original Data')
            axes[1, 1].plot(time_data, moving_avg, linewidth=2, label=f'Moving Avg({window})')
            
            # 标记峰值
            if characteristics['std'] > 0 and len(data) > 20:
                data_norm = (data - data.mean()) / data.std()
                peaks, _ = find_peaks(data_norm, height=0.5, distance=max(1, len(data)//50))
                if len(peaks) > 0:
                    axes[1, 1].scatter(time_data.iloc[peaks], data.iloc[peaks], 
                                     color='red', s=30, label=f'Peaks({len(peaks)})', zorder=5)
            axes[1, 1].legend()
        else:
            axes[1, 1].plot(time_data, data, alpha=0.7, linewidth=1)
        
        axes[1, 1].set_title(f'Periodicity Analysis (Score={characteristics["periodicity_score"]:.2f})')
        axes[1, 1].set_xlabel('Time')
        axes[1, 1].set_ylabel('Value')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # 6. 统计摘要
        axes[1, 2].axis('off')
        summary_text = f"""
Statistical Summary:
──────────────────
Mean: {characteristics['mean']:.3f}
Std Dev: {characteristics['std']:.3f}
CV: {characteristics['cv']:.3f}
Variance: {characteristics['variance']:.3e}
Range: {characteristics['range']:.3f}

Trend Analysis:
──────────────────
Direction: {characteristics['trend_direction']}
Slope: {characteristics['trend_slope']:.6f}
R-squared: {characteristics['trend_r2']:.3f}

Distribution:
──────────────────
Normal: {'Yes' if characteristics['is_normal'] else 'No'}
Skewness: {characteristics['skewness']:.3f}
Kurtosis: {characteristics['kurtosis']:.3f}

Volatility:
──────────────────
Volatility: {characteristics['volatility']:.3f}
Mean Change: {characteristics['mean_change']:.3f}
Max Jump: {characteristics['max_jump']:.3f}
Peak Count: {characteristics['n_peaks']}
"""
        
        axes[1, 2].text(0.05, 0.95, summary_text, transform=axes[1, 2].transAxes,
                        fontsize=9, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        
        # 保存图片
        safe_name = re.sub(r'[^\w\-_\.]', '_', param_name)
        filename = f"{safe_name}_Analysis.png"
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        return True
        
    except Exception as e:
        print(f"  Error creating visualization for {param_name}: {str(e)}")
        plt.close()
        return False

def create_summary_report(all_characteristics, output_dir, analyzed_params):
    """创建汇总报告"""
    print("Generating summary report...")
    
    if not all_characteristics:
        print("No characteristics data available for summary")
        return
    
    # 转换为DataFrame
    df_summary = pd.DataFrame(all_characteristics).T
    
    try:
        # 创建汇总可视化
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Real-time Parameters Analysis Summary Report', fontsize=16, fontweight='bold')
        
        # 1. 变异系数分布
        cv_data = df_summary['cv'].dropna()
        if len(cv_data) > 0:
            axes[0, 0].hist(cv_data, bins=min(20, max(5, len(cv_data)//3)), alpha=0.7, 
                           color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Coefficient of Variation Distribution')
        axes[0, 0].set_xlabel('Coefficient of Variation')
        axes[0, 0].set_ylabel('Parameter Count')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 趋势方向统计
        trend_counts = df_summary['trend_direction'].value_counts()
        if len(trend_counts) > 0:
            axes[0, 1].pie(trend_counts.values, labels=trend_counts.index, autopct='%1.1f%%')
        axes[0, 1].set_title('Trend Direction Distribution')
        
        # 3. R²分布
        r2_data = df_summary['trend_r2'].dropna()
        if len(r2_data) > 0:
            axes[0, 2].hist(r2_data, bins=min(20, max(5, len(r2_data)//3)), alpha=0.7, 
                           color='lightgreen', edgecolor='black')
        axes[0, 2].set_title('Trend Fit (R²) Distribution')
        axes[0, 2].set_xlabel('R²')
        axes[0, 2].set_ylabel('Parameter Count')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 方差分布（对数尺度）
        var_data = df_summary['variance'].dropna()
        if len(var_data) > 0:
            # 过滤掉0值避免对数计算问题
            var_data_positive = var_data[var_data > 0]
            if len(var_data_positive) > 0:
                axes[1, 0].hist(np.log10(var_data_positive), bins=min(20, max(5, len(var_data_positive)//3)), 
                               alpha=0.7, color='orange', edgecolor='black')
                axes[1, 0].set_xlabel('Log10(Variance)')
            else:
                axes[1, 0].hist(var_data, bins=min(20, max(5, len(var_data)//3)), 
                               alpha=0.7, color='orange', edgecolor='black')
                axes[1, 0].set_xlabel('Variance')
        axes[1, 0].set_title('Variance Distribution')
        axes[1, 0].set_ylabel('Parameter Count')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 正态性统计
        normal_counts = df_summary['is_normal'].value_counts()
        if len(normal_counts) > 0:
            labels = ['Non-Normal' if not x else 'Normal' for x in normal_counts.index]
            axes[1, 1].pie(normal_counts.values, labels=labels, autopct='%1.1f%%')
        axes[1, 1].set_title('Data Distribution Normality')
        
        # 6. 波动性分析
        volatility_data = df_summary['volatility'].dropna()
        if len(volatility_data) > 0:
            axes[1, 2].hist(volatility_data, bins=min(20, max(5, len(volatility_data)//3)), 
                           alpha=0.7, color='pink', edgecolor='black')
        axes[1, 2].set_title('Volatility Distribution')
        axes[1, 2].set_xlabel('Volatility')
        axes[1, 2].set_ylabel('Parameter Count')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存汇总图
        summary_path = os.path.join(output_dir, "Parameter_Analysis_Summary_Report.png")
        plt.savefig(summary_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Summary report saved: {summary_path}")
        
    except Exception as e:
        print(f"Error creating summary visualization: {str(e)}")
    
    # 保存汇总数据
    try:
        csv_path = os.path.join(output_dir, "Parameter_Features_Summary.csv")
        df_summary.to_csv(csv_path, encoding='utf-8-sig', index=True)
        print(f"Summary data saved: {csv_path}")
        
        # 保存参数清单
        params_path = os.path.join(output_dir, "Analyzed_Parameters_List.txt")
        with open(params_path, 'w', encoding='utf-8') as f:
            f.write("Analyzed Parameters List\n")
            f.write("=" * 50 + "\n\n")
            for i, param in enumerate(analyzed_params, 1):
                variance = all_characteristics.get(param, {}).get('variance', 0)
                f.write(f"{i:3d}. {param} (Variance: {variance:.3e})\n")
        
        print(f"Parameters list saved: {params_path}")
        
    except Exception as e:
        print(f"Error saving summary data: {str(e)}")

def main():
    """主函数"""
    print("=" * 60)
    print("Real-time Parameters Comprehensive Analysis Started")
    print("=" * 60)
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"Realtime_Parameters_Analysis_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据
    df = load_data()
    
    # 获取可分析的参数
    analyzable_params = get_analyzable_parameters(df)
    
    if not analyzable_params:
        print("Error: No analyzable parameters found!")
        return
    
    print(f"Starting analysis of {len(analyzable_params)} parameters...")
    print("-" * 60)
    
    # 分析所有参数
    all_characteristics = {}
    successful_analysis = []
    failed_analysis = []
    
    for i, param_name in enumerate(analyzable_params):
        print(f"Analyzing ({i+1:3d}/{len(analyzable_params)}): {param_name}")
        
        try:
            # 分析参数特征
            characteristics = analyze_parameter_characteristics(df, param_name)
            
            if characteristics:
                all_characteristics[param_name] = characteristics
                
                # 创建可视化
                if create_parameter_visualization(df, param_name, characteristics, output_dir):
                    successful_analysis.append(param_name)
                    print(f"  ✓ Analysis completed")
                else:
                    failed_analysis.append(param_name)
                    print(f"  ✗ Visualization failed")
            else:
                failed_analysis.append(param_name)
                print(f"  ✗ Characteristics analysis failed")
                
        except Exception as e:
            failed_analysis.append(param_name)
            print(f"  ✗ Error: {str(e)}")
            continue
        
        # 每10个参数显示一次进度
        if (i + 1) % 10 == 0:
            success_rate = len(successful_analysis) / (i + 1) * 100
            print(f"  Progress: {i+1}/{len(analyzable_params)} ({success_rate:.1f}% success rate)")
    
    print("-" * 60)
    
    # 生成汇总报告
    if all_characteristics:
        create_summary_report(all_characteristics, output_dir, successful_analysis)
    
    # 最终总结
    print(f"\n{'='*60}")
    print("Analysis Complete!")
    print(f"{'='*60}")
    print(f"Total parameters found: {len(analyzable_params)}")
    print(f"Successfully analyzed: {len(successful_analysis)}")
    print(f"Failed analysis: {len(failed_analysis)}")
    print(f"Success rate: {len(successful_analysis)/len(analyzable_params)*100:.1f}%")
    print(f"\nResults saved in directory: {output_dir}")
    print("Analysis includes:")
    print("  - Individual parameter analysis charts (trend, distribution, periodicity, volatility)")
    print("  - Parameter features summary table (CSV)")
    print("  - Overall analysis summary report")
    print("  - Analyzed parameters list")
    
    if failed_analysis and len(failed_analysis) <= 10:
        print(f"\nFailed parameters: {', '.join(failed_analysis)}")
    elif len(failed_analysis) > 10:
        print(f"\nFailed parameters (first 10): {', '.join(failed_analysis[:10])}...")

if __name__ == "__main__":
    main()
