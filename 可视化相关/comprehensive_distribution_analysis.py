#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comprehensive Distribution Analysis for All Parameters
生成详细的所有参数分布总览图，确保无中文乱码
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import warnings
import matplotlib
from matplotlib import font_manager
import logging

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')

# 强制设置matplotlib使用英文和无衬线字体，避免中文乱码
plt.rcParams['font.family'] = ['DejaVu Sans', 'Liberation Sans', 'Arial', 'sans-serif']
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Liberation Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

def safe_filename(name):
    """生成安全的文件名，移除特殊字符"""
    return "".join(c for c in name if c.isalnum() or c in (' ', '-', '_')).rstrip()

def load_and_preprocess_data(filepath):
    """加载和预处理数据"""
    logger.info(f"Loading data from: {filepath}")
    
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(filepath, encoding='gbk')
    
    logger.info(f"Data shape: {df.shape}")
    
    # 移除非数值列
    numeric_cols = []
    for col in df.columns:
        if col in ['equipmentCode', 'equipmentName', 'collectionTime']:
            continue
        if df[col].dtype in ['object', 'string']:
            continue
        # 检查是否为有效的数值列
        non_null_count = df[col].notna().sum()
        if non_null_count < 100:  # 至少100个非空值
            continue
        
        # 检查方差（排除常数列）
        try:
            variance = df[col].var()
            if pd.isna(variance) or variance == 0:
                continue
        except:
            continue
            
        numeric_cols.append(col)
    
    logger.info(f"Found {len(numeric_cols)} valid numeric parameters")
    return df[numeric_cols], numeric_cols

def create_individual_distribution_analysis(df, columns, output_dir):
    """为每个参数创建详细的单独分布分析图"""
    logger.info(f"Creating individual detailed distribution analysis for {len(columns)} parameters...")
    
    # 创建子目录用于存放单个参数的分析图
    individual_dir = os.path.join(output_dir, 'Individual_Parameter_Analysis')
    os.makedirs(individual_dir, exist_ok=True)
    
    for idx, col in enumerate(columns):
        logger.info(f"Processing parameter {idx + 1}/{len(columns)}: {col}")
        
        try:
            # 获取数据并清理
            data = df[col].dropna()
            if len(data) == 0:
                logger.warning(f"No valid data for parameter: {col}")
                continue
            
            # 创建安全的文件名
            safe_param_name = safe_filename(col)[:50]  # 限制长度
            param_label = f"Param_{idx + 1:03d}_{safe_param_name}"
            
            # 创建包含多个子图的详细分析图
            fig = plt.figure(figsize=(16, 12))
            
            # 设置整体标题
            fig.suptitle(f'Detailed Distribution Analysis: {param_label}', fontsize=16, fontweight='bold')
            
            # 1. 直方图 + 密度曲线
            ax1 = plt.subplot(2, 3, 1)
            n, bins, patches = ax1.hist(data, bins=50, alpha=0.7, color='skyblue', density=True, edgecolor='black')
            
            # 添加核密度估计曲线
            try:
                from scipy import stats
                density = stats.gaussian_kde(data)
                x_range = np.linspace(data.min(), data.max(), 200)
                ax1.plot(x_range, density(x_range), 'r-', linewidth=2, label='KDE')
            except ImportError:
                # 如果没有scipy，使用简单的移动平均作为平滑曲线
                window_size = max(1, len(data) // 50)
                if window_size > 1:
                    smoothed = np.convolve(n, np.ones(window_size)/window_size, mode='same')
                    bin_centers = (bins[:-1] + bins[1:]) / 2
                    ax1.plot(bin_centers, smoothed, 'r-', linewidth=2, label='Smoothed')
            except Exception:
                pass
            
            ax1.set_title('Histogram with Density Curve', fontsize=12)
            ax1.set_xlabel('Values')
            ax1.set_ylabel('Density')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # 2. 箱线图
            ax2 = plt.subplot(2, 3, 2)
            bp = ax2.boxplot(data, patch_artist=True, vert=True)
            bp['boxes'][0].set_facecolor('lightgreen')
            bp['boxes'][0].set_alpha(0.7)
            
            ax2.set_title('Box Plot', fontsize=12)
            ax2.set_ylabel('Values')
            ax2.grid(True, alpha=0.3)
            
            # 添加统计信息
            stats_text = f'Q1: {data.quantile(0.25):.3f}\nMedian: {data.median():.3f}\nQ3: {data.quantile(0.75):.3f}'
            ax2.text(0.7, 0.95, stats_text, transform=ax2.transAxes, verticalalignment='top', 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
            
            # 3. QQ图 (正态性检验)
            ax3 = plt.subplot(2, 3, 3)
            try:
                from scipy import stats
                stats.probplot(data, dist="norm", plot=ax3)
                ax3.set_title('Q-Q Plot (Normality Check)', fontsize=12)
                ax3.grid(True, alpha=0.3)
            except ImportError:
                # 如果没有scipy，创建简单的分位数图
                sorted_data = np.sort(data)
                n = len(sorted_data)
                theoretical_quantiles = np.array([(i - 0.5) / n for i in range(1, n + 1)])
                theoretical_quantiles = np.percentile(np.random.normal(0, 1, 10000), theoretical_quantiles * 100)
                ax3.scatter(theoretical_quantiles[:len(sorted_data)], sorted_data, alpha=0.6)
                ax3.set_title('Q-Q Plot (Normality Check)', fontsize=12)
                ax3.set_xlabel('Theoretical Quantiles')
                ax3.set_ylabel('Sample Quantiles')
                ax3.grid(True, alpha=0.3)
            except Exception:
                ax3.text(0.5, 0.5, 'Q-Q Plot\nRequires scipy', ha='center', va='center', 
                        transform=ax3.transAxes)
                ax3.set_title('Q-Q Plot (Normality Check)', fontsize=12)
            
            # 4. 时序图 (如果数据足够多)
            ax4 = plt.subplot(2, 3, 4)
            if len(data) > 100:
                # 取样显示趋势
                sample_size = min(1000, len(data))
                sample_indices = np.linspace(0, len(data)-1, sample_size, dtype=int)
                ax4.plot(sample_indices, data.iloc[sample_indices], alpha=0.7, linewidth=0.8)
                ax4.set_title('Time Series Pattern (Sampled)', fontsize=12)
                ax4.set_xlabel('Sample Index')
                ax4.set_ylabel('Values')
            else:
                ax4.plot(range(len(data)), data, alpha=0.7, linewidth=1)
                ax4.set_title('Time Series Pattern', fontsize=12)
                ax4.set_xlabel('Index')
                ax4.set_ylabel('Values')
            ax4.grid(True, alpha=0.3)
            
            # 5. 累积分布函数
            ax5 = plt.subplot(2, 3, 5)
            sorted_data = np.sort(data)
            cumulative = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
            ax5.plot(sorted_data, cumulative, linewidth=2, color='purple')
            ax5.set_title('Cumulative Distribution Function', fontsize=12)
            ax5.set_xlabel('Values')
            ax5.set_ylabel('Cumulative Probability')
            ax5.grid(True, alpha=0.3)
            
            # 6. 统计摘要
            ax6 = plt.subplot(2, 3, 6)
            ax6.axis('off')
            
            # 计算详细统计信息
            stats_info = {
                'Count': len(data),
                'Mean': data.mean(),
                'Std Dev': data.std(),
                'Variance': data.var(),
                'Min': data.min(),
                'Max': data.max(),
                'Range': data.max() - data.min(),
                'Skewness': data.skew(),
                'Kurtosis': data.kurtosis(),
                'CV (%)': (data.std() / data.mean() * 100) if data.mean() != 0 else np.inf
            }
            
            # 格式化统计信息
            stats_text = "Statistical Summary\n" + "="*20 + "\n"
            for key, value in stats_info.items():
                if isinstance(value, (int, float)):
                    if key == 'Count':
                        stats_text += f"{key}: {value:,}\n"
                    elif abs(value) >= 1000 or (abs(value) < 0.01 and value != 0):
                        stats_text += f"{key}: {value:.2e}\n"
                    else:
                        stats_text += f"{key}: {value:.4f}\n"
                else:
                    stats_text += f"{key}: {value}\n"
            
            ax6.text(0.1, 0.9, stats_text, transform=ax6.transAxes, verticalalignment='top',
                    fontfamily='monospace', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            
            plt.tight_layout()
            
            # 保存图片
            filename = f'{param_label}_Detailed_Distribution.png'
            filepath = os.path.join(individual_dir, filename)
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            
            if (idx + 1) % 10 == 0:
                logger.info(f"Completed {idx + 1}/{len(columns)} parameters")
                
        except Exception as e:
            logger.error(f"Error processing parameter {col}: {str(e)}")
            continue
    
    logger.info(f"Individual distribution analysis completed for all {len(columns)} parameters")

def create_parameter_mapping_file(columns, output_dir):
    """创建参数映射文件，记录英文标签与原始参数名的对应关系"""
    logger.info("Creating parameter mapping file...")
    
    mapping_data = []
    for i, col in enumerate(columns):
        mapping_data.append({
            'English_Label': f'Param_{i + 1}',
            'Original_Parameter_Name': col,
            'Safe_Filename': safe_filename(col)
        })
    
    mapping_df = pd.DataFrame(mapping_data)
    mapping_file = os.path.join(output_dir, 'Parameter_Name_Mapping.csv')
    mapping_df.to_csv(mapping_file, index=False, encoding='utf-8')
    
    logger.info(f"Saved parameter mapping: {mapping_file}")
    return mapping_df

def create_summary_statistics(df, columns, output_dir):
    """创建汇总统计信息"""
    logger.info("Creating summary statistics...")
    
    summary_stats = []
    for col in columns:
        data = df[col].dropna()
        stats = {
            'Parameter': col,
            'Count': len(data),
            'Mean': data.mean(),
            'Std': data.std(),
            'Min': data.min(),
            'Q25': data.quantile(0.25),
            'Median': data.median(),
            'Q75': data.quantile(0.75),
            'Max': data.max(),
            'Variance': data.var(),
            'Skewness': data.skew(),
            'Kurtosis': data.kurtosis()
        }
        summary_stats.append(stats)
    
    summary_df = pd.DataFrame(summary_stats)
    summary_file = os.path.join(output_dir, 'Distribution_Summary_Statistics.csv')
    summary_df.to_csv(summary_file, index=False, encoding='utf-8')
    
    logger.info(f"Saved summary statistics: {summary_file}")
    return summary_df

def main():
    """主函数"""
    # 输入文件路径
    data_file = '/home/dke3508/code/my_tobacco/merged_results/merged_all_features_20250722_135319.csv'
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = f'/home/dke3508/code/my_tobacco/Comprehensive_Distribution_Analysis_{timestamp}'
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"Starting comprehensive distribution analysis...")
    logger.info(f"Output directory: {output_dir}")
    
    try:
        # 加载和预处理数据
        df, columns = load_and_preprocess_data(data_file)
        
        logger.info(f"Analyzing {len(columns)} parameters:")
        for i, col in enumerate(columns[:10]):  # 显示前10个参数
            logger.info(f"  {i+1}. {col}")
        if len(columns) > 10:
            logger.info(f"  ... and {len(columns) - 10} more parameters")
        
        # 创建参数映射文件
        mapping_df = create_parameter_mapping_file(columns, output_dir)
        
        # 创建汇总统计
        summary_df = create_summary_statistics(df, columns, output_dir)
        
        # 创建各种分布图
        create_individual_distribution_analysis(df, columns, output_dir)
        
        # 创建总体报告
        report_content = f"""
# Individual Parameter Distribution Analysis Report

## Analysis Overview
- **Analysis Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Data File**: {data_file}
- **Total Parameters Analyzed**: {len(columns)}
- **Total Data Points**: {len(df)}

## Analysis Method
For each parameter, a detailed distribution analysis was performed including:
1. **Histogram with Density Curve**: Shows the frequency distribution and probability density
2. **Box Plot**: Displays quartiles, median, and outliers
3. **Q-Q Plot**: Tests for normality of the distribution
4. **Time Series Pattern**: Shows temporal behavior of the parameter
5. **Cumulative Distribution Function**: Shows the cumulative probability
6. **Statistical Summary**: Comprehensive statistical measures

## Key Findings
- **Most Variable Parameters**: Top 5 by variance
{summary_df.nlargest(5, 'Variance')[['Parameter', 'Variance']].to_string(index=False)}

- **Most Skewed Parameters**: Top 5 by absolute skewness
{summary_df.assign(abs_skew=summary_df['Skewness'].abs()).nlargest(5, 'abs_skew')[['Parameter', 'Skewness']].to_string(index=False)}

## Output Files
- **Individual_Parameter_Analysis/**: Directory containing detailed analysis for each parameter
- **Parameter_Name_Mapping.csv**: Mapping between English labels and original parameter names
- **Distribution_Summary_Statistics.csv**: Statistical summary for all parameters

## Notes
- All visualizations use English labels to avoid character encoding issues
- Each parameter has its own dedicated detailed analysis chart
- Statistical measures include mean, std dev, variance, skewness, kurtosis, and coefficient of variation
- Outliers and anomalies are preserved and highlighted in the visualizations
"""
        
        report_file = os.path.join(output_dir, 'Analysis_Report.md')
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        logger.info("=" * 50)
        logger.info("INDIVIDUAL PARAMETER DISTRIBUTION ANALYSIS COMPLETED!")
        logger.info(f"Output directory: {output_dir}")
        logger.info(f"Parameters analyzed: {len(columns)}")
        logger.info(f"Individual detailed charts created in: {os.path.join(output_dir, 'Individual_Parameter_Analysis')}")
        logger.info("=" * 50)
        
    except Exception as e:
        logger.error(f"Error during analysis: {str(e)}")
        raise

if __name__ == "__main__":
    main()
