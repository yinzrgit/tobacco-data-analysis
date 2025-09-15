#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
特征方差分析脚本
统计CSV文件中各个特征的方差、标准差、变异系数等统计指标
识别变化幅度较大的参数
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

class FeatureVarianceAnalyzer:
    def __init__(self, csv_file):
        """
        初始化方差分析器
        
        Parameters:
        -----------
        csv_file : str
            CSV数据文件路径
        """
        self.csv_file = csv_file
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = "特征方差分析结果"
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 加载数据
        self.df = None
        self.numeric_columns = []
        
    def load_data(self):
        """加载CSV数据"""
        print(f"正在加载数据文件: {self.csv_file}")
        try:
            # 读取数据
            self.df = pd.read_csv(self.csv_file)
            print(f"数据加载成功: {len(self.df)} 行, {len(self.df.columns)} 列")
            
            # 筛选数值型列（排除时间、设备代码等）
            exclude_columns = ['equipmentCode', 'equipmentName', 'collectionTime']
            self.numeric_columns = [col for col in self.df.columns 
                                  if col not in exclude_columns and 
                                  pd.api.types.is_numeric_dtype(self.df[col])]
            
            print(f"找到 {len(self.numeric_columns)} 个数值型特征")
            return True
            
        except Exception as e:
            print(f"数据加载失败: {str(e)}")
            return False
    
    def calculate_variance_statistics(self):
        """计算方差统计指标"""
        print("正在计算方差统计指标...")
        
        variance_stats = []
        
        for col in self.numeric_columns:
            # 获取该列的数据，排除NaN值
            data = self.df[col].dropna()
            
            if len(data) == 0:
                continue
                
            # 计算基本统计量
            mean_val = data.mean()
            median_val = data.median()
            std_val = data.std()
            var_val = data.var()
            min_val = data.min()
            max_val = data.max()
            
            # 计算变异系数（CV = std/mean）
            cv = abs(std_val / mean_val) if mean_val != 0 else np.inf
            
            # 计算极差（Range）
            range_val = max_val - min_val
            
            # 计算相对极差（相对于均值的极差）
            relative_range = range_val / abs(mean_val) if mean_val != 0 else np.inf
            
            # 计算四分位距（IQR）
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            
            # 计算相对四分位距
            relative_iqr = iqr / abs(median_val) if median_val != 0 else np.inf
            
            # 计算偏度和峰度
            skewness = data.skew()
            kurtosis = data.kurtosis()
            
            # 计算非零值占比
            non_zero_ratio = (data != 0).sum() / len(data)
            
            # 计算稳定性评分（综合指标，越低越稳定）
            stability_score = cv + relative_range * 0.5 + abs(skewness) * 0.3
            
            variance_stats.append({
                'feature': col,
                'count': len(data),
                'mean': mean_val,
                'median': median_val,
                'std': std_val,
                'variance': var_val,
                'min': min_val,
                'max': max_val,
                'range': range_val,
                'cv': cv,  # 变异系数
                'relative_range': relative_range,  # 相对极差
                'q1': q1,
                'q3': q3,
                'iqr': iqr,
                'relative_iqr': relative_iqr,
                'skewness': skewness,
                'kurtosis': kurtosis,
                'non_zero_ratio': non_zero_ratio,
                'stability_score': stability_score
            })
        
        # 转换为DataFrame
        variance_df = pd.DataFrame(variance_stats)
        
        # 处理无穷大值
        variance_df = variance_df.replace([np.inf, -np.inf], np.nan)
        
        return variance_df
    
    def identify_high_variance_features(self, variance_df):
        """识别高方差特征"""
        print("正在识别高方差特征...")
        
        # 排除CV为NaN的特征（通常是均值为0的特征）
        valid_cv_df = variance_df.dropna(subset=['cv'])
        
        if len(valid_cv_df) == 0:
            print("警告: 没有找到有效的变异系数数据")
            return {}
        
        # 不同方差指标的排序
        high_variance_analysis = {
            'by_cv': valid_cv_df.nlargest(20, 'cv'),  # 按变异系数
            'by_relative_range': variance_df.dropna(subset=['relative_range']).nlargest(20, 'relative_range'),  # 按相对极差
            'by_std': variance_df.nlargest(20, 'std'),  # 按标准差
            'by_variance': variance_df.nlargest(20, 'variance'),  # 按方差
            'by_stability_score': variance_df.dropna(subset=['stability_score']).nlargest(20, 'stability_score'),  # 按稳定性评分（不稳定）
            'by_relative_iqr': variance_df.dropna(subset=['relative_iqr']).nlargest(20, 'relative_iqr')  # 按相对四分位距
        }
        
        return high_variance_analysis
    
    def categorize_features_by_variance(self, variance_df):
        """按方差水平对特征进行分类"""
        print("正在按方差水平分类特征...")
        
        # 排除无效数据
        valid_df = variance_df.dropna(subset=['cv'])
        
        if len(valid_df) == 0:
            return {}
        
        # 计算变异系数的分位数
        cv_percentiles = valid_df['cv'].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        
        categorized_features = {
            'extremely_high_variance': valid_df[valid_df['cv'] >= cv_percentiles[0.9]],  # 前10%
            'high_variance': valid_df[(valid_df['cv'] >= cv_percentiles[0.75]) & 
                                    (valid_df['cv'] < cv_percentiles[0.9])],  # 75%-90%
            'medium_variance': valid_df[(valid_df['cv'] >= cv_percentiles[0.25]) & 
                                      (valid_df['cv'] < cv_percentiles[0.75])],  # 25%-75%
            'low_variance': valid_df[(valid_df['cv'] >= cv_percentiles[0.1]) & 
                                   (valid_df['cv'] < cv_percentiles[0.25])],  # 10%-25%
            'extremely_low_variance': valid_df[valid_df['cv'] < cv_percentiles[0.1]]  # 后10%
        }
        
        return categorized_features, cv_percentiles
    
    def analyze_feature_patterns(self, variance_df):
        """分析特征模式"""
        print("正在分析特征模式...")
        
        patterns = {}
        
        # 按特征名称分组分析
        feature_groups = {
            '温度相关': [col for col in variance_df['feature'] if '温度' in col],
            '重量相关': [col for col in variance_df['feature'] if '重量' in col],
            '压实相关': [col for col in variance_df['feature'] if '压实' in col],
            '剔除相关': [col for col in variance_df['feature'] if '剔除' in col],
            '标准偏差相关': [col for col in variance_df['feature'] if '标准偏差' in col],
            '密度相关': [col for col in variance_df['feature'] if '密度' in col],
            '前道参数': [col for col in variance_df['feature'] if '前道' in col],
            '后道参数': [col for col in variance_df['feature'] if '后道' in col],
            '风机相关': [col for col in variance_df['feature'] if '风机' in col or '风室' in col],
            '故障频度': [col for col in variance_df['feature'] if '故障频度' in col]
        }
        
        for group_name, feature_list in feature_groups.items():
            if not feature_list:
                continue
                
            group_data = variance_df[variance_df['feature'].isin(feature_list)]
            if len(group_data) == 0:
                continue
                
            patterns[group_name] = {
                'count': len(group_data),
                'avg_cv': group_data['cv'].mean(),
                'avg_std': group_data['std'].mean(),
                'avg_relative_range': group_data['relative_range'].mean(),
                'features': feature_list,
                'top_variance_feature': group_data.loc[group_data['cv'].idxmax(), 'feature'] if not group_data['cv'].isna().all() else None,
                'top_cv': group_data['cv'].max() if not group_data['cv'].isna().all() else 0
            }
        
        return patterns
    
    def save_analysis_results(self, variance_df, high_variance_analysis, categorized_features, patterns):
        """保存分析结果"""
        print("正在保存分析结果...")
        
        # 1. 保存完整的方差统计表
        variance_file = os.path.join(self.output_dir, f"feature_variance_statistics_{self.timestamp}.csv")
        variance_df.to_csv(variance_file, index=False, encoding='utf-8-sig')
        
        # 2. 保存高方差特征排序表
        for analysis_type, df in high_variance_analysis.items():
            if len(df) > 0:
                file_name = os.path.join(self.output_dir, f"high_variance_features_{analysis_type}_{self.timestamp}.csv")
                df.to_csv(file_name, index=False, encoding='utf-8-sig')
        
        # 3. 保存分类结果
        if categorized_features:
            for category, df in categorized_features.items():
                if isinstance(df, pd.DataFrame) and len(df) > 0:
                    file_name = os.path.join(self.output_dir, f"features_{category}_{self.timestamp}.csv")
                    df.to_csv(file_name, index=False, encoding='utf-8-sig')
        
        # 4. 保存特征组模式分析
        if patterns:
            patterns_data = []
            for group_name, group_info in patterns.items():
                patterns_data.append({
                    'feature_group': group_name,
                    'feature_count': group_info['count'],
                    'avg_cv': group_info['avg_cv'],
                    'avg_std': group_info['avg_std'],
                    'avg_relative_range': group_info['avg_relative_range'],
                    'top_variance_feature': group_info['top_variance_feature'],
                    'top_cv': group_info['top_cv']
                })
            
            patterns_df = pd.DataFrame(patterns_data)
            patterns_file = os.path.join(self.output_dir, f"feature_group_patterns_{self.timestamp}.csv")
            patterns_df.to_csv(patterns_file, index=False, encoding='utf-8-sig')
        
        return variance_file
    
    def generate_variance_report(self, variance_df, high_variance_analysis, categorized_features, patterns, cv_percentiles):
        """生成方差分析报告"""
        print("正在生成方差分析报告...")
        
        report_content = []
        report_content.append("特征方差分析报告")
        report_content.append("=" * 60)
        report_content.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_content.append(f"数据源: {self.csv_file}")
        report_content.append(f"分析特征数: {len(self.numeric_columns)}")
        report_content.append(f"数据记录数: {len(self.df)}")
        report_content.append("")
        
        # 总体统计
        report_content.append("总体方差统计:")
        report_content.append("-" * 40)
        valid_cv_data = variance_df.dropna(subset=['cv'])
        if len(valid_cv_data) > 0:
            report_content.append(f"• 变异系数范围: {valid_cv_data['cv'].min():.4f} - {valid_cv_data['cv'].max():.4f}")
            report_content.append(f"• 平均变异系数: {valid_cv_data['cv'].mean():.4f}")
            report_content.append(f"• 中位数变异系数: {valid_cv_data['cv'].median():.4f}")
        report_content.append("")
        
        # 变异系数分位数
        if cv_percentiles is not None:
            report_content.append("变异系数分位数:")
            report_content.append("-" * 30)
            report_content.append(f"• 10%分位数: {cv_percentiles[0.1]:.4f}")
            report_content.append(f"• 25%分位数: {cv_percentiles[0.25]:.4f}")
            report_content.append(f"• 50%分位数(中位数): {cv_percentiles[0.5]:.4f}")
            report_content.append(f"• 75%分位数: {cv_percentiles[0.75]:.4f}")
            report_content.append(f"• 90%分位数: {cv_percentiles[0.9]:.4f}")
            report_content.append("")
        
        # Top 15 高方差特征（按变异系数）
        if 'by_cv' in high_variance_analysis and len(high_variance_analysis['by_cv']) > 0:
            report_content.append("Top 15 高变异系数特征:")
            report_content.append("-" * 50)
            for i, (_, row) in enumerate(high_variance_analysis['by_cv'].head(15).iterrows(), 1):
                report_content.append(f"{i:2d}. {row['feature']}")
                report_content.append(f"    变异系数: {row['cv']:.4f} | 标准差: {row['std']:.2f} | 相对极差: {row['relative_range']:.4f}")
            report_content.append("")
        
        # 特征分类统计
        if categorized_features:
            report_content.append("特征方差水平分类:")
            report_content.append("-" * 40)
            for category, df in categorized_features.items():
                if isinstance(df, pd.DataFrame):
                    chinese_names = {
                        'extremely_high_variance': '极高方差',
                        'high_variance': '高方差',
                        'medium_variance': '中等方差',
                        'low_variance': '低方差',
                        'extremely_low_variance': '极低方差'
                    }
                    report_content.append(f"• {chinese_names.get(category, category)}: {len(df)} 个特征")
            report_content.append("")
        
        # 特征组模式分析
        if patterns:
            report_content.append("特征组方差模式分析:")
            report_content.append("-" * 40)
            # 按平均变异系数排序
            sorted_patterns = sorted(patterns.items(), key=lambda x: x[1]['avg_cv'], reverse=True)
            for group_name, group_info in sorted_patterns:
                report_content.append(f"• {group_name}:")
                report_content.append(f"  特征数量: {group_info['count']}")
                report_content.append(f"  平均变异系数: {group_info['avg_cv']:.4f}")
                report_content.append(f"  最高方差特征: {group_info['top_variance_feature']}")
                report_content.append("")
        
        # 关键发现
        report_content.append("关键发现与建议:")
        report_content.append("-" * 40)
        
        if 'by_cv' in high_variance_analysis and len(high_variance_analysis['by_cv']) > 0:
            top_variance_feature = high_variance_analysis['by_cv'].iloc[0]
            report_content.append(f"• 变异性最高的特征: {top_variance_feature['feature']}")
            report_content.append(f"  (变异系数: {top_variance_feature['cv']:.4f})")
        
        if patterns:
            # 找出平均变异系数最高的特征组
            max_cv_group = max(patterns.items(), key=lambda x: x[1]['avg_cv'])
            report_content.append(f"• 变异性最高的特征组: {max_cv_group[0]}")
            report_content.append(f"  (平均变异系数: {max_cv_group[1]['avg_cv']:.4f})")
        
        report_content.append("• 建议关注变异系数 > 1.0 的特征，这些特征变化幅度较大")
        report_content.append("• 高方差特征可能包含重要的异常信息或工艺变化信息")
        report_content.append("• 对于控制参数，过高的方差可能表明需要优化控制策略")
        
        report_content.append("")
        report_content.append("输出文件说明:")
        report_content.append("-" * 30)
        report_content.append("• feature_variance_statistics_*.csv: 完整的特征方差统计表")
        report_content.append("• high_variance_features_*.csv: 各种高方差特征排序表")
        report_content.append("• features_*_variance_*.csv: 按方差水平分类的特征")
        report_content.append("• feature_group_patterns_*.csv: 特征组模式分析")
        
        # 保存报告
        report_file = os.path.join(self.output_dir, f"variance_analysis_report_{self.timestamp}.txt")
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_content))
        
        print(f"方差分析报告已保存: {report_file}")
        return report_file
    
    def run_analysis(self):
        """运行完整的方差分析流程"""
        print("开始特征方差分析...")
        
        # 1. 加载数据
        if not self.load_data():
            return None
        
        # 2. 计算方差统计指标
        variance_df = self.calculate_variance_statistics()
        
        # 3. 识别高方差特征
        high_variance_analysis = self.identify_high_variance_features(variance_df)
        
        # 4. 按方差水平分类特征
        categorized_result = self.categorize_features_by_variance(variance_df)
        if isinstance(categorized_result, tuple):
            categorized_features, cv_percentiles = categorized_result
        else:
            categorized_features, cv_percentiles = categorized_result, None
        
        # 5. 分析特征模式
        patterns = self.analyze_feature_patterns(variance_df)
        
        # 6. 保存分析结果
        variance_file = self.save_analysis_results(variance_df, high_variance_analysis, categorized_features, patterns)
        
        # 7. 生成分析报告
        report_file = self.generate_variance_report(variance_df, high_variance_analysis, categorized_features, patterns, cv_percentiles)
        
        print("\n" + "="*60)
        print("特征方差分析完成!")
        print("="*60)
        print(f"分析了 {len(self.numeric_columns)} 个数值特征")
        print(f"主要输出文件: {variance_file}")
        print(f"分析报告: {report_file}")
        
        # 显示概要结果
        if 'by_cv' in high_variance_analysis and len(high_variance_analysis['by_cv']) > 0:
            print(f"\nTop 5 高变异系数特征:")
            for i, (_, row) in enumerate(high_variance_analysis['by_cv'].head(5).iterrows(), 1):
                print(f"  {i}. {row['feature']} (CV: {row['cv']:.4f})")
        
        return {
            'variance_df': variance_df,
            'high_variance_analysis': high_variance_analysis,
            'categorized_features': categorized_features,
            'patterns': patterns,
            'variance_file': variance_file,
            'report_file': report_file
        }

def main():
    """主函数"""
    # 使用当前用户选择的CSV文件
    csv_file = "/home/dke3508/code/my_tobacco/merged_results/merged_all_features_20250722_135319.csv"
    
    if not os.path.exists(csv_file):
        print(f"错误: 文件不存在 {csv_file}")
        return
    
    print(f"开始分析CSV文件: {csv_file}")
    
    # 创建分析器并运行
    analyzer = FeatureVarianceAnalyzer(csv_file)
    results = analyzer.run_analysis()
    
    return results

if __name__ == "__main__":
    results = main()
