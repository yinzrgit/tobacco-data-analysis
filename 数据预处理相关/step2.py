#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
时序特征数据集统计分析脚本
对合并后的完整特征数据集进行详细的统计分析
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
import glob
import warnings
warnings.filterwarnings('ignore')

class DataStatisticsAnalyzer:
    """烟草数据分析器"""
    
    def __init__(self, data_file_path):
        """
        初始化分析器
        
        Args:
            data_file_path: 数据文件路径
        """
        self.data_file_path = data_file_path
        self.df = None
        self.feature_columns = []
        self.index_columns = ['equipmentCode', 'equipmentName', 'collectionTime']
        
    def load_data(self):
        """加载数据"""
        try:
            print("正在加载数据...")
            self.df = pd.read_csv(self.data_file_path)
            
            # 转换时间列
            if 'collectionTime' in self.df.columns:
                self.df['collectionTime'] = pd.to_datetime(self.df['collectionTime'])
            
            # 识别特征列
            self.feature_columns = [col for col in self.df.columns if col not in self.index_columns]
            
            print(f"✓ 数据加载成功")
            print(f"  数据形状: {self.df.shape}")
            print(f"  特征列数: {len(self.feature_columns)}")
            print(f"  时间范围: {self.df['collectionTime'].min()} 到 {self.df['collectionTime'].max()}")
            
            return True
            
        except Exception as e:
            print(f"✗ 数据加载失败: {str(e)}")
            return False
    
    def basic_statistics(self):
        """基础统计信息"""
        print("\n" + "="*80)
        print("基础统计信息")
        print("="*80)
        
        # 数据集基本信息
        print(f"数据集形状: {self.df.shape}")
        print(f"内存使用: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # 数据类型统计
        print(f"\n数据类型分布:")
        dtype_counts = self.df.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            print(f"  {dtype}: {count} 列")
        
        # 缺失值统计
        print(f"\n缺失值统计:")
        missing_stats = self.df.isnull().sum()
        missing_percent = (missing_stats / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            '缺失数量': missing_stats,
            '缺失百分比': missing_percent
        })
        missing_df = missing_df[missing_df['缺失数量'] > 0].sort_values('缺失百分比', ascending=False)
        
        if len(missing_df) > 0:
            print(f"  总共 {len(missing_df)} 列存在缺失值:")
            print(missing_df.head(10))
            if len(missing_df) > 10:
                print(f"  ... 还有 {len(missing_df) - 10} 列存在缺失值")
        else:
            print("  ✓ 没有缺失值")
    
    def feature_statistics(self):
        """特征统计分析"""
        print("\n" + "="*80)
        print("特征统计分析")
        print("="*80)
        
        # 只对数值型特征进行统计
        numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) == 0:
            print("没有发现数值型特征")
            return
        
        print(f"数值型特征数量: {len(numeric_features)}")
        
        # 计算统计信息
        stats = self.df[numeric_features].describe()
        
        # 添加更多统计信息
        additional_stats = pd.DataFrame({
            'skewness': self.df[numeric_features].skew(),
            'kurtosis': self.df[numeric_features].kurtosis(),
            'variance': self.df[numeric_features].var(),
            'range': self.df[numeric_features].max() - self.df[numeric_features].min()
        }).T
        
        # 合并统计信息
        full_stats = pd.concat([stats, additional_stats])
        
        # 保存详细统计信息到文件
        output_dir = "analysis_results"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stats_file = os.path.join(output_dir, f"feature_statistics_{timestamp}.csv")
        full_stats.T.to_csv(stats_file, encoding='utf-8')
        
        print(f"✓ 详细统计信息已保存至: {stats_file}")
        
        # 显示前10个特征的统计摘要
        print(f"\n前10个特征的统计摘要:")
        print(full_stats.iloc[:, :10].round(4))
        
        return full_stats
    
    def time_series_analysis(self):
        """时序分析"""
        print("\n" + "="*80)
        print("时序分析")
        print("="*80)
        
        if 'collectionTime' not in self.df.columns:
            print("没有时间列，跳过时序分析")
            return
        
        # 时间范围分析
        time_col = self.df['collectionTime']
        print(f"时间范围: {time_col.min()} 到 {time_col.max()}")
        print(f"总时间跨度: {time_col.max() - time_col.min()}")
        
        # 时间间隔分析
        time_diffs = time_col.sort_values().diff().dropna()
        print(f"时间间隔统计:")
        print(f"  平均间隔: {time_diffs.mean()}")
        print(f"  最小间隔: {time_diffs.min()}")
        print(f"  最大间隔: {time_diffs.max()}")
        print(f"  标准差: {time_diffs.std()}")
        
        # 按日期统计数据点数量
        daily_counts = self.df.groupby(self.df['collectionTime'].dt.date).size()
        print(f"\n每日数据点统计:")
        print(f"  平均每日数据点: {daily_counts.mean():.1f}")
        print(f"  最少数据点的日期: {daily_counts.min()} 点")
        print(f"  最多数据点的日期: {daily_counts.max()} 点")
        
        return daily_counts
    
    def correlation_analysis(self, top_n=20):
        """相关性分析"""
        print("\n" + "="*80)
        print("相关性分析")
        print("="*80)
        
        # 只对数值型特征进行相关性分析
        numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) < 2:
            print("数值型特征不足，跳过相关性分析")
            return
        
        print(f"计算 {len(numeric_features)} 个数值特征的相关性...")
        
        # 计算相关性矩阵
        corr_matrix = self.df[numeric_features].corr()
        
        # 找出高相关性的特征对
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) > 0.8:  # 高相关性阈值
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': corr_val
                    })
        
        # 排序并显示高相关性特征对
        high_corr_df = pd.DataFrame(high_corr_pairs)
        if len(high_corr_df) > 0:
            high_corr_df = high_corr_df.sort_values('correlation', key=abs, ascending=False)
            print(f"\n发现 {len(high_corr_df)} 对高相关性特征 (|r| > 0.8):")
            print(high_corr_df.head(top_n))
        else:
            print("\n没有发现高相关性特征对 (|r| > 0.8)")
        
        # 保存相关性矩阵
        output_dir = "analysis_results"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        corr_file = os.path.join(output_dir, f"correlation_matrix_{timestamp}.csv")
        corr_matrix.to_csv(corr_file, encoding='utf-8')
        print(f"✓ 相关性矩阵已保存至: {corr_file}")
        
        return corr_matrix, high_corr_df
    
    def outlier_analysis(self):
        """异常值分析"""
        print("\n" + "="*80)
        print("异常值分析")
        print("="*80)
        
        # 只对数值型特征进行异常值分析
        numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) == 0:
            print("没有数值型特征，跳过异常值分析")
            return
        
        outlier_stats = []
        
        for feature in numeric_features:
            data = self.df[feature].dropna()
            if len(data) == 0:
                continue
                
            # 使用IQR方法检测异常值
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = data[(data < lower_bound) | (data > upper_bound)]
            outlier_ratio = len(outliers) / len(data) * 100
            
            outlier_stats.append({
                'feature': feature,
                'total_count': len(data),
                'outlier_count': len(outliers),
                'outlier_ratio': outlier_ratio,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'min_value': data.min(),
                'max_value': data.max()
            })
        
        outlier_df = pd.DataFrame(outlier_stats)
        outlier_df = outlier_df.sort_values('outlier_ratio', ascending=False)
        
        # 显示异常值最多的特征
        print(f"异常值分析结果 (前20个特征):")
        print(outlier_df.head(20)[['feature', 'outlier_count', 'outlier_ratio', 'min_value', 'max_value']].round(4))
        
        # 保存异常值分析结果
        output_dir = "analysis_results"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        outlier_file = os.path.join(output_dir, f"outlier_analysis_{timestamp}.csv")
        outlier_df.to_csv(outlier_file, index=False, encoding='utf-8')
        print(f"✓ 异常值分析结果已保存至: {outlier_file}")
        
        return outlier_df
    
    def generate_summary_report(self):
        """生成总结报告"""
        print("\n" + "="*80)
        print("生成总结报告")
        print("="*80)
        
        output_dir = "analysis_results"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = os.path.join(output_dir, f"data_analysis_report_{timestamp}.txt")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("烟草数据集分析报告\n")
            f.write("="*50 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据文件: {self.data_file_path}\n\n")
            
            f.write("数据集概览:\n")
            f.write(f"  数据形状: {self.df.shape}\n")
            f.write(f"  特征数量: {len(self.feature_columns)}\n")
            f.write(f"  时间范围: {self.df['collectionTime'].min()} 到 {self.df['collectionTime'].max()}\n")
            f.write(f"  内存使用: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")
            
            # 缺失值统计
            missing_stats = self.df.isnull().sum()
            missing_features = missing_stats[missing_stats > 0]
            f.write(f"缺失值统计:\n")
            f.write(f"  存在缺失值的特征数: {len(missing_features)}\n")
            if len(missing_features) > 0:
                f.write(f"  缺失值最多的特征: {missing_features.idxmax()} ({missing_features.max()} 个)\n")
            f.write("\n")
            
            # 数值特征统计
            numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
            f.write(f"数值特征统计:\n")
            f.write(f"  数值特征数量: {len(numeric_features)}\n")
            if len(numeric_features) > 0:
                stats = self.df[numeric_features].describe()
                f.write(f"  特征值范围: {stats.loc['min'].min():.4f} 到 {stats.loc['max'].max():.4f}\n")
            f.write("\n")
            
        print(f"✓ 总结报告已保存至: {report_file}")
        
    def run_full_analysis(self):
        """运行完整分析"""
        print("烟草数据集统计分析")
        print("="*50)
        
        # 加载数据
        if not self.load_data():
            return
        
        # 执行各项分析
        self.basic_statistics()
        feature_stats = self.feature_statistics()
        time_stats = self.time_series_analysis()
        corr_matrix, high_corr = self.correlation_analysis()
        outlier_stats = self.outlier_analysis()
        self.generate_summary_report()
        
        print("\n" + "="*80)
        print("分析完成！")
        print("所有结果已保存在 analysis_results/ 文件夹中")
        print("="*80)

def main():
    """主函数"""
    import glob
    
    # 查找最新的合并数据文件
    data_files = glob.glob("merged_results/merged_all_features_*.csv")
    
    if not data_files:
        print("错误: 找不到合并后的数据文件")
        print("请确保已经运行过批量合并脚本")
        return
    
    # 使用最新的文件
    latest_file = max(data_files, key=os.path.getctime)
    print(f"使用数据文件: {latest_file}")
    
    # 创建分析器并运行分析
    analyzer = TobaccoDataAnalyzer(latest_file)
    analyzer.run_full_analysis()

if __name__ == "__main__":
    main()