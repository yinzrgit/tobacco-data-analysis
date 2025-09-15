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
    """数据统计分析器"""
    
    def __init__(self, data_file_path=None):
        """
        初始化分析器
        
        Args:
            data_file_path: 数据文件路径，如果为None则自动查找最新文件
        """
        self.data_file_path = data_file_path
        self.df = None
        self.feature_columns = []
        self.analysis_results = {}
        
        # 创建输出目录
        self.output_dir = "/home/dke3508/code/my_tobacco/analysis_results"
        os.makedirs(self.output_dir, exist_ok=True)
        
    def find_latest_data_file(self):
        """查找最新的实时参数合并文件"""
        pattern = "/home/dke3508/code/my_tobacco/merged_results/merged_all_features_20250722_135319.csv"
        files = glob.glob(pattern)
        
        if not files:
            raise FileNotFoundError("未找到合并的数据文件")
        
        # 按修改时间排序，选择最新的
        latest_file = max(files, key=os.path.getmtime)
        print(f"找到最新数据文件: {latest_file}")
        return latest_file
    
    def load_data(self):
        """加载数据"""
        if self.data_file_path is None:
            self.data_file_path = self.find_latest_data_file()
        
        print(f"正在加载数据文件: {self.data_file_path}")
        self.df = pd.read_csv(self.data_file_path)
        
        # 转换时间列
        if 'collectionTime' in self.df.columns:
            self.df['collectionTime'] = pd.to_datetime(self.df['collectionTime'])
        
        # 识别特征列（排除基础信息列）
        basic_columns = ['equipmentCode', 'equipmentName', 'collectionTime']
        self.feature_columns = [col for col in self.df.columns if col not in basic_columns]
        
        print(f"数据加载完成:")
        print(f"  - 总行数: {len(self.df):,}")
        print(f"  - 总列数: {len(self.df.columns)}")
        print(f"  - 特征列数: {len(self.feature_columns)}")
        print(f"  - 时间范围: {self.df['collectionTime'].min()} 到 {self.df['collectionTime'].max()}")
        
    def basic_statistics(self):
        """基础统计分析"""
        print("\n" + "="*60)
        print("1. 基础统计分析")
        print("="*60)
        
        # 数据基本信息
        basic_info = {
            '总行数': len(self.df),
            '总列数': len(self.df.columns),
            '特征列数': len(self.feature_columns),
            '时间跨度(小时)': (self.df['collectionTime'].max() - self.df['collectionTime'].min()).total_seconds() / 3600,
            '数据点间隔(秒)': self.df['collectionTime'].diff().dt.total_seconds().median(),
            '设备数量': self.df['equipmentCode'].nunique() if 'equipmentCode' in self.df.columns else 1
        }
        
        self.analysis_results['基础信息'] = basic_info
        
        for key, value in basic_info.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: {value:,}")
    
    def feature_statistics(self):
        """特征统计分析"""
        print("\n" + "="*60)
        print("2. 特征统计分析")
        print("="*60)
        
        # 计算数值型特征的统计信息
        numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) == 0:
            print("  未找到数值型特征")
            return
        
        # 计算统计量
        stats_df = self.df[numeric_features].describe()
        
        # 添加额外的统计量
        additional_stats = pd.DataFrame({
            'missing_count': self.df[numeric_features].isnull().sum(),
            'missing_percent': (self.df[numeric_features].isnull().sum() / len(self.df) * 100),
            'zero_count': (self.df[numeric_features] == 0).sum(),
            'zero_percent': ((self.df[numeric_features] == 0).sum() / len(self.df) * 100),
            'unique_count': self.df[numeric_features].nunique(),
            'variance': self.df[numeric_features].var(),
            'skewness': self.df[numeric_features].skew(),
            'kurtosis': self.df[numeric_features].kurtosis()
        }).T
        
        # 合并统计信息
        feature_stats = pd.concat([stats_df, additional_stats])
        
        # 保存特征统计结果
        self.analysis_results['特征统计'] = feature_stats
        
        print(f"  数值型特征数量: {len(numeric_features)}")
        print(f"  缺失值最多的特征: {feature_stats.loc['missing_count'].idxmax()} ({feature_stats.loc['missing_count'].max():.0f}个)")
        print(f"  变异系数最大的特征: {(feature_stats.loc['std'] / feature_stats.loc['mean']).idxmax()}")
        print(f"  取值范围最大的特征: {(feature_stats.loc['max'] - feature_stats.loc['min']).idxmax()}")
        
        # 保存详细统计到文件
        output_file = os.path.join(self.output_dir, f"feature_statistics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        feature_stats.to_csv(output_file)
        print(f"  详细特征统计已保存到: {output_file}")
        
    def time_series_analysis(self):
        """时序分析"""
        print("\n" + "="*60)
        print("3. 时序分析")
        print("="*60)
        
        # 按时间排序
        df_sorted = self.df.sort_values('collectionTime')
        
        # 时间间隔分析
        time_diffs = df_sorted['collectionTime'].diff().dt.total_seconds()
        
        time_analysis = {
            '最小时间间隔(秒)': time_diffs.min(),
            '最大时间间隔(秒)': time_diffs.max(),
            '平均时间间隔(秒)': time_diffs.mean(),
            '中位数时间间隔(秒)': time_diffs.median(),
            '时间间隔标准差(秒)': time_diffs.std(),
            '数据采集频率(次/分钟)': 60 / time_diffs.median() if time_diffs.median() > 0 else 0
        }
        
        self.analysis_results['时序分析'] = time_analysis
        
        for key, value in time_analysis.items():
            if pd.notna(value):
                print(f"  {key}: {value:.2f}")
            else:
                print(f"  {key}: N/A")
        
        # 按小时统计数据点数量
        df_sorted['hour'] = df_sorted['collectionTime'].dt.floor('H')
        hourly_counts = df_sorted.groupby('hour').size()
        
        print(f"  每小时数据点数量:")
        print(f"    平均: {hourly_counts.mean():.1f}")
        print(f"    最少: {hourly_counts.min()}")
        print(f"    最多: {hourly_counts.max()}")
        
    def correlation_analysis(self):
        """相关性分析"""
        print("\n" + "="*60)
        print("4. 相关性分析")
        print("="*60)
        
        # 选择数值型特征
        numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) < 2:
            print("  数值型特征不足，无法进行相关性分析")
            return
        
        # 计算相关性矩阵
        correlation_matrix = self.df[numeric_features].corr()
        
        # 找出高相关性的特征对（排除自相关）
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_val = correlation_matrix.iloc[i, j]
                if abs(corr_val) > 0.8:  # 高相关性阈值
                    high_corr_pairs.append({
                        'feature1': correlation_matrix.columns[i],
                        'feature2': correlation_matrix.columns[j],
                        'correlation': corr_val
                    })
        
        # 按相关性绝对值排序
        high_corr_pairs = sorted(high_corr_pairs, key=lambda x: abs(x['correlation']), reverse=True)
        
        self.analysis_results['高相关性特征对'] = high_corr_pairs
        
        print(f"  特征间相关性分析:")
        print(f"    平均相关性绝对值: {abs(correlation_matrix).values[np.triu_indices_from(correlation_matrix, k=1)].mean():.3f}")
        print(f"    高相关性特征对数量(|r|>0.8): {len(high_corr_pairs)}")
        
        if high_corr_pairs:
            print(f"  前5个高相关性特征对:")
            for i, pair in enumerate(high_corr_pairs[:5]):
                print(f"    {i+1}. {pair['feature1'][:30]}... vs {pair['feature2'][:30]}... : {pair['correlation']:.3f}")
        
        # 保存相关性矩阵
        corr_output_file = os.path.join(self.output_dir, f"correlation_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        correlation_matrix.to_csv(corr_output_file)
        print(f"  相关性矩阵已保存到: {corr_output_file}")
        
    def outlier_analysis(self):
        """异常值分析"""
        print("\n" + "="*60)
        print("5. 异常值分析")
        print("="*60)
        
        numeric_features = self.df[self.feature_columns].select_dtypes(include=[np.number]).columns
        
        if len(numeric_features) == 0:
            print("  未找到数值型特征")
            return
        
        outlier_summary = []
        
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
            outlier_count = len(outliers)
            outlier_percent = (outlier_count / len(data)) * 100
            
            outlier_summary.append({
                'feature': feature,
                'total_count': len(data),
                'outlier_count': outlier_count,
                'outlier_percent': outlier_percent,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'min_outlier': outliers.min() if outlier_count > 0 else None,
                'max_outlier': outliers.max() if outlier_count > 0 else None
            })
        
        # 转换为DataFrame并按异常值比例排序
        outlier_df = pd.DataFrame(outlier_summary)
        outlier_df = outlier_df.sort_values('outlier_percent', ascending=False)
        
        self.analysis_results['异常值分析'] = outlier_df
        
        print(f"  异常值分析结果:")
        print(f"    总特征数: {len(outlier_df)}")
        print(f"    有异常值的特征数: {len(outlier_df[outlier_df['outlier_count'] > 0])}")
        print(f"    异常值比例最高的特征: {outlier_df.iloc[0]['feature'][:50]}... ({outlier_df.iloc[0]['outlier_percent']:.2f}%)")
        
        # 显示异常值最多的前5个特征
        print(f"  异常值比例最高的前5个特征:")
        for i, row in outlier_df.head().iterrows():
            if row['outlier_count'] > 0:
                print(f"    {row['feature'][:40]}... : {row['outlier_count']}个 ({row['outlier_percent']:.2f}%)")
        
        # 保存异常值分析结果
        outlier_output_file = os.path.join(self.output_dir, f"outlier_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        outlier_df.to_csv(outlier_output_file, index=False)
        print(f"  异常值分析结果已保存到: {outlier_output_file}")
    
    def generate_summary_report(self):
        """生成总结报告"""
        print("\n" + "="*60)
        print("6. 生成分析报告")
        print("="*60)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_file = os.path.join(self.output_dir, f"analysis_summary_report_{timestamp}.txt")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("时序特征数据集统计分析报告\n")
            f.write("="*50 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据文件: {self.data_file_path}\n\n")
            
            # 基础信息
            f.write("1. 数据基础信息\n")
            f.write("-" * 30 + "\n")
            if '基础信息' in self.analysis_results:
                for key, value in self.analysis_results['基础信息'].items():
                    if isinstance(value, float):
                        f.write(f"{key}: {value:.2f}\n")
                    else:
                        f.write(f"{key}: {value:,}\n")
            f.write("\n")
            
            # 特征统计摘要
            f.write("2. 特征统计摘要\n")
            f.write("-" * 30 + "\n")
            if '特征统计' in self.analysis_results:
                stats_df = self.analysis_results['特征统计']
                f.write(f"数值型特征数量: {len(stats_df.columns)}\n")
                f.write(f"平均缺失值比例: {stats_df.loc['missing_percent'].mean():.2f}%\n")
                f.write(f"平均变异系数: {(stats_df.loc['std'] / stats_df.loc['mean']).mean():.3f}\n")
            f.write("\n")
            
            # 时序分析摘要
            f.write("3. 时序分析摘要\n")
            f.write("-" * 30 + "\n")
            if '时序分析' in self.analysis_results:
                for key, value in self.analysis_results['时序分析'].items():
                    if pd.notna(value):
                        f.write(f"{key}: {value:.2f}\n")
                    else:
                        f.write(f"{key}: N/A\n")
            f.write("\n")
            
            # 相关性分析摘要
            f.write("4. 相关性分析摘要\n")
            f.write("-" * 30 + "\n")
            if '高相关性特征对' in self.analysis_results:
                high_corr_pairs = self.analysis_results['高相关性特征对']
                f.write(f"高相关性特征对数量(|r|>0.8): {len(high_corr_pairs)}\n")
                if high_corr_pairs:
                    f.write("前5个高相关性特征对:\n")
                    for i, pair in enumerate(high_corr_pairs[:5]):
                        f.write(f"  {i+1}. {pair['feature1']} vs {pair['feature2']} : {pair['correlation']:.3f}\n")
            f.write("\n")
            
            # 异常值分析摘要
            f.write("5. 异常值分析摘要\n")
            f.write("-" * 30 + "\n")
            if '异常值分析' in self.analysis_results:
                outlier_df = self.analysis_results['异常值分析']
                f.write(f"总特征数: {len(outlier_df)}\n")
                f.write(f"有异常值的特征数: {len(outlier_df[outlier_df['outlier_count'] > 0])}\n")
                if len(outlier_df) > 0:
                    f.write(f"异常值比例最高: {outlier_df.iloc[0]['outlier_percent']:.2f}%\n")
                    f.write(f"平均异常值比例: {outlier_df['outlier_percent'].mean():.2f}%\n")
            f.write("\n")
            
            f.write("分析完成！\n")
        
        print(f"  分析报告已保存到: {report_file}")
        
        # 同时创建结果汇总的CSV文件
        summary_csv_file = os.path.join(self.output_dir, f"analysis_summary_{timestamp}.csv")
        
        # 准备汇总数据
        summary_data = []
        
        # 添加基础信息
        if '基础信息' in self.analysis_results:
            for key, value in self.analysis_results['基础信息'].items():
                summary_data.append(['基础信息', key, value, ''])
        
        # 添加时序分析
        if '时序分析' in self.analysis_results:
            for key, value in self.analysis_results['时序分析'].items():
                summary_data.append(['时序分析', key, value, ''])
        
        # 创建汇总DataFrame
        summary_df = pd.DataFrame(summary_data, columns=['分析类别', '指标名称', '数值', '备注'])
        summary_df.to_csv(summary_csv_file, index=False, encoding='utf-8')
        print(f"  分析汇总已保存到: {summary_csv_file}")
        
    def run_analysis(self):
        """运行完整的统计分析"""
        print("开始时序特征数据集统计分析...")
        
        try:
            # 1. 加载数据
            self.load_data()
            
            # 2. 基础统计分析
            self.basic_statistics()
            
            # 3. 特征统计分析
            self.feature_statistics()
            
            # 4. 时序分析
            self.time_series_analysis()
            
            # 5. 相关性分析
            self.correlation_analysis()
            
            # 6. 异常值分析
            self.outlier_analysis()
            
            # 7. 生成总结报告
            self.generate_summary_report()
            
            print("\n" + "="*60)
            print("统计分析完成！")
            print("="*60)
            print(f"所有分析结果已保存到: {self.output_dir}")
            
        except Exception as e:
            print(f"分析过程中发生错误: {str(e)}")
            import traceback
            traceback.print_exc()

def main():
    """主函数"""
    # 创建分析器并运行分析
    analyzer = DataStatisticsAnalyzer()
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
