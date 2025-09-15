#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高相关性参数对筛选脚本
从相关性矩阵中筛选出具有较高相关性的参数对
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

class CorrelationAnalyzer:
    """相关性分析器"""
    
    def __init__(self, correlation_file):
        """
        初始化分析器
        
        Args:
            correlation_file: 相关性矩阵CSV文件路径
        """
        self.correlation_file = correlation_file
        self.corr_matrix = None
        self.high_corr_pairs = []
        self.load_correlation_matrix()
        
    def load_correlation_matrix(self):
        """加载相关性矩阵"""
        print(f"正在加载相关性矩阵: {self.correlation_file}")
        self.corr_matrix = pd.read_csv(self.correlation_file, index_col=0)
        print(f"矩阵尺寸: {self.corr_matrix.shape[0]} × {self.corr_matrix.shape[1]}")
        
        # 检查并处理缺失值
        missing_count = self.corr_matrix.isnull().sum().sum()
        if missing_count > 0:
            print(f"发现 {missing_count} 个缺失值，将用0填充")
            self.corr_matrix = self.corr_matrix.fillna(0)
    
    def extract_high_correlation_pairs(self, threshold=0.8, include_negative=True):
        """
        提取高相关性参数对
        
        Args:
            threshold: 相关性阈值（绝对值）
            include_negative: 是否包含负相关
        """
        print(f"\n正在筛选相关性阈值 ≥ {threshold} 的参数对...")
        
        high_corr_pairs = []
        features = self.corr_matrix.columns
        
        # 遍历相关性矩阵的上三角部分（避免重复和自相关）
        for i in range(len(features)):
            for j in range(i+1, len(features)):
                corr_value = self.corr_matrix.iloc[i, j]
                
                # 检查是否满足阈值条件
                if not pd.isna(corr_value):
                    abs_corr = abs(corr_value)
                    if abs_corr >= threshold:
                        high_corr_pairs.append({
                            'feature1': features[i],
                            'feature2': features[j],
                            'correlation': corr_value,
                            'abs_correlation': abs_corr,
                            'correlation_type': '正相关' if corr_value > 0 else '负相关'
                        })
        
        # 按绝对相关性降序排序
        high_corr_pairs = sorted(high_corr_pairs, key=lambda x: x['abs_correlation'], reverse=True)
        
        if not include_negative:
            high_corr_pairs = [pair for pair in high_corr_pairs if pair['correlation'] > 0]
        
        self.high_corr_pairs = high_corr_pairs
        
        print(f"找到 {len(high_corr_pairs)} 个高相关性参数对")
        
        return high_corr_pairs
    
    def categorize_correlations(self):
        """对相关性参数对进行分类"""
        if not self.high_corr_pairs:
            print("请先运行 extract_high_correlation_pairs 方法")
            return
        
        print(f"\n相关性分类统计:")
        
        # 按相关性强度分类
        very_high = [p for p in self.high_corr_pairs if p['abs_correlation'] >= 0.95]
        high = [p for p in self.high_corr_pairs if 0.8 <= p['abs_correlation'] < 0.95]
        
        print(f"• 极高相关性 (≥0.95): {len(very_high)} 对")
        print(f"• 高相关性 (0.8-0.95): {len(high)} 对")
        
        # 按正负相关分类
        positive = [p for p in self.high_corr_pairs if p['correlation'] > 0]
        negative = [p for p in self.high_corr_pairs if p['correlation'] < 0]
        
        print(f"• 正相关: {len(positive)} 对")
        print(f"• 负相关: {len(negative)} 对")
        
        return {
            'very_high': very_high,
            'high': high,
            'positive': positive,
            'negative': negative
        }
    
    def analyze_feature_relationships(self):
        """分析特征关系模式"""
        if not self.high_corr_pairs:
            print("请先运行 extract_high_correlation_pairs 方法")
            return
        
        print(f"\n特征关系模式分析:")
        
        # 统计每个特征出现的频次
        feature_counts = {}
        for pair in self.high_corr_pairs:
            for feature in [pair['feature1'], pair['feature2']]:
                feature_counts[feature] = feature_counts.get(feature, 0) + 1
        
        # 找出最常出现的特征（与其他特征高度相关）
        top_features = sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"与其他特征高度相关的Top 10特征:")
        for i, (feature, count) in enumerate(top_features, 1):
            print(f"{i:2d}. {feature[:60]}... : {count}个高相关特征")
        
        # 按特征类型分组分析
        self.analyze_by_feature_type()
        
        return feature_counts
    
    def analyze_by_feature_type(self):
        """按特征类型分析相关性"""
        print(f"\n按特征类型分析:")
        
        # 定义特征类型关键词
        feature_types = {
            '温度': ['温度', '室温'],
            '剔除率': ['剔除率'],
            '剔除数': ['剔除数'],
            '密度': ['密度'],
            '压实': ['压实'],
            '圆周': ['圆周'],
            '重量': ['重量'],
            '位置': ['位置'],
            '偏差': ['偏差'],
            '水分': ['水分'],
            '压力': ['压力'],
            '电压': ['电压'],
            '频度': ['频度'],
            '风机': ['风机'],
            '标准差': ['标准差']
        }
        
        type_correlations = {}
        
        for pair in self.high_corr_pairs:
            f1, f2 = pair['feature1'], pair['feature2']
            
            # 判断两个特征的类型
            f1_types = []
            f2_types = []
            
            for type_name, keywords in feature_types.items():
                if any(keyword in f1 for keyword in keywords):
                    f1_types.append(type_name)
                if any(keyword in f2 for keyword in keywords):
                    f2_types.append(type_name)
            
            # 记录同类型或跨类型的相关性
            if f1_types and f2_types:
                for t1 in f1_types:
                    for t2 in f2_types:
                        if t1 == t2:
                            # 同类型内部相关
                            key = f"{t1}_内部"
                        else:
                            # 跨类型相关
                            key = f"{min(t1,t2)}_vs_{max(t1,t2)}"
                        
                        if key not in type_correlations:
                            type_correlations[key] = []
                        type_correlations[key].append(pair)
        
        # 显示各类型相关性统计
        for correlation_type, pairs in sorted(type_correlations.items(), key=lambda x: len(x[1]), reverse=True):
            if len(pairs) >= 3:  # 只显示有3对以上相关性的类型
                avg_corr = np.mean([abs(p['correlation']) for p in pairs])
                print(f"• {correlation_type}: {len(pairs)}对, 平均相关性: {avg_corr:.3f}")
    
    def display_top_correlations(self, top_n=20):
        """显示top相关性参数对"""
        if not self.high_corr_pairs:
            print("请先运行 extract_high_correlation_pairs 方法")
            return
        
        print(f"\nTop {min(top_n, len(self.high_corr_pairs))} 高相关性参数对:")
        print("="*100)
        
        for i, pair in enumerate(self.high_corr_pairs[:top_n], 1):
            corr_type = pair['correlation_type']
            corr_value = pair['correlation']
            abs_corr = pair['abs_correlation']
            
            # 截断长特征名
            f1 = pair['feature1'][:40] + "..." if len(pair['feature1']) > 40 else pair['feature1']
            f2 = pair['feature2'][:40] + "..." if len(pair['feature2']) > 40 else pair['feature2']
            
            print(f"{i:2d}. 相关性: {corr_value:+.3f} ({corr_type})")
            print(f"    特征1: {f1}")
            print(f"    特征2: {f2}")
            print(f"    强度: {'极强' if abs_corr >= 0.95 else '强'}")
            print("-" * 80)
    
    def save_results(self, output_dir=None):
        """保存分析结果"""
        if not self.high_corr_pairs:
            print("没有结果可保存，请先运行分析")
            return
        
        if output_dir is None:
            output_dir = "/home/dke3508/code/my_tobacco/相关性分析结果"
        
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存高相关性参数对
        pairs_df = pd.DataFrame(self.high_corr_pairs)
        pairs_file = os.path.join(output_dir, f"high_correlation_pairs_{timestamp}.csv")
        pairs_df.to_csv(pairs_file, index=False, encoding='utf-8')
        print(f"\n高相关性参数对已保存到: {pairs_file}")
        
        # 保存分类结果
        categories = self.categorize_correlations()
        
        for category_name, pairs in categories.items():
            if pairs:
                category_df = pd.DataFrame(pairs)
                category_file = os.path.join(output_dir, f"correlation_{category_name}_{timestamp}.csv")
                category_df.to_csv(category_file, index=False, encoding='utf-8')
                print(f"{category_name}相关性已保存到: {category_file}")
        
        # 生成分析报告
        report_file = os.path.join(output_dir, f"correlation_analysis_report_{timestamp}.txt")
        self.generate_analysis_report(report_file)
        
        return output_dir
    
    def generate_analysis_report(self, report_file):
        """生成分析报告"""
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("高相关性参数对分析报告\n")
            f.write("="*50 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据源: {self.correlation_file}\n\n")
            
            f.write(f"总体统计:\n")
            f.write(f"• 总特征数: {len(self.corr_matrix.columns)}\n")
            f.write(f"• 高相关性参数对数量: {len(self.high_corr_pairs)}\n\n")
            
            # 相关性分布
            if self.high_corr_pairs:
                correlations = [p['abs_correlation'] for p in self.high_corr_pairs]
                f.write(f"相关性强度分布:\n")
                f.write(f"• 最高相关性: {max(correlations):.3f}\n")
                f.write(f"• 最低相关性: {min(correlations):.3f}\n")
                f.write(f"• 平均相关性: {np.mean(correlations):.3f}\n")
                f.write(f"• 中位数相关性: {np.median(correlations):.3f}\n\n")
                
                # Top 20 相关性对
                f.write("Top 20 高相关性参数对:\n")
                f.write("-" * 50 + "\n")
                for i, pair in enumerate(self.high_corr_pairs[:20], 1):
                    f.write(f"{i:2d}. {pair['correlation']:+.3f} | {pair['feature1']} ←→ {pair['feature2']}\n")
        
        print(f"分析报告已保存到: {report_file}")
    
    def find_correlation_clusters(self, min_threshold=0.8):
        """找出高相关性特征簇"""
        print(f"\n寻找高相关性特征簇...")
        
        # 构建特征关系图
        feature_graph = {}
        for pair in self.high_corr_pairs:
            if pair['abs_correlation'] >= min_threshold:
                f1, f2 = pair['feature1'], pair['feature2']
                
                if f1 not in feature_graph:
                    feature_graph[f1] = set()
                if f2 not in feature_graph:
                    feature_graph[f2] = set()
                
                feature_graph[f1].add(f2)
                feature_graph[f2].add(f1)
        
        # 使用深度优先搜索找出连通分量（特征簇）
        visited = set()
        clusters = []
        
        def dfs(node, cluster):
            if node in visited:
                return
            visited.add(node)
            cluster.add(node)
            
            if node in feature_graph:
                for neighbor in feature_graph[node]:
                    dfs(neighbor, cluster)
        
        for feature in feature_graph:
            if feature not in visited:
                cluster = set()
                dfs(feature, cluster)
                if len(cluster) > 2:  # 只保留包含3个以上特征的簇
                    clusters.append(cluster)
        
        # 按簇大小排序
        clusters = sorted(clusters, key=len, reverse=True)
        
        print(f"发现 {len(clusters)} 个高相关性特征簇:")
        for i, cluster in enumerate(clusters, 1):
            print(f"\n簇 {i} ({len(cluster)}个特征):")
            for feature in sorted(cluster):
                print(f"  • {feature[:60]}...")
        
        return clusters
    
    def run_full_analysis(self, threshold=0.8, top_display=20):
        """运行完整的相关性分析"""
        print("开始高相关性参数对分析...")
        print("="*80)
        
        # 1. 提取高相关性参数对
        self.extract_high_correlation_pairs(threshold=threshold)
        
        if not self.high_corr_pairs:
            print(f"未找到相关性 ≥ {threshold} 的参数对")
            return
        
        # 2. 分类统计
        self.categorize_correlations()
        
        # 3. 特征关系分析
        self.analyze_feature_relationships()
        
        # 4. 显示Top相关性
        self.display_top_correlations(top_n=top_display)
        
        # 5. 找出特征簇
        self.find_correlation_clusters(min_threshold=threshold)
        
        # 6. 保存结果
        output_dir = self.save_results()
        
        print(f"\n分析完成！所有结果已保存到: {output_dir}")
        
        return self.high_corr_pairs

def main():
    """主函数"""
    # 查找相关性矩阵文件
    correlation_files = []
    
    # 检查几个可能的目录
    possible_dirs = [
        "/home/dke3508/code/my_tobacco/实时参数分析结果",
        "/home/dke3508/code/my_tobacco/analysis_results"
    ]
    
    for directory in possible_dirs:
        if os.path.exists(directory):
            files = [f for f in os.listdir(directory) 
                    if f.startswith('correlation_matrix_') and f.endswith('.csv')]
            correlation_files.extend([os.path.join(directory, f) for f in files])
    
    if not correlation_files:
        print("未找到相关性矩阵文件")
        return
    
    # 选择最新的文件
    latest_file = max(correlation_files, key=os.path.getmtime)
    print(f"使用相关性矩阵文件: {latest_file}")
    
    # 创建分析器并运行分析
    analyzer = CorrelationAnalyzer(latest_file)
    
    # 设置分析参数
    threshold = 0.8  # 相关性阈值
    top_display = 30  # 显示Top N
    
    print(f"\n分析参数:")
    print(f"• 相关性阈值: {threshold}")
    print(f"• 显示Top数量: {top_display}")
    
    # 运行完整分析
    high_corr_pairs = analyzer.run_full_analysis(threshold=threshold, top_display=top_display)
    
    return high_corr_pairs

if __name__ == "__main__":
    main()
