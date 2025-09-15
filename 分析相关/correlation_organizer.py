#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相关性分析结果整理脚本
按参数名称整理相关性排序表，展示每个参数与其他参数的相关性关系
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
from collections import defaultdict

class CorrelationSorter:
    """相关性结果整理器"""
    
    def __init__(self, correlation_file):
        """
        初始化整理器
        
        Args:
            correlation_file: 相关性分析结果CSV文件路径
        """
        self.correlation_file = correlation_file
        self.correlation_data = None
        self.parameter_correlations = defaultdict(list)
        self.output_dir = "/home/dke3508/code/my_tobacco/相关性分析结果"
        
    def load_correlation_data(self):
        """加载相关性分析数据"""
        print(f"正在加载相关性分析结果: {self.correlation_file}")
        try:
            self.correlation_data = pd.read_csv(self.correlation_file)
            print(f"加载成功: {len(self.correlation_data)} 个相关性对")
            
            # 显示数据结构
            print(f"数据列: {list(self.correlation_data.columns)}")
            return True
            
        except Exception as e:
            print(f"加载失败: {str(e)}")
            return False
    
    def organize_by_parameter(self):
        """按参数名称组织相关性数据"""
        print(f"\n正在按参数名称组织相关性数据...")
        
        for _, row in self.correlation_data.iterrows():
            feature1 = row['feature1']
            feature2 = row['feature2']
            correlation = row['correlation']
            abs_correlation = row['abs_correlation']
            correlation_type = row['correlation_type']
            
            # 为每个参数记录其相关性关系
            self.parameter_correlations[feature1].append({
                'related_parameter': feature2,
                'correlation': correlation,
                'abs_correlation': abs_correlation,
                'correlation_type': correlation_type
            })
            
            self.parameter_correlations[feature2].append({
                'related_parameter': feature1,
                'correlation': correlation,
                'abs_correlation': abs_correlation,
                'correlation_type': correlation_type
            })
        
        print(f"组织完成: {len(self.parameter_correlations)} 个参数")
        
        # 对每个参数的相关性列表按绝对相关性降序排序
        for param in self.parameter_correlations:
            self.parameter_correlations[param].sort(
                key=lambda x: x['abs_correlation'], reverse=True
            )
    
    def generate_parameter_summary(self):
        """生成参数相关性汇总统计"""
        print(f"\n生成参数相关性汇总统计...")
        
        summary_data = []
        
        for param_name, correlations in self.parameter_correlations.items():
            if correlations:  # 确保有相关性数据
                # 统计信息
                total_correlations = len(correlations)
                max_correlation = max(correlations, key=lambda x: x['abs_correlation'])
                avg_correlation = np.mean([c['abs_correlation'] for c in correlations])
                
                # 按相关性强度分类
                very_high = len([c for c in correlations if c['abs_correlation'] >= 0.95])
                high = len([c for c in correlations if 0.8 <= c['abs_correlation'] < 0.95])
                
                # 正负相关统计
                positive = len([c for c in correlations if c['correlation'] > 0])
                negative = len([c for c in correlations if c['correlation'] < 0])
                
                summary_data.append({
                    '参数名称': param_name,
                    '总相关数': total_correlations,
                    '最高相关性': max_correlation['abs_correlation'],
                    '最高相关参数': max_correlation['related_parameter'],
                    '平均相关性': avg_correlation,
                    '极高相关数(≥0.95)': very_high,
                    '高相关数(0.8-0.95)': high,
                    '正相关数': positive,
                    '负相关数': negative
                })
        
        # 转换为DataFrame并排序
        summary_df = pd.DataFrame(summary_data)
        summary_df = summary_df.sort_values('总相关数', ascending=False)
        
        return summary_df
    
    def create_detailed_parameter_reports(self):
        """为每个参数创建详细的相关性报告"""
        print(f"\n创建详细参数相关性报告...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        reports_dir = os.path.join(self.output_dir, f"parameter_correlations_{timestamp}")
        os.makedirs(reports_dir, exist_ok=True)
        
        # 按参数名称排序
        sorted_parameters = sorted(self.parameter_correlations.keys())
        
        all_reports_data = []
        
        for param_name in sorted_parameters:
            correlations = self.parameter_correlations[param_name]
            
            if correlations:
                # 创建该参数的详细报告数据
                param_data = []
                for i, corr in enumerate(correlations, 1):
                    param_data.append({
                        '排序': i,
                        '主参数': param_name,
                        '相关参数': corr['related_parameter'],
                        '相关系数': corr['correlation'],
                        '绝对相关性': corr['abs_correlation'],
                        '相关类型': corr['correlation_type'],
                        '相关强度': self._get_correlation_strength(corr['abs_correlation'])
                    })
                
                # 保存单个参数的报告
                param_df = pd.DataFrame(param_data)
                param_file = os.path.join(reports_dir, f"{self._clean_filename(param_name)}.csv")
                param_df.to_csv(param_file, index=False, encoding='utf-8')
                
                # 添加到总报告
                all_reports_data.extend(param_data)
        
        # 保存总的详细报告
        all_df = pd.DataFrame(all_reports_data)
        all_file = os.path.join(reports_dir, "all_parameter_correlations_detailed.csv")
        all_df.to_csv(all_file, index=False, encoding='utf-8')
        
        print(f"详细报告已保存到: {reports_dir}")
        return reports_dir, all_df
    
    def _get_correlation_strength(self, abs_corr):
        """获取相关性强度描述"""
        if abs_corr >= 0.95:
            return "极强"
        elif abs_corr >= 0.8:
            return "强"
        elif abs_corr >= 0.6:
            return "中等"
        elif abs_corr >= 0.3:
            return "弱"
        else:
            return "极弱"
    
    def _clean_filename(self, filename):
        """清理文件名，去除特殊字符"""
        import re
        # 替换特殊字符为下划线
        cleaned = re.sub(r'[<>:"/\\|?*()（）]', '_', filename)
        # 去除多余的下划线
        cleaned = re.sub(r'_+', '_', cleaned)
        # 去除首尾下划线
        cleaned = cleaned.strip('_')
        return cleaned[:100]  # 限制长度
    
    def create_top_correlations_by_parameter(self, top_n=10):
        """创建每个参数的Top N相关性表"""
        print(f"\n创建每个参数的Top {top_n} 相关性表...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        top_correlations_data = []
        
        # 按参数名称排序
        sorted_parameters = sorted(self.parameter_correlations.keys())
        
        for param_name in sorted_parameters:
            correlations = self.parameter_correlations[param_name]
            
            # 取前N个最高相关性
            top_correlations = correlations[:top_n]
            
            for i, corr in enumerate(top_correlations, 1):
                top_correlations_data.append({
                    '主参数': param_name,
                    '排名': i,
                    '相关参数': corr['related_parameter'],
                    '相关系数': corr['correlation'],
                    '绝对相关性': corr['abs_correlation'],
                    '相关类型': corr['correlation_type'],
                    '相关强度': self._get_correlation_strength(corr['abs_correlation'])
                })
        
        # 保存Top N相关性表
        top_df = pd.DataFrame(top_correlations_data)
        top_file = os.path.join(self.output_dir, f"top_{top_n}_correlations_by_parameter_{timestamp}.csv")
        top_df.to_csv(top_file, index=False, encoding='utf-8')
        
        print(f"Top {top_n} 相关性表已保存到: {top_file}")
        return top_file, top_df
    
    def generate_correlation_network_analysis(self):
        """生成相关性网络分析"""
        print(f"\n生成相关性网络分析...")
        
        # 分析每个参数的"中心性"（与多少个其他参数高度相关）
        centrality_data = []
        
        for param_name, correlations in self.parameter_correlations.items():
            if correlations:
                # 计算不同强度的相关性数量
                very_high_count = len([c for c in correlations if c['abs_correlation'] >= 0.95])
                high_count = len([c for c in correlations if 0.8 <= c['abs_correlation'] < 0.95])
                
                # 计算加权中心性分数
                centrality_score = very_high_count * 2 + high_count * 1
                
                centrality_data.append({
                    '参数名称': param_name,
                    '总连接数': len(correlations),
                    '极高相关连接': very_high_count,
                    '高相关连接': high_count,
                    '中心性分数': centrality_score,
                    '平均相关性': np.mean([c['abs_correlation'] for c in correlations])
                })
        
        # 按中心性分数排序
        centrality_df = pd.DataFrame(centrality_data)
        centrality_df = centrality_df.sort_values('中心性分数', ascending=False)
        
        return centrality_df
    
    def save_analysis_results(self):
        """保存所有分析结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        print(f"\n保存分析结果...")
        
        # 1. 参数相关性汇总
        summary_df = self.generate_parameter_summary()
        summary_file = os.path.join(self.output_dir, f"parameter_correlation_summary_{timestamp}.csv")
        summary_df.to_csv(summary_file, index=False, encoding='utf-8')
        print(f"参数汇总已保存: {summary_file}")
        
        # 2. 详细报告
        reports_dir, detailed_df = self.create_detailed_parameter_reports()
        
        # 3. Top N相关性
        top_file, top_df = self.create_top_correlations_by_parameter(top_n=15)
        
        # 4. 网络中心性分析
        centrality_df = self.generate_correlation_network_analysis()
        centrality_file = os.path.join(self.output_dir, f"parameter_centrality_analysis_{timestamp}.csv")
        centrality_df.to_csv(centrality_file, index=False, encoding='utf-8')
        print(f"中心性分析已保存: {centrality_file}")
        
        # 5. 生成总结报告
        self.generate_summary_report(timestamp, summary_df, centrality_df, top_df)
        
        return {
            'summary_file': summary_file,
            'reports_dir': reports_dir,
            'top_file': top_file,
            'centrality_file': centrality_file,
            'summary_df': summary_df,
            'centrality_df': centrality_df
        }
    
    def generate_summary_report(self, timestamp, summary_df, centrality_df, top_df):
        """生成文本格式的总结报告"""
        report_file = os.path.join(self.output_dir, f"correlation_organization_report_{timestamp}.txt")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("相关性分析结果整理报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"数据源: {self.correlation_file}\n\n")
            
            # 总体统计
            f.write("总体统计:\n")
            f.write("-" * 30 + "\n")
            f.write(f"总参数数量: {len(self.parameter_correlations)}\n")
            f.write(f"总相关性对数: {len(self.correlation_data)}\n\n")
            
            # Top 10 最多相关性的参数
            f.write("相关性连接最多的Top 10参数:\n")
            f.write("-" * 30 + "\n")
            for i, row in summary_df.head(10).iterrows():
                f.write(f"{row.name+1:2d}. {row['参数名称'][:50]}... : {row['总相关数']}个连接\n")
            f.write("\n")
            
            # Top 10 中心性最高的参数
            f.write("网络中心性最高的Top 10参数:\n")
            f.write("-" * 30 + "\n")
            for i, (idx, row) in enumerate(centrality_df.head(10).iterrows(), 1):
                f.write(f"{i:2d}. {row['参数名称'][:50]}... : 分数{row['中心性分数']}\n")
            f.write("\n")
            
            # 参数类型分析
            f.write("参数类型分析:\n")
            f.write("-" * 30 + "\n")
            type_stats = self._analyze_parameter_types(summary_df)
            for param_type, stats in type_stats.items():
                f.write(f"{param_type}: {stats['count']}个参数, 平均{stats['avg_connections']:.1f}个连接\n")
        
        print(f"总结报告已保存: {report_file}")
    
    def _analyze_parameter_types(self, summary_df):
        """分析不同类型参数的相关性特征"""
        type_keywords = {
            '温度类': ['温度', '室温'],
            '剔除率类': ['剔除率'],
            '剔除数类': ['剔除数'],
            '密度类': ['密度'],
            '压实类': ['压实'],
            '圆周类': ['圆周'],
            '重量类': ['重量'],
            '位置类': ['位置'],
            '偏差类': ['偏差'],
            '标准差类': ['标准差'],
            '风机类': ['风机'],
            '故障类': ['故障', '频度']
        }
        
        type_stats = {}
        
        for param_type, keywords in type_keywords.items():
            matching_params = []
            for _, row in summary_df.iterrows():
                param_name = row['参数名称']
                if any(keyword in param_name for keyword in keywords):
                    matching_params.append(row['总相关数'])
            
            if matching_params:
                type_stats[param_type] = {
                    'count': len(matching_params),
                    'avg_connections': np.mean(matching_params)
                }
        
        return type_stats
    
    def display_preview(self, top_n=5):
        """显示整理结果预览"""
        print(f"\n整理结果预览 (前{top_n}个参数):")
        print("=" * 80)
        
        sorted_parameters = sorted(list(self.parameter_correlations.keys())[:top_n])
        
        for param_name in sorted_parameters:
            correlations = self.parameter_correlations[param_name]
            print(f"\n📊 {param_name}")
            print(f"   相关参数数量: {len(correlations)}")
            
            # 显示前5个最高相关的参数
            print("   Top 5 相关参数:")
            for i, corr in enumerate(correlations[:5], 1):
                corr_type_icon = "📈" if corr['correlation'] > 0 else "📉"
                strength = self._get_correlation_strength(corr['abs_correlation'])
                print(f"     {i}. {corr_type_icon} {corr['related_parameter'][:40]}... "
                      f"({corr['correlation']:+.3f}, {strength})")
            
            if len(correlations) > 5:
                print(f"     ... 还有 {len(correlations)-5} 个相关参数")
    
    def run_organization(self):
        """运行完整的相关性结果整理"""
        print("开始相关性分析结果整理...")
        print("=" * 80)
        
        # 1. 加载数据
        if not self.load_correlation_data():
            return False
        
        # 2. 按参数组织数据
        self.organize_by_parameter()
        
        # 3. 显示预览
        self.display_preview()
        
        # 4. 保存所有分析结果
        results = self.save_analysis_results()
        
        print(f"\n✅ 整理完成！")
        print("=" * 80)
        print("生成的文件:")
        for key, value in results.items():
            if isinstance(value, str) and os.path.exists(value):
                print(f"  📁 {key}: {value}")
        
        return results

def main():
    """主函数"""
    # 查找相关性分析文件
    correlation_files = []
    
    # 检查相关性分析结果目录
    results_dir = "/home/dke3508/code/my_tobacco/相关性分析结果"
    
    if os.path.exists(results_dir):
        # 优先使用高相关性文件，包含所有相关性≥0.8的数据
        high_files = [f for f in os.listdir(results_dir) 
                     if f.startswith('high_correlation_pairs_') and f.endswith('.csv')]
        
        if high_files:
            latest_file = max(high_files, key=lambda x: os.path.getmtime(os.path.join(results_dir, x)))
            correlation_files.append(os.path.join(results_dir, latest_file))
    
    if not correlation_files:
        print("未找到相关性分析结果文件")
        print("请确保已运行correlation_analyzer.py生成相关性分析结果")
        return
    
    # 使用最新的文件
    latest_file = correlation_files[0]
    print(f"使用相关性分析文件: {latest_file}")
    
    # 创建整理器并运行
    sorter = CorrelationSorter(latest_file)
    results = sorter.run_organization()
    
    if results:
        print(f"\n🎯 使用建议:")
        print(f"1. 查看 parameter_correlation_summary_*.csv 了解每个参数的相关性概况")
        print(f"2. 查看 top_15_correlations_by_parameter_*.csv 了解每个参数的主要关联")
        print(f"3. 查看 parameter_centrality_analysis_*.csv 了解参数在网络中的重要性")
        print(f"4. 查看 parameter_correlations_*/ 目录下的单个参数详细报告")

if __name__ == "__main__":
    main()
