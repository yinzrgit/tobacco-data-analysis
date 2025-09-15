#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化版SE机器速度过滤脚本
快速过滤掉SE机器速度为0的数据
"""

import pandas as pd
import os
from datetime import datetime

def filter_se_speed_zero(input_file, output_file=None):
    """
    过滤掉SE机器速度为0的数据
    
    Args:
        input_file: 输入CSV文件路径
        output_file: 输出文件路径，如果为None则自动生成
    
    Returns:
        str: 输出文件路径
    """
    print(f"正在处理文件: {input_file}")
    
    # 加载数据
    df = pd.read_csv(input_file)
    print(f"原始数据: {len(df):,} 行")
    
    # 检查SE机器速度列
    if 'SE机器速度' not in df.columns:
        raise ValueError("数据中未找到 'SE机器速度' 列")
    
    # 统计速度为0的数据
    zero_count = (df['SE机器速度'] == 0).sum()
    print(f"SE机器速度为0的数据: {zero_count:,} 行 ({zero_count/len(df)*100:.2f}%)")
    
    # 过滤数据
    filtered_df = df[df['SE机器速度'] != 0].copy()
    print(f"过滤后数据: {len(filtered_df):,} 行 ({len(filtered_df)/len(df)*100:.2f}%)")
    
    # 生成输出文件名
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_dir = os.path.dirname(input_file)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(output_dir, f"{base_name}_no_zero_speed_{timestamp}.csv")
    
    # 保存结果
    filtered_df.to_csv(output_file, index=False, encoding='utf-8')
    file_size = os.path.getsize(output_file) / (1024 * 1024)
    print(f"结果已保存: {output_file} ({file_size:.2f} MB)")
    
    return output_file

def main():
    """主函数 - 快速过滤"""
    input_file = "/home/dke3508/code/my_tobacco/merged_results/merged_all_features_20250723_103134.csv"
    
    try:
        output_file = filter_se_speed_zero(input_file)
        print(f"\n✅ 过滤完成！输出文件: {output_file}")
    except Exception as e:
        print(f"❌ 处理失败: {str(e)}")

if __name__ == "__main__":
    main()
