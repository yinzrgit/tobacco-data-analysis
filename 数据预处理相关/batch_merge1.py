#!/usr/bin/env python3
"""
批量合并设定参数文件夹中的所有Excel文件
"""

import os
import pandas as pd
import glob
from datetime import datetime
import sys
import subprocess

def get_excel_files(folder_path):
    """获取文件夹中所有的Excel文件，排除临时文件"""
    pattern = os.path.join(folder_path, "*.xlsx")
    all_files = glob.glob(pattern)
    
    # 过滤掉临时文件（以~$开头的文件）
    excel_files = [f for f in all_files if not os.path.basename(f).startswith('~$')]
    
    return sorted(excel_files)

def create_merge_config(file1_path, file2_path, output_path):
    """创建合并配置"""
    config_template = '''
# 自动生成的配置
config.update({{
    'file1_path': '{file1}',
    'file2_path': '{file2}',
    'output_path': '{output}',
    'match_columns': ['collectionTime'],
    'merge_type': 'inner',
    'sort_columns': ['collectionTime'],
    'time_column_file1': 'collectionTime',
    'time_column_file2': 'collectionTime'
}})
'''
    return config_template.format(file1=file1_path, file2=file2_path, output=output_path)

def update_step1_config(file1_path, file2_path, output_path):
    """更新step1.py中的配置"""
    with open('step1.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 找到配置更新的部分并替换
    start_marker = "# 修改配置以适应您的需求"
    end_marker = "try:"
    
    start_idx = content.find(start_marker)
    if start_idx == -1:
        print("错误: 找不到配置更新部分")
        return False
    
    end_idx = content.find(end_marker, start_idx)
    if end_idx == -1:
        print("错误: 找不到配置结束部分")
        return False
    
    # 构建新的配置
    new_config = f'''# 修改配置以适应您的需求
    config.update({{
        'file1_path': '{file1_path}',
        'file2_path': '{file2_path}',
        'output_path': '{output_path}',
        'match_columns': ['collectionTime'],
        'merge_type': 'inner',
        'sort_columns': ['collectionTime'],
        'time_column_file1': 'collectionTime',
        'time_column_file2': 'collectionTime'
    }})
    
    '''
    
    # 替换配置
    new_content = content[:start_idx] + new_config + content[end_idx:]
    
    # 写回文件
    with open('step1.py', 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    return True

def merge_two_files(file1_path, file2_path, output_path):
    """合并两个文件"""
    print(f"\n正在合并:")
    print(f"  文件1: {os.path.basename(file1_path)}")
    print(f"  文件2: {os.path.basename(file2_path)}")
    print(f"  输出: {output_path}")
    
    # 更新step1.py的配置
    if not update_step1_config(file1_path, file2_path, output_path):
        print("配置更新失败，跳过此次合并")
        return False
    
    # 运行step1.py
    try:
        result = subprocess.run([sys.executable, 'step1.py'], 
                              capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print(f"✓ 合并成功: {output_path}")
            return True
        else:
            print(f"✗ 合并失败:")
            print(f"错误输出: {result.stderr}")
            return False
            
    except subprocess.TimeoutExpired:
        print("✗ 合并超时（5分钟）")
        return False
    except Exception as e:
        print(f"✗ 运行出错: {str(e)}")
        return False

def merge_all_files_to_one():
    """将所有Excel文件合并成一个大的数据集，每个文件贡献一个特征列"""
    folder_path = "设定参数"
    excel_files = get_excel_files(folder_path)
    
    if len(excel_files) < 2:
        print(f"错误: 文件夹中只有 {len(excel_files)} 个Excel文件，至少需要2个文件进行合并")
        return
    
    print(f"找到 {len(excel_files)} 个Excel文件")
    print("将逐步合并所有文件，每个文件贡献一个特征列...")
    
    # 创建输出文件夹
    output_folder = "merged_results"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # 从第一个文件开始作为基础
    base_file = excel_files[0]
    remaining_files = excel_files[1:]
    
    print(f"\n基础文件: {os.path.basename(base_file)}")
    
    # 首先读取基础文件并进行初始处理
    try:
        print("正在读取基础文件...")
        df_base = pd.read_excel(base_file)
        
        # 对基础文件进行透视处理
        if 'attributeName' in df_base.columns and 'attributeValue' in df_base.columns:
            base_pivot = df_base.pivot_table(
                index=['equipmentCode', 'equipmentName', 'collectionTime'],
                columns='attributeName',
                values='attributeValue',
                aggfunc='first'
            ).reset_index()
            base_pivot.columns.name = None
            
            # 将时间列转换为datetime
            base_pivot['collectionTime'] = pd.to_datetime(base_pivot['collectionTime'])
            
            print(f"基础数据形状: {base_pivot.shape}")
            print(f"基础特征列: {[col for col in base_pivot.columns if col not in ['equipmentCode', 'equipmentName', 'collectionTime']]}")
        else:
            print("错误: 基础文件缺少必要的列")
            return
            
    except Exception as e:
        print(f"读取基础文件失败: {str(e)}")
        return
    
    # 逐个合并其他文件
    merged_df = base_pivot.copy()
    successful_merges = 0
    failed_merges = []
    
    print(f"\n开始逐步合并 {len(remaining_files)} 个文件:")
    print("=" * 80)
    
    for i, file_path in enumerate(remaining_files, 1):
        print(f"\n[{i}/{len(remaining_files)}] 正在合并: {os.path.basename(file_path)}")
        
        try:
            # 读取当前文件
            df_current = pd.read_excel(file_path)
            
            # 检查必要的列
            if 'attributeName' not in df_current.columns or 'attributeValue' not in df_current.columns:
                print(f"  ✗ 跳过: 文件缺少必要的列")
                failed_merges.append(file_path)
                continue
            
            # 对当前文件进行透视处理
            current_pivot = df_current.pivot_table(
                index=['equipmentCode', 'equipmentName', 'collectionTime'],
                columns='attributeName',
                values='attributeValue',
                aggfunc='first'
            ).reset_index()
            current_pivot.columns.name = None
            
            # 将时间列转换为datetime
            current_pivot['collectionTime'] = pd.to_datetime(current_pivot['collectionTime'])
            
            # 获取新的特征列（排除索引列）
            index_cols = ['equipmentCode', 'equipmentName', 'collectionTime']
            new_feature_cols = [col for col in current_pivot.columns if col not in index_cols]
            
            print(f"  当前文件形状: {current_pivot.shape}")
            print(f"  新增特征列: {new_feature_cols}")
            
            # 合并到主数据集
            before_shape = merged_df.shape
            merged_df = pd.merge(
                merged_df,
                current_pivot,
                on=['equipmentCode', 'equipmentName', 'collectionTime'],
                how='inner'  # 使用inner join只保留所有文件都有的时间点
            )
            
            after_shape = merged_df.shape
            print(f"  ✓ 合并成功: {before_shape} -> {after_shape}")
            successful_merges += 1
            
        except Exception as e:
            print(f"  ✗ 合并失败: {str(e)}")
            failed_merges.append(file_path)
            continue
    
    # 最终处理和保存
    print("\n" + "=" * 80)
    print("后处理和保存...")
    
    # 按时间排序
    merged_df = merged_df.sort_values('collectionTime').reset_index(drop=True)
    
    # 生成最终输出文件名
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = f"merged_all_features_{current_time}.csv"
    output_path = os.path.join(output_folder, output_name)
    
    # 保存结果
    try:
        merged_df.to_csv(output_path, index=False, encoding='utf-8')
        
        print(f"✓ 数据已保存至: {output_path}")
        print(f"\n最终数据集信息:")
        print(f"  数据形状: {merged_df.shape}")
        print(f"  时间范围: {merged_df['collectionTime'].min()} 到 {merged_df['collectionTime'].max()}")
        print(f"  特征列数: {len(merged_df.columns) - 3}")  # 减去索引列
        
        # 显示所有特征列
        feature_cols = [col for col in merged_df.columns if col not in ['equipmentCode', 'equipmentName', 'collectionTime']]
        print(f"  特征列名:")
        for i, col in enumerate(feature_cols, 1):
            print(f"    {i}. {col}")
        
        # 显示数据预览
        print(f"\n数据预览:")
        print(merged_df.head())
        
    except Exception as e:
        print(f"✗ 保存失败: {str(e)}")
        return
    
    # 输出统计信息
    print(f"\n" + "=" * 80)
    print("合并完成统计:")
    print(f"成功合并文件: {successful_merges + 1}/{len(excel_files)} (包括基础文件)")
    print(f"失败文件数: {len(failed_merges)}")
    
    if failed_merges:
        print(f"\n失败的文件:")
        for failed_file in failed_merges:
            print(f"  - {os.path.basename(failed_file)}")
    
    return output_path

def batch_merge_with_reference():
    """以第一个文件为基准，与其他所有文件进行合并"""
    folder_path = "设定参数"
    excel_files = get_excel_files(folder_path)
    
    if len(excel_files) < 2:
        print(f"错误: 文件夹中只有 {len(excel_files)} 个Excel文件，至少需要2个文件进行合并")
        return
    
    print(f"找到 {len(excel_files)} 个Excel文件")
    
    # 选择第一个文件作为基准
    reference_file = excel_files[0]
    other_files = excel_files[1:]
    
    print(f"\n基准文件: {os.path.basename(reference_file)}")
    print(f"将与其他 {len(other_files)} 个文件进行合并")
    
    # 创建输出文件夹
    output_folder = "merged_with_reference"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    successful_merges = []
    failed_merges = []
    
    print("\n开始合并:")
    print("=" * 60)
    
    for i, other_file in enumerate(other_files, 1):
        print(f"\n[{i}/{len(other_files)}] 合并:")
        
        # 生成输出文件名
        ref_name = os.path.splitext(os.path.basename(reference_file))[0]
        other_name = os.path.splitext(os.path.basename(other_file))[0]
        output_name = f"merged_{ref_name}_with_{other_name}.csv"
        output_path = os.path.join(output_folder, output_name)
        
        # 执行合并
        if merge_two_files(reference_file, other_file, output_path):
            successful_merges.append((reference_file, other_file, output_path))
        else:
            failed_merges.append((reference_file, other_file, output_path))
    
    # 输出总结
    print("\n" + "=" * 60)
    print("批量合并完成!")
    print(f"成功合并: {len(successful_merges)} 个")
    print(f"失败合并: {len(failed_merges)} 个")
    
    if successful_merges:
        print(f"\n成功的合并文件保存在: {output_folder}/")

if __name__ == "__main__":
    print("烟草数据批量合并工具")
    print("=" * 40)
    
    # 检查step1.py是否存在
    if not os.path.exists('step1.py'):
        print("错误: 找不到step1.py文件，请确保在正确的目录中运行此脚本")
        sys.exit(1)
    
    # 检查设定参数文件夹是否存在
    if not os.path.exists('设定参数'):
        print("错误: 找不到'设定参数'文件夹")
        sys.exit(1)
    
    print("请选择合并模式:")
    print("1. 全特征合并模式 - 将所有文件合并成一个大数据集，每个文件贡献一个特征列")
    print("2. 基准模式 - 以第一个文件为基准，与其他文件逐一合并（生成多个文件）")
    
    while True:
        try:
            choice = input("\n请输入选择 (1 或 2): ").strip()
            if choice == '1':
                merge_all_files_to_one()
                break
            elif choice == '2':
                batch_merge_with_reference()
                break
            else:
                print("无效选择，请输入 1 或 2")
        except KeyboardInterrupt:
            print("\n\n用户取消操作")
            sys.exit(0)
