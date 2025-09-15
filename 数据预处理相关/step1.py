import pandas as pd
import numpy as np
from datetime import datetime
import os
from typing import List, Dict, Optional

class TimeSeriesDataMerger:
    """
    时序数据集合并器
    用于将两个CSV文件根据匹配字段进行合并
    """
    
    def __init__(self, config: Dict):
        """
        初始化数据合并器
        
        Args:
            config: 配置字典，包含所有必要参数
        """
        self.config = config
        self.validate_config()
    
    def validate_config(self):
        """验证配置参数的完整性"""
        required_keys = [
            'file1_path', 'file2_path', 'output_path', 
            'match_columns', 'merge_type'
        ]
        
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"配置中缺少必要参数: {key}")
        
        # 检查文件是否存在
        if not os.path.exists(self.config['file1_path']):
            raise FileNotFoundError(f"文件1不存在: {self.config['file1_path']}")
        
        if not os.path.exists(self.config['file2_path']):
            raise FileNotFoundError(f"文件2不存在: {self.config['file2_path']}")
    
    def load_data(self) -> tuple:
        """
        加载两个文件（支持CSV和Excel格式）
        
        Returns:
            tuple: (df1, df2) 两个数据框
        """
        try:
            # 读取文件1
            file1_path = self.config['file1_path']
            
            # 检查是否为Excel临时文件
            if os.path.basename(file1_path).startswith('~$'):
                raise ValueError(f"文件1是Excel临时文件，请使用实际的Excel文件: {file1_path}")
            
            if file1_path.endswith('.xlsx') or file1_path.endswith('.xls'):
                df1 = pd.read_excel(file1_path)
            else:
                df1 = pd.read_csv(
                    file1_path,
                    encoding=self.config.get('encoding', 'utf-8')
                )
            
            # 读取文件2
            file2_path = self.config['file2_path']
            
            # 检查是否为Excel临时文件
            if os.path.basename(file2_path).startswith('~$'):
                raise ValueError(f"文件2是Excel临时文件，请使用实际的Excel文件: {file2_path}")
            
            if file2_path.endswith('.xlsx') or file2_path.endswith('.xls'):
                df2 = pd.read_excel(file2_path)
            else:
                df2 = pd.read_csv(
                    file2_path,
                    encoding=self.config.get('encoding', 'utf-8')
                )
            
            print(f"文件1加载成功，形状: {df1.shape}")
            print(f"文件1列名: {list(df1.columns)}")
            print(f"文件2加载成功，形状: {df2.shape}")
            print(f"文件2列名: {list(df2.columns)}")
            
            return df1, df2
            
        except Exception as e:
            raise Exception(f"加载数据时出错: {str(e)}")
    
    def preprocess_data(self, df1: pd.DataFrame, df2: pd.DataFrame) -> tuple:
        """
        数据预处理
        
        Args:
            df1: 第一个数据框
            df2: 第二个数据框
            
        Returns:
            tuple: 预处理后的数据框
        """
        # 处理时间列
        if 'time_column_file1' in self.config:
            time_col1 = self.config['time_column_file1']
            if time_col1 in df1.columns:
                df1[time_col1] = pd.to_datetime(df1[time_col1])
                print(f"文件1时间列 '{time_col1}' 已转换为日期格式")
            else:
                print(f"警告: 文件1中未找到时间列 '{time_col1}'")
        
        if 'time_column_file2' in self.config:
            time_col2 = self.config['time_column_file2']
            if time_col2 in df2.columns:
                df2[time_col2] = pd.to_datetime(df2[time_col2])
                print(f"文件2时间列 '{time_col2}' 已转换为日期格式")
            else:
                print(f"警告: 文件2中未找到时间列 '{time_col2}'")
        
        # 处理其他日期列
        if 'date_columns_file1' in self.config:
            for col in self.config['date_columns_file1']:
                if col in df1.columns:
                    df1[col] = pd.to_datetime(df1[col])
                    print(f"文件1日期列 '{col}' 已转换为日期格式")
        
        if 'date_columns_file2' in self.config:
            for col in self.config['date_columns_file2']:
                if col in df2.columns:
                    df2[col] = pd.to_datetime(df2[col])
                    print(f"文件2日期列 '{col}' 已转换为日期格式")
        
        # 处理缺失值
        if self.config.get('handle_missing', False):
            fill_method = self.config.get('fill_method', 'forward')
            if fill_method == 'forward':
                df1 = df1.ffill()
                df2 = df2.ffill()
            elif fill_method == 'backward':
                df1 = df1.bfill()
                df2 = df2.bfill()
            elif fill_method == 'drop':
                df1 = df1.dropna()
                df2 = df2.dropna()
        
        # 数据类型转换
        if 'dtype_conversions_file1' in self.config:
            for col, dtype in self.config['dtype_conversions_file1'].items():
                if col in df1.columns:
                    df1[col] = df1[col].astype(dtype)
        
        if 'dtype_conversions_file2' in self.config:
            for col, dtype in self.config['dtype_conversions_file2'].items():
                if col in df2.columns:
                    df2[col] = df2[col].astype(dtype)
        
        return df1, df2
    
    def merge_data(self, df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
        """
        合并两个数据框
        
        Args:
            df1: 第一个数据框
            df2: 第二个数据框
            
        Returns:
            pd.DataFrame: 合并后的数据框
        """
        try:
            # 检查匹配列是否存在
            match_cols = self.config['match_columns']
            
            for col in match_cols:
                if col not in df1.columns:
                    raise ValueError(f"匹配列 '{col}' 在文件1中不存在")
                if col not in df2.columns:
                    raise ValueError(f"匹配列 '{col}' 在文件2中不存在")
            
            # 执行合并
            merged_df = pd.merge(
                df1, df2,
                on=match_cols,
                how=self.config.get('merge_type', 'inner'),
                suffixes=self.config.get('suffixes', ('_file1', '_file2'))
            )
            
            print(f"合并完成，结果形状: {merged_df.shape}")
            
            return merged_df
            
        except Exception as e:
            raise Exception(f"合并数据时出错: {str(e)}")
    
    def postprocess_data(self, merged_df: pd.DataFrame) -> pd.DataFrame:
        """
        后处理合并后的数据
        
        Args:
            merged_df: 合并后的数据框
            
        Returns:
            pd.DataFrame: 后处理后的数据框
        """
        # 排序
        if 'sort_columns' in self.config and self.config['sort_columns'] is not None:
            sort_cols = self.config['sort_columns']
            # 检查排序列是否存在于合并后的数据中
            available_sort_cols = [col for col in sort_cols if col in merged_df.columns]
            if available_sort_cols:
                merged_df = merged_df.sort_values(
                    by=available_sort_cols,
                    ascending=self.config.get('sort_ascending', True)
                )
                print(f"数据已按 {available_sort_cols} 排序")
            else:
                print(f"警告: 排序列 {sort_cols} 在合并后的数据中不存在")
        
        # 选择特定列
        if 'output_columns' in self.config and self.config['output_columns'] is not None:
            available_cols = [col for col in self.config['output_columns'] 
                            if col in merged_df.columns]
            if available_cols:
                merged_df = merged_df[available_cols]
                print(f"已选择输出列: {available_cols}")
            else:
                print("警告: 指定的输出列都不存在，保留所有列")
        
        # 重置索引
        merged_df = merged_df.reset_index(drop=True)
        
        return merged_df
    
    def save_data(self, merged_df: pd.DataFrame):
        """
        保存合并后的数据
        
        Args:
            merged_df: 要保存的数据框
        """
        try:
            # 确保输出目录存在
            output_dir = os.path.dirname(self.config['output_path'])
            if output_dir and not os.path.exists(output_dir):
                os.makedirs(output_dir)
            
            # 保存数据
            merged_df.to_csv(
                self.config['output_path'],
                index=False,
                encoding=self.config.get('output_encoding', 'utf-8')
            )
            
            print(f"数据已保存至: {self.config['output_path']}")
            
        except Exception as e:
            raise Exception(f"保存数据时出错: {str(e)}")
    
    def run(self) -> pd.DataFrame:
        """
        执行完整的数据合并流程
        
        Returns:
            pd.DataFrame: 合并后的数据框
        """
        print("开始数据合并流程...")
        
        # 1. 加载数据
        df1, df2 = self.load_data()
        
        # 2. 预处理
        df1, df2 = self.preprocess_data(df1, df2)
        
        # 3. 合并数据
        merged_df = self.merge_data(df1, df2)
        
        # 4. 数据透视和清理（新增步骤）
        if self.config.get('enable_pivot', True):
            merged_df = self.pivot_and_clean_data(merged_df)
        
        # 5. 后处理
        merged_df = self.postprocess_data(merged_df)
        
        # 6. 保存数据
        self.save_data(merged_df)
        
        print("数据合并流程完成!")
        return merged_df
    
    def pivot_and_clean_data(self, merged_df: pd.DataFrame) -> pd.DataFrame:
        """
        将合并后的数据进行透视处理，去除重复列，将attributeName转为列名
        
        Args:
            merged_df: 合并后的数据框
            
        Returns:
            pd.DataFrame: 透视后的数据框
        """
        try:
            print("开始数据透视处理...")
            
            # 1. 先处理重复列，保留公共字段
            common_columns = ['equipmentCode', 'equipmentName', 'collectionTime']
            
            # 检查哪些列实际存在
            existing_common = [col for col in common_columns if col in merged_df.columns]
            print(f"存在的公共列: {existing_common}")
            
            # 分别处理两个文件的数据
            file1_cols = [col for col in merged_df.columns if col.endswith('_file1')] + existing_common
            file2_cols = [col for col in merged_df.columns if col.endswith('_file2')] + existing_common
            
            file1_data = merged_df[file1_cols].copy()
            file2_data = merged_df[file2_cols].copy()
            
            print(f"文件1数据形状: {file1_data.shape}")
            print(f"文件2数据形状: {file2_data.shape}")
            
            # 重命名列，去除后缀
            file1_data.columns = [col.replace('_file1', '') if col.endswith('_file1') else col for col in file1_data.columns]
            file2_data.columns = [col.replace('_file2', '') if col.endswith('_file2') else col for col in file2_data.columns]
            
            # 2. 合并两个数据集
            print("合并数据集...")
            combined_data = pd.concat([file1_data, file2_data], ignore_index=True)
            print(f"合并后数据形状: {combined_data.shape}")
            
            # 检查是否有必要的列
            if 'attributeName' not in combined_data.columns or 'attributeValue' not in combined_data.columns:
                print("警告: 缺少attributeName或attributeValue列，跳过透视处理")
                return merged_df
            
            # 3. 数据透视：将attributeName作为列名，attributeValue作为值
            print("执行数据透视...")
            pivot_df = combined_data.pivot_table(
                index=existing_common,
                columns='attributeName',
                values='attributeValue',
                aggfunc='first'  # 如果有重复值，取第一个
            ).reset_index()
            
            # 4. 扁平化列名（去除多级索引）
            pivot_df.columns.name = None
            
            # 5. 排序
            if 'collectionTime' in pivot_df.columns:
                pivot_df = pivot_df.sort_values('collectionTime').reset_index(drop=True)
            
            print(f"数据透视完成，最终形状: {pivot_df.shape}")
            print(f"最终列名: {list(pivot_df.columns)}")
            
            return pivot_df
            
        except Exception as e:
            print(f"数据透视处理出错: {str(e)}")
            print("返回原始合并数据")
            return merged_df

def create_default_config():
    """
    创建默认配置模板
    用户可以基于此模板修改参数
    """
    config = {
        # 文件路径配置
        'file1_path': 'path/to/file1.csv',  # 第一个CSV文件路径
        'file2_path': 'path/to/file2.csv',  # 第二个CSV文件路径
        'output_path': 'path/to/merged_output.csv',  # 输出文件路径
        
        # 匹配和合并配置
        'match_columns': ['timestamp', 'id'],  # 用于匹配的列名
        'merge_type': 'inner',  # 合并类型: 'inner', 'outer', 'left', 'right'
        'suffixes': ('_file1', '_file2'),  # 重复列名的后缀
        
        # 编码配置
        'encoding': 'utf-8',  # 输入文件编码
        'output_encoding': 'utf-8',  # 输出文件编码
        
        # 时间列配置
        'time_column_file1': 'collectionTime',  # 文件1的时间列名
        'time_column_file2': 'collectionTime',  # 文件2的时间列名
        'date_columns_file1': ['collectionTime'],  # 文件1需要解析为日期的列
        'date_columns_file2': ['collectionTime'],  # 文件2需要解析为日期的列
        
        # 数据预处理配置
        'handle_missing': True,  # 是否处理缺失值
        'fill_method': 'forward',  # 缺失值填充方法: 'forward', 'backward', 'drop'
        
        # 数据透视配置
        'enable_pivot': True,  # 是否启用数据透视处理
        
        # 数据类型转换
        'dtype_conversions_file1': {
            # 'column_name': 'float64'
        },
        'dtype_conversions_file2': {
            # 'column_name': 'float64'
        },
        
        # 后处理配置
        'sort_columns': None,  # 排序列，None表示不排序
        'sort_ascending': True,  # 是否升序排列
        'output_columns': None,  # 输出特定列，None表示输出所有列
    }
    
    return config


# 示例使用方法
if __name__ == "__main__":
    # 首先检查文件结构
    print("正在检查文件结构...")
    try:
        import pandas as pd
        df1 = pd.read_excel('实时参数/SE温度(B63S).xlsx')
        df2 = pd.read_excel('设定参数/SE机器速度.xlsx')
        
        print(f"文件1列名: {list(df1.columns)}")
        print(f"文件2列名: {list(df2.columns)}")
        
        # 找到共同的列
        common_cols = list(set(df1.columns) & set(df2.columns))
        print(f"共同列: {common_cols}")
        
    except Exception as e:
        print(f"检查文件时出错: {e}")
    
    # 创建配置
    config = create_default_config()
    
    # 修改配置以适应您的需求
    config.update({
        'file1_path': '实时参数/SE温度(B63S).xlsx',
        'file2_path': '实时参数/SRM平均剔除率.xlsx',
        'output_path': 'merged_results/merged_SE温度(B63S)_vs_SRM平均剔除率.csv',
        'match_columns': ['collectionTime'],
        'merge_type': 'inner',
        'sort_columns': ['collectionTime'],
        'time_column_file1': 'collectionTime',
        'time_column_file2': 'collectionTime'
    })
    
    try:
        # 创建数据合并器并运行
        merger = TimeSeriesDataMerger(config)
        result_df = merger.run()
        
        # 显示结果信息
        print(f"\n合并结果预览:")
        print(result_df.head())
        print(f"\n数据形状: {result_df.shape}")
        print(f"列名: {list(result_df.columns)}")
        
    except Exception as e:
        print(f"错误: {str(e)}")