import pandas as pd

# 读取feature_statistics文件
df = pd.read_csv('/home/dke3508/code/my_tobacco/实时参数分析结果/feature_statistics_20250724_100535.csv', index_col=0)

# 获取variance行的数据
variance_row = df.loc['variance']

# 转换为Series并排序（从大到小）
variance_sorted = variance_row.sort_values(ascending=False)

# 创建参数名称列表
parameter_names = variance_sorted.index.tolist()

# 保存为简单的文本文件，每行一个参数名和方差值
output_file = '/home/dke3508/code/my_tobacco/参数方差排序_从大到小.txt'
with open(output_file, 'w', encoding='utf-8') as f:
    for i, param in enumerate(parameter_names, 1):
        variance_value = variance_sorted[param]
        f.write(f"{i}. {param} (方差: {variance_value:.2e})\n")

print(f"参数方差排序文件已生成: {output_file}")
print(f"共 {len(parameter_names)} 个参数")
print("\nTop 10 方差最大的参数:")
for i, param in enumerate(parameter_names[:10], 1):
    variance_value = variance_sorted[param]
    print(f"{i:2d}. {param:<30} (方差: {variance_value:.2e})")
