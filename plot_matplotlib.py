import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 数据
labels = ['向量编码+检索', '生成阶段']
sizes = [1, 99]  # 耗时占比
colors = ['#FF9800', '#F44336']
explode = (0.1, 0)  # 突出显示小占比部分

# 绘图（饼图）
fig, ax = plt.subplots(figsize=(8, 6))
ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
       shadow=True, startangle=90, textprops={'fontsize': 12})
ax.axis('equal')  # 保证饼图为正圆形

# 配置标题
ax.set_title('图4.2 端到端响应时间分布', fontsize=14)

# 保存图表
plt.tight_layout()
plt.savefig('图4.2 响应时间分布.png', dpi=300)
plt.show()