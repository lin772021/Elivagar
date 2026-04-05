# 导入 datetime 类，用于创建和处理日期对象
from datetime import datetime

# 导入 os 模块，用于处理文件路径拼接
import os

# 导入 pickle 模块，并简写为 pkl
# pickle 用于读取 Python 序列化后的二进制文件
import pickle as pkl

# 导入 pprint，用于更美观地打印复杂数据结构
# 这段代码里实际上没有使用到
from pprint import pprint

# 导入 json 模块，用于将 Python 数据保存为 JSON 文件
import json


# 定义设备属性文件所在的文件夹路径
# 这里表示当前目录下的 ./device_properties/ibm/ibm_fez 文件夹
device_properties_folder = './device_properties/ibm/ibm_fez'


def default_serializer(obj):
  if isinstance(obj, datetime):
      return obj.isoformat()  # 把时间转成字符串
  raise TypeError(f"Type {type(obj)} not serializable")



# 创建一个日期对象，表示 2025 年 10 月 19 日
# 后续会用这个日期来生成文件名
date = datetime(2026, 3, 1)


# 根据日期拼接出 .data 文件的完整路径
# 例如会得到：
# ./device_properties/ibm/ibm_fez/ibm_fez_2025-10-19.data
filename = os.path.join(
    device_properties_folder,
    f'ibm_fez_{date.strftime("%Y-%m-%d")}.data'
)


# 以二进制只读模式打开 .data 文件
# 因为 pickle 文件是二进制格式，所以要用 'rb'
with open(filename, 'rb') as f:

    # 从 .data 文件中反序列化读取内容
    # 假设这个文件里存的是两个对象：dev_properties 和 config
    dev_properties, config = pkl.load(f)

    # 将 dev_properties 对象转换成普通字典
    # 便于后续保存为 JSON
    props_dict = dev_properties.to_dict()

    # 将 config 对象转换成普通字典
    # 同样是为了便于后续写入 JSON
    conf_dict = config.to_dict()


# 构造要保存的 JSON 文件路径
# 例如会得到：
# ./device_properties/ibm/ibm_fez/ibm_fez_2025-10-19.json
save_path = os.path.join(
    device_properties_folder,
    f'ibm_fez_{date.strftime("%Y-%m-%d")}.json'
)


# 以文本写入模式打开 JSON 文件
# 如果文件不存在会自动创建，如果存在会覆盖原内容
with open(save_path, 'w') as f:

    # 将 (props_dict, conf_dict) 这个元组写入 JSON 文件
    # default=default_serializer 表示：如果遇到 JSON 不能直接处理的对象，
    # 就交给 default_serializer 函数去转换
    # indent=2 表示输出格式缩进 2 个空格，便于阅读
    json.dump((props_dict, conf_dict), f, default=default_serializer, indent=2)