from qiskit_ibm_runtime import QiskitRuntimeService
from pprint import pprint
import pickle as pkl
import datetime
import os

QiskitRuntimeService.save_account("lD1NYFkYTHxlfZWpaarqsDdDqF8g_XPELBIPqyhyxbJV",
                                  instance="crn:v1:bluemix:public:quantum-computing:us-east:a/32ec16c670dc4ffb8ef5f699aaae3b8c:c0e1482d-384d-4f5e-96ba-f5ab796b611c::",
                                  overwrite=True,
                                  proxies={
                                      "urls": {
                                          "https": "http://127.0.0.1:7897",
                                          "http": "http://127.0.0.1:7897",
                                      }
                                  },
                                 )

service = QiskitRuntimeService()

# 只获取 ibm_fez 设备
backend = service.backend("ibm_fez")

print(
    f"Name: {backend.name}\n"
    f"Version: {backend.version}\n"
    f"No. of qubits: {backend.num_qubits}\n"
)

# 获取设备配置
config = backend.configuration()

# 创建保存设备属性的文件夹
device_properties_folder = f'./device_properties/ibm/{backend.name}'
if not os.path.exists(device_properties_folder):
    os.makedirs(device_properties_folder)

# 设置日期范围
startdate = datetime.datetime(2025, 12, 21)
enddate = datetime.datetime(2025, 12, 31)

# 按日期逐天拉取并保存噪声数据
date = startdate
while date <= enddate:
    properties = backend.properties(datetime=date)

    pkl.dump(
        (properties, config),
        open(
            os.path.join(
                device_properties_folder,
                f'{backend.name}_{date.strftime("%Y-%m-%d")}.data'
            ),
            'wb'
        )
    )

    print('Device properties saved for date:', date.strftime("%Y-%m-%d"))
    date += datetime.timedelta(days=1)