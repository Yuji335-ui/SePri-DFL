import Server

from tool import show_accuracy,dirichlet_split_noniid
from bls import broadnet_enhmap
import tensorflow.keras as keras
import random
import numpy as np
maptimes = 30
enhancetimes = 30
batchsize = 100
num = 12
batchnum = 2#(n-f)
reg=1#正则化，1为没有正则化
alfa = 0.1
pri = 0.5
fun = 'leaky'
if __name__ == '__main__':
    (traindata, trainlabel), (testdata, testlabel) = keras.datasets.mnist.load_data()  # 加载数据集
    traindata = traindata.reshape(traindata.shape[0], 28 * 28).astype('float64') / 255
    testdata = testdata.reshape(testdata.shape[0], 28 * 28).astype('float64') / 255
    clienttraindatas = {}
    clienttrainlabels = {}
    # 共同的测试集
    testdata = testdata[0:10000]  # 取测试集里10000行
    testlabel = testlabel[0:10000]
    DIRICHLET_ALPHA = 0.3
    client_idcs = dirichlet_split_noniid(trainlabel, alpha=DIRICHLET_ALPHA, n_clients=num)
    # 为六个客户端分配数据，每个客户端分配1000个
    for i in range(num):
        clienttraindata = np.array([traindata[idc] for idc in client_idcs[i]])
        clienttrainlabel = np.array([trainlabel[idc] for idc in client_idcs[i]])

        clienttraindatas[i] = clienttraindata
        clienttrainlabels[i] = clienttrainlabel
    print(1)
    # 本地客户端的权重集合
    localBeta = []
    # 客户端BLS的集合
    clients = []
    # 每个客户端的BLS
    for i in range(num):
        bls = broadnet_enhmap(maptimes=maptimes,
                              enhencetimes=enhancetimes,
                              traintimes=0,
                              map_function=fun,
                              enhence_function=fun,
                              batchsize=batchsize,
                              acc=1,
                              mapstep=100,
                              enhencestep=10,
                              reg=reg)
        clients.append(bls)

# ##设置拜占庭部分
#     badnum = 0.5
#
#     max_num = max(int(badnum * num), 1)  # 计算拜占庭数量
#     # 每个客户端训练本地权重
#     tmp_idx = [i for i in range(num)]  # 客户端数量列表
#     compromised_idxs = random.sample(tmp_idx, max_num)  # sample(seq, n) 从序列seq中选择n个随机且独立的元素；
#     print(compromised_idxs)

    # for i in compromised_idxs:
    #     labels = clienttrainlabels[i]  # 获取该客户端的训练标签
    #
    #     # 计算 50% 需要翻转的样本索引
    #     flip_count = int(len(labels) * 1)
    #     flip_indices = np.random.choice(len(labels), flip_count, replace=False)
    #
    #     for idx in flip_indices:
    #         current_label = labels[idx]
    #         # **方式 1: 随机翻转为一个错误类别**
    #         # new_label = random.choice([l for l in range(10) if l != current_label])
    #
    #         # **方式 2: 固定翻转策略 (可选，注释掉上面的方式)**
    #         new_label = (current_label + 1) % 10  # 把标签+1（mod 10）
    #
    #         labels[idx] = new_label
    #
    #     clienttrainlabels[i] = labels  # 更新该客户端的训练标签
    #     print(f"客户端 {i} 的 {flip_count} 个标签已翻转")

    # 每个客户端训练本地权重
    for i in range(num):
        print("第", i, "个客户端训练")
        clients[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
        # 将本地权重添加到集合中
        # if i in compromised_idxs:
        #     np.random.seed()
        #     badi = np.random.normal(0, 0.2, clients[i].W.shape)
        #     clients[i].W += badi
        localBeta.append(clients[i].W)  # 获得了每个客户端的更新权值（用于提交聚合）

    # 测试每个客户端对测试集的准确率
    for i in range(num):
        predictlabel = clients[i].predict(testdata)
        print("---第" + str(i + 1) + "个客户端测试集准确率---")
        print(show_accuracy(predictlabel, testlabel))

    # 将六个客户端权重聚合
    globalBeta = Server.serverAggregation(localBeta)

    # 六个客户端聚合后的准确率
    bls = broadnet_enhmap(maptimes=maptimes,  #############含义是挑一个客户端测试新一轮的精度吗
                          enhencetimes=enhancetimes,
                          traintimes=0,
                          map_function=fun,
                          enhence_function=fun,
                          batchsize=batchsize,
                          acc=1,
                          mapstep=100,
                          enhencestep=10,
                          reg=reg)

    bls.fit(clienttraindatas.get(0), clienttrainlabels.get(0))  # get 为获取字典内对应标签的值
    bls.W = globalBeta
    predictlabel = bls.predict(testdata)
    print("---聚合后测试集准确率---")
    print(show_accuracy(predictlabel, testlabel))









