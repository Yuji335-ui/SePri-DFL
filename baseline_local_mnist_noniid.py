import Server

from tool import show_accuracy,dirichlet_split_noniid
from bls import broadnet_enhmap
import tensorflow.keras as keras
import numpy as np
maptimes = 10
enhancetimes = 10
batchsize = 10
num = 12

map2=10
en2=10
bat2=20

map3 = 30
en3=40
bat3=40

map4 = 40
en4=40
bat4=60

map5 =40
en5=40
bat5=100

map6 = 50
en6=50
bat6=100
reg = 1
fun = 'leaky'
def dirichlet_split_noniid_adjusted(train_labels, alpha, n_clients,se):
    """
    根据 Dirichlet 分布将数据划分为两部分（可调整不均匀性）。
    :param train_labels: 数据的标签
    :param alpha: Dirichlet 分布参数，控制不均匀性
    :param n_clients: 划分的部分数（默认为 2）
    :return: 每部分数据的索引列表
    """
    np.random.seed(se)  # 固定随机种子
    n_classes = train_labels.max() + 1
    label_distribution = np.random.dirichlet([alpha] * n_clients, n_classes)  # 类别分布
    class_idcs = [np.argwhere(train_labels == y).flatten() for y in range(n_classes)]

    client_idcs = [[] for _ in range(n_clients)]
    for c, fracs in zip(class_idcs, label_distribution):  # 对每个类别进行划分
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1] * len(c)).astype(int))):
            client_idcs[i].append(idcs)
    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]
    return client_idcs
if __name__ == '__main__':
    (traindata, trainlabel1), (testdata, testlabel) = keras.datasets.mnist.load_data()  # 加载数据集
    traindata1 = traindata.reshape(traindata.shape[0], 28 * 28).astype('float64') / 255
    testdata = testdata.reshape(testdata.shape[0], 28 * 28).astype('float64') / 255
    clienttraindatas = {}
    clienttrainlabels = {}
    traindata = traindata1[0:30000]
    trainlabel = trainlabel1[0:30000]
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
    print(3)
    # 本地客户端的权重集合
    localBeta = []
    # 客户端BLS的集合
    clients = []
    clients2 = []
    clients3 = []
    clients4 = []
    clients5 = []
    clients6 = []
    # 每个客户端的BLS
    # 第一组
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
    # 第二组
    for i in range(num):
        bls = broadnet_enhmap(maptimes=map2,
                              enhencetimes=en2,
                              traintimes=0,
                              map_function=fun,
                              enhence_function=fun,
                              batchsize=bat2,
                              acc=1,
                              mapstep=100,
                              enhencestep=10,
                              reg=reg)
        clients2.append(bls)
    # 每个客户端的BLS
    for i in range(num):
        bls = broadnet_enhmap(maptimes=map3,
                              enhencetimes=en3,
                              traintimes=0,
                              map_function=fun,
                              enhence_function=fun,
                              batchsize=bat3,
                              acc=1,
                              mapstep=100,
                              enhencestep=10,
                              reg=reg)
        clients3.append(bls)
    for i in range(num):
        bls = broadnet_enhmap(maptimes=map4,
                              enhencetimes=en4,
                              traintimes=0,
                              map_function=fun,
                              enhence_function=fun,
                              batchsize=bat4,
                              acc=1,
                              mapstep=100,
                              enhencestep=10,
                              reg=reg)
        clients4.append(bls)
    for i in range(num):
        bls = broadnet_enhmap(maptimes=map5,
                              enhencetimes=en5,
                              traintimes=0,
                              map_function=fun,
                              enhence_function=fun,
                              batchsize=bat5,
                              acc=1,
                              mapstep=100,
                              enhencestep=10,
                              reg=reg)
        clients5.append(bls)
    for i in range(num):
        bls = broadnet_enhmap(maptimes=map6,
                              enhencetimes=en6,
                              traintimes=0,
                              map_function=fun,
                              enhence_function=fun,
                              batchsize=bat6,
                              acc=1,
                              mapstep=100,
                              enhencestep=10,
                              reg=reg)
        clients6.append(bls)
    # 每个客户端训练本地权重
    for i in range(num):
        print("第", i, "个客户端训练")
        if (i == 0 or i == 1):
            clients[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
        elif (i == 2 or i == 3):
            clients2[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
            clients[i] = clients2[i]
        elif (i == 5 or i == 4):
            clients3[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
            clients[i] = clients3[i]
        elif (i == 6 or i == 7):
            clients4[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
            clients[i] = clients4[i]
            print(i)
        elif (i == 8 or i == 9):
            clients5[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
            clients[i] = clients5[i]
        elif (i == 10 or i == 11):
            clients6[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
            clients[i] = clients6[i]
            # 将本地权重添加到集合中
        localBeta.append(clients[i].W)  # 获得了每个客户端的更新权值（用于提交聚合）

    acc=[]
    # 测试每个客户端对测试集的准确率
    for i in range(num):
        predictlabel = clients[i].predict(testdata)
        print("---第" + str(i + 1) + "个客户端测试集准确率---")
        c=show_accuracy(predictlabel, testlabel)
        acc.append(c)
        print(show_accuracy(predictlabel, testlabel))


    print(Server.serverAggregation(acc))
