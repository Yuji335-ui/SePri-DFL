import time
import Server
import numpy as np
from tool import show_accuracy
from habls import broadnet_enhmap
import math
import tensorflow.keras as keras


# 定义狄利克雷分布划分函数
def dirichlet_split_noniid(train_labels, alpha, n_clients):
    '''
    参数为alpha的Dirichlet分布将数据索引划分为n_clients个子集
    '''
    np.random.seed(42)
    n_classes = train_labels.max() + 1
    # (n_classes, n_clients)的类别标签分布矩阵，记录每个client占有每个类别的比例
    label_distribution = np.random.dirichlet([alpha] * n_clients, n_classes)

    # 记录每个类别对应的样本下标
    class_idcs = [np.argwhere(train_labels == y).flatten()
                  for y in range(n_classes)]

    # 记录N个client分别对应样本集合的索引
    client_idcs = [[] for _ in range(n_clients)]

    # 遍历每个类别
    for c, fracs in zip(class_idcs, label_distribution):
        # 计算每个客户端应该分配的数量
        splits = (np.cumsum(fracs) * len(c)).astype(int)
        # 确保最后一个分割点是数组长度
        splits = np.append(splits, len(c))
        # 分配样本索引
        for i in range(n_clients):
            start_idx = splits[i]
            end_idx = splits[i + 1]
            if start_idx < end_idx:  # 确保有数据
                client_idcs[i] += [c[start_idx:end_idx]]

    # 连接每个客户端的所有索引
    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]

    return client_idcs


# 设置超参数
maptimes = 30
enhancetimes = 30
batchsize = 100

# 定义6组不同的参数（每组2个客户端）
maptimes1 = 10
enhancetimes1 = 10
batchsize1 = 10

maptimes2 = 20
enhancetimes2 = 20
batchsize2 = 10

maptimes3 = 30
enhancetimes3 = 30
batchsize3 = 20

maptimes4 = 40
enhancetimes4 = 40
batchsize4 = 30

maptimes5 = 50
enhancetimes5 = 50
batchsize5 = 40

maptimes6 = 60
enhancetimes6 = 60
batchsize6 = 50

# 每组客户端数量（每组2个）
num1 = 2  # 组1
num2 = 2  # 组2
num3 = 2  # 组3
num4 = 2  # 组4
num5 = 2  # 组5
num6 = 2  # 组6

total_clients = num1 + num2 + num3 + num4 + num5 + num6  # 总共12个客户端

epoche = 2
acc = 0.93
c1 = 0.25
c2 = 0.75
DIRICHLET_ALPHA = 0.3  # 狄利克雷分布参数
import smallNORBpkl_loader

def get_Dataset():
    x_train, y_train, x_test, y_test = smallNORBpkl_loader.smallnorb_loader()
    # length = len(y_tr)
    # y_train = np.zeros((length, 5))
    # for i in range(length):
    #     y_train[i][int(y_tr[i])] = 1.0
    return x_train, y_train, x_test, y_test
if __name__ == '__main__':
    # 加载数据集
    x_train, y_train, x_test, y_test = get_Dataset()
    traindata = x_train
    trainlabel = y_train
    testdata = x_test
    testlabel = y_test
    print(1)
    # 公共数据（最后2000个样本）
    publicdata = traindata[-2000:]
    publiclabel = trainlabel[-2000:]

    # 剩下的数据用于客户端分配
    traindata = traindata[:-2000]
    trainlabel = trainlabel[:-2000]

    # 使用狄利克雷分布进行non-iid数据划分
    client_idcs = dirichlet_split_noniid(trainlabel, alpha=DIRICHLET_ALPHA, n_clients=total_clients + 20)  # 多分配一些用于额外数据

    # 初始化客户端数据字典
    clienttraindatas1 = {}
    clienttrainlabels1 = {}
    extratraindatas1 = {}
    extratrainlabels1 = {}

    clienttraindatas2 = {}
    clienttrainlabels2 = {}
    extratraindatas2 = {}
    extratrainlabels2 = {}

    clienttraindatas3 = {}
    clienttrainlabels3 = {}
    extratraindatas3 = {}
    extratrainlabels3 = {}

    clienttraindatas4 = {}
    clienttrainlabels4 = {}
    extratraindatas4 = {}
    extratrainlabels4 = {}

    clienttraindatas5 = {}
    clienttrainlabels5 = {}
    extratraindatas5 = {}
    extratrainlabels5 = {}

    clienttraindatas6 = {}
    clienttrainlabels6 = {}
    extratraindatas6 = {}
    extratrainlabels6 = {}

    # 为客户端分配数据
    # 第1组客户端（客户端0-1）
    for i in range(0, num1):
        clienttraindata1 = [traindata[idc] for idc in client_idcs[i]]
        clienttrainlabel1 = [trainlabel[idc] for idc in client_idcs[i]]
        clienttraindatas1[i] = np.array(clienttraindata1)
        clienttrainlabels1[i] = np.array(clienttrainlabel1)

    for j in range(num1, num1 + 8):  # 为第1组客户端分配额外数据
        extratraindata1 = [traindata[idc] for idc in client_idcs[j]]
        extratrainlabel1 = [trainlabel[idc] for idc in client_idcs[j]]
        extratraindatas1[j] = np.array(extratraindata1)
        extratrainlabels1[j] = np.array(extratrainlabel1)

    # 第2组客户端（客户端2-3）
    for i in range(num1, num1 + num2):
        clienttraindata2 = [traindata[idc] for idc in client_idcs[i]]
        clienttrainlabel2 = [trainlabel[idc] for idc in client_idcs[i]]
        clienttraindatas2[i - num1] = np.array(clienttraindata2)
        clienttrainlabels2[i - num1] = np.array(clienttrainlabel2)

    for j in range(num1 + num2, num1 + num2 + 8):
        extratraindata2 = [traindata[idc] for idc in client_idcs[j]]
        extratrainlabel2 = [trainlabel[idc] for idc in client_idcs[j]]
        extratraindatas2[j] = np.array(extratraindata2)
        extratrainlabels2[j] = np.array(extratrainlabel2)

    # 第3组客户端（客户端4-5）
    for i in range(num1 + num2, num1 + num2 + num3):
        clienttraindata3 = [traindata[idc] for idc in client_idcs[i]]
        clienttrainlabel3 = [trainlabel[idc] for idc in client_idcs[i]]
        clienttraindatas3[i - (num1 + num2)] = np.array(clienttraindata3)
        clienttrainlabels3[i - (num1 + num2)] = np.array(clienttrainlabel3)

    for j in range(num1 + num2 + num3, num1 + num2 + num3 + 8):
        extratraindata3 = [traindata[idc] for idc in client_idcs[j]]
        extratrainlabel3 = [trainlabel[idc] for idc in client_idcs[j]]
        extratraindatas3[j] = np.array(extratraindata3)
        extratrainlabels3[j] = np.array(extratrainlabel3)

    # 第4组客户端（客户端6-7）
    for i in range(num1 + num2 + num3, num1 + num2 + num3 + num4):
        clienttraindata4 = [traindata[idc] for idc in client_idcs[i]]
        clienttrainlabel4 = [trainlabel[idc] for idc in client_idcs[i]]
        clienttraindatas4[i - (num1 + num2 + num3)] = np.array(clienttraindata4)
        clienttrainlabels4[i - (num1 + num2 + num3)] = np.array(clienttrainlabel4)

    for j in range(num1 + num2 + num3 + num4, num1 + num2 + num3 + num4 + 8):
        extratraindata4 = [traindata[idc] for idc in client_idcs[j]]
        extratrainlabel4 = [trainlabel[idc] for idc in client_idcs[j]]
        extratraindatas4[j] = np.array(extratraindata4)
        extratrainlabels4[j] = np.array(extratrainlabel4)

    # 第5组客户端（客户端8-9）
    for i in range(num1 + num2 + num3 + num4, num1 + num2 + num3 + num4 + num5):
        clienttraindata5 = [traindata[idc] for idc in client_idcs[i]]
        clienttrainlabel5 = [trainlabel[idc] for idc in client_idcs[i]]
        clienttraindatas5[i - (num1 + num2 + num3 + num4)] = np.array(clienttraindata5)
        clienttrainlabels5[i - (num1 + num2 + num3 + num4)] = np.array(clienttrainlabel5)

    for j in range(num1 + num2 + num3 + num4 + num5, num1 + num2 + num3 + num4 + num5 + 8):
        extratraindata5 = [traindata[idc] for idc in client_idcs[j]]
        extratrainlabel5 = [trainlabel[idc] for idc in client_idcs[j]]
        extratraindatas5[j] = np.array(extratraindata5)
        extratrainlabels5[j] = np.array(extratrainlabel5)

    # 第6组客户端（客户端10-11）
    for i in range(num1 + num2 + num3 + num4 + num5, num1 + num2 + num3 + num4 + num5 + num6):
        clienttraindata6 = [traindata[idc] for idc in client_idcs[i]]
        clienttrainlabel6 = [trainlabel[idc] for idc in client_idcs[i]]
        clienttraindatas6[i - (num1 + num2 + num3 + num4 + num5)] = np.array(clienttraindata6)
        clienttrainlabels6[i - (num1 + num2 + num3 + num4 + num5)] = np.array(clienttrainlabel6)

    for j in range(num1 + num2 + num3 + num4 + num5 + num6, num1 + num2 + num3 + num4 + num5 + num6 + 8):
        extratraindata6 = [traindata[idc] for idc in client_idcs[j]]
        extratrainlabel6 = [trainlabel[idc] for idc in client_idcs[j]]
        extratraindatas6[j] = np.array(extratraindata6)
        extratrainlabels6[j] = np.array(extratrainlabel6)

    # 共同的测试集（取10000行）
    testdata = testdata[0:10000]
    testlabel = testlabel[0:10000]

    # 本地客户端的权重集合
    localBeta1 = []
    localBeta2 = []
    localBeta3 = []
    localBeta4 = []
    localBeta5 = []
    localBeta6 = []

    # 客户端BLS的集合
    clients1 = []
    clients2 = []
    clients3 = []
    clients4 = []
    clients5 = []
    clients6 = []

    # 存储每个客户端的最终准确率
    client_accuracies = []

    # 创建每组客户端
    for i in range(num1):
        bls1 = broadnet_enhmap(maptimes=maptimes1,
                               enhencetimes=enhancetimes1,
                               traintimes=0,
                               map_function='leaky',
                               enhence_function='leaky',
                               batchsize=batchsize1,
                               acc=1,
                               mapstep=100,
                               enhencestep=10,
                               reg=1)
        clients1.append(bls1)

    for i in range(num2):
        bls2 = broadnet_enhmap(maptimes=maptimes2,
                               enhencetimes=enhancetimes2,
                               traintimes=0,
                               map_function='leaky',
                               enhence_function='leaky',
                               batchsize=batchsize2,
                               acc=1,
                               mapstep=100,
                               enhencestep=10,
                               reg=1)
        clients2.append(bls2)

    for i in range(num3):
        bls3 = broadnet_enhmap(maptimes=maptimes3,
                               enhencetimes=enhancetimes3,
                               traintimes=0,
                               map_function='leaky',
                               enhence_function='leaky',
                               batchsize=batchsize3,
                               acc=1,
                               mapstep=100,
                               enhencestep=10,
                               reg=1)
        clients3.append(bls3)

    for i in range(num4):
        bls4 = broadnet_enhmap(maptimes=maptimes4,
                               enhencetimes=enhancetimes4,
                               traintimes=0,
                               map_function='leaky',
                               enhence_function='leaky',
                               batchsize=batchsize4,
                               acc=1,
                               mapstep=100,
                               enhencestep=10,
                               reg=1)
        clients4.append(bls4)

    for i in range(num5):
        bls5 = broadnet_enhmap(maptimes=maptimes5,
                               enhencetimes=enhancetimes5,
                               traintimes=0,
                               map_function='leaky',
                               enhence_function='leaky',
                               batchsize=batchsize5,
                               acc=1,
                               mapstep=100,
                               enhencestep=10,
                               reg=1)
        clients5.append(bls5)

    for i in range(num6):
        bls6 = broadnet_enhmap(maptimes=maptimes6,
                               enhencetimes=enhancetimes6,
                               traintimes=0,
                               map_function='leaky',
                               enhence_function='leaky',
                               batchsize=batchsize6,
                               acc=1,
                               mapstep=100,
                               enhencestep=10,
                               reg=1)
        clients6.append(bls6)

    start_time = time.time()

    # 第1组客户端训练
    print("训练第1组客户端...")
    for i in range(num1):
        clients1[i].fit(clienttraindatas1.get(i), clienttrainlabels1.get(i))
        predictsoftlabel, predictlabel = clients1[i].predict(publicdata)
        accuracy = show_accuracy(predictlabel, publiclabel)
        print(f"客户端{i + 1}初始准确率: {accuracy}")

        extraindata = clienttraindatas1.get(i)
        t = 0

        # 使用第1组客户端的额外数据
        extra_idx = num1 + i * 4  # 每个客户端使用4个额外数据块
        while t < epoche:
            if extra_idx in extratraindatas1:
                clients1[i].incremental_input(extraindata, extratraindatas1.get(extra_idx),
                                              extratrainlabels1.get(extra_idx))
                extraindata = np.row_stack((extraindata, extratraindatas1.get(extra_idx)))
                extra_idx += 1

            t += 1

            predictsoftlabel, predictlabel = clients1[i].predict(publicdata)
            accuracy = show_accuracy(predictlabel, publiclabel)
            print(f"客户端{i + 1}第{t}次增量学习后准确率: {accuracy}")

        localBeta1.append(clients1[i].W)

    # 第2组客户端训练
    print("\n训练第2组客户端...")
    for i in range(num2):
        clients2[i].fit(clienttraindatas2.get(i), clienttrainlabels2.get(i))
        predictsoftlabel, predictlabel = clients2[i].predict(publicdata)
        accuracy = show_accuracy(predictlabel, publiclabel)
        print(f"客户端{i + 3}初始准确率: {accuracy}")

        extraindata = clienttraindatas2.get(i)
        t = 0

        extra_idx = num1 + num2 + i * 4
        while t < epoche:
            if extra_idx in extratraindatas2:
                clients2[i].incremental_input(extraindata, extratraindatas2.get(extra_idx),
                                              extratrainlabels2.get(extra_idx))
                extraindata = np.row_stack((extraindata, extratraindatas2.get(extra_idx)))
                extra_idx += 1

            t += 1

            predictsoftlabel, predictlabel = clients2[i].predict(publicdata)
            accuracy = show_accuracy(predictlabel, publiclabel)
            print(f"客户端{i + 3}第{t}次增量学习后准确率: {accuracy}")

        localBeta2.append(clients2[i].W)

    # 第3组客户端训练
    print("\n训练第3组客户端...")
    for i in range(num3):
        clients3[i].fit(clienttraindatas3.get(i), clienttrainlabels3.get(i))
        predictsoftlabel, predictlabel = clients3[i].predict(publicdata)
        accuracy = show_accuracy(predictlabel, publiclabel)
        print(f"客户端{i + 5}初始准确率: {accuracy}")

        extraindata = clienttraindatas3.get(i)
        t = 0

        extra_idx = num1 + num2 + num3 + i * 4
        while t < epoche:
            if extra_idx in extratraindatas3:
                clients3[i].incremental_input(extraindata, extratraindatas3.get(extra_idx),
                                              extratrainlabels3.get(extra_idx))
                extraindata = np.row_stack((extraindata, extratraindatas3.get(extra_idx)))
                extra_idx += 1

            t += 1

            predictsoftlabel, predictlabel = clients3[i].predict(publicdata)
            accuracy = show_accuracy(predictlabel, publiclabel)
            print(f"客户端{i + 5}第{t}次增量学习后准确率: {accuracy}")

        localBeta3.append(clients3[i].W)

    # 第4组客户端训练
    print("\n训练第4组客户端...")
    for i in range(num4):
        clients4[i].fit(clienttraindatas4.get(i), clienttrainlabels4.get(i))
        predictsoftlabel, predictlabel = clients4[i].predict(publicdata)
        accuracy = show_accuracy(predictlabel, publiclabel)
        print(f"客户端{i + 7}初始准确率: {accuracy}")

        extraindata = clienttraindatas4.get(i)
        t = 0

        extra_idx = num1 + num2 + num3 + num4 + i * 4
        while t < epoche:
            if extra_idx in extratraindatas4:
                clients4[i].incremental_input(extraindata, extratraindatas4.get(extra_idx),
                                              extratrainlabels4.get(extra_idx))
                extraindata = np.row_stack((extraindata, extratraindatas4.get(extra_idx)))
                extra_idx += 1

            t += 1

            predictsoftlabel, predictlabel = clients4[i].predict(publicdata)
            accuracy = show_accuracy(predictlabel, publiclabel)
            print(f"客户端{i + 7}第{t}次增量学习后准确率: {accuracy}")

        localBeta4.append(clients4[i].W)

    # 第5组客户端训练
    print("\n训练第5组客户端...")
    for i in range(num5):
        clients5[i].fit(clienttraindatas5.get(i), clienttrainlabels5.get(i))
        predictsoftlabel, predictlabel = clients5[i].predict(publicdata)
        accuracy = show_accuracy(predictlabel, publiclabel)
        print(f"客户端{i + 9}初始准确率: {accuracy}")

        extraindata = clienttraindatas5.get(i)
        t = 0

        extra_idx = num1 + num2 + num3 + num4 + num5 + i * 4
        while t < epoche:
            if extra_idx in extratraindatas5:
                clients5[i].incremental_input(extraindata, extratraindatas5.get(extra_idx),
                                              extratrainlabels5.get(extra_idx))
                extraindata = np.row_stack((extraindata, extratraindatas5.get(extra_idx)))
                extra_idx += 1

            t += 1

            predictsoftlabel, predictlabel = clients5[i].predict(publicdata)
            accuracy = show_accuracy(predictlabel, publiclabel)
            print(f"客户端{i + 9}第{t}次增量学习后准确率: {accuracy}")

        localBeta5.append(clients5[i].W)

    # 第6组客户端训练
    print("\n训练第6组客户端...")
    for i in range(num6):
        clients6[i].fit(clienttraindatas6.get(i), clienttrainlabels6.get(i))
        predictsoftlabel, predictlabel = clients6[i].predict(publicdata)
        accuracy = show_accuracy(predictlabel, publiclabel)
        print(f"客户端{i + 11}初始准确率: {accuracy}")

        extraindata = clienttraindatas6.get(i)
        t = 0

        extra_idx = num1 + num2 + num3 + num4 + num5 + num6 + i * 4
        while t < epoche:
            if extra_idx in extratraindatas6:
                clients6[i].incremental_input(extraindata, extratraindatas6.get(extra_idx),
                                              extratrainlabels6.get(extra_idx))
                extraindata = np.row_stack((extraindata, extratraindatas6.get(extra_idx)))
                extra_idx += 1

            t += 1

            predictsoftlabel, predictlabel = clients6[i].predict(publicdata)
            accuracy = show_accuracy(predictlabel, publiclabel)
            print(f"客户端{i + 11}第{t}次增量学习后准确率: {accuracy}")

        localBeta6.append(clients6[i].W)

    # 组内聚合
    print("\n开始组内聚合...")
    global1 = Server.serverAggregation(localBeta1)
    global2 = Server.serverAggregation(localBeta2)
    global3 = Server.serverAggregation(localBeta3)
    global4 = Server.serverAggregation(localBeta4)
    global5 = Server.serverAggregation(localBeta5)
    global6 = Server.serverAggregation(localBeta6)

    # 创建BLS模型用于测试
    bls = broadnet_enhmap(maptimes=maptimes,
                          enhencetimes=enhancetimes,
                          traintimes=0,
                          map_function='leaky',
                          enhence_function='leaky',
                          batchsize=batchsize,
                          acc=1,
                          mapstep=100,
                          enhencestep=10,
                          reg=1)

    bls.fit(publicdata, publiclabel)

    # 应用聚合后的权重并预测
    bls1 = clients1[0] if clients1 else None
    bls2 = clients2[0] if clients2 else None
    bls3 = clients3[0] if clients3 else None
    bls4 = clients4[0] if clients4 else None
    bls5 = clients5[0] if clients5 else None
    bls6 = clients6[0] if clients6 else None

    if bls1:
        bls1.W = global1
        predictsoftlabel1, predictlabel1 = bls1.predict(publicdata)

    if bls2:
        bls2.W = global2
        predictsoftlabel2, predictlabel2 = bls2.predict(publicdata)

    if bls3:
        bls3.W = global3
        predictsoftlabel3, predictlabel3 = bls3.predict(publicdata)

    if bls4:
        bls4.W = global4
        predictsoftlabel4, predictlabel4 = bls4.predict(publicdata)

    if bls5:
        bls5.W = global5
        predictsoftlabel5, predictlabel5 = bls5.predict(publicdata)

    if bls6:
        bls6.W = global6
        predictsoftlabel6, predictlabel6 = bls6.predict(publicdata)

    # 计算权重
    we1 = math.sqrt(maptimes1 * batchsize1 + enhancetimes1 * enhancetimes1)
    we2 = math.sqrt(maptimes2 * batchsize2 + enhancetimes2 * enhancetimes2)
    we3 = math.sqrt(maptimes3 * batchsize3 + enhancetimes3 * enhancetimes3)
    we4 = math.sqrt(maptimes4 * batchsize4 + enhancetimes4 * enhancetimes4)
    we5 = math.sqrt(maptimes5 * batchsize5 + enhancetimes5 * enhancetimes5)
    we6 = math.sqrt(maptimes6 * batchsize6 + enhancetimes6 * enhancetimes6)

    # 计算全局软标签
    GS = (we1 * predictsoftlabel1 + we2 * predictsoftlabel2 +
          we3 * predictsoftlabel3 + we4 * predictsoftlabel4 +
          we5 * predictsoftlabel5 + we6 * predictsoftlabel6) / (we1 + we2 + we3 + we4 + we5 + we6)

    # 更新客户端权重
    if bls1:
        bls1.fitRes(publicdata, GS)
        W11 = bls1.W

    if bls2:
        bls2.fitRes(publicdata, GS)
        W22 = bls2.W

    if bls3:
        bls3.fitRes(publicdata, GS)
        W33 = bls3.W

    if bls4:
        bls4.fitRes(publicdata, GS)
        W44 = bls4.W

    if bls5:
        bls5.fitRes(publicdata, GS)
        W55 = bls5.W

    if bls6:
        bls6.fitRes(publicdata, GS)
        W66 = bls6.W

    # 更新所有客户端的权重
    for i in range(num1):
        clients1[i].W = c1 * clients1[i].W + c2 * W11

    for i in range(num2):
        clients2[i].W = c1 * clients2[i].W + c2 * W22

    for i in range(num3):
        clients3[i].W = c1 * clients3[i].W + c2 * W33

    for i in range(num4):
        clients4[i].W = c1 * clients4[i].W + c2 * W44

    for i in range(num5):
        clients5[i].W = c1 * clients5[i].W + c2 * W55

    for i in range(num6):
        clients6[i].W = c1 * clients6[i].W + c2 * W66

    # 测试每个客户端在测试集上的准确率
    print("\n" + "=" * 50)
    print("各客户端在测试集上的最终准确率:")
    print("=" * 50)

    client_idx = 1
    total_accuracy = 0.0

    # 第1组客户端测试
    for i in range(num1):
        predictsoftlabel, predictlabel = clients1[i].predict(testdata)
        accuracy = show_accuracy(predictlabel, testlabel)
        client_accuracies.append(accuracy)
        print(f"客户端{client_idx}: {accuracy:.4f}")
        total_accuracy += accuracy
        client_idx += 1

    # 第2组客户端测试
    for i in range(num2):
        predictsoftlabel, predictlabel = clients2[i].predict(testdata)
        accuracy = show_accuracy(predictlabel, testlabel)
        client_accuracies.append(accuracy)
        print(f"客户端{client_idx}: {accuracy:.4f}")
        total_accuracy += accuracy
        client_idx += 1

    # 第3组客户端测试
    for i in range(num3):
        predictsoftlabel, predictlabel = clients3[i].predict(testdata)
        accuracy = show_accuracy(predictlabel, testlabel)
        client_accuracies.append(accuracy)
        print(f"客户端{client_idx}: {accuracy:.4f}")
        total_accuracy += accuracy
        client_idx += 1

    # 第4组客户端测试
    for i in range(num4):
        predictsoftlabel, predictlabel = clients4[i].predict(testdata)
        accuracy = show_accuracy(predictlabel, testlabel)
        client_accuracies.append(accuracy)
        print(f"客户端{client_idx}: {accuracy:.4f}")
        total_accuracy += accuracy
        client_idx += 1

    # 第5组客户端测试
    for i in range(num5):
        predictsoftlabel, predictlabel = clients5[i].predict(testdata)
        accuracy = show_accuracy(predictlabel, testlabel)
        client_accuracies.append(accuracy)
        print(f"客户端{client_idx}: {accuracy:.4f}")
        total_accuracy += accuracy
        client_idx += 1

    # 第6组客户端测试
    for i in range(num6):
        predictsoftlabel, predictlabel = clients6[i].predict(testdata)
        accuracy = show_accuracy(predictlabel, testlabel)
        client_accuracies.append(accuracy)
        print(f"客户端{client_idx}: {accuracy:.4f}")
        total_accuracy += accuracy
        client_idx += 1

    # 计算平均准确率
    avg_accuracy = total_accuracy / total_clients

    print("\n" + "=" * 50)
    print(f"平均准确率: {avg_accuracy:.4f}")
    print("=" * 50)

    # 输出统计信息
    print("\n统计信息:")
    print(f"客户端总数: {total_clients}")
    print(f"最高准确率: {max(client_accuracies):.4f}")
    print(f"最低准确率: {min(client_accuracies):.4f}")
    print(f"准确率标准差: {np.std(client_accuracies):.4f}")

    end_time = time.time()
    total_time = end_time - start_time
    print(f"\n总运行时间: {total_time:.2f}秒")