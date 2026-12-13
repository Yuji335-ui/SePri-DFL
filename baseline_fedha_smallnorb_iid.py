import time
import Server

import numpy as np
from scipy import linalg as LA

import math
import tensorflow.keras as keras
from tool import show_accuracy
from habls import broadnet_enhmap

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
    print(2)
    x_train, y_train, x_test, y_test = get_Dataset()
    traindata = x_train
    trainlabel = y_train
    testdata = x_test
    testlabel = y_test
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

    # 共同的测试集（取10000行）
    testdata = testdata[0:10000]
    testlabel = testlabel[0:10000]

    # 重新分配数据给12个客户端（每组2个）
    # 总共有60000个训练样本，分配如下：
    # 每个客户端：1000个训练样本
    # 额外数据：每个客户端500*2=1000个增量学习样本
    # 公共数据：2000个样本

    # 第1组客户端（客户端0-1）
    for i in range(0, 2):  # 每组2个客户端
        clienttraindata1 = traindata[1000 * i:1000 * (i + 1)]
        clienttrainlabel1 = trainlabel[1000 * i:1000 * (i + 1)]
        clienttraindatas1[i] = clienttraindata1
        clienttrainlabels1[i] = clienttrainlabel1

    # 第1组的额外数据
    for j in range(2, 4):  # 每个客户端分配2个额外数据块
        extratraindata1 = traindata[100 * (j + 10):100 * (j + 11)]  # 从不同位置取数据
        extratrainlabel1 = trainlabel[100 * (j + 10):100 * (j + 11)]
        extratraindatas1[j] = extratraindata1
        extratrainlabels1[j] = extratrainlabel1

    # 第2组客户端（客户端2-3）
    for i in range(2, 4):
        clienttraindata2 = traindata[1000 * i:1000 * (i + 1)]
        clienttrainlabel2 = trainlabel[1000 * i:1000 * (i + 1)]
        clienttraindatas2[i - 2] = clienttraindata2  # 重新索引为0-1
        clienttrainlabels2[i - 2] = clienttrainlabel2

    # 第2组的额外数据
    for j in range(2, 4):
        extratraindata2 = traindata[100 * (j + 20):100 * (j + 21)]
        extratrainlabel2 = trainlabel[100 * (j + 20):100 * (j + 21)]
        extratraindatas2[j] = extratraindata2
        extratrainlabels2[j] = extratrainlabel2

    # 第3组客户端（客户端4-5）
    for i in range(4, 6):
        clienttraindata3 = traindata[1000 * i:1000 * (i + 1)]
        clienttrainlabel3 = trainlabel[1000 * i:1000 * (i + 1)]
        clienttraindatas3[i - 4] = clienttraindata3  # 重新索引为0-1
        clienttrainlabels3[i - 4] = clienttrainlabel3

    # 第3组的额外数据
    for j in range(2, 4):
        extratraindata3 = traindata[100 * (j + 30):100 * (j + 31)]
        extratrainlabel3 = trainlabel[100 * (j + 30):100 * (j + 31)]
        extratraindatas3[j] = extratraindata3
        extratrainlabels3[j] = extratrainlabel3

    # 第4组客户端（客户端6-7）
    for i in range(6, 8):
        clienttraindata4 = traindata[1000 * i:1000 * (i + 1)]
        clienttrainlabel4 = trainlabel[1000 * i:1000 * (i + 1)]
        clienttraindatas4[i - 6] = clienttraindata4  # 重新索引为0-1
        clienttrainlabels4[i - 6] = clienttrainlabel4

    # 第4组的额外数据
    for j in range(2, 4):
        extratraindata4 = traindata[100 * (j + 40):100 * (j + 41)]
        extratrainlabel4 = trainlabel[100 * (j + 40):100 * (j + 41)]
        extratraindatas4[j] = extratraindata4
        extratrainlabels4[j] = extratrainlabel4

    # 第5组客户端（客户端8-9）
    for i in range(8, 10):
        clienttraindata5 = traindata[1000 * i:1000 * (i + 1)]
        clienttrainlabel5 = trainlabel[1000 * i:1000 * (i + 1)]
        clienttraindatas5[i - 8] = clienttraindata5  # 重新索引为0-1
        clienttrainlabels5[i - 8] = clienttrainlabel5

    # 第5组的额外数据
    for j in range(2, 4):
        extratraindata5 = traindata[100 * (j + 50):100 * (j + 51)]
        extratrainlabel5 = trainlabel[100 * (j + 50):100 * (j + 51)]
        extratraindatas5[j] = extratraindata5
        extratrainlabels5[j] = extratrainlabel5

    # 第6组客户端（客户端10-11）
    for i in range(10, 12):
        clienttraindata6 = traindata[1000 * i:1000 * (i + 1)]
        clienttrainlabel6 = trainlabel[1000 * i:1000 * (i + 1)]
        clienttraindatas6[i - 10] = clienttraindata6  # 重新索引为0-1
        clienttrainlabels6[i - 10] = clienttrainlabel6

    # 第6组的额外数据
    for j in range(2, 4):
        extratraindata6 = traindata[100 * (j + 60):100 * (j + 61)]
        extratrainlabel6 = trainlabel[100 * (j + 60):100 * (j + 61)]
        extratraindatas6[j] = extratraindata6
        extratrainlabels6[j] = extratrainlabel6

    # 公共数据（最后2000个样本）
    publicdata = traindata[-2000:]
    publiclabel = trainlabel[-2000:]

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
        j = 2  # 额外数据起始索引
        t = 0

        while t < epoche:
            clients1[i].incremental_input(extraindata, extratraindatas1.get(j), extratrainlabels1.get(j))
            extraindata = np.row_stack((extraindata, extratraindatas1.get(j)))
            j += 1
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
        j = 2
        t = 0

        while t < epoche:
            clients2[i].incremental_input(extraindata, extratraindatas2.get(j), extratrainlabels2.get(j))
            extraindata = np.row_stack((extraindata, extratraindatas2.get(j)))
            j += 1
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
        j = 2
        t = 0

        while t < epoche:
            clients3[i].incremental_input(extraindata, extratraindatas3.get(j), extratrainlabels3.get(j))
            extraindata = np.row_stack((extraindata, extratraindatas3.get(j)))
            j += 1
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
        j = 2
        t = 0

        while t < epoche:
            clients4[i].incremental_input(extraindata, extratraindatas4.get(j), extratrainlabels4.get(j))
            extraindata = np.row_stack((extraindata, extratraindatas4.get(j)))
            j += 1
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
        j = 2
        t = 0

        while t < epoche:
            clients5[i].incremental_input(extraindata, extratraindatas5.get(j), extratrainlabels5.get(j))
            extraindata = np.row_stack((extraindata, extratraindatas5.get(j)))
            j += 1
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
        j = 2
        t = 0

        while t < epoche:
            clients6[i].incremental_input(extraindata, extratraindatas6.get(j), extratrainlabels6.get(j))
            extraindata = np.row_stack((extraindata, extratraindatas6.get(j)))
            j += 1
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
    we1 = np.sqrt(maptimes1 * batchsize1 + enhancetimes1 * enhancetimes1)
    we2 = np.sqrt(maptimes2 * batchsize2 + enhancetimes2 * enhancetimes2)
    we3 = np.sqrt(maptimes3 * batchsize3 + enhancetimes3 * enhancetimes3)
    we4 = np.sqrt(maptimes4 * batchsize4 + enhancetimes4 * enhancetimes4)
    we5 = np.sqrt(maptimes5 * batchsize5 + enhancetimes5 * enhancetimes5)
    we6 = np.sqrt(maptimes6 * batchsize6 + enhancetimes6 * enhancetimes6)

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