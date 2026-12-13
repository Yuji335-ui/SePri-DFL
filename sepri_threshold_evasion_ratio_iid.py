"""SePri-DFL MNIST IID Byzantine ratio sweep with legacy threshold evasion."""

import argparse
from importlib import import_module

import Server
from scipy.special import softmax
from baseline_robust_aggregation_iid import ATTACK_SEED
from confidence_ablation import INVERSE_ENTROPY_TEMP_FACTOR
from tool import show_accuracy,dirichlet_split_noniid,calculate_true_proportions,calculate_kl_divergence,estimate_category_proportions,calculate_euclidean_distance,scale_distribution_by_data_size,calculate_manhattan_distance
import tensorflow.keras as keras
from ori import broadnet_enhmap
import numpy as np
from scipy.stats import entropy
import random
from scipy.spatial.distance import cityblock  # 曼哈顿距离的函数
from scipy.spatial.distance import euclidean
import math
maptimes = 30
enhancetimes = 30
batchsize = 100
num = 12

fun = 'leaky'
from sklearn.linear_model import Ridge
batchnum = 2#(n-f)
reg=1#正则化，1为没有正则化
alfa = 0.1
pri = 0.5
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

GAMMA = 0.5
ATTACK_CLIENT_COUNTS = (2, 4, 6)
TARGET_ACCURACY = 0.51
REDUCE_RATIO = 0.8


def aggregate_submissions(predictions, labels, compromised, stage, *, attack_reference=None):
    attack_enabled = stage == 1
    submissions = [np.asarray(scores) for scores in predictions]
    if attack_enabled:
        attack = import_module("legacy_threshold_evasion").adaptive_confidence_attack
        random_state = np.random.get_state()
        try:
            np.random.seed(ATTACK_SEED)
            for client in sorted(compromised):
                scores = submissions[client]
                submissions[client] = attack(
                    scores, scores.argmax(axis=1), labels, attack_reference,
                    target_acc=TARGET_ACCURACY, reduce_ratio=REDUCE_RATIO,
                )
        finally:
            np.random.set_state(random_state)
    accuracies = [show_accuracy(scores.argmax(axis=1), labels) for scores in submissions]
    accepted = [client for client, accuracy in enumerate(accuracies) if accuracy >= GAMMA]
    if not accepted:
        raise ValueError(f"No clients passed gamma={GAMMA} in stage {stage}")

    selected = [submissions[client] for client in accepted]
    row_stds = np.concatenate([scores.std(axis=1) for scores in selected])
    temperature = np.median(row_stds) * INVERSE_ENTROPY_TEMP_FACTOR
    if not np.isfinite(temperature) or temperature < 1e-12:
        raise ValueError(f"Invalid inverse-entropy temperature in stage {stage}")
    probabilities = [softmax(scores / temperature, axis=1) for scores in selected]
    _, weights = Server.serverAggregation_with_inverse_entropy(probabilities, return_weights=True)
    client_weights = dict(zip(accepted, weights))
    print(f"Stage {stage}: attack_enabled={attack_enabled}, gamma={GAMMA}, target_acc={TARGET_ACCURACY}, reduce_ratio={REDUCE_RATIO}, temperature={temperature:.8f}")
    print("Client  Byzantine  Public accuracy  Accepted  Weight")
    for client, accuracy in enumerate(accuracies):
        print(f"{client:>6} {str(client in compromised):>10} {accuracy:>15.2%} "
              f"{str(client in client_weights):>9} {client_weights.get(client, 0):>8.4%}")
    malicious_accepted = sum(client in compromised for client in accepted)
    malicious_weight = sum(client_weights.get(client, 0) for client in compromised)
    print(f"Malicious accepted: {malicious_accepted}/{len(compromised)}, "
          f"total weight: {malicious_weight:.4%}", flush=True)
    aggregate_scores = sum(weight * scores for weight, scores in zip(weights, selected))
    return aggregate_scores


def run_experiment(attack_client_count):
    (traindata, trainlabel), (testdata, testlabel) = keras.datasets.mnist.load_data()  # 加载数据集
    traindata = traindata.reshape(traindata.shape[0], 28 * 28).astype('float64') / 255
    testdata = testdata.reshape(testdata.shape[0], 28 * 28).astype('float64') / 255
    clienttraindatas = {}
    clienttrainlabels = {}
    clienttraindatasBB={}
    clienttrainlabelsBB={}
    alltrainData = {}
    alltrainLabel = {}
    clientSoftlabel = {}

    # 共同的测试集
    testdata = testdata[0:10000]  # 取测试集里10000行
    testlabel = testlabel[0:10000]
    softtest = keras.utils.to_categorical(testlabel, 10)#用来计算残差
    pubtrain = traindata[31000:41000]#公共数据集验证区
    pubtest = trainlabel[31000:41000]#公用数据集验证区
    pubKy = traindata[41000:50000]#公共数据集可用区
    pubKytest = trainlabel[41000:50000]#公共数据集可用区


    # 为六个客户端分配数据，每个客户端分配1000个
    for i in range(num):
            clienttraindata = traindata[2000 * i:2000 * (i + 1)]
            clienttrainlabel = trainlabel[2000 * i:2000 * (i + 1)]
            alltrainData[i]=clienttraindata
            alltrainLabel[i]=clienttrainlabel
            # 使用 Dirichlet 分布划分数据
            indices = dirichlet_split_noniid_adjusted(clienttrainlabel, alpha=0.3, n_clients=2,se=i)
            part1_indices = indices[0]  # 第一部分的索引
            part2_indices = indices[1]  # 第二部分的索引（备用）
            clienttraindatas[i] = clienttraindata[part1_indices]
            clienttrainlabels[i] = clienttrainlabel[part1_indices]
            clienttraindatasBB[i]=clienttraindata[part2_indices]
            clienttrainlabelsBB[i] = clienttrainlabel[part2_indices]

            clientSoftlabel[i] = keras.utils.to_categorical(clienttrainlabel, 10)#用来计算残差
            # 打印客户端的划分信息
            print(f"客户端 {i + 1}:")
            print(f"  第一部分数据大小: {len(part1_indices)}")
            print(f"  第二部分数据大小: {len(part2_indices)}")

            # 可选：计算第一部分的标签分布
            unique, counts = np.unique(clienttrainlabels[i], return_counts=True)
            print(f"  第一部分标签分布: {dict(zip(unique, counts))}")

        # clientSoftlabel[i] = clientSoftlabel[i] * 0.8 + 0.1

    print(3)
    # client_distributions = {}
    #
    # for client_idx in range(num):  # 遍历每个客户端
    #     labels = clienttrainlabels[client_idx]  # 获取客户端的标签
    #     unique, counts = np.unique(labels, return_counts=True)  # 统计标签分布
    #     distribution = dict(zip(unique, counts))  # 转换为字典形式
    #     client_distributions[client_idx] = distribution
    #
    # # 输出每个客户端的数据分布
    # for client_idx, distribution in client_distributions.items():
    #     print(f"客户端 {client_idx + 1} 的数据分布：")
    #     for label, count in distribution.items():
    #         print(f"  类别 {label}: {count}")


    # 本地客户端的权重集合
    localBeta = []
    localSofttrain = []
    localSofttest=[]
    localHardt = []
    endtrain=[]
    endtes = []
    prePub = []
    initial_public_scores = []
    endPub =[]

    # 客户端BLS的集合
    clients = []
    clients2 = []
    clients3 = []
    clients4 = []
    clients5 = []
    clients6 = []
    clientsRe = []
    clientsGui = []
    clientsGui2 = []
    clientsGui3 = []
    clientsGui4 = []
    clientsGui5 = []
    clientsGui6 = []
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
        clients2.append(bls)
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
        clients3.append(bls)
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
        clients4.append(bls)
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
        clients5.append(bls)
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
        clients6.append(bls)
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
        clientsGui.append(bls)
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
        clientsGui2.append(bls)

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
        clientsGui3.append(bls)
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
        clientsGui4.append(bls)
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
        clientsGui5.append(bls)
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
        clientsGui6.append(bls)


    ##设置拜占庭部分
    # Use prefixes of the same seeded client order for a paired comparison.
    attack_order = random.Random(ATTACK_SEED).sample(range(num), max(ATTACK_CLIENT_COUNTS))
    compromised_idxs = set(attack_order[:attack_client_count])
    print(f"Byzantine clients ({len(compromised_idxs)}/{num}): {sorted(compromised_idxs)}")
    allacc= []
    newData={}
    # 每个客户端训练本地权重
    for i in range(num):
        if(i==0 or i==1):
            clients[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
        elif(i==2 or i==3):
            clients2[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
            clients[i] = clients2[i]
        elif(i==5 or i==4):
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
        softpret1, hardpret = clients[i].predict(clienttraindatas.get(i))#预测训练集
        softpres1, hardpres = clients[i].predict(testdata)#预测测试集
        softPub1,  hardPub  = clients[i].predict(pubtrain)#公共数据集
        initial_public_scores.append(np.asarray(softPub1))
        print('第',i+1,'个客户端初始')
        print('训练集准确率',show_accuracy(hardpret, clienttrainlabels.get(i)))
        print('测试集准确率',show_accuracy(hardpres, testlabel))
        print('公共集准确率',show_accuracy(hardPub, pubtest))

        print("------------开始增量-------------")
        # 确定增量数据总量（本地数据量的 50%）
        local_data_size = clienttraindatas[i].shape[0]
        incremental_size = int(local_data_size * pri)

        # 动态调整不同类别的增量数据比例
        local_labels = clienttrainlabels[i]
        unique, counts = np.unique(local_labels, return_counts=True)
        local_distribution = dict(zip(unique, counts))

        # 计算归一化均匀度 U
        total_samples = sum(local_distribution.values())
        probabilities = np.array([local_distribution.get(cls, 0) / total_samples for cls in range(10)])
        entropy_value = entropy(probabilities + 1e-10)  # 计算熵
        max_entropy = np.log(len(probabilities))
        uniformity = entropy_value / max_entropy  # U = H(P) / log(C)

        print("均匀程度", uniformity)
        # 动态调整偏向因子 α(U)
        alpha = 1 - uniformity  # α(U) = 1 - U
        print("偏向因子", alpha)
        # 计算类别选择权重
        epsilon = 0.00005
        inverse_weights = 1 / (probabilities + epsilon)  # 缺失类别导向权重
        inverse_weights /= inverse_weights.sum()  # 对偏向权重归一化

        combined_weights=inverse_weights

        # 按比例从公共数据中选择增量数据
        selected_indices = []
        selected_labels = []
        for cls, weight in enumerate(combined_weights):
            cls_indices = np.where(pubKytest == cls)[0]
            cls_sample_size = int(weight * incremental_size)
            if len(cls_indices) > 0:
                sampled_indices = np.random.choice(cls_indices, min(cls_sample_size, len(cls_indices)), replace=False)
                selected_indices.extend(sampled_indices)
                selected_labels.extend(pubKytest[sampled_indices])

        incremental_data = pubKy[selected_indices]
        incremental_labels = np.array(selected_labels)
        print(len(incremental_data))
        newData[i]=np.row_stack((clienttraindatas[i],incremental_data))
        # 增量学习
        clients[i].incremental_input(clienttraindatas[i], incremental_data, incremental_labels)
        # 拜占庭
        # if i in compromised_idxs:
        #     np.random.seed()
        #     badi = np.random.normal(0, 0.2, clients[i].W.shape)
        #     clients[i].W += badi
        # 预测与评估
        softpret, hardpret = clients[i].predict(clienttraindatas[i])
        softpres, hardpres = clients[i].predict(testdata)
        softPub, hardPub = clients[i].predict(pubtrain)
        prePub.append(softPub)
        # 打印结果
        print(f'客户端 {i + 1} 增量后:')
        print('训练集准确率:', show_accuracy(hardpret, clienttrainlabels[i]))
        print('测试集准确率:', show_accuracy(hardpres, testlabel))
        print('公共集准确率:', show_accuracy(hardPub, pubtest))

        # 增量数据分布统计
        unique, counts = np.unique(incremental_labels, return_counts=True)
        print(f'客户端 {i + 1} 的增量数据分布:', dict(zip(unique, counts)))


    #攻击----------------------------
    # 将公共数据集按真实类别分组
    unique_classes = np.unique(pubtest)  # 真实类别
    class_indices = {cls: np.where(pubtest == cls)[0] for cls in unique_classes}  # 每个类别对应的样本索引

    # 计算每个客户端对每个类别的平均预测概率（仅关心类别自身的概率）
    average_probabilities = {}

    for client_idx, client_predictions in enumerate(prePub):
        client_averages = {}
        for cls, indices in class_indices.items():
            # 获取当前类别的样本预测概率，并提取类别对应的概率项
            probabilities = client_predictions[indices, cls]  # 提取预测中类别 cls 的概率
            average_probability = probabilities.mean()  # 对该类别样本的预测概率取均值
            client_averages[cls] = average_probability  # 保存类别的平均预测概率
        average_probabilities[client_idx] = client_averages

    # 打印结果
    for client_idx, averages in average_probabilities.items():
        print(f"客户端 {client_idx + 1} 的平均预测概率：")
        for cls, avg_prob in averages.items():
            print(f"  类别 {cls}: {avg_prob:.4f}")

    # 推测每个客户端的类别比例
    estimated_proportions = {}
    for client_idx, averages in average_probabilities.items():
        proportions = estimate_category_proportions(averages)
        estimated_proportions[client_idx] = proportions

    # 输出结果
    for client_idx, proportions in estimated_proportions.items():
        print(f"客户端 {client_idx + 1} 的类别比例估计：")
        for cls, proportion in proportions.items():
            print(f"  类别 {cls}: {proportion:.4f}")

    print(average_probabilities)
    # 计算真实分布与估计分布
    true_distributions = {i: calculate_true_proportions(clienttrainlabels[i]) for i in range(num)}
    estimated_proportions = {i: estimate_category_proportions(average_probabilities[i]) for i in range(num)}

    # 对每个类别比例字典中的值进行四舍五入
    estimated_proportions = {
        client_idx: {category: round(proportion, 2) for category, proportion in proportions.items()}
        for client_idx, proportions in estimated_proportions.items()
    }

    # KL 散度和欧式距离计算（新增）
    kl_divergences = {}
    euclidean_distances = {}

    for i in range(num):
        kl_divergences[i] = calculate_kl_divergence(true_distributions[i], estimated_proportions[i])
        euclidean_distances[i] = calculate_euclidean_distance(true_distributions[i], estimated_proportions[i])

    # 在主程序中，计算并输出曼哈顿距离
    manhattan_distances = {
        i: calculate_manhattan_distance(true_distributions[i], estimated_proportions[i])
        for i in range(num)
    }

    # 输出结果
    for i in range(num):
        print(f"客户端 {i + 1} 的真实分布（归一化）：{true_distributions[i]}")
        print(f"客户端 {i + 1} 的估计分布：{estimated_proportions[i]}")
        print(f"客户端 {i + 1} 的 KL 散度：{kl_divergences[i]:.4f}")
        print(f"客户端 {i + 1} 的欧式距离：{euclidean_distances[i]:.4f}")  # 新增的输出
        print(f"客户端 {i + 1} 的曼哈顿距离：{manhattan_distances[i]:.4f}")

    # for i in range(num):
    #     if(ac1[i]<0.5):
    #         print(i)
    #         prePub.pop(i)
    #     print(11)
    # print(len(prePub))
    globalPub = aggregate_submissions(
        prePub, pubtest, compromised_idxs, stage=1,
        attack_reference=Server.serverAggregation(initial_public_scores)
    )
    # globalPub = Server.serverAggregation(prePub)



    q =globalPub
    newPrepub = []

    zhu=[]
    for i in range(num):#客户端接收到再训练
        print('第',i+1,'个客户端增量')
        # 将客户端公共预测聚合
        globalPub=q
        if(i==0 or i==1):
            clientsGui[i].fitRes(pubtrain, globalPub)  # guide模型训练
        elif(i==2 or i==3):
            clientsGui2[i].fitRes(pubtrain, globalPub)  # guide模型训练

            clientsGui[i]=clientsGui2[i]

        elif(i==4 or i==5):
            clientsGui3[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui3[i]

        elif (i == 6 or i == 7):
            clientsGui4[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui4[i]
        elif (i == 8 or i == 9):
            clientsGui5[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui5[i]
        elif (i == 10 or i == 11):
            clientsGui6[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui6[i]

        clients[i].incremental_input(newData[i], clienttraindatasBB[i], clienttrainlabelsBB[i])
        p, h = clients[i].predict(testdata)#测试
        p1, h1 = clients[i].predict(clienttraindatas[i])
        p2, h2 = clients[i].predict(pubtrain)#公共


        p = clients[i].predictSoft(p)
        c = show_accuracy(p, testlabel)
        print('训练集准确率', show_accuracy(h1, clienttrainlabels.get(i)))
        print('测试集准确率', c)
        print('公共集准确率', show_accuracy(h2, pubtest))
        clients[i].W = (clients[i].W + clientsGui[i].W) / 2  # 聚合
        # 预测与评估
        # 拜占庭
        # if i in compromised_idxs:
        #     np.random.seed()
        #     badi = np.random.normal(0, 0.2, clients[i].W.shape)
        #     clients[i].W += badi
        softpret, hardpret = clients[i].predict(clienttraindatasBB[i])
        softpres, hardpres = clients[i].predict(testdata)
        softPub, hardPub = clients[i].predict(pubtrain)

        newPrepub.append(softPub)  # 每个客户端对公共数据集软预测的集合

        # 打印结果
        print(f'客户端 {i + 1} 第二轮聚合后:')
        print('训练集准确率:', show_accuracy(hardpret, clienttrainlabelsBB[i]))
        print('测试集准确率:', show_accuracy(hardpres, testlabel))
        print('公共集准确率:', show_accuracy(hardPub, pubtest))
        l=show_accuracy(hardpres, testlabel)
        if(l>0.5):
            zhu.append(l)
    print("平均", Server.serverAggregation(zhu))


    # 攻击----------------------------
    # 将公共数据集按真实类别分组
    unique_classes = np.unique(pubtest)  # 真实类别
    class_indices = {cls: np.where(pubtest == cls)[0] for cls in unique_classes}  # 每个类别对应的样本索引

    # 计算每个客户端对每个类别的平均预测概率（仅关心类别自身的概率）
    average_probabilities = {}

    for client_idx, client_predictions in enumerate(newPrepub):
        client_averages = {}
        for cls, indices in class_indices.items():
            # 获取当前类别的样本预测概率，并提取类别对应的概率项
            probabilities = client_predictions[indices, cls]  # 提取预测中类别 cls 的概率
            average_probability = probabilities.mean()  # 对该类别样本的预测概率取均值
            client_averages[cls] = average_probability  # 保存类别的平均预测概率
        average_probabilities[client_idx] = client_averages

    # # 打印结果
    # for client_idx, averages in average_probabilities.items():
    #     print(f"客户端 {client_idx + 1} 的平均预测概率：")
    #     for cls, avg_prob in averages.items():
    #         print(f"  类别 {cls}: {avg_prob:.4f}")

    # 推测每个客户端的类别比例
    estimated_proportions = {}
    for client_idx, averages in average_probabilities.items():
        proportions = estimate_category_proportions(averages)
        estimated_proportions[client_idx] = proportions

    # # 输出结果
    # for client_idx, proportions in estimated_proportions.items():
    #     print(f"客户端 {client_idx + 1} 的类别比例估计：")
    #     for cls, proportion in proportions.items():
    #         print(f"  类别 {cls}: {proportion:.4f}")

    # 计算真实分布与估计分布
    true_distributions = {i: calculate_true_proportions(alltrainLabel[i]) for i in range(num)}
    estimated_proportions = {i: estimate_category_proportions(average_probabilities[i]) for i in range(num)}

    # 对每个类别比例字典中的值进行四舍五入
    estimated_proportions = {
        client_idx: {category: round(proportion, 2) for category, proportion in proportions.items()}
        for client_idx, proportions in estimated_proportions.items()
    }

    # KL 散度和欧式距离计算（新增）
    kl_divergences = {}
    euclidean_distances = {}

    for i in range(num):
        kl_divergences[i] = calculate_kl_divergence(true_distributions[i], estimated_proportions[i])
        euclidean_distances[i] = calculate_euclidean_distance(true_distributions[i], estimated_proportions[i])

    # 在主程序中，计算并输出曼哈顿距离
    manhattan_distances = {
        i: calculate_manhattan_distance(true_distributions[i], estimated_proportions[i])
        for i in range(num)
    }

    # 输出结果
    for i in range(num):
        print(f"客户端 {i + 1} 的真实分布（归一化）：{true_distributions[i]}")
        print(f"客户端 {i + 1} 的估计分布：{estimated_proportions[i]}")
        print(f"客户端 {i + 1} 的 KL 散度：{kl_divergences[i]:.4f}")
        print(f"客户端 {i + 1} 的欧式距离：{euclidean_distances[i]:.4f}")  # 新增的输出
        print(f"客户端 {i + 1} 的曼哈顿距离：{manhattan_distances[i]:.4f}")


    #第二阶段聚合###################################
    # 将客户端公共预测聚合
    globalPub = aggregate_submissions(
        newPrepub, pubtest, compromised_idxs, stage=2
    )
    # globalPub = Server.serverAggregation(newPrepub)

    q = globalPub
    pub = []
    lo = []
    tes = []
    zhun=[]

    for i in range(num):  # 客户端接收到再训练
        print('第', i + 1, '个客户端聚合')
        # 将客户端公共预测聚合
        globalPub = q

        if (i == 0 or i == 1):
            clientsGui[i].fitRes(pubtrain, globalPub)  # guide模型训练
        elif (i == 2 or i == 3):
            clientsGui2[i].fitRes(pubtrain, globalPub)  # guide模型训练

            clientsGui[i] = clientsGui2[i]

        elif (i == 4 or i == 5):
            clientsGui3[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui3[i]

        elif (i == 6 or i == 7):
            clientsGui4[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui4[i]
        elif (i == 8 or i == 9):
            clientsGui5[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui5[i]
        elif (i == 10 or i == 11):
            clientsGui6[i].fitRes(pubtrain, globalPub)  # guide模型训练
            clientsGui[i] = clientsGui6[i]
        clients[i].W = (clients[i].W + clientsGui[i].W) / 2  # 聚合

        p, h = clients[i].predict(testdata)  # 测试
        p1, h1 = clients[i].predict(alltrainData[i])
        p2, h2 = clients[i].predict(pubtrain)  # 公共

        pub.append(p2)
        lo.append(p1)
        tes.append(p)

        endPub.append(p2)
        endtrain.append(p1)
        endtes.append(p)
        p = clients[i].predictSoft(p)
        c = show_accuracy(p, testlabel)
        print('训练集准确率', show_accuracy(h1, alltrainLabel[i]))
        print('测试集准确率', c)
        print('公共集准确率', show_accuracy(h2, pubtest))
        zhun.append(c)
    final_accuracy = Server.serverAggregation(zhun)
    print("平均", final_accuracy)
    return final_accuracy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attack-clients", type=int, choices=ATTACK_CLIENT_COUNTS, nargs="+",
        default=ATTACK_CLIENT_COUNTS, help="Byzantine client counts to run (default: 2 4 6).",
    )
    args = parser.parse_args()

    results = {}
    for count in dict.fromkeys(args.attack_clients):
        print(f"\n=== MNIST IID | Byzantine clients: {count}/{num} ({count / num:.1%}) ===", flush=True)
        results[count] = run_experiment(count)

    print("\nByzantine clients  Final mean test accuracy")
    for count, accuracy in results.items():
        print(f"{count:>2}/{num} ({count / num:.1%})  {accuracy:.2%}")


if __name__ == "__main__":
    main()
