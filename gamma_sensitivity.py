"""SePri-DFL MNIST gamma sensitivity under the Gaussian model-weight perturbation."""

import argparse
import csv
import sys
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
from time import perf_counter

import Server
from scipy.special import softmax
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

GAMMAS = (0.1, 0.5, 0.9)
ATTACK_SEED = 42
ATTACK_RATIO = 0.30
ATTACK_CLIENT_COUNT = int(num * ATTACK_RATIO)
DIRICHLET_ALPHA = 0.3
WEIGHT_NOISE_STD = 0.2


class NoEligibleSubmissions(ValueError):
    pass


def predict_public_submission(client, public_images, client_id, compromised, stage):
    if client_id not in compromised:
        return client.predict(public_images)

    # Perturb only the weights used to generate the submitted public scores.
    weights = client.W
    rng = np.random.RandomState(ATTACK_SEED + stage * num + client_id)
    client.W = weights + rng.normal(0, WEIGHT_NOISE_STD, weights.shape)
    try:
        return client.predict(public_images)
    finally:
        client.W = weights


def aggregate_submissions(predictions, labels, compromised, stage, gamma, filtering):
    submissions = [np.asarray(scores) for scores in predictions]
    accuracies = [show_accuracy(scores.argmax(axis=1), labels) for scores in submissions]
    accepted = [client for client, accuracy in enumerate(accuracies) if accuracy >= gamma]
    # Our uses one shared filter and includes each sender as in the reference implementation.
    for receiver in range(num):
        if receiver in compromised:
            continue
        for sender, accuracy in enumerate(accuracies):
            filtering.append(dict(stage=stage, receiver=receiver, sender=sender,
                                  byzantine=int(sender in compromised), public_accuracy=accuracy,
                                  accepted=int(sender in accepted)))

    print(f"Stage {stage}: gamma={gamma}, accepted={len(accepted)}/{num}", flush=True)
    if not accepted:
        raise NoEligibleSubmissions(f"No clients passed gamma={gamma} in stage {stage}")

    selected = [submissions[client] for client in accepted]
    row_stds = np.concatenate([scores.std(axis=1) for scores in selected])
    temperature = np.median(row_stds) * INVERSE_ENTROPY_TEMP_FACTOR
    if not np.isfinite(temperature) or temperature < 1e-12:
        raise ValueError(f"Invalid inverse-entropy temperature in stage {stage}")
    probabilities = [softmax(scores / temperature, axis=1) for scores in selected]
    _, weights = Server.serverAggregation_with_inverse_entropy(probabilities, return_weights=True)
    return sum(weight * scores for weight, scores in zip(weights, selected))


def run_experiment(dataset, distribution, gamma, compromised, filtering):
    traindata, trainlabel, testdata, testlabel = dataset
    np.random.seed(ATTACK_SEED)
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


    if distribution == "Non-IID":
        client_indices = dirichlet_split_noniid(trainlabel[:30000], alpha=DIRICHLET_ALPHA, n_clients=num)
    else:
        client_indices = np.split(np.arange(2000 * num), num)
    for i in range(num):
            clienttraindata = traindata[client_indices[i]]
            clienttrainlabel = trainlabel[client_indices[i]]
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
    print(f"Byzantine clients ({len(compromised)}/{num}): {sorted(compromised)}")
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
        if len(incremental_data):
            clients[i].incremental_input(clienttraindatas[i], incremental_data, incremental_labels)
        else:
            print(f"Client {i}: PPIL selected 0 samples; skipped update.")
        # 拜占庭
        # if i in compromised_idxs:
        #     np.random.seed()
        #     badi = np.random.normal(0, 0.2, clients[i].W.shape)
        #     clients[i].W += badi
        # 预测与评估
        softpret, hardpret = clients[i].predict(clienttraindatas[i])
        softpres, hardpres = clients[i].predict(testdata)
        softPub, hardPub = predict_public_submission(
            clients[i], pubtrain, i, compromised, stage=1
        )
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
        prePub, pubtest, compromised, 1, gamma, filtering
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
        softPub, hardPub = predict_public_submission(
            clients[i], pubtrain, i, compromised, stage=2
        )

        newPrepub.append(softPub)  # 每个客户端对公共数据集软预测的集合

        # 打印结果
        print(f'客户端 {i + 1} 第二轮聚合后:')
        print('训练集准确率:', show_accuracy(hardpret, clienttrainlabelsBB[i]))
        print('测试集准确率:', show_accuracy(hardpres, testlabel))
        print('公共集准确率:', show_accuracy(hardPub, pubtest))
        l=show_accuracy(hardpres, testlabel)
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
        newPrepub, pubtest, compromised, 2, gamma, filtering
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
    return zhun


def detection_metrics(rows):
    malicious = [row for row in rows if row["byzantine"]]
    benign = [row for row in rows if not row["byzantine"]]
    mal_accepted = sum(row["accepted"] for row in malicious)
    benign_rejected = sum(not row["accepted"] for row in benign)
    return dict(
        malicious_trials=len(malicious), benign_trials=len(benign),
        malicious_detected=len(malicious) - mal_accepted, malicious_accepted=mal_accepted,
        benign_rejected=benign_rejected,
        bdr=(len(malicious) - mal_accepted) / len(malicious) if malicious else None,
        far=mal_accepted / len(malicious) if malicious else None,
        frr=benign_rejected / len(benign) if benign else None,
    )


def run_sweep(output_dir):
    (train, labels), (test, test_labels) = keras.datasets.mnist.load_data()
    dataset = (train.reshape(-1, 784).astype("float64") / 255, labels,
               test[:10000].reshape(-1, 784).astype("float64") / 255, test_labels[:10000])
    compromised = set(random.Random(ATTACK_SEED).sample(range(num), ATTACK_CLIENT_COUNT))
    config_fields = ["distribution", "dirichlet_alpha", "gamma", "seed", "byzantine_clients",
                     "attack", "nominal_byzantine_ratio", "actual_byzantine_ratio", "weight_noise_std"]
    metric_fields = list(detection_metrics([]))
    with (output_dir / "summary.csv").open("w", newline="") as summary_file, (
        output_dir / "filtering.csv").open("w", newline="") as filtering_file, (
        output_dir / "client_accuracy.csv").open("w", newline="") as accuracy_file:
        summary = csv.DictWriter(summary_file, config_fields + ["status", "accuracy", "runtime_seconds"] +
                                 [prefix + field for prefix in ("", "stage1_", "stage2_") for field in metric_fields])
        decisions = csv.DictWriter(filtering_file, config_fields +
                                   ["stage", "receiver", "sender", "byzantine", "public_accuracy", "accepted"])
        clients = csv.DictWriter(accuracy_file, config_fields + ["client", "byzantine", "test_accuracy"])
        for writer in (summary, decisions, clients):
            writer.writeheader()

        results = {"IID": [], "Non-IID": []}
        total = len(results) * len(GAMMAS)
        completed = 0
        for distribution in results:
            for gamma in GAMMAS:
                config = dict(distribution=distribution, gamma=gamma, seed=ATTACK_SEED,
                              dirichlet_alpha=DIRICHLET_ALPHA if distribution == "Non-IID" else None,
                              byzantine_clients=" ".join(map(str, sorted(compromised))),
                              attack="gaussian_weight_noise", nominal_byzantine_ratio=ATTACK_RATIO,
                              actual_byzantine_ratio=len(compromised) / num, weight_noise_std=WEIGHT_NOISE_STD)
                print(f"\nStarting {distribution} gamma={gamma:.1f} ({completed}/{total} completed)", flush=True)
                print(f"Gaussian weight noise: mean=0, std={WEIGHT_NOISE_STD}, both stages; "
                      f"Byzantine {len(compromised)}/{num} ({len(compromised) / num:.1%})", flush=True)
                start = perf_counter()
                filtering = []
                accuracies = []
                status = "ok"
                try:
                    accuracies = run_experiment(dataset, distribution, gamma, compromised, filtering)
                except NoEligibleSubmissions as exc:
                    status = str(exc)

                metrics = detection_metrics(filtering)
                row = dict(config, status=status, accuracy=float(np.mean(accuracies)) if accuracies else None,
                           runtime_seconds=round(perf_counter() - start, 3), **metrics)
                for stage in (1, 2):
                    stage_metrics = detection_metrics([item for item in filtering if item["stage"] == stage])
                    row.update({f"stage{stage}_{key}": value for key, value in stage_metrics.items()})
                summary.writerow(row)
                decisions.writerows(dict(config, **item) for item in filtering)
                clients.writerows(dict(config, client=i, byzantine=int(i in compromised), test_accuracy=acc)
                                  for i, acc in enumerate(accuracies))
                for stream in (summary_file, filtering_file, accuracy_file):
                    stream.flush()
                results[distribution].append(row)
                completed += 1
                filled = completed * 20 // total
                print(f"[{'#' * filled}{'-' * (20 - filled)}] {completed}/{total} "
                      f"{distribution} gamma={gamma:.1f} {format_result(row)} | {status}", flush=True)

    for distribution, rows in results.items():
        print(f"\n{distribution} summary")
        for row in rows:
            print(f"gamma={row['gamma']:.1f} {format_result(row)} | {row['status']}")


def format_result(row):
    return " ".join(
        f"{key.upper()}={row[key]:.2%}" if row[key] is not None else f"{key.upper()}=N/A"
        for key in ("accuracy", "bdr", "far", "frr")
    )


class Tee:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, message):
        self.terminal.write(message)
        return self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = args.output_dir or Path("gamma_results") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "run.log").open("w", buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f"Results directory: {output_dir}", flush=True)
            print("Zero-based IDs. Shared filtering, including self; rates use normal-receiver × sender decisions "
                  "over stages reached.", flush=True)
            run_sweep(output_dir)


if __name__ == "__main__":
    main()
