"""Varyd comparison under high-confidence threshold evasion on MNIST Non-IID."""

import Server
from tool import show_accuracy, dirichlet_split_noniid, calculate_true_proportions, calculate_kl_divergence, \
    estimate_category_proportions, calculate_euclidean_distance, scale_distribution_by_data_size, \
    calculate_manhattan_distance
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
ATTACK_SEED = 42
TARGET_ACCURACY = 0.51
TARGET_CLASS = 3
TRIM_PER_SIDE = 2

fun = 'leaky'
from sklearn.linear_model import Ridge

batchnum = 2  # (n-f)
reg = 1  # 正则化，1为没有正则化
alfa = 0.1


def dirichlet_split_noniid_adjusted(train_labels, alpha, n_clients, se):
    """
    根据 Dirichlet 分布将数据划分为两部分（可调整不均匀性）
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


def high_confidence_threshold_evasion(
    soft_scores, true_labels, rng, target_acc=TARGET_ACCURACY, *, narrow_correct_margin=False
):
    """Direct eligible errors toward a fixed class, optionally narrowing correct margins."""
    attacked = np.asarray(soft_scores).copy()
    labels = np.asarray(true_labels).reshape(-1)
    eligible = labels != TARGET_CLASS
    correct = attacked.argmax(axis=1) == labels
    print(f"攻击前公共集准确率: {correct.mean():.4f}")
    if correct.mean() <= target_acc:
        return attacked

    candidates = np.flatnonzero(correct & eligible)
    flip_count = min(len(candidates), int(correct.sum()) - int(target_acc * len(labels)))
    flip_indices = rng.choice(candidates, size=flip_count, replace=False)
    wrong = eligible & ~correct
    wrong[flip_indices] = True

    if narrow_correct_margin:
        kept_correct = np.flatnonzero(eligible & correct & ~wrong)
        attacked[kept_correct] = 0.0
        attacked[kept_correct, labels[kept_correct]] = 0.51
        attacked[kept_correct, TARGET_CLASS] = 0.49

    eps = 1e-12
    attacked[wrong] = eps
    attacked[wrong, TARGET_CLASS] = 1.0 - eps * (attacked.shape[1] - 1)
    print(f"攻击后准确率: {np.mean(attacked.argmax(axis=1) == labels):.4f}")
    return attacked


def targeted_flip_rate(aggregate_scores, labels, clean_submissions, attacked_submissions):
    changed = np.any(
        np.stack([np.any(np.asarray(before) != np.asarray(after), axis=1)
                  for before, after in zip(clean_submissions, attacked_submissions)]),
        axis=0,
    )
    eligible = changed & (np.asarray(labels).reshape(-1) != TARGET_CLASS)
    if not np.any(eligible):
        return "N/A (0 modified samples)"
    predictions = np.asarray(aggregate_scores).argmax(axis=1)
    hits = np.count_nonzero(predictions[eligible] == TARGET_CLASS)
    return f"{hits / eligible.sum():.2%} ({hits}/{eligible.sum()})"


def fltrust_aggregation(updates, server_update):

    # ⭐ 保存原始shape
    original_shape = np.asarray(updates[0]).shape

    # 强制统一 ndarray
    updates = [np.asarray(u).reshape(-1) for u in updates]
    server_update = np.asarray(server_update).reshape(-1)

    server_norm = np.linalg.norm(server_update) + 1e-12

    trust_scores = []

    for u in updates:

        cos_sim = np.dot(u, server_update) / (
            (np.linalg.norm(u)+1e-12)*server_norm
        )

        trust_scores.append(max(0, cos_sim))

    trust_scores = np.array(trust_scores)

    if trust_scores.sum() == 0:
        trust_scores = np.ones(len(updates))

    weights = trust_scores / trust_scores.sum()

    agg = np.zeros_like(server_update)

    for w, u in zip(weights, updates):
        agg += w * u

    # ⭐ reshape 回 soft prediction
    return agg.reshape(original_shape)


def compute_loss(predictions, true_labels, eps=1e-15):

    # ⭐⭐⭐ 强制转换 ndarray（关键修复）
    predictions = np.asarray(predictions)

    predictions = np.clip(predictions, eps, 1 - eps)
    n_classes = predictions.shape[1]

    true_one_hot = np.eye(n_classes)[true_labels]

    loss = -np.mean(np.sum(true_one_hot * np.log(predictions), axis=1))
    return loss


def simple_zeno_aggregation(updates, server_soft, pubtrain, pubtest, f, rho=0.0005):
    """
    简化的Zeno聚合，适合你的代码结构
    假设updates是客户端对公共数据的soft predictions
    """
    n = len(updates)
    server_soft = np.asarray(server_soft)
    updates = [np.asarray(u) for u in updates]
    # 1. 计算服务器当前预测的损失
    current_loss = compute_loss(server_soft, pubtest)

    scores = []

    # 2. 为每个客户端计算分数
    for client_soft in updates:
        # 将客户端预测视为更新方向
        update_direction = client_soft - server_soft

        # 模拟应用更新：x_new = x - γ*(client_pred - server_pred)
        # 这里γ=1.0简化处理
        new_pred = server_soft - 1.0 * update_direction
        new_pred = np.clip(new_pred, 1e-10, 1.0)
        new_pred = new_pred / new_pred.sum(axis=1, keepdims=True)

        # 计算新预测的损失
        new_loss = compute_loss(new_pred, pubtest)

        # 计算更新范数
        update_norm = np.mean(np.linalg.norm(update_direction, axis=1) ** 2)

        # Zeno分数：损失下降 - 正则化项
        loss_decrease = current_loss - new_loss
        score = loss_decrease - rho * update_norm

        scores.append(score)

    scores = np.array(scores)

    # 3. 选择最好的n-f个客户端
    keep_count = max(1, n - f)
    keep_indices = np.argsort(scores)[-keep_count:]

    print(f"Zeno分数: {scores}")
    print(f"保留客户端: {keep_indices}")

    # 4. 聚合
    selected = [updates[i] for i in keep_indices]
    return np.mean(selected, axis=0), scores, keep_indices

def krum_aggregation(updates, f):
    """
    Krum防御聚合算法
    Args:
        updates: 客户端更新列表，每个更新是一个二维数组 (样本数×类别数)
        f: 恶意客户端数量上限 (假设 f < n/2)
    Returns:
        聚合后的更新
    """
    n = len(updates)
    if n == 0:
        return None

    # 1. 将每个更新展平为一维向量
    flat_updates = []
    for update in updates:
        update = np.asarray(update)  # ⭐ 关键修复

        flat_updates.append(update.reshape(-1))

    flat_updates = np.stack(flat_updates, axis=0)

    # 2. 计算每对客户端之间的欧氏距离
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(flat_updates[i] - flat_updates[j])
            distances[i, j] = dist
            distances[j, i] = dist

    # 3. 计算每个客户端的得分（到最近 n-f-2 个邻居的距离和）
    scores = np.zeros(n)

    # 每个客户端需要选择的最近邻居数
    neighbors_count = n - f - 2

    for i in range(n):
        # 获取所有其他客户端的距离
        dists = distances[i]

        # 排除自己
        other_dists = np.delete(dists, i)

        # 找到最近的 neighbors_count 个距离
        sorted_dists = np.sort(other_dists)
        nearest_dists = sorted_dists[:neighbors_count]

        # 计算得分（距离和）
        scores[i] = np.sum(nearest_dists)

    # 4. 选择得分最小的客户端（即最接近其他客户端的客户端）
    selected_idx = np.argmin(scores)

    print(f"Krum选择了客户端 {selected_idx}，得分: {scores[selected_idx]:.4f}")

    # 5. 返回选择的客户端的更新（不展平）
    return updates[selected_idx]


def trimmed_mean_aggregation(updates, f):
    """
    Trimmed Mean防御聚合算法
    Args:
        updates: 客户端更新列表
        f: 恶意客户端数量上限
    Returns:
        聚合后的更新
    """
    n = len(updates)
    if f < 0 or 2 * f >= n:
        raise ValueError(f"Trimmed Mean requires 0 <= 2 * trim < n (trim={f}, n={n})")

    # 将每个更新展平为一维向量
    flat_updates = []
    for update in updates:
        update = np.asarray(update)  # ⭐ 关键修复

        flat_updates.append(update.reshape(-1))

    flat_updates = np.stack(flat_updates, axis=0)

    # 对每个维度独立进行Trimmed Mean
    result = []
    d = flat_updates.shape[1]  # 维度数

    for dim in range(d):
        # 获取所有客户端在该维度的值
        values = flat_updates[:, dim]

        # 排序
        sorted_values = np.sort(values)

        # 修剪掉最大的f个和最小的f个
        trimmed_values = sorted_values[f:n - f]

        # 计算剩余值的均值
        mean_val = np.mean(trimmed_values)
        result.append(mean_val)

    # 重塑为原始形状
    result = np.array(result)
    result = result.reshape(updates[0].shape)

    return result


def median_aggregation(updates):
    """
    Median防御聚合算法
    Args:
        updates: 客户端更新列表
    Returns:
        聚合后的更新
    """
    n = len(updates)
    if n == 0:
        return None

    # 将每个更新展平为一维向量
    flat_updates = []
    for update in updates:
        update = np.asarray(update)  # ⭐ 关键修复

        flat_updates.append(update.reshape(-1))

    flat_updates = np.stack(flat_updates, axis=0)

    # 对每个维度独立取中位数
    result = []
    d = flat_updates.shape[1]  # 维度数

    for dim in range(d):
        # 获取所有客户端在该维度的值
        values = flat_updates[:, dim]

        # 取中位数
        median_val = np.median(values)
        result.append(median_val)

    # 重塑为原始形状
    result = np.array(result)
    result = result.reshape(updates[0].shape)

    return result


def bulyan_aggregation(updates, f):
    """
    Bulyan防御聚合算法 (Krum + Trimmed Mean的组合)
    Args:
        updates: 客户端更新列表
        f: 恶意客户端数量上限 (需要满足 n > 4f+1)
    Returns:
        聚合后的更新
    """
    n = len(updates)
    if n == 0:
        return None

    # 1. 使用Krum-like方法选择n-2f个客户端
    # 首先计算所有更新的距离
    flat_updates = []
    for update in updates:
        update = np.asarray(update)  # ⭐ 关键修复

        flat_updates.append(update.reshape(-1))

    flat_updates = np.stack(flat_updates, axis=0)

    # 计算每对客户端之间的欧氏距离
    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            dist = np.linalg.norm(flat_updates[i] - flat_updates[j])
            distances[i, j] = dist
            distances[j, i] = dist

    # 选择n-2f个客户端
    selected_count = n - 2 * f
    selected_indices = []

    while len(selected_indices) < selected_count:
        # 找到最中心的客户端
        scores = np.zeros(n)
        neighbors_count = n - f - 2

        for i in range(n):
            if i in selected_indices:
                scores[i] = np.inf
                continue

            dists = distances[i]
            other_dists = np.delete(dists, i)
            sorted_dists = np.sort(other_dists)
            nearest_dists = sorted_dists[:neighbors_count]
            scores[i] = np.sum(nearest_dists)

        # 选择得分最小的客户端
        selected_idx = np.argmin(scores)
        selected_indices.append(selected_idx)

    # 2. 从选中的客户端中收集更新
    selected_updates = [updates[i] for i in selected_indices]

    # 3. 使用Trimmed Mean聚合选中的更新
    # 这里f_bulyan是对于选中集合的恶意客户端数量估计
    # 通常设为f，因为选中集合中最多可能有f个恶意客户端
    f_bulyan = f

    return trimmed_mean_aggregation(selected_updates, f_bulyan)


if __name__ == '__main__':
    (traindata, trainlabel), (testdata, testlabel) = keras.datasets.mnist.load_data()  # 加载数据集
    traindata = traindata.reshape(traindata.shape[0], 28 * 28).astype('float64') / 255
    testdata = testdata.reshape(testdata.shape[0], 28 * 28).astype('float64') / 255
    clienttraindatas = {}
    clienttrainlabels = {}
    clienttraindatasBB = {}
    clienttrainlabelsBB = {}
    alltrainData = {}
    alltrainLabel = {}
    clientSoftlabel = {}
    print(3)
    # 共同的测试集
    testdata = testdata[0:10000]  # 取测试集里10000行
    testlabel = testlabel[0:10000]

    pubtrain = traindata[31000:41000]  # 公共数据集验证区
    pubtest = trainlabel[31000:41000]  # 公用数据集验证区

    # Keep private samples disjoint from the public aggregation and PPIL pools.
    client_indices = dirichlet_split_noniid(trainlabel[:30000], alpha=0.3, n_clients=num)
    print("MNIST Non-IID: Dirichlet alpha=0.3, private pool=[0:30000)")
    for i in range(num):
        clienttraindata = traindata[client_indices[i]]
        clienttrainlabel = trainlabel[client_indices[i]]

        clienttraindatas[i] = clienttraindata
        clienttrainlabels[i] = clienttrainlabel

    # clientSoftlabel[i] = clientSoftlabel[i] * 0.8 + 0.1


    # 客户端BLS的集合
    clients = []

    clientsGui = []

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

    ##设置拜占庭部分
    badnum = 0.5

    max_num = max(int(badnum * num), 1)  # 计算拜占庭数量
    # 每个客户端训练本地权重
    tmp_idx = [i for i in range(num)]  # 客户端数量列表
    compromised_idxs = random.Random(ATTACK_SEED).sample(tmp_idx, max_num)  # sample(seq, n) 从序列seq中选择n个随机且独立的元素；
    print("恶意客户端索引:", compromised_idxs)
    print(f"恶意客户端比例: {len(compromised_idxs)}/{num} = {len(compromised_idxs) / num:.2f}")

    allacc = []
    newData = {}
    ac1 = []
    prePub = []
    pub = []
    # 收集
    for i in range(num):
        clients[i].fit(clienttraindatas.get(i), clienttrainlabels.get(i))  # get()函数是用于返回键值的函数
        # 2. 预测公共数据集
        softPub, hardPub = clients[i].predict(pubtrain)
        pub.append(softPub)
    gp = Server.serverAggregation(pub)

    attack_rng = np.random.RandomState(ATTACK_SEED)
    for i, scores in enumerate(pub):
        submitted_scores = np.asarray(scores)
        if i in compromised_idxs:
            submitted_scores = high_confidence_threshold_evasion(
                submitted_scores, pubtest, attack_rng, narrow_correct_margin=True
            )
        hardPub = np.argmax(submitted_scores, axis=1)
        prePub.append(submitted_scores)
        # 5. 评估本地模型
        test_soft, test_hard = clients[i].predict(testdata)
        local_acc = show_accuracy(test_hard, testlabel)
        pub_acc = show_accuracy(hardPub, pubtest)
        print(f"本地模型测试集准确率: {local_acc:.4f}")
        print(f"公共提交准确率: {pub_acc:.4f}")

    print("\n=== 不同防御机制的聚合效果 ===")
    for i, u in enumerate(prePub):
        print(i, type(u))
    # 恶意客户端数量上限（Krum需要这个参数）
    f = len(compromised_idxs)

    # 1. 无防御（简单平均）
    print("\n1. 无防御（简单平均）:")
    globalPub_naive = Server.serverAggregation(prePub)
    global_hard_naive = np.argmax(globalPub_naive, axis=1)
    global_acc_naive = np.mean(global_hard_naive == pubtest)
    print(f"聚合后公共集准确率: {global_acc_naive:.4f}")

    # 训练引导模型
    bls_naive = broadnet_enhmap(maptimes=maptimes,
                                enhencetimes=enhancetimes,
                                traintimes=0,
                                map_function=fun,
                                enhence_function=fun,
                                batchsize=batchsize,
                                acc=1,
                                mapstep=100,
                                enhencestep=10,
                                reg=reg)
    bls_naive.fit(pubtrain, global_hard_naive)
    predictlabel_naive, h_naive = bls_naive.predict(testdata)
    p_naive = bls_naive.predictSoft(predictlabel_naive)
    c_naive = show_accuracy(p_naive, testlabel)
    print(f"测试集准确率: {c_naive:.4f}")

    # 2. Krum防御
    print("\n2. Krum防御:")
    globalPub_krum = krum_aggregation(prePub, f)
    if globalPub_krum is not None:
        global_hard_krum = np.argmax(globalPub_krum, axis=1)
        global_acc_krum = np.mean(global_hard_krum == pubtest)
        print(f"聚合后公共集准确率: {global_acc_krum:.4f}")

        # 训练引导模型
        bls_krum = broadnet_enhmap(maptimes=maptimes,
                                   enhencetimes=enhancetimes,
                                   traintimes=0,
                                   map_function=fun,
                                   enhence_function=fun,
                                   batchsize=batchsize,
                                   acc=1,
                                   mapstep=100,
                                   enhencestep=10,
                                   reg=reg)
        bls_krum.fit(pubtrain, global_hard_krum)
        predictlabel_krum, h_krum = bls_krum.predict(testdata)
        p_krum = bls_krum.predictSoft(predictlabel_krum)
        c_krum = show_accuracy(p_krum, testlabel)
        print(f"测试集准确率: {c_krum:.4f}")

    # 3. Trimmed Mean防御
    print("\n3. Trimmed Mean防御:")
    print(f"Trimmed Mean: trim per side={TRIM_PER_SIDE}, Byzantine clients={f}/{len(prePub)}")
    globalPub_trimmed = trimmed_mean_aggregation(prePub, TRIM_PER_SIDE)
    if globalPub_trimmed is not None:
        global_hard_trimmed = np.argmax(globalPub_trimmed, axis=1)
        global_acc_trimmed = np.mean(global_hard_trimmed == pubtest)
        print(f"聚合后公共集准确率: {global_acc_trimmed:.4f}")

        # 训练引导模型
        bls_trimmed = broadnet_enhmap(maptimes=maptimes,
                                      enhencetimes=enhancetimes,
                                      traintimes=0,
                                      map_function=fun,
                                      enhence_function=fun,
                                      batchsize=batchsize,
                                      acc=1,
                                      mapstep=100,
                                      enhencestep=10,
                                      reg=reg)
        bls_trimmed.fit(pubtrain, global_hard_trimmed)
        predictlabel_trimmed, h_trimmed = bls_trimmed.predict(testdata)
        p_trimmed = bls_trimmed.predictSoft(predictlabel_trimmed)
        c_trimmed = show_accuracy(p_trimmed, testlabel)
        print(f"测试集准确率: {c_trimmed:.4f}")

    # 4. Median防御
    print("\n4. Median防御:")
    globalPub_median = median_aggregation(prePub)
    if globalPub_median is not None:
        global_hard_median = np.argmax(globalPub_median, axis=1)
        global_acc_median = np.mean(global_hard_median == pubtest)
        print(f"聚合后公共集准确率: {global_acc_median:.4f}")

        # 训练引导模型
        bls_median = broadnet_enhmap(maptimes=maptimes,
                                     enhencetimes=enhancetimes,
                                     traintimes=0,
                                     map_function=fun,
                                     enhence_function=fun,
                                     batchsize=batchsize,
                                     acc=1,
                                     mapstep=100,
                                     enhencestep=10,
                                     reg=reg)
        bls_median.fit(pubtrain, global_hard_median)
        predictlabel_median, h_median = bls_median.predict(testdata)
        p_median = bls_median.predictSoft(predictlabel_median)
        c_median = show_accuracy(p_median, testlabel)
        print(f"测试集准确率: {c_median:.4f}")

    # 5. FLtrust防御
    print("\n5. fltrust防御:")
    globalPub_trust = fltrust_aggregation(prePub, gp)
    if globalPub_trust is not None:
        global_hard_trust = np.argmax(globalPub_trust, axis=1)
        global_acc_trust = np.mean(global_hard_trust == pubtest)
        print(f"聚合后公共集准确率: {global_acc_trust:.4f}")
        # 训练引导模型
        bls_trust = broadnet_enhmap(maptimes=maptimes,
                                     enhencetimes=enhancetimes,
                                     traintimes=0,
                                     map_function=fun,
                                     enhence_function=fun,
                                     batchsize=batchsize,
                                     acc=1,
                                     mapstep=100,
                                     enhencestep=10,
                                     reg=reg)
        bls_trust.fit(pubtrain, global_hard_trust)
        predictlabel_trust, h_trust = bls_trust.predict(testdata)
        p_trust = bls_trust.predictSoft(predictlabel_trust)
        c_trust = show_accuracy(p_trust, testlabel)
        print(f"测试集准确率: {c_trust:.4f}")







    print(f"Fixed target class: {TARGET_CLASS}")
    for method, scores in (
        ("Mean", globalPub_naive), ("Krum", globalPub_krum),
        ("Trimmed Mean", globalPub_trimmed), ("Median", globalPub_median),
        ("FLTrust", globalPub_trust),
    ):
        if scores is not None:
            print(f"{method} target-class error on modified samples: "
                  f"{targeted_flip_rate(scores, pubtest, pub, prePub)}")

    # 总结对比
    print("\n=== 防御机制对比 ===")
    print(f"恶意客户端比例: {len(compromised_idxs)}/{num} = {len(compromised_idxs) / num:.2f}")
    print(f"无防御 (平均): 测试准确率 = {c_naive:.4f}")
    if 'c_krum' in locals():
        print(f"Krum防御: 测试准确率 = {c_krum:.4f} ({'✓' if c_krum > c_naive else '✗'})")
    if 'c_trimmed' in locals():
        print(f"Trimmed Mean: 测试准确率 = {c_trimmed:.4f} ({'✓' if c_trimmed > c_naive else '✗'})")
    if 'c_median' in locals():
        print(f"Median防御: 测试准确率 = {c_median:.4f} ({'✓' if c_median > c_naive else '✗'})")
    if 'c_trust' in locals():
        print(f"FLTrust防御: 测试准确率 = {c_trust:.4f} ({'✓' if c_trust > c_naive else '✗'})")
