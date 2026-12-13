"""Historical BLS and data-split settings used by experiment imports."""

import numpy as np
from ori import broadnet_enhmap

num = 12

fun = 'leaky'

reg=1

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
