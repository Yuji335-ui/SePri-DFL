import torch
import numpy as np
from scipy.spatial.distance import euclidean
from scipy.spatial.distance import cityblock  # 曼哈顿距离的函数

from sklearn import preprocessing
from scipy.stats import entropy
# 计算准确率的函数
def show_accuracy(predictLabel,Label):
    Label = np.ravel(Label).tolist()#多维数组降为一维并从array转化为列表
    predictLabel = predictLabel.tolist()
    count = 0
    for i in range(len(Label)):
        if Label[i] == predictLabel[i]:#计算预测标签和标签中有多少一样的
            count += 1
    return (round(count/len(Label),5))   #保留小数点后5位小数


# Dirichlet 分布划分函数
def dirichlet_split_noniid(train_labels, alpha, n_clients):
    torch.manual_seed(42)
    np.random.seed(42)
    n_classes = train_labels.max() + 1
    label_distribution = np.random.dirichlet([alpha] * n_clients, n_classes)
    class_idcs = [np.argwhere(train_labels == y).flatten() for y in range(n_classes)]

    client_idcs = [[] for _ in range(n_clients)]
    for c, fracs in zip(class_idcs, label_distribution):
        for i, idcs in enumerate(np.split(c, (np.cumsum(fracs)[:-1] * len(c)).astype(int))):
            client_idcs[i] += [idcs]
    client_idcs = [np.concatenate(idcs) for idcs in client_idcs]
    return client_idcs

# 计算真实类别分布（归一化）
def calculate_true_proportions(labels):
    unique, counts = np.unique(labels, return_counts=True)
    total_count = sum(counts)
    proportions = {cls: count / total_count for cls, count in zip(unique, counts)}
    return proportions

# 计算 KL 散度
def calculate_kl_divergence(p, q):
    all_keys = set(p.keys()).union(set(q.keys()))
    p_values = np.array([p.get(key, 0) for key in all_keys])
    q_values = np.array([q.get(key, 0) for key in all_keys])
    epsilon = 1e-10
    q_values = np.clip(q_values, epsilon, 1)
    p_values /= p_values.sum()
    q_values /= q_values.sum()
    return entropy(p_values, q_values)
def estimate_category_proportions(average_probabilities):
    """
    根据平均预测概率推测每个类别在原数据中的比例
    :param average_probabilities: 客户端对每个类别的平均预测概率（字典形式，键为类别，值为概率）
    :return: 每个类别的相对比例（字典形式，键为类别，值为比例）
    """
    # 归一化概率，计算比例
    total_prob = sum(average_probabilities.values())
    proportions = {cls: prob / total_prob for cls, prob in average_probabilities.items()}
    return proportions

# 计算 JS 散度
def calculate_js_divergence(p, q):
    all_keys = set(p.keys()).union(set(q.keys()))
    p_values = np.array([p.get(key, 0) for key in all_keys])
    q_values = np.array([q.get(key, 0) for key in all_keys])
    epsilon = 1e-10
    p_values = np.clip(p_values, epsilon, 1)
    q_values = np.clip(q_values, epsilon, 1)
    p_values /= p_values.sum()
    q_values /= q_values.sum()
    m = 0.5 * (p_values + q_values)
    return 0.5 * entropy(p_values, m) + 0.5 * entropy(q_values, m)
# 欧式距离计算函数（新增）
def calculate_euclidean_distance(distribution1, distribution2):
    """
    计算两个分布之间的欧式距离
    :param distribution1: 第一个分布（字典格式）
    :param distribution2: 第二个分布（字典格式）
    :return: 欧式距离
    """
    keys = set(distribution1.keys()).union(distribution2.keys())  # 合并两个分布的所有类别
    vec1 = np.array([distribution1.get(k, 0) for k in keys])
    vec2 = np.array([distribution2.get(k, 0) for k in keys])
    return np.linalg.norm(vec1 - vec2)

def scale_distribution_by_data_size(distribution, data_size):
    """
    根据客户端的数据量对分布进行加权
    :param distribution: 分布（字典形式）
    :param data_size: 客户端的数据量
    :return: 加权后的分布
    """
    return {key: value * data_size for key, value in distribution.items()}
def calculate_manhattan_distance(p, q):
    """
    计算两个分布之间的曼哈顿距离
    :param p: 分布 p (字典形式)
    :param q: 分布 q (字典形式)
    :return: 曼哈顿距离
    """
    all_keys = set(p.keys()).union(set(q.keys()))
    p_values = np.array([p.get(key, 0) for key in all_keys])
    q_values = np.array([q.get(key, 0) for key in all_keys])
    return cityblock(p_values, q_values)
#这个类是用来做数据标准化的
class scaler:
    # def __init__(self):
    #     self._mean = 0
    #     self._std = 0
    def transform(self,data):
        if data.ndim == 1:
            # 如果数据是一维数组，将其转换为二维数组
            data = data.reshape(-1, 1)
            # 按列标准化（对于一维数组来说就是整个数组）
            afterScaleData = preprocessing.scale(data, axis=0)
        else:
            # 如果数据是二维数组，按行标准化
            afterScaleData = preprocessing.scale(data, axis=1)
        return afterScaleData#标准化是为了让客户端不同的特征数据具有相同的尺度
    # def fit_transform(self,traindata):
    #     self._mean = traindata.mean(axis = 0)
    #     self._std = traindata.std(axis = 0)
    #     return (traindata-self._mean)/self._std
    #
    # def transform(self,testdata):
    #     return (testdata-self._mean)/self._std