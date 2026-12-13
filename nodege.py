import numpy as np
from numpy import random

class node_generator  :  # 类里self后面的相当于形式参数，使用类必须实例化，比如a=nodegenerator（）
    def __init__(self ,whiten = False):
        self.Wlist = []  # 随机权重
        self.blist = []  # 随机偏置
        self.nonlinear = 0
        self.whiten = whiten  # 是否要进行正交化，只有增强节点才正交化

    def sigmoid(self ,data)  :  # 四个激活函数
        return 1.0 /( 1 +np.exp(-data))

    def linear(self ,data):
        return data

    def tanh(self ,data):
        return (np.exp(data ) -np.exp(-data) ) /(np.exp(data ) +np.exp(-data))

    def relu(self ,data):
        return np.maximum(data ,0)

    def leaky_relu(self, data):
        alpha = 0.01
        return np.where(data > 0, data, alpha * data)

    def orth(self ,W):
        # orth是正交基的意思，求正交基可能是为了使增强节点彼此无关
        # 目前看来，这个函数应该配合下一个generator函数是生成权重的
        # 此函数传入的weights与传出的weights的shape是一样的。
        for i in range(0 ,W.shape[1]):
            w = np.mat(W[: ,i].copy()).T
            w_sum = 0
            for j in range(i):
                wj = np.mat(W[: ,j].copy()).T
                w_sum += (w.T.dot(wj))[0 ,0 ] *wj
            w -= w_sum
            w = w/ np.sqrt(w.T.dot(w))
            W[:, i] = np.ravel(w)
        return W

    # 生成随机权重和偏置
    def generator(self, shape, times):
        for i in range(times):
            random.seed(i)  # 每个seed固定一个random
            W = (2 * random.random(size=shape) - 1)  ##############################3
            if self.whiten == True:
                W = self.orth(W)
            b = 2 * random.random() - 1  # random.random 为随机生成0-1的数
            yield (W, b)  # yield返回后会继续执行函数，而return会直接中止

    # 生成特征节点或者是增强节点
    def generator_nodes(self, data,  batchsize, times,nonlinear,c):
        if c==1:
            self.whiten=True
        # 生成的随机权重
        self.Wlist = [elem[0] for elem in self.generator((data.shape[1], batchsize), times)]
        # 生成的随机偏置
        self.blist = [elem[1] for elem in self.generator((data.shape[1], batchsize), times)]
        # 列表for循环实现形式等于:all_idxs = [i for i……] for i in range(len(train_data)):all_idxs.append(i)
        self.nonlinear = {'linear': self.linear,
                          'sigmoid': self.sigmoid,
                          'tanh': self.tanh,
                          'relu': self.relu,
                          'leaky':self.leaky_relu
                          }[nonlinear]
        # 根据随机权重和偏置生成第一组节点
        nodes = self.nonlinear(data.dot(self.Wlist[0]) + self.blist[0])  # 节点= wx+b
        # 如果有多组节点，生成剩余组的节点，横向拼接
        for i in range(1, len(self.Wlist)):
            nodes = np.column_stack((nodes, self.nonlinear(data.dot(self.Wlist[i]) + self.blist[i])))
        return nodes

    # 对测试数据生成节点
    def transform(self, testdata):
        testnodes = self.nonlinear(testdata.dot(self.Wlist[0]) + self.blist[0])
        for i in range(1, len(self.Wlist)):
            testnodes = np.column_stack((testnodes, self.nonlinear(testdata.dot(self.Wlist[i]) + self.blist[i])))
        return testnodes

    def update(self, otherW, otherb):
        self.Wlist += otherW
        self.blist += otherb
