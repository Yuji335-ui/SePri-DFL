import numpy as np
from sklearn import preprocessing
import tensorflow.keras as keras
from tool import scaler
from nodege import node_generator

# 这个类是根据输入数据来构建宽度学习结构的
class broadnet_enhmap:
    def __init__(self,
                 maptimes=10,  # 特征节点的数量
                 enhencetimes=10,  # 增强节点的数量
                 traintimes=100,
                 map_function='linear',
                 enhence_function='linear',
                 batchsize='auto',
                 acc=1,
                 mapstep=1,
                 enhencestep=1,
                 reg=0.001):
        self._maptimes = maptimes
        self._enhencetimes = enhencetimes
        self._batchsize = batchsize
        self._traintimes = traintimes
        self._acc = acc
        self._mapstep = mapstep
        self._enhencestep = enhencestep
        self._reg = reg
        self._map_function = map_function
        self._enhence_function = enhence_function

        # 下面的属性是公共的
        self.W = 0  # 网络的权重
        self.P = 0
        self.pesuedoinverse = 0  # 隐藏层特征的伪逆
        self.normalscaler = scaler()  # 标准化
        self.onehotencoder = preprocessing.OneHotEncoder()
        self.mapping_generator = node_generator()
        self.enhence_generator = node_generator(whiten=True)
        self.local_mapgeneratorlist = []
        self.local_enhgeneratorlist = []

    def feafit(self, oridata):#生成了增强层
        if self._batchsize == 'auto':
            self._batchsize = oridata.shape[1]
        data = self.normalscaler.transform(oridata)  # 标准化
        # label = self.onehotencoder.fit_transform(np.mat(orilabel).T)
        # 生成增强节点
        self.mappingdata = self.mapping_generator.generator_nodes(data, self._batchsize, self._maptimes, self._map_function,0)
        self.enhencedata = self.enhence_generator.generator_nodes(self.mappingdata, self._enhencetimes, self._enhencetimes,
                                                             self._enhence_function,1)



    def fitt(self, oridata, label, mappingdata, enhencedata):#生成了增强层和映射层，并计算了伪逆
        if self._batchsize == 'auto':
            self._batchsize = oridata.shape[1]
        data = self.normalscaler.transform(oridata)  # 标准化
        # label = self.onehotencoder.fit_transform(np.mat(orilabel).T)
        label = keras.utils.to_categorical(label, 27)  # 标签转化为one hot
        # 生成映射层和增强层
        #enhencedata = self.enhence_generator.generator_nodes(mappingdata, self._enhencetimes, self._enhencetimes,                                              self._enhence_function,1)
        inputdata = np.column_stack((mappingdata, enhencedata))  # 输入
        self.pesuedoinverse = self.pinv(inputdata)
        self.P = np.mat(np.eye(inputdata.shape[1]) + inputdata.T.dot(inputdata)).I  # P*A.T=A+
        self.W = self.pesuedoinverse.dot(label)  # W=伪逆.dotY

    def fit(self, oridata, label):#生成了增强层和映射层，并计算了伪逆
        if self._batchsize == 'auto':
            self._batchsize = oridata.shape[1]
        data = self.normalscaler.transform(oridata)  # 标准化
        # label = self.onehotencoder.fit_transform(np.mat(orilabel).T)
        label = keras.utils.to_categorical(label, 27)  # 标签转化为one hot

        # 生成映射层和增强层
        mappingdata = self.mapping_generator.generator_nodes(data, self._batchsize, self._maptimes, self._map_function,0)
        enhencedata = self.enhence_generator.generator_nodes(mappingdata, self._enhencetimes, self._enhencetimes,
                                                             self._enhence_function,1)
        inputdata = np.column_stack((mappingdata, enhencedata))  # 输入

        self.A = inputdata
        self.pesuedoinverse = self.pinv(inputdata)
        self.P = np.mat(np.eye(inputdata.shape[1]) + inputdata.T.dot(inputdata)).I  # P*A.T=A+
        self.W = self.pesuedoinverse.dot(label)  # W=伪逆.dotY

    def fitRes(self, oridata, label):#生成了增强层和映射层，并计算了伪逆
        if self._batchsize == 'auto':
            self._batchsize = oridata.shape[1]
        data = self.normalscaler.transform(oridata)  # 标准化
        # label = self.onehotencoder.fit_transform(np.mat(orilabel).T)
        # 生成映射层和增强层
        mappingdata = self.mapping_generator.generator_nodes(data, self._batchsize, self._maptimes, self._map_function,0)
        enhencedata = self.enhence_generator.generator_nodes(mappingdata, self._enhencetimes, self._enhencetimes,
                                                             self._enhence_function,1)
        inputdata = np.column_stack((mappingdata, enhencedata))  # 输入

        self.pesuedoinverse = self.pinv(inputdata)
        self.P = np.mat(np.eye(inputdata.shape[1]) + inputdata.T.dot(inputdata)).I  # P*A.T=A+
        self.W = self.pesuedoinverse.dot(label)  # W=伪逆.dotY

    def pinv(self, A):  # 求伪逆
        return np.mat(np.eye(A.shape[1]) + A.T.dot(A)).I.dot(A.T)  # np.mat创建矩阵； .I为求逆矩阵

    # np.eye生成对角阵，主对角线上元素为1，其余位置均为0,也可用于生成onehot

    def decode(self, Y_onehot):  ############
        Y = []
        for i in range(Y_onehot.shape[0]):
            lis = np.ravel(Y_onehot[i, :]).tolist()  # 多维到1维并存在列表中
            #print(lis)
            Y.append(lis.index(max(lis)))  # index(1)为返回列表中1的位置。
        return np.array(Y)

    def accuracy(self, predictlabel, label):
        label = np.ravel(label).tolist()
        predictlabel = predictlabel.tolist()
        count = 0
        for i in range(len(label)):
            if label[i] == predictlabel[i]:
                count += 1
        return (round(count / len(label), 27))

    def predict(self, testdata: object) -> object:
        testdata = np.asarray(testdata)
        testdata = self.normalscaler.transform(testdata)  # 标准化
        test_inputdata = self.transform(testdata)
        softlabel = test_inputdata.dot(self.W)
        hardlabel = self.decode(softlabel)
        return softlabel, hardlabel  # 对WX decode

    def predictSoft(self, soft):
        hardlabel = self.decode(soft)
        return hardlabel  # 对WX decode

    def transform(self, data):  # 合并增强和映射构成输入
        mappingdata = self.mapping_generator.transform(data)  # 这个transform为对测试数据生成节点
        enhencedata = self.enhence_generator.transform(mappingdata)
        inputdata = np.column_stack((mappingdata, enhencedata))
        return inputdata

    def incremental_input(self, traindata,extratraindata, extratrainlabel):  # 增量学习
        data = self.normalscaler.transform(traindata)  # 标准化
        data = self.transform(data)  # 生成输入

        xdata = self.normalscaler.transform(extratraindata)  # 标准化
        xdata = self.transform(xdata).T  # 生成输入
        extratrainlabel = keras.utils.to_categorical(extratrainlabel, 27).T  # 标签转化为one hot
        # extratrainlabel = self.onehotencoder.transform(np.mat(extratrainlabel).T).T   和上面的一个意思

        DT = xdata.T.dot(self.pesuedoinverse)
        CT = xdata.T - DT.dot(data)
        B = self.pinv(CT) if (CT.T == 0).any() else self.pesuedoinverse.dot(DT.T).dot(
            np.mat((DT.dot(DT.T) + np.eye(DT.shape[0]))).I)

        self.W = self.W + B.dot((extratrainlabel.T - xdata.T.dot(self.W)))
        self.pesuedoinverse = np.column_stack((self.pesuedoinverse - B.dot(DT), B))

    def newincremental_input(self, traindata,extratraindata, extratrainlabel):  # 增量学习
        data = self.normalscaler.transform(traindata)  # 标准化
        data = self.transform(data)  # 生成输入

        xdata = self.normalscaler.transform(extratraindata)  # 标准化
        xdata = self.transform(xdata).T  # 生成输入
        extratrainlabel = keras.utils.to_categorical(extratrainlabel, 27).T  # 标签转化为one hot
        # extratrainlabel = self.onehotencoder.transform(np.mat(extratrainlabel).T).T   和上面的一个意思

        self.pesuedoinverse = self.pinv(data)
        DT = xdata.T.dot(self.pesuedoinverse)
        CT = xdata.T - DT.dot(data)
        B = self.pinv(CT) if (CT.T == 0).any() else self.pesuedoinverse.dot(DT.T).dot(
            np.mat((DT.dot(DT.T) + np.eye(DT.shape[0]))).I)

        self.W = self.W + B.dot((extratrainlabel.T - xdata.T.dot(self.W)))
        self.pesuedoinverse = np.column_stack((self.pesuedoinverse - B.dot(DT), B))