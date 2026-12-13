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
import smallNORBpkl_loader

def get_Dataset():
    x_train, y_train, x_test, y_test = smallNORBpkl_loader.smallnorb_loader()
    # length = len(y_tr)
    # y_train = np.zeros((length, 5))
    # for i in range(length):
    #     y_train[i][int(y_tr[i])] = 1.0
    return x_train, y_train, x_test, y_test
if __name__ == '__main__':
    x_train, y_train, x_test, y_test = get_Dataset()  # 此时ytest为[01234012340123401234……],shape 为[24300,]// xtest为[24300,2048]32x32x2

    clienttraindatas = {}
    clienttrainlabels = {}
    # 共同的测试集
    testdata = x_test
    testlabel = y_test
    DIRICHLET_ALPHA = 0.3
    client_idcs = dirichlet_split_noniid(y_train, alpha=DIRICHLET_ALPHA, n_clients=num)
    # 为六个客户端分配数据，每个客户端分配1000个
    for i in range(num):
        clienttraindata = np.array([x_train[idc] for idc in client_idcs[i]])
        clienttrainlabel = np.array([y_train[idc] for idc in client_idcs[i]])

        clienttraindatas[i] = clienttraindata
        clienttrainlabels[i] = clienttrainlabel
    print(2)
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
