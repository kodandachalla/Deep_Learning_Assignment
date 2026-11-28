import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import edf
import mnist_loader
import copy

train_images, train_labels = mnist_loader.load_mnist(section = 'training', path = 'MNIST', x_dtype=np.float32)
test_images, test_labels = mnist_loader.load_mnist(section = 'testing', path = 'MNIST', x_dtype=np.float32)

# quickly check the shape of data
print('Train data shape: ', train_images.shape)
print('Train labels shape: ', train_labels.shape)
print('Test data shape: ', test_images.shape)
print('Test labels shape: ', test_labels.shape)

# Params
class MLPParams:

    nInputs = None
    nHiddens = None
    nOutputs = None
    nLayers = None
    ActivationClass = None
    enableReg = None
    RegClass = None
    alpha = None
    dropOutProb = None

# MLP
class MLP:

    def __init__(self, params: MLPParams ):
        self.params = params

    def construct(self):

        params = self.params

        nInputs = int(params.nInputs)
        nHiddens = int(params.nHiddens)
        nOutputs = int(params.nOutputs)
        nLayers = int(params.nLayers)
        ActivationClass = params.ActivationClass
        RegClass = params.RegClass
        enableReg = params.enableReg
        alpha = params.alpha
        dropOutProb = params.dropOutProb

        if RegClass is None:
            enableReg = False

        # clean global parameters
        edf.clear_compgraph()

        # input
        x_node = edf.Input()
        y_node = edf.Input()
        loss_nodes = []
        weight_params = []

        # 1st layer
        param_first = edf.AffineParams(nInputs, nHiddens)
        weight_params.append( param_first )
        h = DropOut ( ActivationClass (edf.Affine( param_first, x_node )), dropOutProb)

        # reg
        if enableReg:
            reg_loss_node = RegClass(param_first.A, alpha)
            loss_nodes.append(reg_loss_node)
            reg_loss_node = RegClass(param_first.b, alpha)
            loss_nodes.append(reg_loss_node)

        for i in range(nLayers - 1):

            # hidden layer
            param = edf.AffineParams(nHiddens, nHiddens)
            weight_params.append(param)
            h = DropOut ( ActivationClass ( edf.Affine(param, h) ), dropOutProb)

            if enableReg:
                reg_loss_node = RegClass(param.A, alpha)
                loss_nodes.append(reg_loss_node)
                reg_loss_node = RegClass(param.b, alpha)
                loss_nodes.append(reg_loss_node)

        # the last layer
        param_last = edf.AffineParams(nHiddens, nOutputs)
        weight_params.append( param_last )
        #prob_node = DropOut ( edf.Softmax (ActivationClass ( edf.Affine(param, h) )), dropOutProb)
        prob_node = edf.Softmax(edf.Affine(param_last, h))

        if enableReg:
            reg_loss_node = RegClass(param_last.A, alpha)
            loss_nodes.append(reg_loss_node)
            reg_loss_node = RegClass(param_last.b, alpha)
            loss_nodes.append(reg_loss_node)

        # loss
        crossloss_node = edf.CrossEntropyLoss(prob_node, y_node)
        sum_node = AverageMiniBatch(crossloss_node)
        loss_nodes.append(sum_node)

        # probability
        self.x_node = x_node
        self.y_node = y_node
        self.loss_node = Add(loss_nodes)
        self.prob_node = prob_node
        self.output_node = prob_node
        self.weight_params = weight_params

    def forward(self, X,y = None):

        if y is None:
            y = np.ones_like ( X[:,0],dtype =np.int32)

        # parse input
        self.x_node.value = X
        self.y_node.value = y

        # run
        edf.Forward()

        # get output
        output = np.round(self.output_node.value)

        return output

    def load (self):
        print("TBA")

    def record (self):
        self.rep = copy.deepcopy(self)

# Add
class Add(edf.CompNode):

    def __init__(self, x_list):
        edf.CompNodes.append(self)
        self.x_list = x_list

    def forward(self):

        value = np.zeros_like(self.x_list[0].value, self.x_list[0].value.dtype)

        for x in self.x_list:
            value += x.value

        self.value = value

    def backward(self):

        for x in self.x_list:
            x.addgrad(np.ones_like(x.value, x.value.dtype)* self.grad[0])

# Average loss over a minibach
class AverageMiniBatch(edf.CompNode):

    def __init__(self, x):
        edf.CompNodes.append(self)
        self.x = x

    def forward(self):
        value = np.average(self.x.value)
        self.value = np.resize(value, (1, 1))

    def backward(self):
        self.x.addgrad(np.ones_like(self.x.value, self.x.value.dtype)/self.x.value.size* self.grad[0])

# ReLU
class ReLU(edf.CompNode):
    def __init__(self, x):
        edf.CompNodes.append(self)
        self.x = x

    def forward(self):
        self.value = np.maximum(0, self.x.value)
        # pass

    def backward(self):
        # pass
        v = np.ones_like(self.x.value)
        v[self.x.value <= 0.0] = 0.0
        self.x.addgrad(self.grad * v)

# Dropout
class DropOut ( edf.CompNode ):

    def __init__(self, x, dropout_prob = 0.5):
        edf.CompNodes.append(self)
        self.x = x
        self.dropout_prob = dropout_prob

    def forward(self):

        mask = np.ones_like(self.x.value)
        value = self.x.value
        if edf.enable_dropout:
            samples = np.random.rand ( *self.x.value.shape )

            mask = np.where ( samples < self.dropout_prob, np.zeros_like(mask), np.ones_like(mask))
            value = np.array( mask * self.x.value,dtype =  edf.DT)

        self.mask = np.array( mask , dtype = edf.DT)
        self.value = value
        
        
        
        
    def backward(self):
        self.x.addgrad(self.grad * self.mask) 
        
# basic gradient descent method
class GDOptimizer:

    def __init__(self):
        print("")

    def initialize (self):
        print("")
           
    def updateParameters (self):

        for p in edf.Parameters:
            p.UpdateParameters()

def run_epoch(batch_size, data, labels, x_node, y_node, prob_node, loss_node = None, optimizer=GDOptimizer(), transformer = None):

    num_samples = len(data)
    total_err = 0.0
    num_batches = num_samples//batch_size


    for i in range(num_batches):
        start, end = i*batch_size, (i+1)*batch_size

        # load supervised training data
        if transformer is None:
            x_node.value = data[start:end].reshape(end - start, -1)
        else:
            x_node.value = transformer.transform ( data[start:end] ).reshape(end - start, -1)

        y_node.value = labels[start:end]

        #  forward
        edf.Forward()

        # compute error
        total_err += np.sum(np.not_equal(np.argmax(prob_node.value, axis=1), y_node.value))


        # step
        if loss_node:

            # backpropagation
            edf.Backward(loss_node)
            optimizer.updateParameters()

        if i>0 and i%400 == 0:
            print ("\t Batch {}/{}".format(i, num_batches))

    return 100*total_err/num_samples

def train_and_test(num_epochs, batch_size, x_node, y_node, prob_node, loss_node, optimizer=GDOptimizer(), transformer=None, enable_dropout = False):

    train_err_log = []
    test_err_log = []

    # initialize optimizer
    optimizer.initialize()

    for epoch in range(num_epochs):

        print("Epoch: {}/{} (learning rate: {})".format(epoch+1, num_epochs, edf.learning_rate))

        edf.enable_dropout = enable_dropout
        train_err = run_epoch(batch_size, train_images, train_labels, x_node, y_node, prob_node, loss_node, optimizer, transformer)
        train_err_log.append(train_err)
        print ("\t Training Error {:.2f} %".format(train_err))

        edf.enable_dropout = False
        test_err = run_epoch(len(test_images), test_images, test_labels, x_node, y_node, prob_node, None, optimizer, None)
        test_err_log.append(test_err)
        print ("\t Test Error {:.2f} %".format(test_err))

        # print out the error late per label.
        for i in range(10):
            err_n_per_i = np.sum(np.not_equal(np.argmax(prob_node.value[y_node.value==i], axis=1), y_node.value[y_node.value==i]))
            n_per_i = np.sum(y_node.value==i)
            print( i," : ", err_n_per_i,'/', n_per_i,'  ', '%.2f' % (err_n_per_i / n_per_i))


    return train_err_log, test_err_log

def plot(train_err_log, test_err_log):

    plt.xlabel("epochs")
    plt.ylabel("error (%)")
    plt.plot(np.arange(len(test_err_log)), test_err_log, color='red')
    plt.plot(np.arange(len(train_err_log)), train_err_log, color='blue')
    plt.legend(['test error', 'train error'], loc='upper right')
    plt.show()
    plt.clf()


