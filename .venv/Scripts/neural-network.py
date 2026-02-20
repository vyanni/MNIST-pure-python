import os
import re
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

handWritten = pd.read_csv('C:/ANONYMIZED-DIRECTORY/NeuralNetworkData/MNIST_CSV/mnist_train.csv', header=None)
dataArray = np.array(handWritten)
dataArray = dataArray.T
trainingArray = dataArray[1:, :]
trainingArray = trainingArray / 255
n, m = dataArray.shape

numIterations = 100

def readParameters():
    parameterFileList = os.listdir("C:/ANONYMIZED-DIRECTORY//NeuralNetworkData/OutputTest/Parameters")

    if parameterFileList:
        fileIndices = []
        for file in parameterFileList:
            match = re.match(r"parameters-testSample(\d+)\.npz", file)
            if match:
                fileIndices.append(int(match.group(1)))

        mostRecentIndex = max(fileIndices) if fileIndices else 0
        parameterFile = np.load(f"C:/ANONYMIZED-DIRECTORY//NeuralNetworkData/OutputTest/Parameters/parameters-testSample{mostRecentIndex}.npz")

        W1 = parameterFile['W1']
        W2 = parameterFile['W2']
        W3 = parameterFile['W3']
        B1 = parameterFile['B1']
        B2 = parameterFile['B2']
        B3 = parameterFile['B3']

        return W1, W2, W3, B1, B2, B3, mostRecentIndex
    else:
        return None

def saveParameters(W1, W2, W3, B1, B2, B3, mostRecentIndex):
    filePath = f"C:/ANONYMIZED-DIRECTORY//NeuralNetworkData/OutputTest/Parameters/parameters-testSample{mostRecentIndex+1}.npz"
    parameterFile = np.savez(filePath, W1 = W1, W2 = W2, W3 = W3, B1 = B1, B2 = B2, B3 = B3)

def start_network():
    W1 = np.random.rand(32, 784) - 0.5
    W2 = np.random.rand(32, 32) - 0.5
    W3 = np.random.rand(10, 32) - 0.5

    B1 = np.random.rand(32, 1) - 0.5
    B2 = np.random.rand(32, 1) - 0.5
    B3 = np.random.rand(10, 1) - 0.5

    return W1, W2, W3, B1, B2, B3

def ReLU(x):
    return np.maximum(x, 0)

def deriv_ReLU(x):
    return x > 0

def softmax(x):
    sm = (np.exp(x) / sum(np.exp(x)))
    return sm

def forward_prop(W1, W2, W3, B1, B2, B3, dataArr):
    z1 = W1.dot(dataArr) + B1
    a1 = ReLU(z1)

    z2 = W2.dot(a1) + B2
    a2 = ReLU(z2)

    z3 = W3.dot(a2) + B3
    a3 = softmax(z3)
    return a3, a2, a1, z1, z2

def backwards_prop(a3, a2, a1, w3, w2, w1, z2, z1, y_one_hot, m_examples, dataArr):
    dCdA3 = (a3 - y_one_hot)
    dCdW3 = (1/m_examples) * dCdA3.dot(a2.T)
    dCdB3 = (1/m_examples) * np.sum(dCdA3, axis=1, keepdims=True)

    dCdA2 = np.dot(w3.T, dCdA3) * deriv_ReLU(z2)
    dCdW2 = (1/m_examples) * dCdA2.dot(a1.T)
    dCdB2 = (1/m_examples) * np.sum(dCdA2, axis=1, keepdims=True)

    dCdA1 = np.dot(w2.T, dCdA2) * deriv_ReLU(z1)
    dCdW1 = (1/m_examples) * dCdA1.dot(dataArr.T)
    dCdB1 = (1/m_examples) * np.sum(dCdA1, axis=1, keepdims=True)

    return dCdW3, dCdB3, dCdW2, dCdB2, dCdW1, dCdB1

def get_predictions(a3):
    return np.argmax(a3, 0)

def get_accuracy(predictions, y_ideal):
    return (np.sum(predictions == y_ideal) / y_ideal.size) * 100

def one_hot(y_ideal):
    one_hot_Y = np.zeros((y_ideal.size, y_ideal.max() + 1))
    one_hot_Y[np.arange(y_ideal.size), y_ideal] = 1
    one_hot_Y = one_hot_Y.T
    return one_hot_Y

def updateParameters(W3, W2, W1, B3, B2, B1, dCdW3, dCdB3, dCdW2, dCdB2, dCdW1, dCdB1, eta):
    W3 = W3 - eta * dCdW3
    B3 = B3 - eta * dCdB3

    W2 = W2 - eta * dCdW2
    B2 = B2 - eta * dCdB2

    W1 = W1 - eta * dCdW1
    B1 = B1 - eta * dCdB1

    return W3, W2, W1, B3, B2, B1

def gradient_descent(dataArr, y_one_hot, iterations, eta, previousParameters, W1, W2, W3, B1, B2, B3):
    if previousParameters == False:
        W1, W2, W3, B1, B2, B3 = start_network()
    for i in range(iterations):
        a3, a2, a1, z1, z2 = forward_prop(W1, W2, W3, B1, B2, B3, dataArr)
        dCdW3, dCdB3, dCdW2, dCdB2, dCdW1, dCdB1 = backwards_prop(a3, a2, a1, W3, W2, W1, z2, z1, y_one_hot, m, dataArr)
        W3, W2, W1, B3, B2, B1 = updateParameters(W3, W2, W1, B3, B2, B1, dCdW3, dCdB3, dCdW2, dCdB2, dCdW1, dCdB1, eta)
        if i % 10 == 0:
            print("Iteration: ", i)
            predictions = get_predictions(a3)
            print("Accuracy: ", get_accuracy(predictions, y_ideal), "%")
    return W1, W2, W3, B1, B2, B3

y_ideal = dataArray[0, :]
y_one_hot = one_hot(y_ideal)

parameters = readParameters()
if parameters:
    W1, W2, W3, B1, B2, B3, mostRecentIndex = parameters
    W1, W2, W3, B1, B2, B3 = gradient_descent(trainingArray, y_one_hot, numIterations, 0.1, True, W1, W2, W3, B1, B2, B3)
    saveParameters(W1, W2, W3, B1, B2, B3, mostRecentIndex)
else:
    W1, W2, W3, B1, B2, B3 = gradient_descent(trainingArray, y_one_hot, numIterations, 0.1, False, 0, 0, 0, 0, 0, 0)
    saveParameters(W1, W2, W3, B1, B2, B3, 0)


def predictor(W1, W2, W3, B1, B2, B3, dataArr):
    new_a3, _, _, _, _ = forward_prop(W1, W2, W3, B1, B2, B3, dataArr)
    predictions = get_predictions(new_a3)
    return predictions

def test_predictions(imageIndex, W1, W2, W3, B1, B2, B3, dataArr, counter):
    current_img = dataArr[:, imageIndex, None]
    predictions = predictor(W1, W2, W3, B1, B2, B3, current_img)

    realNum = y_ideal[imageIndex]

    print("\n\nIndex: ", imageIndex + 1)
    print("Prediction: ", predictions)
    print("Answer: ", realNum)

    current_img = current_img.reshape((28, 28)) * 255
    plt.gray()
    plt.imshow(current_img, interpolation='nearest')
    #plt.show()
    counter = counter + 1
    plt.savefig(f'C:/ANONYMIZED-DIRECTORY//NeuralNetworkData/OutputTest/output_image{imageIndex+1}.png')
    return counter

counter = 0
for i in range(5):
    counter = test_predictions(i, W1, W2, W3, B1, B2, B3, trainingArray, counter)

while True:
    print("Examples Above")

    index = int(input("Enter an index: "))
    counter = test_predictions(index, W1, W2, W3, B1, B2, B3, trainingArray, counter)


