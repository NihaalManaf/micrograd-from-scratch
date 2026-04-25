# I'm trying to build micrograd or atleast a variant of it from scratch to ensure I understand the concepts and how it works.

import math
import random

class Value:

    def __init__(self, data, children=None, operand = None):
        self.data: float = data
        self.grad: float = 0
        self.children = children or []
        self.operand = operand

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other) 
        out: Value = Value(self.data + other.data, [self, other], '+')
        return out

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        other = other if isinstance(other, Value) else Value(other) 
        out: Value = Value(self.data - other.data, [self, other], '-')
        return out

    def __mul__(self, other):
       other = other if isinstance(other, Value) else Value(other) 
       out: Value = Value(self.data * other.data, [self, other], '*')
       return out

    def __pow__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data ** other.data, [self, other], '**')
        return out

       
    def __rmul__(self, other):
        out: Value = self * other
        return out

    def __str__(self):
        return f"Value = {self.data} | Gradient = {self.grad}"
    
    def tanh(self):
        return Value(math.tanh(self.data), [self], 'tanh')
    
    def backward(self):
        topo = topo_sort(self)
        self.grad = 1

        for value in topo:
            value._backward()

    def _backward(self):
        if self.operand == '+':
            for child in self.children:
                child.grad += self.grad

        elif self.operand == '-':
            first, second = self.children
            first.grad += self.grad
            second.grad -= self.grad

        elif self.operand == '*':
            first, second = self.children
            first.grad += second.data * self.grad
            second.grad += first.data * self.grad

        elif self.operand == '**':
            first, second = self.children
            first.grad += second.data * (first.data ** (second.data - 1)) * self.grad

        elif self.operand == 'tanh':
            child: Value = self.children[0] #the only child 
            child.grad += (1 - self.data ** 2) * self.grad


        else: # This is for leaf node
            pass

def topo_sort(value: Value) -> list:

    reversed_list = []
    visited = set[Value]()

    def topo_sort_helper(child: Value):

        if child not in visited:
            visited.add(child)

            for x in child.children:
                topo_sort_helper(x)
            
            reversed_list.append(child)
            
    topo_sort_helper(value)
    reversed_list.reverse()
    return reversed_list

class Neuron:
    
    def __init__(self, no_of_inputs, activation='tanh'):
        self.bias = Value(random.uniform(-1,1))
        self.weights = [Value(random.uniform(-1,1)) for _ in range(no_of_inputs)]
        self.activation=activation

    def __call__(self, inputs) -> Value:
        pairs = zip(inputs, self.weights)
        total = Value(0)

        for pair in pairs:
            total += pair[0] * pair[1]

        total += self.bias

        if self.activation == 'tanh':
            return total.tanh()
        else:
            return total

    def parameters(self):
        return self.weights + [self.bias]

class Layer:
 
    def __init__(self, no_of_inputs, no_of_neurons): # number of outputs determine the number of nuerons in the next layer
        self.no_of_neurons =  no_of_neurons
        self.no_of_inputs = no_of_inputs
        self.layer = [Neuron(no_of_inputs) for _ in range(no_of_neurons)]

    def __call__(self, inputs) -> list[Value]:
        outputs = [item(inputs) for item in self.layer]
        return outputs

    def parameters(self):
        return [neuron.parameters() for neuron in self.layer]

class NeuralNetwork:

    def __init__(self, no_of_inputs, layer_dimensions): # eg [1,4,2], [4, 4, 1]
        self.layer_dimensions = layer_dimensions
        self.layers =[]
        for i in self.layer_dimensions:
            layer = Layer(no_of_inputs, i)
            self.layers.append(layer)
            no_of_inputs = i
        
    
    def __call__(self, inputs):
        for layer in self.layers:
            output = layer(inputs)
            inputs = output
        return output[0] if len(output) == 1 else output
    
    def parameters(self):
        return [neuron for layer in self.layers for neuron in layer.parameters()]
    

def print_params(nn: NeuralNetwork):
    x = 1
    for points in nn.parameters():
        print(f"neuron {x} -----")
        for point in points:
            print(point)
        x += 1


# Create a dataset x with 6 sets of inputs (each is a list of Value) and a corresponding y_target for each set.
# Each example is a dict with 'inputs' and 'y_target' fields.

dataset = [
    {'inputs': [Value(1), Value(2), Value(3)], 'y_target': Value(1)},
    {'inputs': [Value(4), Value(5), Value(6)], 'y_target': Value(-1)},
    {'inputs': [Value(7), Value(8), Value(9)], 'y_target': Value(-1)},
    {'inputs': [Value(0), Value(-1), Value(-2)], 'y_target': Value(0.7)},
    {'inputs': [Value(1), Value(0), Value(-1)], 'y_target': Value(-1)},
    {'inputs': [Value(-3), Value(-2), Value(-1)], 'y_target': Value(0.5)}
]

# create an array of y_target for MSE calculation later
y_targets = [row['y_target'] for row in dataset]
nn = NeuralNetwork(3, [4, 4, 1]) # defining the neural network yippieee
epochs = 10000

for i in range(epochs):
    
    #forward pass
    y_preds = [] 
    for row in dataset:
        x = row['inputs']
        y_pred = nn(x) ## running the forward pass for each input set
        y_preds.append(y_pred)

    #compute loss
    loss = sum((y_pred - y_target) ** 2 for y_pred, y_target in zip(y_preds, y_targets))
    print(loss)

    #backward pass
    loss.backward()

    #gradient descent and reset gradient
    learning_rate = 0.02
    for neuron in nn.parameters():
        for param in neuron:
            param.data -= learning_rate * param.grad
            param.grad = 0

print("\n\n\nComparing predicted (y_pred) vs target (y_target) values:")
for y_pred, y_target in zip(y_preds, y_targets):
    print(f"y_pred: {y_pred}, y_target: {y_target}")

