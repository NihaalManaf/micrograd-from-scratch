# I'm trying to build micrograd or atleast a variant of it from scratch to ensure I understand the concepts and how it works.

from typing import Any


import math

class Value:

    def __init__(self, data, children=[], operand = None):
        self.data: float = data
        self.grad: float = 0
        self.children = children
        self.operand = operand

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other) #doesn't feel very memory efficient
        out: Value = Value(self.data + other.data, [self, other], '+')
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
       other = other if isinstance(other, Value) else Value(other) 
       out: Value = Value(self.data * other.data, [self, other], '*')
       return out
       
    def __rmul__(self, other):
        out: Value = self * other
        return out

    def __str__(self):
        return f"Value = {self.data} | Gradient = {self.grad}"
    
    def tanh(self):
        return Value(math.tanh(self.data), [self], 'tanh')
    
    def backward(self):
        if self.operand == '+':
            for child in self.children:
                child.grad += self.grad

        elif self.operand == '*':
            first, second = self.children
            first.grad += second.data * self.grad
            second.grad += first.data * self.grad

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


x1 = Value(2)
w1 = Value(1)

x2 = Value(1)
w2 = Value(-2)

b = 2

# This is one forward pass
x1w1 = x1*w1
x2w2 = x2*w2
x3_ = x1w1 + x2w2
x3 = x3_ + b
o = x3.tanh()

# This is a backward pass
o.grad = 1
topo_list = topo_sort(o)

for value in topo_list:
    value.backward()


print("x1:", x1)
print("w1:", w1)
print("x2:", x2)
print("w2:", w2)
print("x1w1:", x1w1)
print("x2w2:", x2w2)
print("x3:", x3)
print("o:", o)



