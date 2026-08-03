"""
Minimal reverse-mode autodiff engine for 2D numpy arrays.
Built from scratch (no torch/tensorflow available in this sandbox) to implement
genuine trainable LSTM / CNN-BiLSTM-Attention / ANFIS architectures with real
backpropagation, for the FertiGuard-AI hybrid AI benchmark (Module 1).
"""
import numpy as np

class Tensor:
    __slots__ = ("data", "grad", "_backward", "_prev", "requires_grad")

    def __init__(self, data, _prev=(), requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_prev)
        self.requires_grad = requires_grad

    def __repr__(self):
        return f"Tensor(shape={self.data.shape})"

    # ---- ops ----
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, (self, other))
        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, (self, other))
        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)
        out._backward = _backward
        return out

    def __sub__(self, other):
        return self + (other * -1.0 if isinstance(other, Tensor) else Tensor(-np.asarray(other), requires_grad=False))

    def matmul(self, other):
        out = Tensor(self.data @ other.data, (self, other))
        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad
        out._backward = _backward
        return out

    def sigmoid(self):
        s = 1.0 / (1.0 + np.exp(-np.clip(self.data, -30, 30)))
        out = Tensor(s, (self,))
        def _backward():
            self.grad += out.grad * s * (1 - s)
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,))
        def _backward():
            self.grad += out.grad * (1 - t ** 2)
        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(np.clip(self.data, -30, 30))
        out = Tensor(e, (self,))
        def _backward():
            self.grad += out.grad * e
        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data / other.data, (self, other))
        def _backward():
            self.grad += _unbroadcast(out.grad / other.data, self.data.shape)
            other.grad += _unbroadcast(-out.grad * self.data / (other.data**2), other.data.shape)
        out._backward = _backward
        return out

    def relu(self):
        r = np.maximum(0, self.data)
        out = Tensor(r, (self,))
        def _backward():
            self.grad += out.grad * (self.data > 0)
        out._backward = _backward
        return out

    def sum(self):
        out = Tensor(np.sum(self.data), (self,))
        def _backward():
            self.grad += out.grad * np.ones_like(self.data)
        out._backward = _backward
        return out

    def mean(self):
        n = self.data.size
        out = Tensor(np.mean(self.data), (self,))
        def _backward():
            self.grad += out.grad * np.ones_like(self.data) / n
        out._backward = _backward
        return out

    def square(self):
        out = Tensor(self.data ** 2, (self,))
        def _backward():
            self.grad += out.grad * 2 * self.data
        out._backward = _backward
        return out

    def softmax_rows(self):
        z = self.data - np.max(self.data, axis=1, keepdims=True)
        e = np.exp(z)
        s = e / np.sum(e, axis=1, keepdims=True)
        out = Tensor(s, (self,))
        def _backward():
            # Jacobian-vector product for row-wise softmax
            for i in range(s.shape[0]):
                si = s[i].reshape(-1, 1)
                J = np.diagflat(si) - si @ si.T
                self.grad[i] += J @ out.grad[i]
        out._backward = _backward
        return out

    def concat_cols(self, other):
        out = Tensor(np.concatenate([self.data, other.data], axis=1), (self, other))
        c = self.data.shape[1]
        def _backward():
            self.grad += out.grad[:, :c]
            other.grad += out.grad[:, c:]
        out._backward = _backward
        return out

    # ---- backward ----
    def backward(self):
        topo, visited = [], set()
        def build(v):
            if id(v) not in visited:
                visited.add(id(v))
                for p in v._prev:
                    build(p)
                topo.append(v)
        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


def _unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


def zeros(shape):
    return Tensor(np.zeros(shape))


def randn(shape, scale=0.1, seed=None):
    rng = np.random.default_rng(seed)
    return Tensor(rng.standard_normal(shape) * scale)
