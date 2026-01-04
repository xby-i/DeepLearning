# numpy_cnn_mnist.py  —— 实验二：NumPy 实现 CNN（MNIST）
# 依赖：numpy, matplotlib, scikit-learn（用于从 OpenML 下载 MNIST）
from __future__ import annotations
import time, math
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.utils import shuffle as sk_shuffle

# ---------------------------
# 实用函数：激活 & one-hot
# ---------------------------
def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)

def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)

def softmax(x: np.ndarray) -> np.ndarray:
    # 数值稳定：减去行最大值
    x = x - np.max(x, axis=1, keepdims=True)
    expx = np.exp(x)
    return expx / (np.sum(expx, axis=1, keepdims=True) + 1e-12)

def to_one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    out = np.zeros((y.shape[0], num_classes), dtype=np.float64)
    out[np.arange(y.shape[0]), y] = 1.0
    return out

# ---------------------------
# 卷积层（互相关实现）
# 输入: (N, H, W, C_in)
# 权重: (K_h, K_w, C_in, C_out)
# 输出: (N, H_out, W_out, C_out)
# ---------------------------
class Conv2D:
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, seed=42):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        self.stride = stride
        self.padding = padding
        rng = np.random.default_rng(seed)
        # He 初始化（适合 ReLU）
        limit = math.sqrt(2.0 / (in_channels * self.kernel_size * self.kernel_size))
        self.kernel = rng.normal(0, limit, size=(self.kernel_size, self.kernel_size, in_channels, out_channels))
        self.bias = np.zeros((1, 1, 1, out_channels), dtype=np.float64)
        # 缓存
        self._x = None
        self.d_kernel = np.zeros_like(self.kernel)
        self.d_bias = np.zeros_like(self.bias)

    def _pad(self, x):
        if self.padding == 0:
            return x
        return np.pad(x, ((0,0),(self.padding,self.padding),(self.padding,self.padding),(0,0)), mode="constant")

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        N, H, W, C = x.shape
        x_pad = self._pad(x)
        H_p, W_p = x_pad.shape[1], x_pad.shape[2]
        Kh, Kw = self.kernel_size, self.kernel_size
        Sh, Sw = self.stride, self.stride
        H_out = (H_p - Kh) // Sh + 1
        W_out = (W_p - Kw) // Sw + 1
        out = np.zeros((N, H_out, W_out, self.out_channels), dtype=np.float64)

        # 朴素实现（更易懂；之后可用 sliding_window_view 向量化提速）
        for n in range(N):
            for i in range(H_out):
                for j in range(W_out):
                    h0 = i * Sh
                    w0 = j * Sw
                    patch = x_pad[n, h0:h0+Kh, w0:w0+Kw, :]  # (Kh, Kw, C_in)
                    # (Kh, Kw, C_in, C_out) · (Kh, Kw, C_in) -> (C_out)
                    out[n, i, j, :] = np.tensordot(patch, self.kernel, axes=([0,1,2],[0,1,2]))
        out += self.bias
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # dout: (N, H_out, W_out, C_out)
        x = self._x
        N, H, W, C = x.shape
        x_pad = self._pad(x)
        H_p, W_p = x_pad.shape[1], x_pad.shape[2]
        Kh, Kw = self.kernel_size, self.kernel_size
        Sh, Sw = self.stride, self.stride
        H_out, W_out = dout.shape[1], dout.shape[2]

        dx_pad = np.zeros_like(x_pad)
        self.d_kernel.fill(0.0)
        self.d_bias = np.sum(dout, axis=(0,1,2), keepdims=True)  # (1,1,1,C_out)

        for n in range(N):
            for i in range(H_out):
                for j in range(W_out):
                    h0 = i * Sh
                    w0 = j * Sw
                    # dL/dW += patch * dout
                    patch = x_pad[n, h0:h0+Kh, w0:w0+Kw, :]  # (Kh, Kw, C_in)
                    # (Kh, Kw, C_in, C_out) 累加
                    self.d_kernel += patch[:, :, :, np.newaxis] * dout[n, i, j, :][np.newaxis, np.newaxis, np.newaxis, :]
                    # dL/dx_pad += W * dout
                    dx_pad[n, h0:h0+Kh, w0:w0+Kw, :] += np.tensordot(self.kernel, dout[n, i, j, :], axes=([3],[0]))

        # 去除 padding
        if self.padding == 0:
            dx = dx_pad
        else:
            dx = dx_pad[:, self.padding:-self.padding, self.padding:-self.padding, :]
        return dx

# ---------------------------
# 最大池化层
# 输入: (N, H, W, C)
# 输出: (N, H_out, W_out, C)
# ---------------------------
class MaxPool2D:
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size if isinstance(pool_size, int) else pool_size[0]
        self.stride = stride
        self._x = None
        self._argmax = None  # 记录最大值位置，用于反传

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        N, H, W, C = x.shape
        P, S = self.pool_size, self.stride
        H_out = (H - P) // S + 1
        W_out = (W - P) // S + 1
        out = np.zeros((N, H_out, W_out, C), dtype=np.float64)
        self._argmax = np.zeros_like(out, dtype=np.int32)  # 0..P*P-1

        for n in range(N):
            for i in range(H_out):
                for j in range(W_out):
                    h0 = i * S
                    w0 = j * S
                    window = x[n, h0:h0+P, w0:w0+P, :]  # (P,P,C)
                    # 展平找最大值索引
                    flat = window.reshape(P*P, C)
                    idx = np.argmax(flat, axis=0)  # (C,)
                    out[n, i, j, :] = flat[idx, np.arange(C)]
                    self._argmax[n, i, j, :] = idx
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        x = self._x
        N, H, W, C = x.shape
        P, S = self.pool_size, self.stride
        H_out, W_out = dout.shape[1], dout.shape[2]
        dx = np.zeros_like(x)

        for n in range(N):
            for i in range(H_out):
                for j in range(W_out):
                    h0 = i * S
                    w0 = j * S
                    idx = self._argmax[n, i, j, :]  # (C,)
                    # 把梯度撒回最大值位置
                    for c in range(C):
                        r = idx[c] // P
                        col = idx[c] % P
                        dx[n, h0+r, w0+col, c] += dout[n, i, j, c]
        return dx

# ---------------------------
# 全连接层
# 输入: (N, D_in)  输出: (N, D_out)
# ---------------------------
class Dense:
    def __init__(self, in_features, out_features, weight_init="xavier", seed=42):
        rng = np.random.default_rng(seed)
        if weight_init == "xavier":
            limit = math.sqrt(6.0 / (in_features + out_features))
            W = rng.uniform(-limit, limit, size=(in_features, out_features))
        else:
            W = rng.normal(0, 0.01, size=(in_features, out_features))
        self.w = W.astype(np.float64)
        self.b = np.zeros((1, out_features), dtype=np.float64)
        self._x = None
        self.d_w = np.zeros_like(self.w)
        self.d_b = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.w + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        N = self._x.shape[0]
        self.d_w = (self._x.T @ dout) / N
        self.d_b = np.sum(dout, axis=0, keepdims=True) / N
        dx = dout @ self.w.T
        return dx

# ---------------------------
# 交叉熵（与 Softmax 结合）
# ---------------------------
class CrossEntropyLoss:
    def __init__(self):
        self._p = None
        self._y = None

    def forward(self, logits: np.ndarray, y_true_onehot: np.ndarray) -> float:
        self._y = y_true_onehot
        p = softmax(logits)
        self._p = p
        # 避免 log(0)
        loss = -np.mean(np.sum(y_true_onehot * np.log(p + 1e-12), axis=1))
        return loss

    def backward(self) -> np.ndarray:
        # dL/dz = p - y （Softmax+CE 的简化结果）
        N = self._y.shape[0]
        return (self._p - self._y) / N

# ---------------------------
# Flatten 层（展平）
# ---------------------------
class Flatten:
    def __init__(self):
        self._shape = None
    def forward(self, x):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)
    def backward(self, dout):
        return dout.reshape(self._shape)

# ---------------------------
# CNN 模型
# 结构：Conv(1->16, 3x3, pad=1) -> ReLU -> MaxPool(2x2)
#      -> Flatten -> Dense(16*14*14 -> 128) -> ReLU
#      -> Dense(128 -> 10) -> Softmax
# ---------------------------
class CNN:
    def __init__(self, lr=0.01, weight_decay=0.0):
        self.conv1 = Conv2D(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool1 = MaxPool2D(pool_size=2, stride=2)
        self.flatten = Flatten()
        self.fc1 = Dense(16*14*14, 128)
        self.fc2 = Dense(128, 10)

        self.criterion = CrossEntropyLoss()
        self.lr = lr
        self.weight_decay = weight_decay  # L2 正则强度

    def forward(self, x, training=True):
        # 卷积 + ReLU + 池化
        x = self.conv1.forward(x)
        x_relu1 = relu(x)
        x = self.pool1.forward(x_relu1)
        # 展平 + 全连接 + ReLU
        x = self.flatten.forward(x)
        x1 = self.fc1.forward(x)
        x_relu2 = relu(x1)
        # 输出层
        logits = self.fc2.forward(x_relu2)
        # 缓存中间激活用于反传
        self._cache = (x_relu1, x, x1, x_relu2)
        return logits

    def backward(self, d_logits):
        # 反向：输出层 -> ReLU -> FC1 -> Flatten -> 池化 -> ReLU -> Conv
        x_relu1, x_flat, x1, x_relu2 = self._cache

        # FC2
        dx = self.fc2.backward(d_logits)  # (N,128)
        # ReLU
        dx *= relu_grad(x1)
        # FC1
        dx = self.fc1.backward(dx)        # (N,16*14*14)
        # Flatten
        dx = self.flatten.backward(dx)    # (N,14,14,16)
        # MaxPool 反传
        dx = self.pool1.backward(dx)      # (N,28,28,16) after unpool
        # ReLU
        dx *= relu_grad(x_relu1)
        # Conv
        dx = self.conv1.backward(dx)
        return dx

    def _l2_regularize(self):
        # 仅对权重做 L2：conv kernel, fc1.w, fc2.w（偏置不正则）
        l2 = 0.0
        if self.weight_decay > 0:
            l2 += 0.5 * self.weight_decay * (np.sum(self.conv1.kernel**2) +
                                             np.sum(self.fc1.w**2) + np.sum(self.fc2.w**2))
        return l2

    def _apply_update(self):
        # SGD + L2（权重衰减以“加在梯度上”的方式实现）
        wd = self.weight_decay
        # Conv
        gk = self.conv1.d_kernel + wd * self.conv1.kernel
        gb = self.conv1.d_bias      # 不对 bias 做 L2
        self.conv1.kernel -= self.lr * gk
        self.conv1.bias   -= self.lr * gb
        # FC1
        g1 = self.fc1.d_w + wd * self.fc1.w
        self.fc1.w -= self.lr * g1
        self.fc1.b -= self.lr * self.fc1.d_b
        # FC2
        g2 = self.fc2.d_w + wd * self.fc2.w
        self.fc2.w -= self.lr * g2
        self.fc2.b -= self.lr * self.fc2.d_b

    def train_one_epoch(self, x_train, y_train, batch_size=32):
        N = x_train.shape[0]
        x_train, y_train = sk_shuffle(x_train, y_train, random_state=None)
        num_batches = int(np.ceil(N / batch_size))
        total_loss, total_acc = 0.0, 0.0
        for i in range(num_batches):
            s = i * batch_size
            e = min((i+1) * batch_size, N)
            xb = x_train[s:e]
            yb = y_train[s:e]
            # forward
            logits = self.forward(xb, training=True)
            ce = self.criterion.forward(logits, yb)
            loss = ce + self._l2_regularize()
            # accuracy
            pred = np.argmax(softmax(logits), axis=1)
            label = np.argmax(yb, axis=1)
            acc = np.mean(pred == label)
            # backward
            d_logits = self.criterion.backward()
            self.backward(d_logits)
            # update
            self._apply_update()
            total_loss += loss * (e - s)
            total_acc  += acc  * (e - s)
        return total_loss / N, total_acc / N

    def evaluate(self, x, y, batch_size=128):
        N = x.shape[0]
        num_batches = int(np.ceil(N / batch_size))
        total_loss, total_acc = 0.0, 0.0
        for i in range(num_batches):
            s = i * batch_size
            e = min((i+1) * batch_size, N)
            xb = x[s:e]; yb = y[s:e]
            logits = self.forward(xb, training=False)
            ce = self.criterion.forward(logits, yb)
            loss = ce  # 评估不加正则项（遵循常规做法）
            pred = np.argmax(softmax(logits), axis=1)
            label = np.argmax(yb, axis=1)
            acc = np.mean(pred == label)
            total_loss += loss * (e - s)
            total_acc  += acc  * (e - s)
        return total_loss / N, total_acc / N

# ---------------------------
# 数据加载：OpenML MNIST（避免 TF/Keras 兼容性问题）
# 输出：x_train/x_test -> (N, 28, 28, 1)，y_train/y_test -> onehot
# ---------------------------
# 替换 numpy_cnn_mnist.py 中的 load_mnist_via_openml
def load_mnist_via_openml(limit_train=1000, limit_test=100, seed=42):
    """
    依次尝试：
      A) fetch_openml(name='mnist_784', version=None)
      B) fetch_openml(data_id=554)
      C) 本地文件 mnist.npz （结构同 keras 的 npz）
    返回: x_train, x_test, y_train_oh, y_test_oh
    """
    import os
    rng = np.random.default_rng(seed)

    X = y = None
    # --- A) 按名称，不固定版本 ---
    try:
        from sklearn.datasets import fetch_openml
        print("Loading MNIST from OpenML by name (latest version)...")
        data = fetch_openml(name='mnist_784', version=None, as_frame=False, parser='auto')
        X = data.data.astype(np.float64).reshape(-1, 28, 28, 1) / 255.0
        y = data.target.astype(np.int64)
    except Exception as e1:
        # --- B) 按 data_id=554 ---
        try:
            from sklearn.datasets import fetch_openml
            print("OpenML by name failed. Trying data_id=554 ...")
            data = fetch_openml(data_id=554, as_frame=False, parser='auto')
            X = data.data.astype(np.float64).reshape(-1, 28, 28, 1) / 255.0
            y = data.target.astype(np.int64)
        except Exception as e2:
            # --- C) 本地 mnist.npz ---
            print("OpenML failed. Trying local mnist.npz ...")
            if os.path.exists("mnist.npz"):
                with np.load("mnist.npz") as f:
                    x_tr, y_tr = f["x_train"], f["y_train"]
                    x_te, y_te = f["x_test"],  f["y_test"]
                # 组合成与 OpenML 一致的 X/y，再自行切分
                X_full = np.concatenate([x_tr, x_te], axis=0).astype(np.float64)
                y_full = np.concatenate([y_tr, y_te], axis=0).astype(np.int64)
                X = (X_full.reshape(-1, 28, 28, 1)) / 255.0
                y = y_full
            else:
                raise RuntimeError(
                    "无法通过 OpenML 获取 MNIST，且未找到本地 mnist.npz。\n"
                    "方案：手动下载 mnist.npz 放到脚本同目录（文件名保持 mnist.npz）。\n"
                    "你也可以把 limit_train/limit_test 设很小，先用别的数字数据集验证流程。"
                )

    # 打乱 & 切分（保持 60k/10k 的传统划分）
    idx = rng.permutation(X.shape[0])
    X = X[idx]; y = y[idx]
    X_train = X[:60000]; y_train = y[:60000]
    X_test  = X[60000:]; y_test  = y[60000:]

    # 为了先快速验证：限制样本数（想跑全量，传 None 或注释掉两行切片）
    if limit_train is not None:
        X_train = X_train[:limit_train]; y_train = y_train[:limit_train]
    if limit_test is not None:
        X_test  = X_test[:limit_test];  y_test  = y_test[:limit_test]

    y_train_oh = to_one_hot(y_train, 10)
    y_test_oh  = to_one_hot(y_test, 10)
    print(f"Dataset loaded: train {X_train.shape}, test {X_test.shape}")
    return X_train, X_test, y_train_oh, y_test_oh

# ---------------------------
# 可视化：预测样例 + 训练曲线
# ---------------------------
def plot_examples(x_test, y_test_oh, model, num=10):
    N = x_test.shape[0]
    idx = np.random.choice(N, size=min(num, N), replace=False)
    imgs = x_test[idx]; labels = np.argmax(y_test_oh[idx], axis=1)

    logits = model.forward(imgs, training=False)
    preds = np.argmax(softmax(logits), axis=1)

    plt.figure(figsize=(12, 3))
    for i in range(len(idx)):
        plt.subplot(2, 5, i+1)
        plt.imshow(imgs[i, :, :, 0], cmap='gray')
        ok = (preds[i] == labels[i])
        title = f"GT:{labels[i]} / Pred:{preds[i]}"
        plt.title(title, color=('g' if ok else 'r'))
        plt.axis('off')
    plt.suptitle("MNIST Predictions")
    plt.tight_layout(rect=[0,0,1,0.93])

def plot_curves(history):
    epochs = np.arange(1, len(history["train_loss"])+1)
    fig, ax1 = plt.subplots(figsize=(7,4))
    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["test_loss"],  label="Test Loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(epochs, history["train_acc"],  '--', label="Train Acc")
    ax2.plot(epochs, history["test_acc"],   '--', label="Test Acc")
    ax2.set_ylabel("Accuracy")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines+lines2, labels+labels2, loc="best")
    plt.title("Training Curves")
    plt.tight_layout()

# ---------------------------
# 主流程
# ---------------------------
if __name__ == "__main__":
    # ============ 数据 ============
    # 先快速验证：1000/100；想跑全量，改成 limit_train=None / limit_test=None 并在函数里去掉切片
    x_train, x_test, y_train, y_test = load_mnist_via_openml(limit_train=1000, limit_test=100)

    # ============ 模型 ============
    # 文档建议：学习率从 0.01 起步；可逐步调大/调小；可加入 weight_decay 稍微正则化
    # （大数据量再考虑 BN/Dropout 等扩展项）
    model = CNN(lr=0.01, weight_decay=0.0)

    # ============ 训练 ============
    epochs = 20           # 先 2~3 轮验证流程；全量时建议 20+
    batch_size = 32

    history = {"train_loss":[], "test_loss":[], "train_acc":[], "test_acc":[]}
    print("Start training ...")
    t0 = time.time()
    for ep in range(1, epochs+1):
        tr_loss, tr_acc = model.train_one_epoch(x_train, y_train, batch_size=batch_size)
        te_loss, te_acc = model.evaluate(x_test, y_test)
        history["train_loss"].append(tr_loss)
        history["test_loss"].append(te_loss)
        history["train_acc"].append(tr_acc)
        history["test_acc"].append(te_acc)
        print(f"Epoch {ep}/{epochs}: "
              f"Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:.4f}, "
              f"Test Loss: {te_loss:.4f}, Test Acc: {te_acc:.4f}")
    t1 = time.time()
    print(f"总训练时间: {t1 - t0:.2f} 秒，平均每轮: {(t1 - t0)/epochs:.2f} 秒")

    # ============ 可视化 ============
    plot_examples(x_test, y_test, model, num=10)
    plot_curves(history)
    plt.show()
    print("Experiment completed!")
