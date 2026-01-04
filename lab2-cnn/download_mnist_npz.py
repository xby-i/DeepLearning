# download_mnist_npz.py
import urllib.request

url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
print("Downloading mnist.npz ...")
urllib.request.urlretrieve(url, "mnist.npz")
print("Saved to mnist.npz")
