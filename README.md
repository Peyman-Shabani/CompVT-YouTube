# CompVT: Machine Learning, Explained Visually

The PyTorch code from the videos on the [CompVT YouTube channel](https://www.youtube.com/@CompVT). Each folder belongs to one video. Most scripts draw **live plots**, so the training can be watched while it runs.

## Videos and code

| Topic | Video | Code |
|---|---|---|
| [Convolutional Neural Networks (CNNs)](#convolutional-neural-networks-cnns) | Coming soon | [Open](./Convolutional%20Neural%20Networks%20in%20PyTorch/code) |
| [Reinforcement Learning (Q-Learning)](#reinforcement-learning-q-learning) | Coming soon | [Open](./Q-Learning%20in%20Python/code) |
| [Diffusion Models](#diffusion-models) | Coming soon | [Open](./Diffusion%20Models%20in%20PyTorch/code) |
| [U-Net and Image Segmentation](#u-net-and-image-segmentation) | Coming soon | [Open](./U-Net%20in%20PyTorch/code) |
| [Decision Trees, Random Forests and Boosting](#decision-trees-random-forests-and-boosting) | [Watch](https://www.youtube.com/watch?v=27FrqIV6rSU) | [Open](./Decision%20Trees%2C%20Random%20Forests%20and%20Boosting%20in%20Python/code) |
| [Batch and Layer Normalization](#batch-and-layer-normalization) | [Watch](https://www.youtube.com/watch?v=LGP1lVD3YYU) | [Open](./Normalization%20in%20PyTorch/code) |
| [Dropout](#dropout) | [Watch](https://www.youtube.com/watch?v=q-JfagZlIbM) | [Open](./Dropout%20in%20PyTorch/code) |
| [Physics + AI](#physics--ai) | [Watch](https://www.youtube.com/watch?v=mcbL6Q6dSK0) | [Open](./Physics%20%2B%20AI%20in%20PyTorch/code) |
| [Graph Neural Networks (GNNs)](#graph-neural-networks-gnns) | [Watch](https://www.youtube.com/watch?v=2qNnj2SaoiY) | [Open](./Graph%20Neural%20Networks%20in%20PyTorch/code) |
| [L1 and L2 Regularization](#l1-and-l2-regularization) | [Watch](https://www.youtube.com/watch?v=_WlquWalkSA) | [Open](./L1%20and%20L2%20Regularization%20in%20PyTorch/code) |
| [Generative Adversarial Networks (GANs)](#generative-adversarial-networks-gans) | [Watch](https://www.youtube.com/watch?v=PYb9FB6EEJg) | [Open](./GANs%20from%20Scratch%20in%20PyTorch/code) |

## How to run

**1. Download the code**

```bash
git clone https://github.com/Peyman-Shabani/CompVT-YouTube.git
cd CompVT-YouTube
```

**2. Install the packages**

```bash
pip install torch torchvision matplotlib numpy scikit-learn scipy networkx
```

**3. Run a script from its folder**

```bash
cd "Dropout in PyTorch/code"
python my_dropout.py
```

Good to know:

- Keep all the files of a folder together. `live_style.py` holds the colours of the plots, and most scripts need it.
- A GPU is not required. Many scripts use one automatically if it is available.
- The datasets (MNIST and Cora) are downloaded automatically on the first run.
- The numbers can differ slightly from the videos, depending on the computer and the PyTorch version.

## Convolutional Neural Networks (CNNs)

Convolution and max pooling, first by hand, then in a full network for handwritten digits. It is compared with a plain network, opened up to see what it learned, and tested on digits that have moved.

| File | What it does |
|---|---|
| [`convolution.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/convolution.py) | slides a filter over a picture by hand, compared with PyTorch |
| [`pooling.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/pooling.py) | ReLU and max pooling on a real digit |
| [`networks.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/networks.py) | the plain and the convolutional network (used by the other files); run it to see the shape after every layer |
| [`train_cnn.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/train_cnn.py) | trains both networks and counts their mistakes |
| [`look_inside.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/look_inside.py) | shows the feature maps of both layers (run `train_cnn.py` first) |
| [`shift_test.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/shift_test.py) | moves the test digits and counts the mistakes again (run `train_cnn.py` first) |
| [`train_moved.py`](./Convolutional%20Neural%20Networks%20in%20PyTorch/code/train_moved.py) | trains the convolutional network with moved digits |

## Reinforcement Learning (Q-Learning)

A mouse finds its way through a maze without any instructions, only by trying and by collecting rewards. It takes a few seconds on a normal computer.

| File | What it does |
|---|---|
| [`maze.py`](./Q-Learning%20in%20Python/code/maze.py) | the maze and its rewards |
| [`qlearning.py`](./Q-Learning%20in%20Python/code/qlearning.py) | Q-learning, from scratch |
| [`run.py`](./Q-Learning%20in%20Python/code/run.py) | shows live how the mouse learns |

## Diffusion Models

The idea behind many AI image generators: start with pure noise and clean it, little by little. First for a spiral of points, then for handwritten digits that can be chosen.

| File | What it does |
|---|---|
| [`noise.py`](./Diffusion%20Models%20in%20PyTorch/code/noise.py) | shows how the noise is added |
| [`diffusion.py`](./Diffusion%20Models%20in%20PyTorch/code/diffusion.py) | guesses the noise, and creates something new (used by the other files) |
| [`points.py`](./Diffusion%20Models%20in%20PyTorch/code/points.py) | trains on a spiral of points |
| [`unet.py`](./Diffusion%20Models%20in%20PyTorch/code/unet.py) | the network for pictures |
| [`digits.py`](./Diffusion%20Models%20in%20PyTorch/code/digits.py) | trains on handwritten digits and draws new ones (a GPU makes it much faster) |

## U-Net and Image Segmentation

One answer for every pixel of a picture. The U-Net is built from scratch, and trained with and without its bridges to see what they are good for.

| File | What it does |
|---|---|
| [`pictures.py`](./U-Net%20in%20PyTorch/code/pictures.py) | makes the pictures and the right answer for every pixel |
| [`unet.py`](./U-Net%20in%20PyTorch/code/unet.py) | the U-Net |
| [`train.py`](./U-Net%20in%20PyTorch/code/train.py) | trains it with and without the bridges, live |

## Decision Trees, Random Forests and Boosting

<a href="https://www.youtube.com/watch?v=27FrqIV6rSU"><img src="https://img.youtube.com/vi/27FrqIV6rSU/maxresdefault.jpg" alt="Video: Decision Trees, Random Forests and Boosting" width="480"></a>

A decision tree written from scratch, and two ways to improve it with many trees: random forests, where the trees vote, and boosting, where each new tree fixes what is still wrong. All three are compared on real medical data.

| File | What it does |
|---|---|
| [`fruit.py`](./Decision%20Trees%2C%20Random%20Forests%20and%20Boosting%20in%20Python/code/fruit.py) | makes the fruit data: size and sweetness of lemons and plums (used by the other files) |
| [`tree.py`](./Decision%20Trees%2C%20Random%20Forests%20and%20Boosting%20in%20Python/code/tree.py) | finds the best question and grows a decision tree, from scratch |
| [`forest.py`](./Decision%20Trees%2C%20Random%20Forests%20and%20Boosting%20in%20Python/code/forest.py) | a random forest: many different trees vote |
| [`boosting.py`](./Decision%20Trees%2C%20Random%20Forests%20and%20Boosting%20in%20Python/code/boosting.py) | boosting: small trees added one after another, each one learning what is still missing |
| [`compare.py`](./Decision%20Trees%2C%20Random%20Forests%20and%20Boosting%20in%20Python/code/compare.py) | compares one tree, a random forest and boosting on breast cancer data |

## Batch and Layer Normalization

<a href="https://www.youtube.com/watch?v=LGP1lVD3YYU"><img src="https://img.youtube.com/vi/LGP1lVD3YYU/maxresdefault.jpg" alt="Video: Batch and Layer Normalization" width="480"></a>

Batch normalization and layer normalization, written from scratch and compared with PyTorch. In the main test, a network with 10 hidden layers learns nothing without them.

| File | What it does |
|---|---|
| [`fading.py`](./Normalization%20in%20PyTorch/code/fading.py) | shows how the differences between digits fade, layer after layer |
| [`my_norm.py`](./Normalization%20in%20PyTorch/code/my_norm.py) | batch norm and layer norm from scratch, compared with PyTorch |
| [`train_norm.py`](./Normalization%20in%20PyTorch/code/train_norm.py) | trains three deep networks: no normalization, batch norm and layer norm |
| [`batch_size.py`](./Normalization%20in%20PyTorch/code/batch_size.py) | tests both methods with small and large batches |
| [`eval_bug.py`](./Normalization%20in%20PyTorch/code/eval_bug.py) | what happens when `net.eval()` is forgotten (run `train_norm.py` first) |

## Dropout

<a href="https://www.youtube.com/watch?v=q-JfagZlIbM"><img src="https://img.youtube.com/vi/q-JfagZlIbM/maxresdefault.jpg" alt="Video: Dropout" width="480"></a>

Dropout, written from scratch and tested: which dropout rate works best, when it stops helping, and how Monte Carlo dropout shows how sure a network is.

| File | What it does |
|---|---|
| [`my_dropout.py`](./Dropout%20in%20PyTorch/code/my_dropout.py) | dropout from scratch, compared with `nn.Dropout` |
| [`train_dropout.py`](./Dropout%20in%20PyTorch/code/train_dropout.py) | trains a network with and without dropout on 1,000 digits |
| [`compare.py`](./Dropout%20in%20PyTorch/code/compare.py) | compares five dropout rates; the number of training digits can be changed, e.g. `python compare.py 10000` |
| [`eval_bug.py`](./Dropout%20in%20PyTorch/code/eval_bug.py) | forgetting `net.eval()`, and Monte Carlo dropout (run `train_dropout.py` first) |

## Physics + AI

<a href="https://www.youtube.com/watch?v=mcbL6Q6dSK0"><img src="https://img.youtube.com/vi/mcbL6Q6dSK0/maxresdefault.jpg" alt="Video: Physics + AI" width="480"></a>

A simple physics formula leaves things out. A neural network learns only the missing part, for the path of a thrown ball.

| File | What it does |
|---|---|
| [`throws.py`](./Physics%20%2B%20AI%20in%20PyTorch/code/throws.py) | simulates the throws, with gravity and air resistance |
| [`learn_gap.py`](./Physics%20%2B%20AI%20in%20PyTorch/code/learn_gap.py) | learns the whole path, or only the gap between the formula and reality |
| [`learn_force.py`](./Physics%20%2B%20AI%20in%20PyTorch/code/learn_force.py) | learns the missing force inside the physics |
| [`compare.py`](./Physics%20%2B%20AI%20in%20PyTorch/code/compare.py) | compares all the methods on new and on faster throws |

## Graph Neural Networks (GNNs)

<a href="https://www.youtube.com/watch?v=2qNnj2SaoiY"><img src="https://img.youtube.com/vi/2qNnj2SaoiY/maxresdefault.jpg" alt="Video: Graph Neural Networks (GNNs)" width="480"></a>

A graph neural network from scratch: first one layer by hand, then a club of 34 members, then 2,708 research papers and their citations.

| File | What it does |
|---|---|
| [`message_passing.py`](./Graph%20Neural%20Networks%20in%20PyTorch/code/message_passing.py) | one layer by hand, on a tiny graph |
| [`gnn.py`](./Graph%20Neural%20Networks%20in%20PyTorch/code/gnn.py) | the graph layer, the network and the data loader (used by the other files) |
| [`karate_club.py`](./Graph%20Neural%20Networks%20in%20PyTorch/code/karate_club.py) | predicts the two sides of Zachary's karate club from 2 labelled members |
| [`cora_papers.py`](./Graph%20Neural%20Networks%20in%20PyTorch/code/cora_papers.py) | predicts the topics of the Cora papers from 140 labelled ones |
| [`layers.py`](./Graph%20Neural%20Networks%20in%20PyTorch/code/layers.py) | tests how many layers work best |

## L1 and L2 Regularization

<a href="https://www.youtube.com/watch?v=_WlquWalkSA"><img src="https://img.youtube.com/vi/_WlquWalkSA/maxresdefault.jpg" alt="Video: L1 and L2 Regularization" width="480"></a>

Two penalties that reduce overfitting. L2 makes the weights small, and L1 sets many of them to exactly zero.

| File | What it does |
|---|---|
| [`fit_curve.py`](./L1%20and%20L2%20Regularization%20in%20PyTorch/code/fit_curve.py) | fits a curve to 10 noisy points, with L2 |
| [`find_inputs.py`](./L1%20and%20L2%20Regularization%20in%20PyTorch/code/find_inputs.py) | finds the 5 useful inputs among 100, with L1 |
| [`digits_net.py`](./L1%20and%20L2%20Regularization%20in%20PyTorch/code/digits_net.py) | both penalties in a small neural network for handwritten digits |

## Generative Adversarial Networks (GANs)

<a href="https://www.youtube.com/watch?v=PYb9FB6EEJg"><img src="https://img.youtube.com/vi/PYb9FB6EEJg/maxresdefault.jpg" alt="Video: Generative Adversarial Networks (GANs)" width="480"></a>

Two networks compete: one makes fakes, the other tries to spot them. Built first for 2-D points, then for handwritten digits.

| File | What it does |
|---|---|
| [`gan_toy.py`](./GANs%20from%20Scratch%20in%20PyTorch/code/gan_toy.py) | a GAN that learns 8 clusters of points |
| [`gan_digits.py`](./GANs%20from%20Scratch%20in%20PyTorch/code/gan_digits.py) | a GAN that learns to draw handwritten digits |
| [`check_digits.py`](./GANs%20from%20Scratch%20in%20PyTorch/code/check_digits.py) | checks if the fakes are copies, and if all ten digits appear (run `gan_digits.py` first) |

## License

The code is free for **noncommercial use**, such as learning, personal projects, teaching and research, under the [PolyForm Noncommercial License 1.0.0](LICENSE.md). Commercial use is not allowed without written permission.

Copyright 2026 Peyman Shabani

## More

New videos about machine learning and deep learning are on [YouTube](https://www.youtube.com/@CompVT). Questions and ideas are welcome in the comments of each video.

---

Created by Peyman Shabani
