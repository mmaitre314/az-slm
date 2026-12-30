# Nonlinear functions: a quick crash course

The functions that sit between the matrices of a neural network: what they look like, what each one is good at, and how they compare. About eight
minutes. Where Qwen4 uses them is in the [architecture document](5-qwen4-architecture.md#38-between-the-matrices-nonlinear-functions).

| To … | use |
| --- | --- |
| build the networks inside an LLM's layers, experts included | **SwiGLU**: SiLU plus a gate |
| do the same as simply and cheaply as possible | **ReLU** |
| turn something up or down | **sigmoid** |
| choose among many options | **softmax** |
| get a number that is always positive | **softplus** |
| keep a number between -1 and 1 | **tanh** |

## 1. Why networks need them

Two matrices in a row are worth one: `B · (A · x)` is the same as `(B · A) · x`. A hundred layers of nothing but matrices could do no more than a
single one.

A nonlinear function in between changes that. With ReLU, each unit (each number in the middle of the layer) adds a bend to the result. A few bends can
follow any curve, and more of them follow it more closely:

![A sine wave, and eight straight pieces that follow it closely](6-nonlinear-functions/bends.svg)

This is a sum of eight shifted and scaled ReLUs. The dots are the bends. An expert in Qwen4 has 512 units, and it works on 2,048 inputs instead of
one.

## 2. What to look at: the slope

Training works backwards. The correction for a wrong guess travels from the last layer to the first, and each function on the way multiplies it by its
slope at that point. So the slope decides how much of the correction gets through:

- **Near 1**, it passes unchanged.
- **Near 0**, it dies out, and the layers before learn almost nothing. This is called the *vanishing gradient*.

A sigmoid's slope is at most 0.25. After ten sigmoids in a row, at most a millionth of the correction is left (0.25¹⁰). That is why they disappeared
from the middle of deep networks.

In the plots below, blue is the function and orange its slope.

## 3. The functions

### Sigmoid

`1 / (1 + e^-x)`, always between 0 and 1

![Sigmoid: an S-shaped curve from 0 to 1, with a slope of at most 0.25](6-nonlinear-functions/sigmoid.svg)

- **Best at:** gates. It turns any number into "how much", from 0 to 1. Also good for the probability of a yes.
- **Weak at:** the middle of deep networks. Both ends are flat, so the slope vanishes.
- **Found in:** gates everywhere, including Qwen4's.

### Tanh

`(e^x - e^-x) / (e^x + e^-x)`, always between -1 and 1

![Tanh: an S-shaped curve from -1 to 1, with a slope of at most 1](6-nonlinear-functions/tanh.svg)

- **Best at:** values that have to stay small but can be negative. It is a sigmoid, stretched and moved down.
- **Weak at:** the same as the sigmoid. The slope is better in the middle, but both ends are flat.
- **Found in:** older recurrent networks such as LSTMs.

### ReLU

`max(0, x)`

![ReLU: 0 for negative numbers, then a straight line. Leaky ReLU falls slightly for negative numbers](6-nonlinear-functions/relu.svg)

- **Best at:** being simple and fast. For positive numbers the slope is exactly 1, so nothing gets lost.
- **Weak at:** negative numbers. The slope is 0 there, so a unit that only gets negative numbers stops learning ("dead ReLU"). **Leaky ReLU** keeps a
  small slope instead.
- **Found in:** image networks such as ResNet, and the first transformer (2017).

### GELU

`x · Φ(x)`, where `Φ(x)` is the probability that a normally distributed number is below `x`

![GELU: like ReLU without the kink, with a dip to -0.17](6-nonlinear-functions/gelu.svg)

- **Best at:** the job of ReLU, but without the kink. Slightly negative numbers still have a slope, so units rarely die.
- **Weak at:** cost. It takes about twice as long as SiLU. Some models use a formula with tanh instead, which gives almost the same curve.
- **Found in:** BERT, GPT-2, and many image models, Qwen4's vision encoder among them.

### SiLU, also called Swish

`x · sigmoid(x)`

![SiLU: like ReLU without the kink, with a dip to -0.28](6-nonlinear-functions/silu.svg)

- **Best at:** the same as GELU, and it looks almost the same, but it is cheaper to calculate.
- **Weak at:** little. It needs `e^x`, so it takes about three times as long as ReLU.
- **Found in:** most current LLMs, as part of SwiGLU. It was [proposed for game-playing networks](https://arxiv.org/abs/1702.03118) in 2017. The same
  year, [an automatic search](https://arxiv.org/abs/1710.05941) came up with it as well and called it Swish.

### SwiGLU

`C · (silu(A · x) × (B · x))`, where × multiplies number by number

![SwiGLU: silu(a) times b rises with a for b = 1 and 2, is 0 for b = 0 and falls for b = -1](6-nonlinear-functions/swiglu.svg)

This is not a function of one number but a small layer with three matrices, A, B and C. The plot shows one unit: `a` is its number from `A · x`, and
`b` the one from `B · x`. What happens to `a` depends on `b`. It can be passed on, doubled, blocked or turned around.

- **Best at:** the networks inside an LLM's layers. In tests it beats the plain functions (section 4).
- **Weak at:** size. It needs a third matrix, so the middle of the layer is usually made narrower to keep the number of parameters the same.
- **Found in:** Llama, Mistral, DeepSeek, and the experts of Qwen4. Gemma has GELU in place of SiLU, which is called GEGLU.

### Softmax

`e^x / (sum of e^x over the whole list)`

![Softmax: the scores 2, 3, 0 and -1 become the weights 0.26, 0.70, 0.03 and 0.01](6-nonlinear-functions/softmax.svg)

This one works on a list, not on single numbers. The weights are positive and add up to 1.

- **Best at:** choosing among many. Only the differences between the scores count: a score that is higher by 1 gets 2.7 times the weight.
- **Weak at:** saying no. Every option keeps a weight above 0. To save work, you need an extra cut, such as "the best 8" for Qwen4's experts.
- **Found in:** attention, routers, and the choice of the next token. For two options, it is the sigmoid of their difference.

### Softplus

`ln(1 + e^x)`, always positive

![Softplus: near 0 for negative numbers, close to a straight line for positive ones. Its slope is the sigmoid](6-nonlinear-functions/softplus.svg)

- **Best at:** numbers that have to be positive, such as a width or a rate.
- **Weak at:** cost. In the middle of a network, ReLU does a similar job for a fraction of the time.
- **Found in:** Qwen4's linear attention, where it sets how fast the state forgets.

## 4. How they compare

ReLU, GELU and SiLU only differ around 0. GELU and SiLU are never more than 0.2 apart:

![ReLU, GELU and SiLU between -4 and 2: ReLU has a kink at 0, GELU dips to -0.17 and SiLU to -0.28](6-nonlinear-functions/compare.svg)

| Function | Range | Slope far left | Slope far right | Time for 1,000 numbers |
| --- | --- | ---: | ---: | ---: |
| ReLU | 0 and up | 0 | 1 | 0.2 µs |
| Leaky ReLU | any | small | 1 | 0.2 µs |
| Tanh | -1 to 1 | 0 | 0 | 0.4 µs |
| Sigmoid | 0 to 1 | 0 | 0 | 0.6 µs |
| SiLU | -0.28 and up | 0 | 1 | 0.6 µs |
| Softmax, lists of 256 | 0 to 1 | | | 0.8 µs |
| GELU | -0.17 and up | 0 | 1 | 1.2 µs |
| Softplus | above 0 | 0 | 1 | 1.8 µs |

I measured the times with PyTorch 2.14 on one core of an Intel Xeon with AVX-512. Copying the numbers alone takes 0.17 µs, so ReLU is almost free.
Other programs use other approximations, so take them as a rough guide.

**Does that matter for Qwen4?** A little. A token of a prompt needs about 1.3 million values of such functions. At these speeds, that is 0.8 ms on one
core. In your prefill runs, a token takes about 10 ms of core time in all ([E40](../../E40-int8-experts/README.md)).

**Does the choice matter for quality?** The gate matters more than the function. In [a well-known test](https://arxiv.org/abs/2002.05202), the same
transformer was trained with eight variants that have the same number of parameters:

![Test error: the five variants with a gate reach 1.633 to 1.663, the three without 1.677 to 1.683](6-nonlinear-functions/gate-test.svg)

- All five variants with a gate beat all three without one.
- A gate without any function, just `(A · x) × (B · x)`, already beats ReLU, GELU and SiLU. Multiplying two things that both depend on `x` is
  nonlinear by itself.
- SwiGLU and GEGLU are about 4% better than ReLU (measured as perplexity). The difference between the two is within the noise.

Nobody quite knows why the gate helps. The paper says openly that it has no explanation.

## 5. Check yourself

<details><summary>1. Why is the sigmoid good for gates but bad between deep layers?</summary>

A gate should end up between 0 and 1, and the flat ends keep it there. Between layers, the same flat ends stop the correction during training: the
slope is at most 0.25 and often close to 0.
</details>

<details><summary>2. You remove SiLU from an expert and keep <code>C · ((A · x) × (B · x))</code>. Do the three matrices now collapse into one?</summary>

No. The product of two things that both depend on `x` is still nonlinear. Without the second factor, `C · (A · x)`, they would.
</details>

<details><summary>3. What is the softmax of [5, 5]? And of [105, 105]?</summary>

[0.5, 0.5] both times. Only the differences between the scores count.
</details>

## Sources

- Noam Shazeer, [GLU variants improve transformer](https://arxiv.org/abs/2002.05202) (2020): the test in section 4 (log-perplexity after 524,288
  training steps, model of the size of T5 base).
- [GELU](https://arxiv.org/abs/1606.08415) (2016), [SiLU](https://arxiv.org/abs/1702.03118) (2017), [Swish](https://arxiv.org/abs/1710.05941) (2017),
  [first transformer](https://arxiv.org/abs/1706.03762) (2017).
- Which model uses what: the default settings in Hugging Face Transformers 5.27.1.
