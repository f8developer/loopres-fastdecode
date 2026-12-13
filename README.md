# loopres-fastdecode

A small hack to make decoding faster for the LoopRes Qwen3-1.7B checkpoint. I tested it on my 7900 XTX.

The stock transformers path makes the KV cache bigger on every token by concatenating onto it, then copies the key/value heads to match the query heads. With a long context that's a lot of pointless copying. So I allocate the cache once and do the single-token attention without the copies. That's all of `bench/fastdecode.py`, about 100 lines.

Everything below is bf16 on one RX 7900 XTX with PyTorch 2.14.1+rocm7.2 and transformers 5.2.0. The raw output of every run is in `results/`.

## Does it give the same outputs?

In float32, yes. Stock and fast pick the same top token every time and the logits differ by about 1e-6 (relative).

In bf16 they differ a little. On the trained 1.7B model the top token matches 99.5% of the time (2 positions out of 400) and the relative logit error is 1.1e-2. But bf16 on its own is just as far from float32. Stock bf16 against stock float32 gives 99.25% and 9.6e-3. So the gap is bf16 rounding and not a bug in the fast path.

| model | fp32 stock vs fast | bf16 stock vs fast | bf16 vs fp32 (stock) |
|---|---:|---:|---:|
| 1.7B (trained) | 1.1e-6 | 1.1e-2 | 9.6e-3 |
| 0.6B shape (random weights) | 1.1e-6 | 8.9e-3 | 1.5e-2 |
| 4B shape (random weights) | 1.5e-5 | 5.6e-2 | 1.5e-1 |

Relative logit error. The 8B shape only has the bf16 comparison (stock vs fast: 1.5e-1), because its float32 weights don't fit on the card.

## How much faster is it?

It only helps when the history is long. Time per decoded step with 2 sequences, stock then fast:

| model | 1k history | 4k history | 12k history |
|---|---:|---:|---:|
| 0.6B shape | 30.3 / 31.6 ms (0.96x) | 37.2 / 31.4 ms (1.18x) | 64.9 / 37.5 ms (1.73x) |
| 1.7B | 40.7 / 40.2 ms (1.01x) | 50.3 / 41.9 ms (1.20x) | 77.9 / 50.8 ms (1.53x) |
| 4B shape | 63.2 / 62.1 ms (1.02x) | 78.2 / 64.3 ms (1.22x) | 118.7 / 76.9 ms (1.54x) |
| 8B shape | 89.6 / 88.4 ms (1.01x) | 104.1 / 90.7 ms (1.15x) | out of memory |

More sequences at once helps more. On the 1.7B at 4k history it goes 1.17x (1 sequence), 1.20x (2), 1.35x (4) and 1.42x (8). At 8 sequences that's 108 tok/s stock and 153 tok/s fast. The 12k case is 1.47x with 1 sequence.

Memory is about the same, within 0.1 to 0.4 GiB. But the fast path reserves the whole cache up front, and there's one case where that cost me. The 1.7B with 4 sequences at 12k history fits on the stock path (16.8 GiB) and runs out of memory on the fast path. I didn't track down why.

On real generation the gain is smaller than the per-step numbers. I ran 6 MATH-500 problems, 2 at a time, up to 4096 new tokens each. Stock got 36.4 tok/s and fast got 42.3 tok/s, which is 1.16x. Most of a generation happens at short or medium history, and it includes reading the prompt. That's one run with random sampling, so don't read much into the second digit.

The 0.6B, 4B and 8B rows use the real Qwen3 shapes with random weights, because LoopRes only released the 1.7B checkpoint. Speed and "do both paths agree" don't depend on the weights being trained, but I can't say anything about output quality at those sizes.

## The authors' kernel on RDNA3

I compared their Triton read kernel on the GPU against their plain PyTorch version on CPU, forward and backward. The output differs by about 5e-5 (relative) and most gradients by about 1e-6. The worst gap is 3e-3, on the source gradients, which is about what bf16 rounding gives you.

## MATH-500

I ran the fast path on MATH-500 with the authors' prompt, sampling, grader and 32,768 token cap, two problems at a time. The problems are shuffled with a fixed seed, so any prefix is a random sample. I set a time limit and stopped it after 64 minutes, which means this is only 10 of the 500 problems.

8 of the 10 were correct. A 95% interval for that is roughly 49% to 94%, so it fits almost any accuracy and I can't compare it with the authors' number. Nine replies finished on their own and one hit the 32,768 token cap (and was wrong). The replies averaged about 9,300 tokens. The other wrong answer finished after 17,908 tokens. Per problem results are in `results/math500_fast.jsonl` (the reply text is left out to keep it small).

It's slow. That was 6.4 minutes per problem, around 30 tokens per second with two sequences at once. LoopRes keeps 56 cache layers, so one 32k sequence needs about 7.5 GB and only two fit on the card. All 500 problems would take about 53 hours.

To go on from where I stopped, run `bench/loopres_eval_fast.py` again. It resumes from `bench/logs/loopres_math500_fast.jsonl` if that file exists.

## Running it

LoopRes isn't included. Clone it next to the scripts:

```
git clone https://github.com/NUS-HPC-AI-Lab/LoopRes third_party/LoopRes
git -C third_party/LoopRes checkout 3e94a59
```

Get `oahzxl/LoopRes-Qwen3-1.7B` and the `HuggingFaceH4/MATH-500` dataset into your Hugging Face cache. Then:

```
export PYTHONPATH=$PWD/third_party/LoopRes
bench/safe.sh bench/loopres_check.py                  # authors' kernel on your GPU
bench/safe.sh bench/fastdecode_check.py               # same outputs? speed at 1k, 4k, 12k
bench/safe.sh bench/fp32_check.py                     # is the bf16 gap just rounding?
bench/safe.sh bench/e2e_timing.py                     # real generation, stock vs fast
MODEL=4B bench/safe.sh bench/batch_sweep.py           # released, 0.6B, 4B or 8B
bench/safe.sh bench/fp32_shapes.py 0.6B 4B            # float32 check for the random shapes
MINUTES=60 bench/safe.sh bench/loopres_eval_fast.py   # MATH-500, resumes where it stopped
```

`safe.sh` wraps a GPU script with a RAM cap, a time limit and a temperature watchdog. It reads the temperature from `card1`, so change that if your card has a different index. Set `PY` if you don't use `.venv/bin/python`. `bench/` has to sit right under the repo root, next to `third_party/`. `bench/loopres_eval.py` is the older version of the eval that uses the stock path.

## Limits

- It only covers single-token steps. Reading the prompt still uses the stock path.
- It relies on internal details of the `transformers` cache classes, and those change between versions.
- Only the 1.7B has trained weights. The other sizes are shapes with random weights.
- The 8B shape wasn't tested in float32 or at 12k history.
- One GPU, one machine, one set of library versions.

Some of the code and this text was written with help from AI tools. The numbers come from my own machine.

MIT license. LoopRes is its own MIT project by its authors.
