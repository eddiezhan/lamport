# How many banks does one resident 70B step need?

A full stack of identical channel groups makes memory easy to address, but
rounds capacity up on every layer. I keep the regular part of that layout
and give six channels a short second address range. That saves eleven banks
per layer relative to the 780-bank comparison point.

The stock engine plans **9.7875 ms/token at USD 718.41 for eight devices**.
The challenge workload is Llama 3.1 70B, 32 requests at context 4096, FP8
weights and KV, BF16 arithmetic. The selected split is TP8, DP1, PP1. This
is a cost and performance model of a hypothetical accelerator. The machine
is explicitly marked `assumed`. The scorer counts sources in the silicon
file separately. Its 36 entries comprise 25 estimates, 9 paper figures and
2 vendor figures, with four ranges taken at their midpoints.

## The boundary is one bank per layer

The engine allocates 11,504,713,728 bytes per device at this split. In a
4 KiB accounting model that is 2,808,768 pages. Apply the engine's 5% reserve
to each local tier and round each budget down to whole pages. The 16 MiB
of SRAM covers 3,891 pages. Each DRAM bank holds 1,280 rows of 2,048 bytes,
or 640 pages. With six layers the remaining budget requires

```text
ceil((2,808,768 - 3,891) / (6 × 640 × 0.95)) = 769 banks per layer
```

| Banks/layer | Usable DRAM pages | Margin including SRAM | Engine host bytes/device | Eight devices, USD |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 2,801,664 | −3,213 | 131,334,144 | 717.54 |
| 769 | 2,805,312 | +435 | 0 | 718.41 |
| 770 | 2,808,960 | +4,083 | 0 | 719.29 |
| 780 | 2,845,440 | +40,563 | 0 | 728.15 |

The first line still passes the timing test. I excluded that cheaper
configuration because I also require a resident step. Aggregate page
headroom is a necessary check. The planner allocates model objects and can
spill much more than the shortfall. Its tier totals are continuous, so I
check its host allocation separately. At 769 banks the next two context
lengths still fit. Context 4099 is the first to allocate host memory.
This design has very little room for longer requests or fragmentation.

## Routing the six extra banks

Two 16-channel controllers share the stack. Every layer contributes 24
banks to each channel, then gives bank 768 to the channel matching its layer
index (0 through 5). Six channels have 145 banks each and 26 have 144.
Address a 4 KiB page `p` within a single stack as follows, counting from zero.

1. For the first `32 × 144 × 640` pages, set `local, c = divmod(p, 32)`
   and `block, pair = divmod(local, 640)`. The destination is layer
   `block % 6`, bank `24*c + block//6`, row pair `pair`.
2. For the last 3,840 pages, `pair, c = divmod(p - 2949120, 6)`. Use
   layer `c`, bank 768 and that row pair.

The replay checks every destination exactly once across 2,952,960 pages.
At the [ATLAS](https://arxiv.org/pdf/2604.08044#page=7) controller rate
of 62.5 GB/s per channel, a full sweep is limited by the longest channel.
I use `62.5 × 4614 / 145 = 1988.79` GB/s rounded down to 1988. The larger
stacks in the grid also clear that bound with balanced allocation. Six
layers increase capacity without multiplying the channel rate. Traffic
concentrated in the tail can use at most six channels. The engine has no
per-page contention or bank-conflict model.

## Keeping the logic under the stack

At 8,192 banks per 800 mm² the continuous DRAM footprint is 75.0977 mm².
The estimated logic uses 74.6937 mm², leaving just 0.4039 mm².

| Component per device | Basis | mm² |
| --- | --- | ---: |
| Non-core allowance | Two ATLAS shares of `800/16 − 45.43` | 9.1400 |
| Controllers | Two at 5 mm² | 10.0000 |
| SRAM | 16 MiB at 0.274 mm² per decimal MB | 4.5970 |
| BF16 arrays | 0.1242528 PFLOP/s at 318.84 mm²/PFLOP/s | 39.6168 |
| I/O | 18 transceivers at 0.63 mm² | 11.3400 |

Eight 86 × 86 arrays at 1.05 GHz give 124.2528 TFLOP/s at two operations
per MAC. Feeding both edges at two bytes per element takes
`8 × 2 × 86 × 2 × 1.05 GHz = 2.8896 TB/s` before extra reads. The 3 TB/s
SRAM path assumes local accumulation and operand reuse. The clock and
area proxy come from [TPU v4i](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf).
I carry the decode efficiency of 0.7 from the hypothetical
[Fractile-like control](../../machines/fractile-like.yaml). Vector work,
routing, control for the short stripe and clock distribution must fit the
area allowance. The model estimates 65.60 W per device. Cooling a six-layer
stack at that density remains an open engineering question.

The ring has two eight-lane ports, each at 112 GB/s. A separate two-lane
host port provides 28 GB/s raw, capped at 24 GB/s payload in each direction.
Lamport charges the topology at 112 + 28 GB/s. I assign all 18 physical
[112 Gb/s transceivers](https://doi.org/10.1109/JSSC.2023.3313524) to that
rate in both area and energy. The cold load and host software are outside
the decode target. This pricing ratio is specific to this port arrangement.

## What changes the result?

- Reducing stack and card bandwidth together to 90% yields 9.9331 ms.
  At 85% it takes 10.0188 ms. Reducing peak compute alone by 5% takes
  10.1543 ms. Compute is the tighter constraint.
- 769 is prime. The area model allows nonrectangular groupings. It proves
  neither macro packing nor routability. Padding to 770 sites costs USD
  719.29. A 28 × 28 footprint costs 731.76. Increasing logic area by 1% or
  5% costs 721.10 or 748.62. Restoring a five-lane host port costs 731.79.
  Either square padding or the wider host port erases the advantage over
  [#394](https://github.com/inferphysics/lamport/pull/394).
- The shared-footprint model gives 767 wafer sites. It charges six wafers
  of DRAM, six bond steps, one logic wafer and a test per stack. It applies
  one DRAM wafer yield and six bond yields, as implemented by Lamport.
  A four-layer control needs 1,154 banks per layer for comparable capacity.

| Bond yield per step | Six layers, USD | Four layers, USD |
| ---: | ---: | ---: |
| 95% | 718.41 | 775.73 |
| 93% | 814.17 | 842.62 |
| 90% | 987.90 | 957.52 |

The [DeepStack study](https://arxiv.org/pdf/2604.04750#page=11) includes
six layers in its sweep. Bond yields and costs here are
[AccelStack proxies](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
A lower bonding yield can reverse the preference for six layers.

## Reproduce from the repository root

Use a release build following [CONTRIBUTING.md](../../CONTRIBUTING.md)
and activate its Python environment. No GPU, weights or network are needed
for the replay.

```sh
lamport check experiments/hackathon/ch8_n7_769.yaml
lamport size --model models/llama-3.1-70b \
  --machine experiments/hackathon/ch8_n7_769.yaml --prices silicon/n7-769.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine --jobs 1 \
  --vary level.card.devices=2,4,8,16 \
  --vary tier.stacked_dram.capacity_bytes=11535MiB,11550MiB,11700MiB \
  --vary peak.bf16=102.2112e12,112.9632e12,124.2528e12,136.08e12,148.4448e12 \
  -o experiments/hackathon/ch8_n7_769_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_769_sizing.json silicon/n7-769.yaml
python experiments/hackathon/ch8_bank_layout.py --all
python -m pytest -q tests/python/test_silicon_n7_769.py
```

The axes correspond to 2/4/8/16 devices, 769/770/780 banks per layer and
array sides of 78/82/86/90/94. The CLI planned 11 of 60 hardware points.
The replay checks all 60 with the stock inner engine search and independent
cost arithmetic. It finds 24 passing points and the same minimum. This
establishes a grid minimum only. A second control repartitions the same
eight compute and memory tiles, keeping one external port set per device.

| Devices | Tiles per device | USD | ms/token |
| ---: | ---: | ---: | ---: |
| 2 | 4 | 922.76 | 8.8097 |
| 4 | 2 | 746.38 | 9.3442 |
| 8 | 1 | 718.41 | 9.7875 |

### Prior work

The price book adapts [n7-mesh36.yaml](../../silicon/n7-mesh36.yaml) from
[#377](https://github.com/inferphysics/lamport/pull/377). I kept the wafer
and test basis of [#344](https://github.com/inferphysics/lamport/pull/344)
and the packaging approach of [#216](https://github.com/inferphysics/lamport/pull/216).
[#178](https://github.com/inferphysics/lamport/pull/178) identified the
TPU area proxy. [#391](https://github.com/inferphysics/lamport/pull/391)
motivated checking residency separately from latency. #394 showed how to
price six layers with whole banks. Their reported totals for #344, #377,
#391 and #394 are approximately USD 946, 775, 769 and 728 respectively.
The new comparison uses the 32-channel map, a narrower host port and the
fixed-resource control above. The 780-bank row uses this design's own
assumptions. The other submissions' numbers are from their authors.
