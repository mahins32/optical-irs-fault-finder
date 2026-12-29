---
title: "Finding Broken Mirrors in an Optical IRS While the Link Keeps Running"
author:
  - Saiful Mahin
  - Undergraduate student, Department of Electrical and Electronic Engineering, University of Asia Pacific, Dhaka, Bangladesh
date: Technical report, 29 December 2026
---

::: {custom-style="Abstract"}
**Abstract.** An optical intelligent reflecting surface sends a laser beam around obstacles with many small mirrors. When mirrors break, the link only gets weaker, and nothing shows which ones have failed. Methods for radio surfaces find such faults in quiet test set-ups, mostly from the amplitude and phase of a test signal. This report finds them from the received power alone, through turbulence, while the link carries data. In every millisecond a few mirrors reverse the sign of their light. The estimator learns how the air behaves from the same power readings, removes what can be predicted, and gives each mirror a score with an uncertainty. A small neural network, trained only on random fault maps, turns the scores into a map. We prove a limit that holds for all test patterns: the test time grows with the square of the number of mirrors and doubles when the link power given up is halved. The method was tested on simulated panels of 256 mirrors with fading from five measured records. At a price of 0.5 dB it stopped by itself on all 300 panels, typically after 0.4 to 1.9 s, and 296 of the 300 maps had no error. Testing one mirror at a time and sparse recovery found less than half of the faults on average, even after 16 s. The method also held up against moving air across the panel, unseen fault shapes and up to 30% broken mirrors. It gives a few false alarms when the beam is much narrower than assumed. No real panel has been tested yet.
:::

# 1 Introduction

A free-space optical (FSO) link needs a clear line of sight. Where a building blocks the way, an optical intelligent reflecting surface (IRS) can send the laser beam around it [1], [2]. Such a surface can be built from many small mirrors. Each one moves by less than a micrometre, so that all reflections arrive at the receiver in phase. A laboratory array of 4 × 4 piezo mirrors was reported in 2026 [3].

Mirrors and their drivers fail. A mirror may get stuck at some height, turn dark, or lose its control line together with its whole row. The controller does not notice, because a passive surface has no sensors. The operator sees only that the link has become weaker, and turbulence makes the received power jump around far more than one mirror in 256 ever could.

This report asks whether the receiver can find the broken mirrors on its own, with the detector it already has, and without taking the link out of service. The surface makes small test moves while the data keeps flowing. In each test, which lasts one millisecond, a few mirrors move by a quarter of a wavelength, and this reverses the sign of their light. If a mirror works, the power changes slightly. If it is broken, nothing happens. These changes are hidden under the turbulence, so many tests have to be combined.

The report makes four contributions.

1. A diagnosis method that runs inside the working link. It needs one power reading per millisecond, no phase, no extra detector and no pause. It learns how the air behaves from the same readings and reports an uncertainty for every mirror.
2. A limit that no set of test patterns can beat. It ties together the test time, the link power that is given up, the size of the panel and the strength of the fading. It also shows how often each mirror should be flipped.
3. A neural network that turns the evidence into a fault map. It is trained only on random fault maps and has never seen a measured link.
4. A test on five measured fading records, with stress tests for moving air across the panel, wrong beam data, unseen fault shapes and other panel sizes.

The mirrors are simulated and the fading is measured. We say so here because it matters: no optical IRS with broken mirrors was available, and the results are a prediction until someone tries the method on hardware.

# 2 Closest earlier work

Fault finding is well studied for radio surfaces. Table 1 lists the nearest works. Sun et al. [4] recover the faults of a millimetre-wave IRS with sparse recovery. Zhao et al. [5] find a defective block with patterns that narrow the search step by step. Li et al. [6] test a real 1-bit surface. All three measure the complex signal, amplitude and phase. Zheng et al. [7] give every column its own code in time and find stuck elements on hardware.

The work closest to ours is by Zhang et al. [8]. They flip pairs of elements between 0° and 180° and read only the power, so power-only diagnosis by sign flips is not new. Their surface reflects a test signal in an anechoic chamber, where nothing moves, and carries no data. Power-only diagnosis is also known for antenna arrays [9], again in quiet conditions. In laser beam combining, single-detector methods tag each beam with a small phase dither at its own frequency in order to lock the phases [10]. Section 4.3 shows why a small dither is a poor choice for diagnosis.

::: {custom-style="Table Caption"}
Table 1. The closest works on finding faulty elements.
:::

| Work | Surface | Measurement | Channel during the test | Link in service |
|:----------------------|:----------------------|:--------------------|:----------------------------|:-------------|
| Sun et al. [4] | radio IRS, simulated | complex | static, known or sparse | no |
| Zhao et al. [5] | radio IRS, simulated | complex | static, noise only | no |
| Li et al. [6] | radio, 1-bit, hardware | complex | static test set-up | no |
| Zheng et al. [7] | radio, 1-bit, hardware | code channels | static, high SNR | no |
| Zhang et al. [8] | radio, 1-bit, hardware | power | anechoic chamber | no |
| This report | optical, simulated | power | measured turbulence | yes |

To our knowledge, this is the first fault finder for an optical IRS, and the first for any IRS that works through measured fading while the link carries data. We also found no earlier limit on the price of such a diagnosis in lost link power.

# 3 System model

Figure 1 shows the link and the method.

## 3.1 The panel

The panel has $N$ mirrors in a square. A mirror $n$ that works and is aligned adds the share $g_n>0$ to the received field, with $\sum_n g_n=1$. The shares follow from the optics: the laser spot on the panel and the mode of the receiving fibre, traced back to the panel, are both Gaussian, so

EQ $g_n\ \propto\ \displaystyle\int_{\text{mirror } n}\exp\left(-\dfrac{x^2+y^2}{w^2}\right)dx\,dy$

We set $w$ to half the width of the panel. A mirror in the middle then has 5.7 times the share of a mirror at the corner.

Let $h_n=1$ for a working mirror and $h_n=0$ for a broken one. A broken mirror ignores commands. It either reflects with an unknown fixed phase (stuck) or not at all (dead), so its light adds the constant $g_n c_n$ with $|c_n|=1$ or $c_n=0$. In test $k$ the controller multiplies the light of mirror $n$ by $s_{kn}=\pm 1$. The received field is

EQ $y_k=\displaystyle\sum_{n=1}^{N}g_n h_n s_{kn}+B\text{ with }B=\displaystyle\sum_{n:\,h_n=0}g_n c_n$

## 3.2 The detector

The detector gives the mean power of each millisecond. In logarithmic form,

EQ $x_k=f_k+\ln |y_k|^2$

where $f_k$ is the fading. It is unknown, strongly correlated in time and much larger than the effect of the tests. We take $f_k$ from measured links.

![Figure 1. System model. (a) The panel sends the beam around a building. A few mirrors flip during each test. (b) A flip moves a mirror by λ/4 and reverses its light. All broken mirrors together add one constant field *B*. (c) From test patterns to the fault map. The small plots show 8 s of a simulated run with measured fading. (d) Weak mirrors are flipped more often. (e) Training of the fault network.](figures/system_model.png){width=16.5cm}

## 3.3 What one detector can and cannot see

Equation (2) contains the broken mirrors only through $h_n$ and the sum $B$. This has a simple consequence.

**Proposition 1.** Two panels with the same working mirrors and the same $B$ give the same power for every test pattern.

One detector can therefore tell which mirrors are broken, but not what is wrong with each of them. A dead mirror next to a stuck one looks the same as two stuck mirrors whose light adds up to the same field. The estimator below uses $h_1,\dots,h_N$ and $B$ as unknowns and nothing more. A common phase of the field cannot be seen either, and the average level of $f_k$ hides the overall scale of $h$ and $B$. We fix the scale with the assumption that most mirrors work.

# 4 What a test costs

## 4.1 The price in link power

Every flipped mirror takes light away, so the tests cost link power. If mirror $n$ is flipped with probability $r_n$, independently in every test, a healthy panel keeps on average the field $1-2\sum_n g_n r_n$. A loss of 0.5 dB allows $\sum_n g_n r_n=0.028$, which is about 10 of 256 mirrors per test when they are chosen as below. For larger panels the number of flipped mirrors grows and the effect of each one shrinks.

## 4.2 A limit for all patterns

Suppose that the part of the fading that cannot be predicted from its past is Gaussian with variance $\sigma^2$ in every test. The panel may use any phases, not only flips: $s_{kn}=e^{j\theta_{kn}}$. Let $\varphi_{kn}$ be the angle between the light of mirror $n$ and the total field $y_k$. Near a healthy panel, the information about $h_n$ after $K$ tests is at most

EQ $J_n=\dfrac{4g_n^2}{\sigma^2}\displaystyle\sum_{k=1}^{K}\left(u_{kn}-m_n\right)^2\text{ with }u_{kn}=\dfrac{\cos\varphi_{kn}}{|y_k|}$

because $2g_n u_{kn}$ is the derivative of $\ln|y_k|^2$ with respect to $h_n$. The mean $m_n$ of $u_{kn}$ over the tests is removed since the average level of the fading is unknown. Equation (4) treats all other unknowns as known, which can only help the diagnosis.

**Proposition 2.** Let $\Lambda=\frac{1}{K}\sum_k|y_k|^{-2}-1$. For any test patterns,

EQ $\displaystyle\sum_{n=1}^{N}\dfrac{J_n}{g_n}\ \le\ \dfrac{4K\Lambda}{\sigma^2}\text{ and }\min_n J_n\ \le\ \dfrac{4K\Lambda}{\sigma^2\sum_n 1/g_n}$

*Proof.* The field $y_k$ is the sum of the light of all mirrors, so the parts of this light that point along $y_k$ add up to its length: $\sum_n g_n\cos\varphi_{kn}=|y_k|$. This means $\sum_n g_n u_{kn}=1$ in every test, and therefore $\sum_n g_n m_n=1$. The shares $g_n$ add up to one, and by the inequality of Jensen $\sum_n g_n m_n^2\ge 1$. Since $|u_{kn}|\le 1/|y_k|$, also $\sum_n g_n u_{kn}^2\le 1/|y_k|^2$. Inserting both into (4) gives

EQ $\displaystyle\sum_n\dfrac{J_n}{g_n}=\dfrac{4}{\sigma^2}\left(\displaystyle\sum_k\sum_n g_n u_{kn}^2-K\sum_n g_n m_n^2\right)\le\dfrac{4}{\sigma^2}\left(\displaystyle\sum_k\dfrac{1}{|y_k|^2}-K\right)$

which is the first part. The second follows because $\sum_n J_n/g_n\ge\min_n J_n\,\sum_n 1/g_n$. ∎

The number $\Lambda$ is the price. If the power stays constant during the tests, $\Lambda=L/(1-L)$, where $L$ is the share of the power that is given up. The proof also works for correlated Gaussian fading. In that case $\sigma^2$ is the smallest value of the noise spectrum of $f_k$, scaled so that white noise has the spectrum $\sigma^2$.

To decide at $h=1/2$ with a safety of $z$ standard deviations, a mirror needs $J_n=4z^2$. The limit then says how long a diagnosis must take:

EQ $K\ \ge\ \dfrac{z^2\sigma^2}{\Lambda}\displaystyle\sum_{n=1}^{N}\dfrac{1}{g_n}\ \ge\ \dfrac{z^2\sigma^2N^2}{\Lambda}$

Half the price needs twice the time. Twice as many mirrors need four times as long. The second step is an equality only if all mirrors carry the same share.

## 4.3 Which patterns come close

The proof shows what a good pattern does. The bound on $u_{kn}^2$ is tight only if every mirror is either exactly in phase or exactly out of phase, that is, for sign flips. Small phase changes around the best setting barely change the power, which is why a dither is so inefficient here.

The second part of (5) is tight only if $J_n$ is the same for every mirror. With independent flips, $J_n$ is close to proportional to $g_n^2\,r_n(1-r_n)$, so for small rates

EQ $r_n=\min\left(\dfrac{c}{g_n^2},\ \dfrac{1}{2}\right)$

where $c$ is set by the allowed loss. Corner mirrors are flipped in about a quarter of the tests at 0.5 dB, and mirrors in the middle in 0.7%. Compared with equal rates at the same loss, the weakest mirror gets 6.8 times the information.

Table 2 compares the patterns with the limit in numbers. The proposed flips reach 76% of the limit at 0.5 dB for the weakest mirror. A small random dither reaches less than 1%.

::: {custom-style="Table Caption"}
Table 2. Information about the weakest mirror in % of the limit in (5), computed for 6000 random tests on 16 × 16 mirrors.
:::

| Patterns | 0.1 dB | 0.5 dB | 1 dB | 2 dB |
|:-----------------------------------------|:-------|:-------|:-------|:-------|
| Flips with rates (8), proposed | 46 | 76 | 54 | 31 |
| Flips with equal rates | 6.9 | 12 | 10 | 11 |
| Small random phase dither | 0.12 | 0.61 | 1.1 | 2.1 |

# 5 Finding the faults

## 5.1 Estimator

The unknowns are $h_1,\dots,h_N$, the real part of $B$ and the square of its imaginary part. The estimator repeats four steps until nothing changes.

First, it subtracts the current model $\ln|y_k|^2$ from the readings. What remains is an estimate of the fading.

Second, it learns a filter that predicts the fading from its last 12 values. The coefficients are found by least squares under the condition that they add up to one, which makes the unknown average level disappear. The filter is applied to the readings and to the model.

Third, it weighs every test by the noise level around it. The level is estimated within 151 tests by a Student t model with 4 degrees of freedom, so deep fades and single jumps count little.

Fourth, it solves the weighted least-squares problem for a better estimate (a Gauss-Newton step). A weak prior with standard deviation 0.5 keeps the solution stable when the data is short.

The air can change from calm to rough within seconds. The record is therefore cut into blocks of about 2 s, and each block has its own filter and its own noise level. Calm moments then count fully even if the rest of the record is rough.

The inverse of the weighted normal matrix gives the uncertainty of every mirror. It is scaled with the ratio $E[\psi']^2/\text{Var}[\psi]$ of robust statistics [11], where $\psi$ is the weighted residual, and the variance includes the correlation between neighbouring tests. The share of each residual that the fit itself has absorbed (its leverage) is taken into account, both here and in the noise level. On separate tuning data the squared errors were still about 1.3 times as large as reported, so the information is multiplied by a fixed factor of 0.8.

The result for each mirror is a log likelihood ratio. With the estimate $\hat{h}_n$ and the information $\hat{J}_n$, both after removing the prior, it is

EQ $e_n=\hat{J}_n\left(\hat{h}_n-\dfrac{1}{2}\right)$

A large positive value speaks for a working mirror and a negative value for a broken one.

## 5.2 Fault network

If faults were independent, with a known share $\pi$, the chance that a mirror is broken would follow from $e_n$ alone. Real faults have shapes. A failed driver takes out a whole row or column, and local damage affects neighbours. A network can learn such shapes and use weak evidence from many mirrors together.

The output has the form

EQ $p_n=\dfrac{1}{1+\exp\left(e_n-q_n(e,\hat{J})\right)}$

The network computes only $q_n$, the log odds that the surroundings give to mirror $n$ before its own evidence is added. If the evidence is strong, $e_n$ decides. The network has four blocks. Each block combines a 3 × 3 convolution with the averages of the whole row and the whole column, so a line fault is visible in one step. It has 30,577 parameters and accepts any panel size.

Training needs no optical data at all. Every step draws new fault maps with up to 10% broken mirrors on 12 × 12, 16 × 16 or 20 × 20 panels: single mirrors, lines, blocks, or two of these together. The evidence is drawn from the statistics in Section 5.1, with information from 0.3 to 1000 per mirror. The network is trained on 384,000 maps with the cross-entropy loss and the AdamW optimiser. This took 10 minutes on four processor cores.

## 5.3 When to stop

The chances $p_n$ also tell when the diagnosis is finished. The expected number of wrong mirrors in the map is $\sum_n\min(p_n,1-p_n)$. We stop as soon as it falls below 0.1. The test then takes as long as the weather demands, and nobody has to choose a duration.

# 6 Experiment

## 6.1 Is the panel model right?

Equation (2) is simple, so it was checked against a full diffraction calculation with the TorchOptics library [12]. The calculated link has a wavelength of 1550 nm, 500 m from the laser to the panel, and 500 m from the panel to the receiver. The panel has 16 × 16 square mirrors of 13 mm on a 14 mm grid. Both collimators have a beam waist of 1.6 mm. Each mirror corrects tilt and phase at its centre.

In 24 random cases with faults and flips, the received power of the simple model and of the full calculation differed by at most 0.054%. The shares of 16 single mirrors agreed within 0.4%. The model is therefore accurate enough for a panel with exact alignment. Section 7.4 adds errors.

## 6.2 Measured fading

Table 3 lists the records [13], [14]. They are public and were made on direct links, not over a panel. Each value is the mean power of one millisecond. The first 55% of every record was used to choose the constants of the methods, and all results come from the rest. The noise that remains after filtering differs by a factor of about 50 between the records, and within the mixed chamber runs it changes just as much from one moment to the next.

::: {custom-style="Table Caption"}
Table 3. Measured fading. The last column is the noise that remains for randomly timed flips after filtering, as a standard deviation of the natural logarithm of the power.
:::

| Record | Site | Length | Scintillation index | Deepest fade | Remaining noise, median (10% to 90%) |
|:-----------------|:-------------------|:--------|:-------------|:-----------|:-------------------------|
| Chamber, fan | Aveiro, laboratory | 9 min | 0.0013 | 2 dB | 0.0021 (0.0016 to 0.0033) |
| 42 m | Aveiro, outdoor | 60 min | 0.002 | 7 dB | 0.0015 (0.0012 to 0.0021) |
| Chamber, heat | Aveiro, laboratory | 20 min | 0.43 | 52 dB | 0.0754 (0.0379 to 0.1220) |
| Chamber, mixed A | Aveiro, laboratory | 13 min | 0.68 | 47 dB | 0.0228 (0.0034 to 0.1485) |
| Chamber, mixed B | Aveiro, laboratory | 8 min | 0.44 | 43 dB | 0.0049 (0.0025 to 0.1314) |

The record with fans only is calm at first and becomes much rougher in its last third, which lies in the test part.

## 6.3 Test cases

For every record 60 panels with 16 × 16 mirrors were drawn. A third of them have scattered faults, a third have failed rows or columns, and a third have a damaged block. Between 2% and 8% of the mirrors are broken, and 30% of the faults are dead. With a price of 0.5 dB this gives 300 panels. For 0.1, 0.25 and 1 dB, the first 30 panels of each record are repeated with the same faults and the same fading. The methods see up to 16 s of tests.

The panels of one record share the same few minutes of air, so they are not independent. We report averages and make no claim of statistical significance.

## 6.4 Methods for comparison

One by one: a single mirror is flipped in one test and returned in the next, and the two powers are compared. This follows the power-only idea of [8] with the reference taken right after each flip, because the air does not stand still. It costs only 0.03 dB.

Sparse recovery: the patterns have equal flip rates, the logarithm is linearised, and the broken mirrors are found with the LASSO, as in [4] but with power instead of complex values. The average level is removed and nothing else is done about the fading. The penalty was tuned for every record separately, which favours this method.

Difference filter: our estimator, but the learned filter is replaced by the difference between neighbouring tests.

Equal flip rates: our estimator, but all mirrors are flipped equally often.

Independent prior: our estimator without the network. Every mirror is broken with a chance of 4%, independent of the others.

All methods except one by one use the same link power. A mirror counts as broken if its chance is above one half.

# 7 Results

## 7.1 Faults found over time

Figure 2 and Table 4 show the main result. After 2 s the proposed method has found between 91% and 100% of the broken mirrors, depending on the record. After 4 s, 97.7% of all 300 maps are perfect, which means that all 256 mirrors are judged correctly. After 11.2 s all of them are.

![Figure 2. Broken mirrors found over the test time at a price of 0.5 dB, 60 panels per record. The dotted line marks 95%.](figures/curves.png){width=16.5cm}

::: {custom-style="Table Caption"}
Table 4. Faults found after 2 s in % / false alarms per panel, at a price of 0.5 dB.
:::

| Method | Fan | 42 m | Heat | Mixed A | Mixed B | All, perfect maps at 4 s |
|:-----------------------|:-------|:-------|:-------|:-------|:-------|:---------|
| One by one | 54 / 8.4 | 82 / 7.8 | 0 / 0.5 | 17 / 7.8 | 41 / 10.7 | 9% |
| Sparse recovery | 61 / 1.9 | 77 / 6.7 | 0 / 0.1 | 0 / 0.1 | 0 / 0.0 | 8% |
| Difference filter | 84 / 0.2 | 98 / 0.0 | 31 / 0.1 | 71 / 0.6 | 86 / 0.0 | 73% |
| Equal flip rates | 100 / 0.0 | 100 / 0.0 | 80 / 0.5 | 83 / 0.4 | 91 / 0.0 | 86% |
| Proposed, independent prior | 100 / 0.0 | 100 / 0.0 | 81 / 0.6 | 82 / 0.3 | 91 / 0.1 | 89% |
| **Proposed, learned prior** | 100 / 0.0 | 100 / 0.0 | 96 / 0.1 | 91 / 0.2 | 96 / 0.0 | 98% |

One by one fails for a simple reason. Each mirror moves in only one of 512 tests, and the first estimate needs two full rounds. In the heated chamber it finds nothing within 16 s. Sparse recovery finds many faults in calm air and almost none in the chamber with heaters, because the slow fading is many times stronger than the effect of the flips. The difference filter, which is the usual quick remedy, closes part of the gap. The learned filter closes most of the rest: the share of perfect maps after 4 s rises from 73% to 89%.

The network adds a second step, from 89% to 98%. It helps where faults have a shape. After 1 s it recovers 99% of the mirrors in failed lines and 92% of those in blocks, compared with 83% and 81% for the independent prior. For scattered faults there is nothing to learn, and both find 85% to 86%. Figure 3 shows two panels.

![Figure 3. Two panels in the heated chamber. Without knowledge of shapes the map is still uncertain after 1 s, and a few mirrors are still wrong after 4 s.](figures/maps.png){width=16.5cm}

The weighted flip rates matter less than the theory suggests. They raise the share of perfect maps after 4 s from 86% to 89%. The information on the weakest mirror grows by a factor of 6.8, but the strong mirrors get less, and in the first second it is easier to find faults in the bright middle with equal rates.

## 7.2 Stopping by itself

Table 5 shows what happens when the method decides on its own when to stop. All 300 diagnoses ended within 16 s, and 296 of the 300 maps were perfect. In calm air a diagnosis takes 0.35 to 0.5 s, not much more than the 258 tests that are needed to have one reading per unknown. In the heated chamber it takes 2 s.

::: {custom-style="Table Caption"}
Table 5. Diagnosis that stops when less than 0.1 wrong mirrors are expected, at a price of 0.5 dB.
:::

| Link | Learned prior: median time | Perfect maps | Independent prior: median time | Perfect maps |
|:---------------------|:-----------------|:-----------|:-----------------|:-----------|
| Chamber, fan | 0.5 s | 98% | 0.5 s | 92% |
| 42 m | 0.35 s | 98% | 0.5 s | 90% |
| Chamber, heat | 2 s | 98% | 3.4 s | 92% |
| Chamber, mixed A | 0.7 s | 98% | 0.7 s | 92% |
| Chamber, mixed B | 0.5 s | 100% | 0.7 s | 93% |

This behaviour was not free. In our first full run, one panel in the mixed chamber A was reported with six false alarms while the method claimed to be certain. The reason was a feedback inside the estimator. A calm stretch that is fitted too closely looks even calmer, gets more weight, and is fitted more closely still. The estimator now takes into account how much of each residual the fit has already absorbed, and it judges the noise over 151 tests instead of 51. We checked the change on the tuning parts of the records and then repeated all runs. Before the change 91.7% of the stopped maps were perfect, and afterwards 98.7%.

## 7.3 Time against price

Figure 4(a) shows Table 2 as a graph. Figure 4(b) shows how long the diagnosis takes when more or less power is given up. With 0.1 dB, which is hardly noticeable, it still ends within 16 s in 146 of 150 cases, and typically after 0.7 to 4.2 s, depending on the record. Of those 146 maps 92% are perfect.

In white noise the estimator comes close to the limit: over losses from 0.1 to 1 dB and panels from 64 to 576 mirrors, its squared error is 9% to 23% above the smallest value that (5) allows for the weakest mirror. On the measured links the time falls more slowly with the price than the limit says. Two effects explain this. A diagnosis cannot end before there are about as many tests as unknowns. And real air has calm moments, so a longer test also has a better chance to catch one.

![Figure 4. (a) Information on the weakest mirror compared with the limit. (b) Typical time (geometric mean) until the method stops. The dashed line has the slope of the limit.](figures/theory.png){width=16.5cm}

## 7.4 Stress tests

Each stress test uses 24 panels and the price of 0.5 dB. Figure 5 shows the harder ones.

Moving air over the panel. So far the fading was the same for all mirrors. Real air also bends the wavefront, so every mirror gets its own changing phase error. We simulated two Kolmogorov phase screens that move across the panel at 5 m/s, removed the average tilt as a pointing system would, and added the measured fading of the 42 m link. The strength is given by the ratio of panel width $D$ to coherence length $r_0$ [15]. For $D/r_0$ of 0.5 and 1, all maps were perfect after 1 s. At $D/r_0=2$ almost all faults were found after 2 s, with 0.7 false alarms per panel that fell to 0.1 after 16 s.

Wrong light shares. The estimator needs to know $g_n$. A beam that is shifted by up to 20% of the half width, or 20% wider than believed, did no harm in the 42 m record. A beam that is 20% narrower led to about three false alarms, and more time did not remove them. The corner mirrors then carry so little light that they look dead. One diagnosis of a new panel, when all mirrors are known to work, would measure the shares and remove this error.

Wrong half-wave step. If the flips of the mirrors miss the half wave by random errors of 5% or 10%, nothing changes. At 20% about two mirrors per panel are reported although they still move. For these the error exceeds half of the step, so calling them faulty is not unreasonable.

Fault shapes that the network never saw. Discs, slanted cracks and broken corners were found about as well as with the independent prior, in the 42 m record and in the mixed chamber run A. The learned prior did not force the shapes it knows onto the ones it does not know.

Number of faults. The network was trained with up to 10% broken mirrors. With 20% and 30%, 98% and 95% of them were found after 2 s in the heated chamber. A panel without any fault gave 0.4 false alarms after 2 s and none after 4 s.

Panel size. In the heated chamber, a panel with 64 mirrors was diagnosed without error after 1 s. With 576 mirrors, 83% of the faults were found after 4 s, with 3 false alarms, and all of them after 16 s. The limit (7) predicts this steep growth.

Slower mirrors. The two records from the 500 m link in Athens [16] have a resolution of 10 ms, so each test takes ten times as long. At night every map was perfect after 20 s. By day 80% of the faults were found after 40 s.

![Figure 5. Stress tests with 24 panels each, after 2 s (open) and 16 s (filled).](figures/stress.png){width=16.5cm}

## 7.5 What the map is good for

A fault map is useful for maintenance: it says which mirrors or drivers to replace and whether a fault is growing. Its use for the power is smaller than one might expect. Light that is lost on dead mirrors cannot be brought back. What can be done is to shift all working mirrors together until their light is in phase with the stuck ones, and the estimate of $B$ gives this shift up to its sign, so two trials are enough.

In 300 further panels with 6% broken mirrors, faults cost 0.5 to 0.6 dB on average. The shift won back 0.28 dB for failed lines, 0.09 dB for scattered faults and 0.03 dB for blocks. The largest loss, 1.5 dB from a failed line, became smaller than 1 dB in all cases. A plain search over the common phase could reach the same without any map, so the map should not be sold as a way to repair the link.

# 8 Discussion

The results suggest that an optical IRS does not need its own sensors to report broken mirrors. The receiver has to be able to read its power once per millisecond and to tell the panel controller about it. The tests cost half a decibel for a few seconds. With one diagnosis per hour the average loss would be negligible.

The study has limits.

No real panel was used. The diffraction check covers the geometry, but not vibration, slow drift of the mirrors, crosstalk between drivers or the time a mirror needs to settle. The 4 × 4 array in [3] needs less than 5 ms for its full range. We assume that a quarter wavelength is reached well within one millisecond. If not, the test time grows with the settling time.

The fading was recorded on direct links. A link over a panel passes through the air twice and may fade differently. All five records with 1 ms resolution come from one research group, and strong turbulence was measured only in a laboratory chamber.

We assume that a sign flip of a few mirrors does not disturb the data. It changes the received field by a few percent for one millisecond, which a normal receiver should follow, but this was not tested.

The estimator was improved after a failure in the first full run, as Section 7.2 describes. The change was judged on tuning data, but the failure was seen in the test data.

Two extensions look worthwhile. The flip rates could be adapted during the test, so that mirrors with a clear verdict are left alone and the price is spent on the doubtful ones. And the test patterns could avoid the slow part of the fading spectrum on purpose, which the general form of the limit allows.

# 9 Conclusion

A laser link over a mirror surface can check that surface while it carries data. Small sign flips, one power reading per millisecond and a filter that learns the air from the same readings are enough to find the broken mirrors among 256 in a time between 0.4 s and a few seconds, at a price of 0.5 dB. The limit in Section 4 shows that the test patterns leave little room for improvement, and that the time grows with the square of the number of mirrors. The next step is a test on a real panel.

# Code and data

The code, the trained network, the fading records in 1 ms steps, all results and the editable diagram are available at https://github.com/mahins32/optical-irs-fault-finder.

# Acknowledgment

The fading records were published by their authors under CC BY 4.0. The code and the text of this report were written with the help of Claude (Anthropic).

# References

::: {custom-style="Reference"}
[1] M. Najafi, B. Schmauss, and R. Schober, "Intelligent reflecting surfaces for free space optical communication systems," *IEEE Transactions on Communications*, vol. 69, no. 9, pp. 6134–6151, 2021.

[2] H. Wang, Z. Zhang, B. Zhu, J. Dang, L. Wu, and Y. Zhang, "Approaches to array-type optical IRSs: Schemes and comparative analysis," *Journal of Lightwave Technology*, vol. 40, no. 12, pp. 3576–3591, 2022.

[3] A. Rittler, J. Wiedemann, V. Papanikolaou, H. Ajam, R. Schober, and B. Schmauss, "Multipath interference in a 4 × 4 mirror-array intelligent reflecting surface for free-space optical communication," *Photonics*, vol. 13, no. 6, art. 525, 2026.

[4] R. Sun, W. Wang, L. Chen, G. Wei, and W. Zhang, "Diagnosis of intelligent reflecting surface in millimeter-wave communication systems," arXiv:2101.03792, 2021.

[5] Z. Zhao et al., "Over-the-air diagnosis of defective elements in intelligent reflecting surface," *IEEE Transactions on Wireless Communications*, 2026, doi: 10.1109/TWC.2026.3690038.

[6] Y. Li, F. Zhang, K. Olesen, Z. Ying, and W. Fan, "Experimental over-the-air diagnosis of 1-bit RIS based on complex signal measurements," *IEEE Antennas and Wireless Propagation Letters*, vol. 23, no. 11, pp. 3544–3548, 2024.

[7] Y. N. Zheng et al., "Rapid diagnostics of reconfigurable intelligent surfaces using space-time-coding modulation," *Advanced Functional Materials*, vol. 36, no. 1, art. e07430, 2026.

[8] F. Zhang, Y. Li, G. Pedersen, and W. Fan, "Over-the-air diagnosis of 1-bit RIS based on amplitude-only measurement," *IEEE Transactions on Vehicular Technology*, vol. 74, no. 5, pp. 8374–8378, 2025.

[9] R. Palmeri, G. M. Battaglia, A. F. Morabito, S. Costanzo, F. Venneri, and T. Isernia, "Fault diagnosis of realistic arrays from a reduced number of phaseless near-field measurements," *IEEE Transactions on Antennas and Propagation*, vol. 71, no. 9, pp. 7206–7219, 2023.

[10] T. M. Shay, "Theory of electronically phased coherent beam combination without a reference beam," *Optics Express*, vol. 14, no. 25, pp. 12188–12195, 2006.

[11] P. J. Huber, "Robust estimation of a location parameter," *The Annals of Mathematical Statistics*, vol. 35, no. 1, pp. 73–101, 1964.

[12] M. J. Filipovich and A. I. Lvovsky, "TorchOptics: An open-source Python library for differentiable Fourier optics simulations," arXiv:2411.18591, 2024.

[13] F. P. Guiomar, M. A. Fernandes, J. L. Nascimento, and P. P. Monteiro, "800G coherent FSO demonstration: Datasets and post-processing routines," Zenodo, 2022, doi: 10.5281/zenodo.5819082.

[14] V. F. Correia, "Atmospheric chamber tests," Zenodo, 2022, doi: 10.5281/zenodo.7351605.

[15] R. J. Noll, "Zernike polynomials and atmospheric turbulence," *Journal of the Optical Society of America*, vol. 66, no. 3, pp. 207–211, 1976.

[16] P. Kourelias et al., "DS3 intra-campus and inter-campus FSO links characterization campaign for polarization-encoded QKD, LAIQA WP8, v1.0," Zenodo, 2025, doi: 10.5281/zenodo.15776230.
:::
