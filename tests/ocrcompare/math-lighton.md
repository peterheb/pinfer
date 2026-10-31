The key advance of the MILP model is its global optimality guarantee, since it can explore all possible combinations via branch-and-bound. Furthermore, by employing upper and lower bound pruning strategies, MILP significantly reduces ineffective search efforts, thereby enhancing computational efficiency and guaranteeing the identification of the global optimality. However, despite its global optimality, its computational complexity still grows rapidly as the problem size increases with the time complexity $O(2^M \cdot K)$ . Empirical results show that when $M > 50$ and $K > 100$ , the size of the branch-and-bound search tree leads to memory and time costs that exceed practical limits.

**Algorithm 2 GRSIP: Greedy Row Selection with Isolated Preselection.**

**Require:** $\mathbf{G}, N_r, N_{\text{init}}, \Delta n$

**Ensure:** $\mathcal{I}_s$

1: Initialize: $l = 0$ , $T_{(0)} = \{\varnothing\}$

2: **while** $l \leq N_{\text{init}}$ **do**

3: $\quad i = \arg\max_{i \in T_{(l)}^c} \bar{\mathbf{g}}_i$ , s.t. $D_1(\{i\}, T_{(l)}) \leq \Delta n$

4: $\quad l = l + 1$

5: $\quad T_{(l)} = T_{(l)} \cup \{i\}$

6: **end while**

7: **while** $l \leq N_r$ **do**

8: $\quad i = \arg\max_{i \in T_{(l)}^c} \|\mathbf{h}_k\|_2$ , s.t. $\mathbf{h}_k \in \text{Col}(\mathbf{H}_{T_{(l)} \cup \{i\}})$

9: $\quad l = l + 1$

10: $\quad T_{(l)} = T_{(l)} \cup \{i\}$

11: **end while**

12: **return** $\mathcal{I}_s = T_{(l)}$

Hence, in the following we also propose a greedy algorithm in Algorithm 2 with the time complexity $O(MKN_r)$ . The algorithm starts by choosing $N_{\text{init}}$ positions with the top average channel gains for each subcarrier, maintaining a minimum separation of $\Delta n$ between them, where $D_1(\cdot, \cdot)$ represents the minimal $\ell_1$ -norm distance between two point sets. Then it incrementally adds indices to the candidate set, following the principle of maximizing the minimum subcarrier gain, until $N_r$ positions are chosen. Note that $\mathbf{H}_T$ is formed by the row vectors of $\mathbf{G}$ associated with row indices in $T$ .

**Remark 2 (Applications to Other Models).** The theoretical analysis and algorithms of the two-step framework for FAS proposed in this work could be extended to other problems besides FAS. First, the proposed two-step framework could be directly extended to the antenna selection problem with discrete positions, regardless of whether the exact antennas deployment [38]–[41]. The group-sparse recovery formulation and D-GRIP analysis can be directly adapted to delay-Doppler domain channel estimation [42], [43], where structures induce similar group-wise sparsity patterns in reconstruction. The DC-GOMP algorithm employs a correlation-aware selection mechanism to dynamically resolve coherence conflicts, offering a systematic and efficient approach to sparse event detection. Then, MILP-based spatial equalization offers new insights for the resource-constrained optimization in RIS configuration on discrete phase [44]. These potential extensions highlight that our methodology effectively tackles the unified challenge of sparsity-aware optimization under structured constraints, making it applicable to a wide range of domains, including computational sensing, adaptive control, and beyond.

## V. SIMULATION RESULTS

In this section, we present the performance of the proposed group-sparsity based frequency-space channel estimation algorithm, i.e., DC-GOMP, in comparison to two traditional algorithms (OMP, GOMP), under FAS-assisted wideband SIMO system. The proposed positions optimization methods, i.e., MILP and GRSIP, are also evaluated through the physical layer simulations and in terms of BER.

![image](image_1.png)

Figure 2. (1) The first row has four expressions in frequency-space domain. The first one represents the original SFG and the last three represent the recovered version by three different algorithm (our proposed DC-GOMP, OMP and GOMP). (2) Delay-wavenumber domain expressions corresponding to ones above. Black boxes denote the low power regions and red boxes denote the regions failing to correctly allocate the energy.
