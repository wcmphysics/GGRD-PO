# Controlling High-$\kappa$ Metal Gate Stress Toward Compression: Literature Review, Mechanistic Models, and Verification DOEs

> [!IMPORTANT]
> **Scope & Design Constraints:** This engineering review targets **compressive gate-stack stress ($\sigma_f < 0$)** for High-$\kappa$ Metal Gate (HKMG) stacks incorporating N-to-mid-gap work-function metals ($\text{TiAl}$, $\text{TiAlN}$, $\text{TiAlC}$, $\text{TiAlCN}$, $\text{TiN}$, $\text{TiSiN}$, $\text{TiWN}$) and gate fills ($\text{W}$, $\text{Mo}$, $\text{Ru}$), co-constrained to an **effective work function ($\text{EWF}$) of $4.4\text{–}4.7\text{ eV}$** and a **maximum thermal budget strictly below $575\,^\circ\text{C}$**. All 34 references (`[R1]`–`[R34]`) are peer-reviewed and CrossRef-verified. Note that direct experimental stress literature is richest for $\text{TiN}$, $\text{TiAlN}$ (PVD), $\text{W}$, and $\text{Mo}$; extrapolations to binary $\text{TiAl}$, $\text{TiAlCN}$, and ALD $\text{TiAlC}/\text{TiAlN}$ are explicitly flagged as mechanistic hypotheses to be tested by the accompanying DOEs.

---

## 1. Executive Summary & Quantitative Solution Trade-Off Matrix

Shifting an HKMG stack toward **compressive residual stress ($\sigma_f < 0$)** requires addressing the entire multilayer membrane force balance—not merely tuning a single thin work-function metal (WFM) liner. Conventional thermal atomic layer deposition (ALD) $\text{TiN}$ ($\text{TiCl}_4 + \text{NH}_3$) and $\text{SiH}_4$-nucleated ALD/CVD $\text{W}$ fill both deposit with **strong tensile intrinsic stress** ($+1.0\text{ to }+2.4\text{ GPa}$) `[R12, R22, R27]`. Worse, annealing an uncapped gate stack below $575\,^\circ\text{C}$ normally drives films **further tensile** due to volatile outgassing shrinkage and thermal-expansion mismatch during cooling ($\alpha_f > \alpha_{\text{Si}}$) `[R1, R24]`.

Crucially, targeting a **mid-gap EWF ($4.4\text{–}4.7\text{ eV}$)** rather than an extreme conduction-band-edge EWF ($\sim 4.05\text{ eV}$) removes the tight ban on oxygen, nitrogen, silicon, and high-work-function liners. This unlocks **six practical, quantitative engineering solutions** spanning three physical tracks:

- **Track A (Deposition Energetics & Alloying):** RF-biased PEALD knock-on subplantation (**A1**) and ternary alloy lattice-distortion / amorphous $\text{Si}_3\text{N}_4$ grain-boundary tissue blocking (**A2**).
- **Track B (Reactive Treatments & Clamped RTA $< 575\,^\circ\text{C}$):** Controlled low-temperature $\text{O}_3$ or clean-dry-air (CDA) grain-boundary Pilling–Bedworth wedging (**B1**) and hermetically capped reactive scavenging RTA (**B2**).
- **Track C (Multilayer Force & Superlattice Engineering):** Replacing high-tensile $\text{SiH}_4$-$\text{W}$ with compressive low-pressure $\text{Mo}$, $\text{Ru}$, or $\text{B}_2\text{H}_6$-nucleated $\text{W}$ (**C1**), and dipole-decoupled compressive nanolaminate stacking (**C2**).

### Quantitative Comparison Matrix

| ID | Target Layer & Platform | Key Process Lever (All $T < 575\,^\circ\text{C}$) | Expected Stress Shift ($\Delta\sigma$ / Net $\sigma_f$) | Membrane-Force Swing $\Delta\Sigma$ ($\text{GPa}\cdot\text{nm}$) | EWF Window ($\text{eV}$) | Max Temp ($^\circ\text{C}$) | 3D GAA Inter-Sheet Conformality | Primary Failure Mode / Risk | Key Refs |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | $3\text{–}10\text{ nm}$ $\text{TiN}$, $\text{TiAlN}$, $\text{TiAlCN}$ (PEALD) | RF bias $\langle V_{\text{bias}} \rangle = -70\text{ to }-140\text{ V}$ at $7\text{–}25\text{ mTorr}$ after $1.0\text{–}1.5\text{ nm}$ unbiased wetting layer | From $+0.6\text{ to }+1.5\text{ GPa}$ $\rightarrow$ **$-0.8\text{ to }-2.2\text{ GPa}$** *(demonstrated on $\text{TiN}_x$ `[R10]`; hypothesis for $\text{TiAlN}/\text{TiAlCN}$)* | $-11\text{ to }-37$ (at $8\text{–}10\text{ nm}$) | $4.45\text{–}4.68$ | $250\text{–}350$ | **Moderate** (ion incidence directional on sheet undersides) | Gas blistering / delamination & $\text{HfO}_2$ damage if $\lvert \langle V_{\text{bias}} \rangle \rvert > 180\text{ V}$ | `[R8–R11, R16]` |
| **A2** | $4\text{–}10\text{ nm}$ $\text{TiSiN}$ (pulsed CVD/ALD) or $\text{TiAlN}/\text{TiWN}$ (PVD/HiPIMS) | $\text{TiSiN}$: $4\text{–}9\text{ at.}\%\text{ Si}$ via partial-sat. $\text{SiH}_4$; PVD $\text{TiWN}$: $x_{\text{W}}=0.10\text{–}0.25$ at $1.5\text{–}3.0\text{ mTorr}$ | $\text{TiSiN}$: $\Delta\sigma \approx -0.4\text{ to }-1.0\text{ GPa}$ vs. columnar $\text{TiN}$; PVD $\text{TiWN}/\text{TiAlN}$: net **$-1.2\text{ to }-2.7\text{ GPa}$** | $-4\text{ to }-10$ ($\text{TiSiN}$); $-12\text{ to }-27$ (PVD, $10\text{ nm}$, vs. $0\text{ GPa}$ ref) | $4.35\text{–}4.60$ ($\text{TiSiN}$); $4.55\text{–}4.70$ ($\text{TiWN}$ w/ $\text{TiAlC}$ underlayer) | $200\text{–}380$ | **High** ($\text{TiSiN}$ ALD/pulsed CVD); **Low** (PVD $\text{TiWN}$) | High $\rho$ if $\text{Si} > 12\text{ at.}\%$; soft wurtzite phase if $x_{\text{Al}} > 0.65$ | `[R4, R16–R21]` |
| **B1** | $5\text{–}8\text{ nm}$ ALD $\text{TiN}$ (or $2\text{–}2.5\text{ nm}$ in GAA), $\text{TiAlC}$, $\text{TiAlN}$ ($\text{O}_3$ or CDA bake) | In-situ $5\text{–}15\text{ wt.}\%\ \text{O}_3$ ($1\text{–}5\text{ Torr}$, $15\text{–}90\text{ s}$) or CDA bake ($180\text{–}240\,^\circ\text{C}$, $3\text{–}10\text{ min}$) before cap | From $+0.5\text{ to }+0.75\text{ GPa}$ $\rightarrow$ **$-0.5\text{ to }-0.75\text{ GPa}$** ($\Delta\sigma \approx -1.0\text{ to }-1.5\text{ GPa}$, *demonstrated on $\text{TiN}$ `[R22]`*) | $-6\text{ to }-12$ (at $6\text{–}8\text{ nm}$) | $4.50\text{–}4.68$ ($+120\text{ to }+220\text{ mV}$ shift) | $175\text{–}250$ | **High** (if executed *before* cavity pinch-off) | Surface $\text{TiO}_2$ raises $R_s$ (DHF strip for $\text{TiN}$ only; may etch $\text{TiAlC}$); EOT regrowth if $T > 300\,^\circ\text{C}$ | `[R14, R15, R22, R23]` |
| **B2** | $\text{HfO}_2 / \text{TiN} / \text{TiAlC}$ + hermetic $\text{TiSiN}$ cap (RTA) | `vacuum_break = 0` cap ($\rho \ge 4.7\text{ g/cm}^3$) + $\text{N}_2$ RTA $475\text{–}540\,^\circ\text{C}$, $15\text{–}60\text{ s}$ | Suppresses $+0.4\text{ to }+0.9\text{ GPa}$ tensile outgassing/relaxation jump; preserves clamped state | Relative $\Delta\Sigma \approx -3\text{ to }-8$ vs. uncapped RTA | $4.40\text{–}4.60$ (EOT $-0.1\text{ to }-0.2\text{ nm}$) | $475\text{–}540$ | **High** (conformal ALD cap + thermal RTA) | Uncapped/porous cap turns net stack tensile; cooling adds tension if $T_{\text{RTA}}$ relaxes stress | `[R7, R14, R21, R24–R26]` |
| **C1** | $20\text{–}40\text{ nm}$ gate fill ($\text{Mo}$, $\text{Ru}$, or $\text{B}_2\text{H}_6$-$\text{W}$) | PVD $\text{Mo}$ at $1.0\text{–}2.2\text{ mTorr}$ (or $\text{Ru}$ at $1.5\text{–}2.5\text{ mTorr}$); or ALD $\text{B}_2\text{H}_6$-$\text{W}$ nucleation ($300\,^\circ\text{C}$) + compressive liner | $\text{Mo}$: **$-0.8\text{ to }-1.8\text{ GPa}$** (vs. $+2.4\text{ GPa}$ $\text{SiH}_4$-$\text{W}$); $\text{B}_2\text{H}_6$-$\text{W}$: $+0.9\text{ GPa}$ ($\Delta\sigma = -1.5\text{ GPa}$) | **$-80\text{ to }-105$** ($\text{Mo}$ vs. $\text{SiH}_4$-$\text{W}$ at $25\text{ nm}$); $-37.5$ ($\text{B}_2\text{H}_6$-$\text{W}$ at $25\text{ nm}$) | $4.50\text{–}4.68$ ($\text{Mo}$); $\text{Ru}$ requires $\ge 3\text{ nm}$ $\text{TiAlC}$ screen | $150\text{–}300$ | **Outer-Trench-Only** (PVD $\text{Mo}/\text{Ru}$); **High** ($\text{B}_2\text{H}_6$-$\text{W}$ ALD) | PVD $\text{Mo}$ voids in high-AR trenches; $P_{\text{Ar}} > P_t$ flips $\text{Mo}$ tensile | `[R4, R27–R30]` |
| **C2** | $\text{LaO}_x/\text{AlO}_x$ dipole + $1.2\text{ nm}$ $\text{TiN}$ + $N=4\text{–}8$ $\text{TiAlN}/\text{TiSiN}$ nanolaminate | Pin EWF with sub-nm dipole + fixed-ratio biased PEALD $\text{TiAlN}$ / amorphous $\text{TiSiN}$ periods (`vacuum_break = 0`) | **Target $-0.9\text{ to }-1.9\text{ GPa}$** *(proposed hypothesis; `[R32]` measured tensile oxide nanolaminates)* | $-11\text{ to }-23$ (at $12\text{ nm}$, hypothesis vs. $0\text{ GPa}$ ref) | $4.50 \pm 0.08$ (decoupled from metal) | $280\text{–}320$ | **High** (thermal/mild-bias ALD); **Moderate** (strong bias) | Excess interfaces raise $R_s$; dipole diffusion if $T > 550\,^\circ\text{C}$ | `[R2, R7, R14, R31, R32]` |

### Engineering Selection Flowchart

```mermaid
flowchart LR
    Start["Target: Compressive HKMG<br/>(EWF 4.4-4.7 eV, T < 575 C)"] --> Q1{"Structure / Cavity<br/>Geometry?"}
    Q1 -->|"3D GAA Inner-Sheet Cavity<br/>(8-12 nm gap, conformal only)"| GAA1["Pin/Trim EWF: Dipole or TiAlC/TiAlN<br/>(C2 / A2 TiSiN)"]
    GAA1 --> GAA2["Apply Gas-Phase PBR Wedging:<br/>In-Situ O3 at 200 C (B1a)"]
    GAA2 --> GAA3["Seal In-Situ (vacuum_break=0)<br/>with Dense TiSiN Cap (A2 / B2)"]
    GAA3 --> Fill3D["Outer Trench Fill:<br/>B2H6-W + Compressive Liner (C1)"]
    Q1 -->|"Blanket Wafer or<br/>Low-AR RMG Overfill"| BL1["1.2 nm Unbiased TiN Wetting Layer<br/>(protects HfO2 from ion damage)"]
    BL1 --> BL2["N=4 Biased PEALD TiAlN/TiSiN<br/>(-110 V, 15 mTorr, 300 C) (A1 + C2)"]
    BL2 --> BL3["Low-Pressure PVD Mo Fill<br/>(1.5 mTorr < P_t) (C1)"]
    Fill3D --> Verify["Verify: Wafer Curvature + sin2(psi) XRD<br/>+ XRR + XPS + MOSCAP C-V / TEM-NBD"]
    BL3 --> Verify
```

---

## 2. Review-Grounded Theoretical Framework & Blanket-to-Nanosheet Mechanics

### 2.1 Sign Convention & Modified Anisotropic Stoney Mechanics

Following thin-film mechanics reviews by Janssen `[R5, R6]` and Abadias et al. `[R1]`, this document enforces a single sign convention throughout all equations, tables, and DOEs:

- **Compressive film stress ($\sigma_f < 0$):** Film wants to expand laterally relative to the Si substrate; it creates a **convex wafer dome** ($\Delta\kappa < 0$ using the concave-positive convention) and places the **top surface of the Si wafer in tension ($\sigma_{\text{Si,top}} > 0$)**.
- **Tensile film stress ($\sigma_f > 0$):** Film wants to contract laterally; it creates a **concave wafer bowl** ($\Delta\kappa > 0$) and places the upper Si surface in compression.

Because single-crystal $\text{Si}(100)$ is elastically anisotropic, the isotropic Stoney formula must use the $\text{Si}(100)$ biaxial modulus $M_{\text{Si}(100)} = (s_{11} + s_{12})^{-1} \approx 180.5\text{ GPa}$ `[R6]`. For a multilayer HKMG stack of layers $i = 1 \dots N$ with thickness $h_i$ and interface stress jumps $\Delta f_{\text{int},k}$, total **membrane force per unit width** ($\Sigma_{\text{total}}$, units $\text{N/m} \equiv \text{GPa}\cdot\text{nm}$) is additive in the small-deflection linear limit ($h_{\text{stack}} \ll h_s$):

$$\Sigma_{\text{total}} = \sum_{i=1}^{N} \sigma_i h_i + \sum_{k} \Delta f_{\text{int},k} = \frac{M_{\text{Si}(100)} h_s^2}{6} \Delta\kappa$$

where $h_s$ is the Si wafer thickness (typically $725\text{–}775\ \mu\text{m}$ for $200\text{–}300\text{ mm}$ wafers) and $\Delta\kappa = \kappa_{\text{post}} - \kappa_{\text{pre}}$ is the curvature change `[R5, R6]`.

> [!NOTE]
> **Why Gate-Fill Stress Dominates Membrane Force:** Because $\Sigma_i = \sigma_i h_i$ weights stress by thickness, a **$25\text{ nm}$ gate fill** carries **$10\times$ the leverage of a $2.5\text{ nm}$ WFM liner**. Shifting a $2.5\text{ nm}$ WFM by $-1.0\text{ GPa}$ yields $\Delta\Sigma = -2.5\text{ GPa}\cdot\text{nm}$, whereas eliminating $+2.4\text{ GPa}$ tensile $\text{SiH}_4$-$\text{W}$ fill (`25 nm`, $\Sigma = +60\text{ GPa}\cdot\text{nm}$) `[R27]` changes $\Sigma_{\text{total}}$ by up to **$-80\text{ to }-105\text{ GPa}\cdot\text{nm}$**.

### 2.2 Three Competing Physical Origins of Gate Film Stress

Total measured film stress decomposes into three physically separable components `[R1]`:

$$\sigma_{\text{total}} = \sigma_{\text{intrinsic}} + \sigma_{\text{thermal}} + \sigma_{\text{chemical/phase}}$$

#### A. Intrinsic Growth Stress ($\sigma_{\text{intrinsic}}$): Tensile vs. Compressive Kinetics
1. **Tensile Drivers (What to Suppress):**
   - *Island Coalescence ("Grain Zipping"):* When adjacent 3D crystallites impinge during Volmer–Weber growth, replacing two free surfaces ($\gamma_s$) with one grain boundary ($\gamma_{\text{gb}}$) closes the gap elastically, creating **tensile stress** scaling with grain size $L_{\text{grain}}$ and effective biaxial modulus $M_f = E_f/(1-\nu_f)$ (Nix–Clemens upper-bound zipping model `[R1, R2]`; note the classical Hoffman relation scales as $1/L_{\text{grain}}$ rather than $L_{\text{grain}}^{-1/2}$):
     $$\sigma_{\text{coal}} \approx \sqrt{\frac{2(2\gamma_s - \gamma_{\text{gb}}) M_f}{L_{\text{grain}}}}$$
   - *Thermal-ALD Ligand-Elimination Shrinkage:* Halide or metal-organic thermal ALD films (e.g., $\text{TiCl}_4 + \text{NH}_3 \rightarrow \text{TiN} + 4\text{HCl}\uparrow$ `[R12]`, or TDMAT $+ \text{NH}_3$ `[R13]`) evolve gaseous byproducts after chemisorption. Void collapse and residual $\text{Cl}/\text{H}/\text{C}$ elimination contract the film laterally, locking in **$+0.8\text{ to }+2.0\text{ GPa}$ tensile stress** `[R12, R22]`.
2. **Compressive Drivers (What to Amplify):**
   - *Chason Chemical-Potential Grain-Boundary Insertion (`[R2, R3]`):* During film growth, supersaturation raises the surface chemical potential by $\Delta\mu_s$ relative to equilibrium. Excess adatoms diffuse into grain boundaries at a flux proportional to effective grain-boundary diffusivity $D_{\text{GB}}$ and the chemical-potential gradient:
     $$J_{\text{GB}} \propto \frac{D_{\text{GB}}}{k_B T} \left(\Delta\mu_s + \sigma_{\text{GB}} \Omega\right)$$
     where $\Omega$ is atomic volume, $\sigma_{\text{GB}} < 0$ opposes further insertion until steady state ($\sigma_{\text{GB}} = -\Delta\mu_s/\Omega < 0$), and the concentration/atomic-area factor converting diffusivity to particle flux is absorbed into the proportionality constant `[R2, R3]`. Interrupting tensile coalescence or increasing mobile adatom chemical potential shifts steady-state stress **compressive**.
   - *Windischmann Atomic Peening / Knock-On Subplantation (`[R4, R8–R11]`):* Energetic ions or reflected neutral working-gas atoms with kinetic energy $E_{\text{ion}}$ exceeding the subsurface displacement/subplantation threshold ($E_{\text{th}} \approx 15\text{–}30\text{ eV}$) implant surface atoms into interstitial sites. Windischmann's universal scaling law relates resulting compressive stress to the **normalized momentum transfer parameter** $P_n^*$ `[R4]`:
     $$\sigma_{\text{peen}} \propto -\frac{\gamma \sqrt{M_{\text{ion}} E_{\text{ion}}}}{1 + \text{relax}(T, J_{\text{atom}})}, \qquad \gamma = \frac{J_{\text{ion}}}{J_{\text{atom}}}$$
     where $\gamma$ is the ion-to-depositing-atom flux ratio and $M_{\text{ion}}$ is ion mass. For sputtered films, the **energy reflection coefficient** of neutralized $\text{Ar}^+$ backscattering off a target atom of mass $M_t$ follows binary elastic collision scaling `[R4]`:
     $$R_E \approx \left(\frac{M_t - M_{\text{Ar}}}{M_t + M_{\text{Ar}}}\right)^2$$
     This directly explains why heavy-element alloying (e.g., $\text{W}$ in $\text{TiWN}$, $M_{\text{W}} = 183.8\text{ u}$ vs. $M_{\text{Ti}} = 47.9\text{ u}$ and $M_{\text{Ar}} = 39.9\text{ u}$) drastically boosts intrinsic compression.

#### B. Extrinsic Thermal Mismatch & Defect-Relaxation Stress ($\sigma_{\text{thermal}}$)

> [!WARNING]
> **Critical Pitfall — Why Uncapped Inert RTA ($< 575\,^\circ\text{C}$) Usually Shifts HKMG Films *Tensile*, Not Compressive:**
> Transition-metal nitrides, carbides, and refractory metals all possess larger coefficients of thermal expansion ($\alpha_f$) than single-crystal Si ($\alpha_{\text{Si}} \approx 2.6 \times 10^{-6}\text{ K}^{-1}$). Upon cooling from a **stress-free reference temperature** $T_{\text{ref}}$ to room temperature $T_{\text{RT}}$:
> $$\Delta\sigma_{\text{th}} = M_f \left(\alpha_f - \alpha_{\text{Si}}\right)\left(T_{\text{ref}} - T_{\text{RT}}\right) > 0$$
> Crucially, purely **elastic** heating and cooling of a film deposited at $300\text{–}350\,^\circ\text{C}$ yields **zero net $\Delta\sigma_{\text{th}}$**. A permanent tensile shift appears after an RTA **only** when high-temperature creep, crystallization, or outgassing relaxes prior stress and resets the stress-free reference state toward $T_{\text{RTA}}$ (adding up to $M_f\Delta\alpha(T_{\text{RTA}} - T_{\text{dep}})$ relative to as-deposited room-temperature stress, *plus* any loss of as-deposited compressive intrinsic stress).

Representative magnitude of **total cooling stress** from **$T_{\text{ref}} = 500\,^\circ\text{C}$ ($\Delta T = 475\text{ K}$)** to $25\,^\circ\text{C}$ (using compliant/ALD-like biaxial moduli $M_f = E_f/(1-\nu_f)$; note dense/biased PVD or PEALD $\text{TiN}$ reaches $M_f \approx 450\text{–}600\text{ GPa}$, raising $\Delta\sigma_{\text{th}}$ to $+1.5\text{ to }+1.9\text{ GPa}$):

| Gate Material | Representative $\alpha_f$ ($\times 10^{-6}\text{ K}^{-1}$) | $\alpha_f - \alpha_{\text{Si}}$ ($\times 10^{-6}\text{ K}^{-1}$) | Typical $M_f$ ($\text{GPa}$) | Cooling $\Delta\sigma_{\text{th}}$ at $\Delta T = 475\text{ K}$ |
| :--- | :--- | :--- | :--- | :--- |
| **$\text{TiN}$** | $\sim 9.4$ | $+6.8$ | $\sim 340$ *(ALD)* | **$+1.10\text{ GPa}$ (tensile)** |
| **$\text{TiAlN}$** | $\sim 8.0$ | $+5.4$ | $\sim 310$ *(ALD)* | **$+0.80\text{ GPa}$ (tensile)** |
| **$\text{Mo}$** | $\sim 5.0$ | $+2.4$ | $\sim 475$ | **$+0.54\text{ GPa}$ (tensile)** |
| **$\text{W}$** | $\sim 4.5$ | $+1.9$ | $\sim 560$ | **$+0.51\text{ GPa}$ (tensile)** |

During the heat-up ramp of an **uncapped inert anneal**, residual $\text{HCl}/\text{NH}_x/\text{CH}_x$ outgassing, vacancy annihilation, and grain-boundary densification permanently shrink the film and relax growth compression (by analogy with sputtered $\text{TiO}_x\text{N}_y$ annealing in `[R24]`), compounding the reset-reference cooling stress `[R1, R24]`. Therefore, thermal steps must be kept low ($200\text{–}350\,^\circ\text{C}$ for deposition/$\text{O}_3$) or paired with **hermetic capping and reactive/volume-expanding chemistry** (Solutions B1 and B2).

#### C. Extrinsic Chemical & Phase-Transformation Stress ($\sigma_{\text{chemical/phase}}$)

When an atomistic oxidation or phase transformation converts a fraction $f_{\text{reacted}}$ of a laterally clamped film into a product with molar volume $V_{m,\text{product}} > V_{m,\text{reactant}}$, the **Pilling–Bedworth Ratio (PBR)** governs the sign and idealized single-modulus upper bound of chemical stress:

$$\text{PBR} = \frac{V_{m,\text{product}}}{V_{m,\text{reactant}}}, \qquad \Delta\sigma_{\text{chem}} \approx -\frac{M_f}{3} \left(\text{PBR} - 1\right) f_{\text{reacted}}$$

For **dense stoichiometric $\text{TiN}$ ($\rho \approx 5.39\text{ g/cm}^3$, $V_{m,\text{TiN}} \approx 11.5\text{ cm}^3/\text{mol}$) $\rightarrow$ rutile/anatase $\text{TiO}_2$ ($V_{m,\text{TiO}_2} \approx 18.8\text{–}20.5\text{ cm}^3/\text{mol}$)**, **$\text{PBR} \approx 1.64\text{–}1.79$**. Using $M_f = 340\text{ GPa}$, converting even **$f_{\text{reacted}} = 1\text{–}3\text{ vol.}\%$** along laterally confined grain boundaries produces an idealized upper-bound compressive shift of **$-0.71\text{ to }-2.65\text{ GPa}$** (attenuated in practice by the lower modulus of $\text{TiO}_2$ relative to $\text{TiN}$ and partial free-surface expansion). For **porous** as-deposited ALD $\text{TiN}$ ($\rho \approx 4.0\text{–}4.5\text{ g/cm}^3$), internal void filling drops the effective PBR to **$\sim 1.22\text{–}1.50$**, requiring slightly higher $f_{\text{reacted}}$ to reach the same $-0.5\text{ to }-0.75\text{ GPa}$ compressive target `[R22]`.

### 2.3 Blanket-to-3D RMG & GAA Nanosheet Channel Stress Transfer

In advanced Replacement Metal Gate (RMG) FinFET and stacked Gate-All-Around (GAA) nanosheet transistors, mechanical stress transfer is strongly geometry-dependent `[R27, R33, R34]`:

1. **Why Compressive Gate Stress Helps nMOS Mobility:**
   - A **compressive gate stack** ($\sigma_{\text{gate}} < 0$) confined between rigid inner/outer $\text{SiN}$ spacers and $\text{ILD}_0$ expands outward against the gate trench sidewalls, driving **longitudinal tensile strain ($\varepsilon_{xx} > 0$ along $\langle 110 \rangle$)** and **out-of-plane vertical compression ($\varepsilon_{zz} < 0$)** into the Si channel `[R34]`.
   - For $\text{Si}(100)/\langle 110 \rangle$ nMOS, both $\varepsilon_{xx} > 0$ and $\varepsilon_{zz} < 0$ break the 6-fold conduction-band degeneracy, lowering the 2-fold $\Delta_2$ valleys (light in-plane transverse mass $m_t^* = 0.19 m_0$) relative to the 4-fold $\Delta_4$ valleys, suppressing intervalley phonon scattering and boosting electron mobility `[R33, R34]`.
   - Conversely, a **tensile gate fill** (e.g., $\text{SiH}_4$-nucleated $\text{W}$ at $+2.4\text{ GPa}$ `[R27]`) contracts inside the trench, imposing **longitudinal compression** on the channel (beneficial for pMOS hole mobility `[R27]`, detrimental for nMOS).
2. **Outer Gate Trench vs. Inter-Sheet GAA Cavity (`8–12 nm` suspension gap):**
   - *Outer Trench / Top Sheet:* Governed by the $15\text{–}40\text{ nm}$ gate fill + liner $\Sigma_{\text{total}}$. Both PVD compressive fills (`C1`) and biased PEALD liners (`A1`) exert substantial membrane force here.
   - *Inter-Sheet Cavity ($T_{\text{sus}} \approx 8\text{–}12\text{ nm}$):* Filled strictly by conformal $\text{HfO}_2$ ($1.5\text{–}2.0\text{ nm}$ per side) + thin WFM/barrier ($2.0\text{–}2.5\text{ nm}$ per side in a $12\text{ nm}$ gap; no room for thick PVD $\text{Mo}/\text{Ru}$). Note the distinction between **as-deposited conformal growth stress** and **post-deposition confined volume expansion**: gas-phase $\text{O}_3$ grain-boundary wedging (**B1a**) must execute *before cavity pinch-off* (while a $\ge 2.5\text{–}3\text{ nm}$ open gas gap remains between top and bottom WFM surfaces), followed by seam-sealing $\text{TiSiN}$ to lock in lateral compression.
3. **FinFET vs. Planar Stiffness Caveat (`[R33]`):** Kang et al. demonstrated on SOI FinFETs that modulating $\text{TiN}$ gate thickness ($3\text{ nm}$ vs. $20\text{ nm}$, altering film stress by $\sim 390\text{ MPa}$) yields opposite optimal thicknesses for nMOS vs. pMOS depending on vertical vs. lateral fin clamping `[R33]`. Therefore, **blanket wafer curvature** establishes the material's intrinsic stress state, and **TEM Nano-Beam Electron Diffraction (TEM-NBD)** on patterned macros is required to confirm actual channel $\varepsilon_{xx}, \varepsilon_{zz}$ transfer signs.

### 2.4 Why the Mid-Gap EWF Target ($4.4\text{–}4.7\text{ eV}$) Unlocks Compressive Gate Engineering

In the review by Robertson & Wallace `[R7]`, achieving band-edge nMOS EWF ($\sim 4.05\text{–}4.15\text{ eV}$) requires strong oxygen scavenging by metallic $\text{Al}$ (e.g., thick $\text{TiAl}/\text{TiAlC}$ protected from oxygen and nitrogen). Trace oxygen incorporation immediately oxidizes $\text{Al}$ and drives $V_{\text{fb}}$ positive by $+200\text{ to }+500\text{ mV}$, disqualifying $\text{O}_3$ wedging, $\text{TiSiN}$, or $\text{Mo}$ gates for extreme band-edge nMOS.

In contrast, targeting the **mid-gap window ($4.4\text{–}4.7\text{ eV}$)** aligns precisely with the natural EWF regimes of several highly controllable, compressive-capable systems:
- **Thermal ALD $\text{TiAlC}$** ($\text{TiCl}_4 + \text{TMA}$ at $300\text{–}400\,^\circ\text{C}$): tunable across **$4.49\text{–}4.79\text{ eV}$** `[R14]`, with EWF shifting negatively by $\sim 200\text{ mV}$ from $300 \rightarrow 400\,^\circ\text{C}$, $\sim 60\text{ mV}$ from $0.9 \rightarrow 5.0\text{ s}$ TMA pulse, and $\sim 240\text{ mV}$ from $1.2 \rightarrow 7.8\text{ nm}$ thickness `[R14, R15]`.
- **Trace-Al ALD $\text{TiAlN}$** (TDMAT + $\text{NH}_3$ + TMA supercycles at $300\,^\circ\text{C}$, $<10\text{ at.}\%\text{ Al}$): pulls baseline $\text{TiN}$ ($4.7\text{–}4.9\text{ eV}$) cleanly into **$4.45\text{–}4.70\text{ eV}$** `[R16]`.
- **Pulsed-CVD $\text{Ti}_x\text{Si}_y\text{N}_z$** (TDMAT + partial-saturation $\text{SiH}_4$ + $\text{NH}_3$): tunable across **$4.35\text{–}4.60\text{ eV}$** `[R20]`.
- **Refractory $\text{Mo}$ gate** on $\text{HfO}_2$: native mid-gap EWF **$\sim 4.5\text{–}4.7\text{ eV}$** `[R30]`.

---

## 3. Six Detailed, Quantitative Engineering Solutions

### Track A — Deposition Energetics & Alloy Lattice Engineering

#### Solution A1: RF-Substrate-Biased PEALD Knock-On Subplantation ($\text{TiN}$, $\text{TiAlN}$, $\text{TiAlCN}$)

- **Process Prescription & Quantitative Window (`[R8–R11, R16]`):**
  1. *High-$\kappa$ Protection Wetting Layer:* On $\text{HfO}_2$, deposit **$1.0\text{–}1.5\text{ nm}$ unbiased ($\langle V_{\text{bias}} \rangle = 0\text{ V}$) PEALD or thermal ALD $\text{TiN}$** (or $\text{TiAlN}$) to shield $\text{HfO}_2$ from direct ion-impact traps and interface damage.
  2. *Biased Compressive Bulk Liner ($3\text{–}10\text{ nm}$ total):* Switch on substrate RF biasing during the plasma half-cycle only:
     - **Substrate temperature:** $T_{\text{sub}} = 250\text{–}350\,^\circ\text{C}$.
     - **Precursors:** TDMAT (or $\text{TiCl}_4$ for lower C) for $\text{TiN}$; supercycle with TMA at **$1:19$ to $1:9$ TMA:$\text{Ti}$ ratio** ($< 10\text{ at.}\%\text{ Al}$) for $\text{TiAlN}$/`TiAlCN` `[R16]`.
     - **Plasma chemistry & ICP power:** $150\text{–}300\text{ W}$ remote ICP. Note that `[R10]` demonstrated bias-driven compressive tuning specifically on **$\text{TiN}_x$ using TDMAT + $\text{Ar}/\text{H}_2$ plasma** (without $\text{N}_2$ gas); adding $\text{N}_2$ (e.g., $\text{H}_2/\text{N}_2$ or $\text{Ar}/\text{N}_2$) is recommended for stoichiometric control of $\text{TiAlN}/\text{TiAlCN}$ and must be verified in `DOE-A1`.
     - **Working pressure during plasma step:** **$7\text{–}25\text{ mTorr}$ ($0.93\text{–}3.3\text{ Pa}$)** — critical to stay below the collisional sheath thermalization regime so ions arrive near full sheath energy $e(V_p - \langle V_{\text{bias}} \rangle)$.
     - **Time-averaged RF substrate bias:** **$\langle V_{\text{bias}} \rangle = -70\text{ V}$ to $-140\text{ V}$**, applied during the final $2\text{–}5\text{ s}$ of each plasma exposure `[R9–R11]`.
     - **Transition:** **`vacuum_break = 0`** into the capping barrier or gate fill.
- **Physical Mechanism Model:**
  Unbiased PEALD $\text{TiN}_x$ from TDMAT retains significant C/O/H impurities and microporosity ($\rho \approx 3.9\text{ g/cm}^3$ `[R10]`), producing tensile or near-zero stress. Applying $\langle V_{\text{bias}} \rangle = -70\text{ to }-140\text{ V}$ pushes $\text{Ar}^+/\text{N}_2^+$ ion energies ($E_{\text{ion}} \approx 80\text{–}155\text{ eV}$) cleanly into the **atomic peening / knock-on subplantation window** `[R4, R10, R11]`. Subplanted atoms create local interstitial strain ($\Delta V > 0$) while breaking weak ligand fragments and densifying the lattice to **$4.8\text{–}5.2\text{ g/cm}^3$**, shifting residual stress from tensile (**$+0.6\text{ to }+1.5\text{ GPa}$**) to strongly **compressive ($-0.8\text{ to }-2.2\text{ GPa}$)** in $\text{TiN}_x$ `[R10]`.
- **Mid-Gap EWF & Electrical Co-Effects:**
  For pure biased PEALD $\text{TiN}_x$, lower impurity content and higher mass density reduce resistivity below **$150\ \mu\Omega\cdot\text{cm}$** `[R10]`. In contrast, the reference thermal-ALD trace-$\text{Al}$ $\text{TiAlN}$ study (`[R16]`, no plasma, no RF bias, no stress data) reported much higher resistivity ($\sim 5000\ \mu\Omega\cdot\text{cm}$, spiking further above 9 $\text{AlN}$ cycles) while lowering $\text{TiN}$'s baseline $4.7\text{–}4.9\text{ eV}$ EWF into **$4.45\text{–}4.68\text{ eV}$** (`< 10 at.% Al`). Combining bias densification (`[R10]`) with trace-$\text{Al}$ doping (`[R16]`) to achieve *both* low resistivity and compressive stress in **$\text{TiAlN}/\text{TiAlCN}$** is therefore an **engineering hypothesis** directly tested by `DOE-A1`.
- **Failure Thresholds & 3D GAA Caveat:**
  - *Over-bias threshold:* Exceeding **$\lvert \langle V_{\text{bias}} \rangle \rvert > 180\text{–}200\text{ V}$** induces excess Ar/$\text{N}_2$ gas entrapment, subsurface amorphization, compressive stress peaking/relaxation via **blistering or delamination**, and C–V hysteresis/leakage degradation `[R10, R11]`.
  - *3D anisotropy:* Vertical sidewalls and horizontal GAA nanosheet undersides receive grazing or shadowed ion flux; far stronger densification occurs on horizontal top surfaces than vertical sidewalls `[R10]`. Treat **A1** as high-efficacy for **blanket wafers and trench bottoms**, and moderate-efficacy for 3D inner-sheet sidewalls.

---

#### Solution A2: Ternary Alloy Solid-Solution Distortion & $\text{a-Si}_3\text{N}_4$ Tissue Blocking ($\text{Ti}_x\text{Si}_y\text{N}_z$, $\text{Ti}_{1-x}\text{Al}_x\text{N}$, $\text{Ti}_{1-x}\text{W}_x\text{N}$)

Two complementary sub-routes target **conformal 3D GAA** vs. **blanket/liner baselines**:

- **Route A2a — Conformal Pulsed-CVD / ALD $\text{Ti}_x\text{Si}_y\text{N}_z$ (GAA & Blanket):**
  - *Recipe (`[R20, R21]`):* TDMAT + partial-saturation $\text{SiH}_4$ pulse (**$0.5\text{–}5.0\text{ s}$**) + $\text{NH}_3$ (or remote $\text{N}_2/\text{H}_2$ plasma) at **$T_{\text{sub}} = 320\text{–}380\,^\circ\text{C}$**, chamber pressure **$0.5\text{–}2.0\text{ Torr}$**, thickness **$4\text{–}10\text{ nm}$**, target composition **$4\text{–}9\text{ at.}\%\text{ Si}$** (`vacuum_break = 0`).
  - *Mechanism (`[R19]`):* Per the Vepřek–Reiprich spinodal phase-segregation model `[R19]`, adding $4\text{–}9\text{ at.}\%\text{ Si}$ drives formation of **nanocrystalline $\text{fcc-TiN}$ grains encapsulated by $1\text{–}2\text{ ML}$ amorphous $\text{a-Si}_3\text{N}_4$ grain-boundary tissue**. This amorphous intergranular layer **blocks long-range columnar coalescence**, suppressing Nix–Clemens tensile grain-zipping ($\Delta\sigma \approx -0.4\text{ to }-1.0\text{ GPa}$ relative to pure columnar $\text{TiN}$) while creating a thermally stable barrier against $\text{O}$ and $\text{F}$ diffusion `[R21]`.
  - *Mid-Gap EWF:* Partial $\text{SiH}_4$ saturation directly tunes EWF across **$4.35\text{–}4.60\text{ eV}$** `[R20]`.
  - *Failure Threshold:* Above **$12\text{–}14\text{ at.}\%\text{ Si}$**, the thickening insulating $\text{a-Si}_3\text{N}_4$ matrix breaks electron percolation (resistivity surges $> 1000\ \mu\Omega\cdot\text{cm}$) and drives structural stress relaxation back toward zero `[R19, R20]`.

- **Route A2b — Energetic PVD / HiPIMS-DCMS $\text{Ti}_{1-x}\text{Al}_x\text{N}$ or $\text{Ti}_{1-x}\text{W}_x\text{N}$ (Blanket / Low-AR Liner):**
  - *Recipe (`[R4, R17, R18]`):* Reactive co-sputtering in $\text{Ar}/\text{N}_2$ at **$T_{\text{sub}} = 200\text{–}350\,^\circ\text{C}$**, working pressure **$1.5\text{–}3.0\text{ mTorr}$ ($0.2\text{–}0.4\text{ Pa}$)**, negative substrate bias **$-40\text{ to }-100\text{ V}$**, targeting **$x_{\text{Al}} = 0.15\text{–}0.40$** (for $\text{Ti}_{1-x}\text{Al}_x\text{N}$) or **$x_{\text{W}} = 0.10\text{–}0.25$** (for $\text{Ti}_{1-x}\text{W}_x\text{N}$).
  - *Mechanism (`[R4, R17]`):*
    1. In **$\text{Ti}_{1-x}\text{Al}_x\text{N}$**, metal-ion-flux-controlled growth (HiPIMS/DCMS `[R17]`) embeds energetic $\text{Ti}^+/\text{Al}^+$ ions sub-surface, driving compressive stress up to **$-1.2\text{ to }-2.7\text{ GPa}$** depending on whether $\text{Ti}$ or $\text{Al}$ ion flux dominates. Staying strictly below $x_{\text{Al}} < 0.65$ retains the stiff cubic $B1$ rocksalt phase (avoiding precipitation of lower-modulus hexagonal wurtzite $\text{AlN}$ `[R17, R18]`).
    2. In **$\text{Ti}_{1-x}\text{W}_x\text{N}$**, substituting heavy $\text{W}$ ($M_{\text{W}} = 183.8\text{ u}$) amplifies the Windischmann backscattered $\text{Ar}^0$ energy reflection coefficient from **$R_E(\text{Ti}) = \left(\frac{47.9 - 39.9}{47.9 + 39.9}\right)^2 \approx 0.8\%$** to **$R_E(\text{W}) = \left(\frac{183.8 - 39.9}{183.8 + 39.9}\right)^2 \approx 41\%$** `[R4]`, delivering intense self-peening compression at minimal external bias.
  - *Mid-Gap EWF & Caveat:* Naturally positions EWF around **$4.55\text{–}4.70\text{ eV}$** (higher $\text{W}$ fraction pushes slightly above $4.7\text{ eV}$ if directly contacting $\text{HfO}_2$; insert $1.5\text{–}2.5\text{ nm}$ $\text{TiAlC}$ underneath). Poor step coverage limits Route A2b to blanket wafers and outer trench liners.

---

### Track B — Reactive Treatments & Clamped RTA ($< 575\,^\circ\text{C}$)

#### Solution B1: Controlled Low-Temperature $\text{O}_3$ Oxidation or Clean-Dry-Air Bake ("Grain-Boundary PBR Wedging")

- **Process Prescription & Quantitative Window (`[R14, R15, R22]`):**
  Deposit **$5\text{–}8\text{ nm}$ ALD $\text{TiN}$** ($350\text{–}425\,^\circ\text{C}$, the direct reference system of `[R22]`), **ALD $\text{TiAlC}$** ($\text{TiCl}_4 + \text{TMA}$, $350\text{–}400\,^\circ\text{C}$ `[R14]`), or **ALD $\text{TiAlN}$** ($300\,^\circ\text{C}$ `[R16]`). *(In $8\text{–}12\text{ nm}$ GAA inter-sheet cavities, thin WFM down to $2.0\text{–}2.5\text{ nm}$ per side so an open gas gap remains prior to $\text{O}_3$ dosing.)* Prior to top capping, execute **one** of two controlled oxidation routes:
  - **Route B1a — In-Situ $\text{O}_3$ Wedging (`vacuum_break = 0`):** Hold wafer at **$T_{\text{ox}} = 175\text{–}250\,^\circ\text{C}$**, expose to **$5\text{–}15\text{ wt.}\%\ \text{O}_3/\text{O}_2$ at $1.0\text{–}5.0\text{ Torr}$ for $15\text{–}90\text{ s}$** `[R22]`, $\text{N}_2$-purge, and **immediately seal in-situ (`vacuum_break = 0`)** with $3\text{–}5\text{ nm}$ dense $\text{TiSiN}$ or PEALD $\text{TiN}$ (or $1.5\text{–}2.0\text{ nm}$ seam-seal inside narrow GAA gaps).
  - **Route B1b — Controlled Atmospheric / CDA Bake (`vacuum_break = 1`):** Break vacuum explicitly into **clean dry air ($21\%\ \text{O}_2$, $< 1\%\ \text{RH}$** — critical to prevent uncontrolled ambient humidity hydroxylation) on a hotplate/furnace at **$180\text{–}240\,^\circ\text{C}$ for $3\text{–}10\text{ min}$**, then transfer back for capping.
  - **Optional Conductivity-Recovery Variant (`[R22]` — demonstrated on $\text{TiN}$ only):** Following Nahar et al., execute a brief ex-situ **$1:500$ dilute $\text{HF}$ (DHF) dip for $10\text{–}20\text{ s}$** before final metal fill. This selectively strips the insulating top $\text{TiO}_2$ crust on **$\text{TiN}$** while retaining the subsurface $\text{TiO}_x\text{N}_y$ compressive layer. **Caution:** Do *not* blindly apply DHF to $\text{TiAlC}/\text{TiAlN}$, as DHF can directly etch $\text{Al}_2\text{O}_3/\text{TiAlC}$ and alter thickness and EWF.
- **Physical Mechanism Model & Evidence Boundary (`[R2, R22, R23]`):**
  Because as-deposited ALD $\text{TiN}/\text{TiAlN}$ films contain fast-diffusing columnar grain boundaries, low-temperature $\text{O}_3$/$\text{O}_2$ ($< 250\,^\circ\text{C}$) is hypothesized to penetrate along grain-boundary mouths rather than only through the bulk lattice, converting $\text{TiN} \rightarrow \text{TiO}_x\text{N}_y / \text{TiO}_2$ (**$\text{PBR} \approx 1.64\text{–}1.79$** for dense $\text{TiN}$) and wedging adjacent grains apart laterally. Note the **exact reference boundary**: Nahar et al. `[R22]` demonstrated continuous stress tuning of $5\text{–}10\text{ nm}$ **$425\,^\circ\text{C}$ ALD $\text{TiN}$** (no $\text{TiAlC}$, no $\text{TiAlN}$, no EWF data) from **$+750\text{ MPa}$ (tensile) down to $-750\text{ MPa}$ (compressive)** ($\Delta\sigma \approx -1.5\text{ GPa}$) at $< 275\,^\circ\text{C}$, and attributed the force to a **top surface $\text{TiO}_2/\text{Ti}_x\text{O}_y\text{N}_z$ layer** rather than directly proving subsurface grain-boundary-only wedges. Applying this to $\text{TiAlC}$ (which forms $\text{Al}_2\text{O}_3$ + volatile $\text{CO}/\text{CO}_2$) is therefore an **extrapolation** explicitly tested against an **ALD $\text{TiN}$ control arm** in `DOE-B1`.
- **Mid-Gap EWF & Electrical Co-Effects (`[R14, R15, R22]`):**
  Mild oxidation oxidizes trace $\text{Al}/\text{Ti}$ near the upper grain boundaries and shifts EWF positively by **$+120\text{ to }+220\text{ mV}$**. Pairing B1 with an initially lower-EWF **$\text{TiAlC}$ ($4.35\text{–}4.49\text{ eV}$)** `[R14]` or **Al-doped $\text{TiAlN}$** `[R16]` lands the final EWF squarely inside **$4.50\text{–}4.68\text{ eV}$**. At $T_{\text{ox}} \le 250\,^\circ\text{C}$, bulk oxygen diffusion is kinetically arrested above the $\text{HfO}_2/\text{SiO}_2$ interfacial layer ($\Delta\text{EOT} < 0.05\text{ nm}$).
- **3D GAA Advantage & Failure Modes:**
  Gas-phase $\text{O}_3$ diffusion achieves **100% conformality inside open GAA nanosheet gaps** (before pinch-off). *Failure thresholds:* Over-dosing ($> 180\text{ s}$ or $T_{\text{ox}} > 300\,^\circ\text{C}$) causes complete conversion to insulating $\text{TiO}_2$, severe series resistance rise, and oxygen breakthrough into $\text{HfO}_2/\text{SiO}_2$ ($\Delta\text{EOT} > 0.1\text{ nm}$ and positive $V_{\text{fb}}$ runaway $> 4.8\text{ eV}$).

---

#### Solution B2: Hermetically Capped Reactive Scavenging & Clamped High-$\kappa$ Phase-Volume Engineering Under Sub-$575\,^\circ\text{C}$ RTA

- **Process Prescription & Quantitative Window (`[R7, R14, R21, R24–R26]`):**
  1. **Base Stack:** $\text{HfO}_2$ ($1.8\text{–}2.5\text{ nm}$, amorphous as-deposited at $250\,^\circ\text{C}$) / bottom wetting ALD $\text{TiN}$ ($1.0\text{ nm}$) / **ALD $\text{TiAlC}$** ($3.0\text{–}4.5\text{ nm}$, TMA-rich recipe at $350\,^\circ\text{C}$ `[R14]`).
  2. **Mandatory Hermetic Cap (`vacuum_break = 0`):** Immediately deposit **$4\text{–}6\text{ nm}$ dense ALD/PEALD $\text{TiSiN}$ ($\rho \ge 4.7\text{ g/cm}^3$ `[R21]`) or biased PEALD $\text{TiN}$ ($\rho \ge 4.9\text{ g/cm}^3$ `[R10]`)** with zero vacuum break.
  3. **Sub-$575\,^\circ\text{C}$ RTA:** $\text{N}_2$ ambient, **$T_{\text{soak}} = 475\text{–}540\,^\circ\text{C}$**, soak **$15\text{–}60\text{ s}$**, ramp **$25\text{–}50\,^\circ\text{C/s}$** (giving a $35\text{–}100\,^\circ\text{C}$ safety margin below the $575\,^\circ\text{C}$ budget).
- **Physical Mechanism Model (`[R24–R26]`):**
  - *Why Uncapped RTA Fails:* By indirect analogy with **sputtered $\text{TiO}_x\text{N}_y$** crystallization/densification annealing in Mohamed et al. `[R24]` (which was compressive as-deposited at room temperature, not ALD $\text{TiAlC}$), annealing uncapped films releases trapped gas/impurities, annihilates point defects, and coarsens grains—resetting $T_{\text{ref}}$ toward $T_{\text{RTA}}$ so cooling CTE mismatch ($\Delta\sigma_{\text{th}} > 0$) shifts stress **$+400\text{ to }+900\text{ MPa}$ tensile**.
  - *Role of the Hermetic Cap & Dielectric Stress Sign:* A high-density $\text{TiSiN}$/PEALD-$\text{TiN}$ lid seals volatile $\text{HCl}/\text{CH}_x$ inside, suppresses ambient $\text{O}_2$ intrusion, and enforces **mechanical clamping** on both $\text{TiAlC}$ and underlying $\text{HfO}_2$. Note the **exact sign in `[R25]`**: Fields et al. showed that clamping caps on ferroelectric $\text{Hf}_{0.5}\text{Zr}_{0.5}\text{O}_2$ (HZO) **increase *tensile* in-plane stress inside the oxide** (suppressing the higher-volume monoclinic phase and favoring denser tetragonal/orthorhombic polymorphs `[R25, R26]`). Likewise, amorphous $\rightarrow t/o$-$\text{HfO}_2$ crystallization is a volume *contraction* (tensile), and ultrathin $2.0\text{ nm}$ $\text{HfO}_2$ often resists crystallization at $500\,^\circ\text{C}/30\text{ s}$. Therefore, **Solution B2 is strictly a *tensile-shift suppressor & EOT/EWF stabilizer*** (preventing uncapped outgassing shrinkage and interfacial oxidation when an RTA is required for $\text{HfO}_2$ curing/scavenging), rather than a standalone compressive stress generator like **A1** or **C1**.
- **Mid-Gap EWF & Electrical Co-Effects:**
  Reduces EOT by **$0.1\text{–}0.2\text{ nm}$** via oxygen scavenging `[R7]` while maintaining **$\text{EWF} \approx 4.40\text{–}4.60\text{ eV}$** and reducing interface-state density ($D_{it}$) and gate leakage ($J_g$).
- **Failure Threshold:** If the cap is porous ($\rho < 4.2\text{ g/cm}^3$) or exposed to ambient moisture prior to RTA (`vacuum_break = 1`), the stack suffers both tensile relaxation *and* oxygen-scavenging loss ($V_{\text{fb}}$ shifts positive $> +250\text{ mV}$).

---

### Track C — Multilayer Force Balance & Superlattice Engineering

#### Solution C1: Eliminating the $+2.4\text{ GPa}$ Tensile $\text{W}$-Fill Penalty via Low-Pressure $\text{Mo}$, $\text{Ru}$, or $\text{B}_2\text{H}_6$-Nucleated $\text{W}$

- **Quantitative Membrane-Force Proof (`[R6, R27]`):**
  Consider a representative mid-gap gate stack with a $5\text{ nm}$ compressive WFM liner ($\sigma = -1.0\text{ GPa}$) topped by a **$25\text{ nm}$ metal fill**:

| Fill Option (`25 nm`) | Typical Fill Stress $\sigma_{\text{fill}}$ | Fill $\Sigma_{\text{fill}}$ ($\text{GPa}\cdot\text{nm}$) | Total Stack $\Sigma_{\text{total}}$ ($5\text{ nm}$ liner $+ 25\text{ nm}$ fill) | Net Stack Stress $\bar{\sigma}_{\text{stack}}$ |
| :--- | :--- | :--- | :--- | :--- |
| Baseline $\text{SiH}_4$-nucleated ALD/CVD $\text{W}$ `[R27]` | $+2.4\text{ GPa}$ (tensile) | $+60.0$ | **$+55.0\text{ GPa}\cdot\text{nm}$** | **$+1.83\text{ GPa}$ (tensile)** |
| $\text{B}_2\text{H}_6$-nucleated ALD $\text{W}$ `[R27, R28]` | $+0.9\text{ GPa}$ (tensile) | $+22.5$ | $+17.5\text{ GPa}\cdot\text{nm}$ (needs thicker/more compressive liner or CMP thin-down) | $+0.58\text{ GPa}$ (or $<0$ if $\text{W}\le 10\text{ nm}$ + $-2.0\text{ GPa}$ liner) |
| Low-pressure PVD $\text{Mo}$ ($1.5\text{ mTorr}$) `[R29]` | $-1.3\text{ GPa}$ (compressive) | $-32.5$ | **$-37.5\text{ GPa}\cdot\text{nm}$** | **$-1.25\text{ GPa}$ (compressive)** |

Switching from $\text{SiH}_4$-$\text{W}$ to low-pressure PVD $\text{Mo}$ swings total gate membrane force by **$\Delta\Sigma \approx -92.5\text{ GPa}\cdot\text{nm}$**—an order of magnitude larger than liner-only adjustments.

- **Route C1a — Low-Pressure PVD $\text{Mo}$ (or $\text{Ru}$) Below the Hoffman–Thornton Cutoff (Blanket & Low-AR RMG Overfill):**
  - *Recipe (`[R29, R30]`):* Over the mid-gap WFM stack ($1.5\text{ nm}$ $\text{TiN} / 2.5\text{ nm}$ $\text{TiAlC}$ or direct $\text{TiN}$), deposit **$20\text{–}40\text{ nm}$ planar-magnetron PVD $\text{Mo}$** at **$P_{\text{Ar}} = 1.0\text{–}2.2\text{ mTorr}$ ($0.13\text{–}0.30\text{ Pa}$)**—safely below the Hoffman–Thornton compressive-to-tensile transition pressure (**$P_t \approx 3\text{–}5\text{ mTorr}$**, which physically scales with the pressure–distance product $P \cdot d_{ts}$ and must be calibrated per chamber `[R29]`)—at **$T_{\text{sub}} = 150\text{–}300\,^\circ\text{C}$**, optional RF bias **$-30\text{ to }-80\text{ V}$**.
  - *Mechanism (`[R4, R29]`):* Below $P_t$, the mean free path $\lambda_{\text{mfp}}$ exceeds the target-to-substrate spacing, so both sputtered $\text{Mo}$ atoms and backscattered energetic $\text{Ar}^0$ neutrals ($M_{\text{Mo}} = 95.9\text{ u} \Rightarrow R_E \approx 17\%$) arrive un-thermalized, producing dense **atomic-peened compressive $\text{Mo}$ ($\sigma = -0.8\text{ to }-1.8\text{ GPa}$)**. Above $P_t$, gas scattering thermalizes the flux, shifting growth into porous Zone 1 tensile columns.
  - *$\text{Ru}$ Alternative:* Low-pressure PVD $\text{Ru}$ ($1.5\text{–}2.5\text{ mTorr}$, $M_{\text{Ru}} = 101.1\text{ u} \Rightarrow R_E \approx 19\%$) similarly yields strong compression and low thin-film resistivity. However, because $\text{Ru}$'s vacuum/metal work function is high ($\sim 4.7\text{–}4.9\text{ eV}$ `[R7]`), pair $\text{Ru}$ strictly with a **$\ge 3\text{ nm}$ $\text{TiAlC}$ screening liner** to hold EWF inside **$4.45\text{–}4.68\text{ eV}$**, whereas $\text{Mo}$ natively resides in the mid-gap window (**$4.50\text{–}4.68\text{ eV}$** `[R30]`).

- **Route C1b — Conformal $\text{B}_2\text{H}_6$-Reduced $\text{W}$ Nucleation + Compressive $\text{TiWN}$ Liner (High-AR 3D RMG Trench):**
  - *Recipe (`[R27, R28]`):* Over an $8\text{ nm}$ compressive biased-PEALD $\text{TiN}$ or PVD $\text{TiWN}$ liner ($\sigma \approx -2.0\text{ GPa}$; note $8\text{ nm}$ on *each* sidewall consumes **$16\text{ nm}$ of trench width** in narrow RMG gates), replace $\text{SiH}_4/\text{WF}_6$ nucleation with **$\text{B}_2\text{H}_6/\text{WF}_6$ ALD nucleation at $300\,^\circ\text{C}$** (**$3.5\text{–}5.0\text{ nm}$** amorphous $\text{W(B)}$ layer `[R28]`), followed by CMP-limited bulk $\text{W}$ fill ($\le 12\text{–}15\text{ nm}$ remaining in trench).
  - *Mechanism (`[R27]`):* Wang et al. proved on 22 nm HKMG CMOS that $\text{SiH}_4$ reduction forms polycrystalline $\text{W}$ with **$+2.4\text{ GPa}$ blanket tensile stress**, whereas $\text{B}_2\text{H}_6$ reduction produces an **amorphous/nanocrystalline $\text{W(B)}$ phase** that slashes blanket tensile stress to **$+0.9\text{ GPa}$** ($\Delta\sigma = -1.5\text{ GPa}$) `[R27]`. Combining $8\text{ nm}$ liner ($-16\text{ GPa}\cdot\text{nm}$) with $\le 12\text{–}15\text{ nm}$ $\text{B}_2\text{H}_6$-$\text{W}$ ($+10.8\text{ to }+13.5\text{ GPa}\cdot\text{nm}$) achieves **net compressive $\Sigma_{\text{total}} < 0$** while retaining 3D gap-fill conformality.

---

#### Solution C2: Dipole-Decoupled Compressive Nanolaminate Stacking ($\text{HfO}_2 / \text{LaO}_x\text{–}\text{AlO}_x$ + $\text{TiAlN}/\text{TiSiN}$ Superlattice)

- **Process Prescription & Quantitative Window (`[R7, R14, R31, R32]`):**
  1. *Electrostatic Mid-Gap Pinning Layer:* On $\text{HfO}_2$ ($1.8\text{ nm}$), deposit an ultrathin **ALD dipole cap** per the Kita–Toriumi oxygen-areal-density model `[R31]`: **$0.3\text{–}0.5\text{ nm}$ $\text{LaO}_x$** (drives $V_{\text{fb}}$ negative toward mid-gap/nMOS) balanced by **$0.2\text{–}0.4\text{ nm}$ $\text{AlO}_x$** (trims $V_{\text{fb}}$ positively toward exact mid-gap). Cap immediately with **$1.2\text{ nm}$ unbiased ALD $\text{TiN}$** wetting barrier to pin **$\text{EWF} = 4.50 \pm 0.08\text{ eV}$** independently of overlying metal thickness and stress.
  2. *Mechanical Grain-Interrupt Superlattice (`vacuum_break = 0`):* Deposit **$N = 4$ bilayer periods** (fixed total metal budget: **$8.0\text{ nm}$ $\text{TiAlN}$ + $4.0\text{ nm}$ $\text{TiSiN}$ = $12.0\text{ nm}$**, i.e. $\Lambda = 3.0\text{ nm}$: $2.0\text{ nm}$ $\text{TiAlN}$ / $1.0\text{ nm}$ $\text{TiSiN}$; extendable to $N = 8$, $\Lambda = 1.5\text{ nm}$) at **$T_{\text{sub}} = 280\text{–}320\,^\circ\text{C}$**:
     - Sublayer 1: **biased-PEALD $\text{TiAlN}$ (or $\text{TiN}$)** at $\langle V_{\text{bias}} \rangle = -100\text{ V}$, $P = 15\text{ mTorr}$ (`A1`).
     - Sublayer 2: **amorphous ALD $\text{TiSiN}$** (or $0.3\text{ nm}$ $\text{AlO}_x$ if insulating spacer is acceptable) to interrupt crystallinity (`A2`).
     - Total stack thickness: **$12.0\text{ nm}$ superlattice + $1.2\text{ nm}$ unbiased wetting $\text{TiN}$ = $13.2\text{ nm}$**.
- **Physical Mechanism Model & Evidence Boundary (`[R2, R31, R32]`):**
  - *Dipole Decoupling (`[R31]`):* Kita & Toriumi showed that the oxygen areal-density difference across high-$\kappa$/$\text{SiO}_2$ interfaces creates a fixed atomic dipole ($\text{LaO}_x$ < $\text{SiO}_2$ < $\text{AlO}_x$ oxygen density) shifting $V_{\text{fb}}$ independently of the metal gate's bulk strain or composition.
  - *Periodic Grain-Growth Interruption (Proposed Hypothesis vs. `[R32]`):* In continuous films, tensile coalescence and columnar coarsening accumulate tensile strain as thickness grows. Note the **exact reference boundary**: Ylivaara et al. `[R32]` demonstrated ALD nanolaminate stress tuning on **dielectric $\text{Al}_2\text{O}_3/\text{TiO}_2$ stacks**, which were **tensile ($+360\text{ to }+470\text{ MPa}$)**—*not* compressive—with tensile stress decreasing as bilayer thickness and amorphous $\text{Al}_2\text{O}_3$ fraction increased. Extending periodic amorphous $\text{TiSiN}$ interlayers into **biased PEALD $\text{TiAlN}/\text{TiSiN}$** to reset grain nucleation ($d_{\text{grain}} \le 2.0\text{ nm}$), suppress tensile zipping, and accumulate negative interface stress jumps ($N \cdot \Delta f_{\text{int}} < 0$) toward a target **$-0.9\text{ to }-1.9\text{ GPa}$** is therefore a **proposed hypothesis** explicitly isolated from bulk volume-fraction effects in `DOE-C2`.
- **Failure Threshold:** Do not anneal above **$550\,^\circ\text{C}$** (risk of $\text{La}$/$\text{Al}$ interdiffusion altering EWF and softening $\text{a-TiSiN}$ boundaries). Verify total series resistance ($R_s$) remains acceptable when using $\text{TiSiN}$ (conductive) vs. $\text{AlO}_x$ (tunneling-limited) interlayers.

---

## 4. Falsifiable Verification DOE Split Matrices & Metrology Protocols

### 4.1 Metrology Integration Strategy (Leveraging Tier-1 & Tier-2 Tools)

The key diagnostic principle is **pairing tools that isolate different physical stress origins**—specifically separating *total macro-stress* (including grain-boundary wedging) from *intragranular crystal lattice strain* `[R1, R23]`:

| Metrology Tier | Tool | Physical Quantity Extracted | Diagnostic Role in Falsifying Stress Models |
| :--- | :--- | :--- | :--- |
| **Tier-1 (Primary)** | **Wafer Curvature / Bow** | $\Delta\kappa \rightarrow \Sigma_{\text{total}} = \sigma_{\text{macro}} h_f$ | Measures **total** macro-stress ($\sigma_{\text{grain}} + \sigma_{\text{GB}} + \sigma_{\text{int}}$); perform pre-dep ($\kappa_0$), post-WFM/monitor ($\kappa_1$), post-cap/fill ($\kappa_2$) differential scans `[R6]`. |
| **Tier-1 (Primary)** | **$\sin^2\psi$ XRD / GI-XRD** | Crystal phase, $d_{hkl}(\psi) \rightarrow \sigma_{\text{grain}}$; FWHM $\rightarrow L_{\text{grain}}$ | Measures **intragranular lattice strain only** via the $\sin^2\psi$ slope (avoids confounding unstressed $a_0$ shifts) `[R23]`. *Caveat:* On ultrathin ($4\text{–}8\text{ nm}$) or buried layers, use **parallel $20\text{–}30\text{ nm}$ witness wafers** or synchrotron GI-XRD for usable SNR. |
| **Tier-1 (Primary)** | **XRR** | Mass density $\rho$ ($\text{g/cm}^3$), $h$, roughness $\sigma_R$ | Confirms subplantation densification (**A1**), amorphous tissue/cap hermeticity (**A2/B2**), post-DHF thickness retention (**B1**), and layer periodicity $\Lambda$ (**C2**). |
| **Tier-1 (Primary)** | **FX (XRF)** | Elemental areal density & rapid thickness $h$ | Normalizes constant metal mass/thickness across splits (**A1, A2, C1, C2**) and measures $\text{Ti}/\text{Al}/\text{W}/\text{Mo}$. *Caveat:* **Cannot** quantify $\text{Si}\text{ at.}\%$ in `10 nm` $\text{TiSiN}$ on a **Si(100) substrate** (use **XPS/SIMS/RBS**). |
| **Tier-1 (Primary)** | **4-Point Probe ($R_s$)** | Sheet resistance $R_s$ ($\Omega/\text{sq}$) $\rightarrow \rho = R_s h$ | Tracks conductivity trade-offs for **A1** (bias densification vs. Al doping), **A2** ($\text{a-Si}_3\text{N}_4$ percolation loss $> 12\text{ at.}\%\text{ Si}$), **B1** ($\text{O}_3$ oxidation & DHF recovery), and **C2** (interface scattering). |
| **Tier-1 (Primary)** | **XPS** (Al/Mg $K\alpha$) | Surface/shallow stoichiometry, $\text{TiO}_2/\text{TiON}/\text{TiN}$, $\text{Si } 2p$ ($\text{Si}_3\text{N}_4$), $\text{Al } 2p$ | Verifies $\text{O}_3$ surface oxidation (**B1**), $\text{Si}$ $\text{at.}\%$ & $\text{a-Si}_3\text{N}_4$ bonding at $\sim 101.8\text{ eV}$ (**A2**), and $\text{Cl}/\text{C}$ reduction (**A1**). |
| **Tier-1 (Primary)** | **MOSCAP C–V & I–V** | $V_{\text{fb}} \rightarrow \text{EWF}$, EOT/CET, hysteresis, $J_g$ | Co-verifies **$\text{EWF} \in [4.4, 4.7]\text{ eV}$**, $\Delta\text{EOT} < 0.05\text{ nm}$ (no IL regrowth), and absence of plasma/ion damage ($J_g$, hysteresis). |
| **Tier-1 (Patterned)** | **TEM-NBD** | Local Si channel strain $\varepsilon_{xx}, \varepsilon_{zz}$ ($\pm 0.05\text{–}0.1\%$) | Validates **blanket-to-RMG/GAA stress transfer** on patterned macros (confirms $\sigma_{\text{gate}} < 0 \Rightarrow \varepsilon_{xx} > 0$ tensile channel) (**C1**, **B1**). |
| **Tier-2 (Escalation)** | **HAXPES** | Non-destructive buried interface redox & band bending | Probes buried $\text{TiAlC}/\text{HfO}_2$ beneath intact **$4\text{–}8\text{ nm}$** caps (`Cr Kα 5.4 keV`) **without $\text{Ar}^+$ sputter-reduction artifacts** (**B2**). *Caveat:* Signal beneath **`12–13 nm`** metal (**C2**) is marginal even with `Ga Kα (9.25 keV)`. |
| **Tier-2 (Escalation)** | **SIMS / ToF-SIMS** | Trace depth profiles ($\text{Cl}, \text{F}, \text{H}, \text{B}, \text{O}, \text{C}, \text{Si}$) | Quantifies outgassing/trapping (**B2**), $\text{B}$ retention in $\text{B}_2\text{H}_6$-$\text{W}$ (**C1**), $\text{Si}$ profile (**A2**), and $\text{O}$ penetration depth (**B1**). |
| **Tier-2 (Escalation)** | **AFM Roughness** | Surface RMS roughness & blister density | Detects incipient compressive buckling/blistering at high bias (**A1**) or $\text{O}_3$ swelling (**B1**). |

---

### 4.2 DOE-A1: RF-Biased PEALD Subplantation vs. Collisional-Sheath Control

*Base substrate:* $300\text{ mm}$ $\text{Si}(100)$ / $2.0\text{ nm}$ $\text{HfO}_2$ / $1.2\text{ nm}$ unbiased wetting PEALD $\text{TiN}$ (`vacuum_break = 0`). Fixed: $T_{\text{sub}} = 300\,^\circ\text{C}$, ICP $250\text{ W}$ $\text{H}_2/\text{N}_2$ (plus optional $\text{Ar}/\text{H}_2$ $\text{TiN}_x$ witness matching `[R10]`), TMA:$\text{Ti}$ $= 1:14$ (target $\sim 6\text{ at.}\%\text{ Al}$). Record pre-dep $\kappa_0$, post-bulk-liner $\kappa_1$ on **twin uncapped monitor wafers**, and post-cap $\kappa_2$ (identical $4.0\text{ nm}$ `TiSiN` cap across all splits; cap-only witness subtracted).

| Split | Step 1: Bulk PEALD $\text{TiAlN}$ | Pressure ($P$) | RF Bias $\langle V_{\text{bias}} \rangle$ | Transition | Checkpoints (Tier-1 / Tier-2) | Purpose / Control Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A1-1** | $8.0\text{ nm}$ | $15\text{ mTorr}$ | $0\text{ V}$ | `vb = 0` cap | Bow ($\kappa_0,\kappa_1,\kappa_2$), FX, XRR, $R_s$, $\sin^2\psi$ XRD *(+25 nm witness)*, C–V/I–V | Unbiased baseline control |
| **A1-2** | $8.0\text{ nm}$ | $15\text{ mTorr}$ | $-60\text{ V}$ | `vb = 0` cap | Same | Low-energy onset near $E_{\text{th}}$ |
| **A1-3** | $8.0\text{ nm}$ | $15\text{ mTorr}$ | $-110\text{ V}$ | `vb = 0` cap | Same + XPS + *AFM* | Target compressive operating point |
| **A1-4** | $8.0\text{ nm}$ | $15\text{ mTorr}$ | $-170\text{ V}$ | `vb = 0` cap | Same + *AFM* + *SIMS* | Over-bias blistering / damage probe |
| **A1-5** | $8.0\text{ nm}$ | **$80\text{ mTorr}$** | **$-110\text{ V}$** | `vb = 0` cap | Same + XPS | **Falsification control:** collisional sheath suppresses $E_{\text{ion}}$ *(also monitor $\gamma$, radical chemistry via XPS)* |
| **A1-6** | **$4.0\text{ nm}$** | $15\text{ mTorr}$ | $-110\text{ V}$ | `vb = 0` cap | Bow, FX, XRR, $R_s$ | Thickness ladder (low $h$) for $\partial\Sigma/\partial h$ |
| **A1-7** | **$16.0\text{ nm}$** | $15\text{ mTorr}$ | $-110\text{ V}$ | `vb = 0` cap | Bow, FX, XRR, $R_s$ | Thickness ladder (high $h$) for $\partial\Sigma/\partial h$ |

- **Confirmation Criteria (Subplantation Model Proven):**
  1. Monotonic shift toward compression (`A1-1` $\rightarrow$ `A1-2` $\rightarrow$ `A1-3`, reaching $\sigma_f \le -0.8\text{ GPa}$) accompanied by XRR density increase ($\ge +0.6\text{ g/cm}^3$), **negative $\sin^2\psi$ slope** ($\sigma_{\text{grain}} < 0$ on $25\text{ nm}$ witness, avoiding unstressed $a_0$ confounding from a single $d_\perp$ reading), **$\text{EWF} \in [4.45, 4.68]\text{ eV}$**, and $R_s$-derived resistivity drop relative to `A1-1`.
  2. **Linear $\Sigma(h)$ across `A1-6`, `A1-3`, `A1-7`** yields a negative bulk slope ($\partial\Sigma/\partial h = \sigma_{\text{bulk}} < -0.8\text{ GPa}$), confirming a *bulk* subplantation stress rather than a purely interfacial artifact.
  3. **Collisional sheath collapse:** `A1-5` ($80\text{ mTorr}, -110\text{ V}$) loses **$> 50\%$** of both the compressive shift and XRR densification relative to `A1-3` ($15\text{ mTorr}, -110\text{ V}$), with comparable $\text{Al}/\text{N}/\text{C}$ stoichiometry by XPS.
- **Falsification & Indeterminate Criteria:**
  - *Falsified:* `A1-5` loses **$< 20\%$** of the compressive shift relative to `A1-3` (indicates neutral-radical chemistry / RF heating rather than ion subplantation), OR `A1-6..A1-7` yield $\sigma_{\text{bulk}} \ge -0.2\text{ GPa}$. *(Loss of $20\text{–}50\%$ is indeterminate — repeat with lower pressure or direct $\text{Ar}^+/\text{N}_2^+$ ion-energy diagnostic.)*
  - *Process-window limit:* In `A1-4`, if leakage current $J_g$ rises $> 10\times$ / breakdown voltage $V_{\text{BD}}$ drops significantly, or AFM reveals blisters, $\lvert \langle V_{\text{bias}} \rangle \rvert \ge 170\text{ V}$ exceeds the safe bias ceiling.

---

### 4.3 DOE-A2: Ternary Alloy Lattice Distortion vs. $\text{a-Si}_3\text{N}_4$ Grain-Boundary Blocking

*Base substrate:* $\text{Si}(100)$ / $2.0\text{ nm}$ $\text{HfO}_2$. All films targeted to **$10.0\text{ nm}$ thickness** (FX for Ti/Al/W; **XPS** + *SIMS* for **$\text{Si}\text{ at.}\%$**, since Si-substrate signal swamps FX) with **uniform `vb = 0` $3.0\text{ nm}$ ALD $\text{TiN}$ cap across all splits** (`A2-6` adds a $1.5\text{ nm}$ $\text{TiAlC}$ underlayer to hold $\text{EWF} \le 4.7\text{ eV}$ per Section 3).

| Split | Film Composition & Method | Key Knob | Temp ($^\circ\text{C}$) | Transition | Checkpoints (Tier-1 / Tier-2) | Purpose / Control Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A2-1** | Pure pulsed-CVD $\text{TiN}$ ($0\text{ at.}\%\text{ Si}$) | $\text{SiH}_4 = 0\text{ s}$ | $350$ | `vb = 0` cap | Bow, FX, XRR, $R_s$, GI/$\sin^2\psi$ XRD, XPS, C–V | Columnar CVD reference |
| **A2-2** | $\text{TiSiN}$ ($\sim 2\text{ at.}\%\text{ Si}$) | $\text{SiH}_4 = 0.5\text{ s}$ | $350$ | `vb = 0` cap | Same | Sub-percolation $\text{Si}$ regime |
| **A2-3** | $\text{TiSiN}$ ($\sim 6\text{ at.}\%\text{ Si}$) | $\text{SiH}_4 = 2.0\text{ s}$ | $350$ | `vb = 0` cap | Same + *SIMS* ($\text{Si}$) | Optimal $\text{nc-TiN}/\text{a-Si}_3\text{N}_4$ tissue target |
| **A2-4** | $\text{TiSiN}$ ($\sim 14\text{ at.}\%\text{ Si}$) | $\text{SiH}_4 = 5.0\text{ s}$ | $350$ | `vb = 0` cap | Same + *SIMS* ($\text{Si}$) | Over-dosed amorphous relaxation regime |
| **A2-5** | PVD $\text{Ti}_{0.75}\text{Al}_{0.25}\text{N}$ ($2.0\text{ mTorr}$) | $x_{\text{Al}} = 0.25$ | $250$ | `vb = 0` cap | Same | Cubic $B1$ solid-solution Al alloy |
| **A2-6** | PVD $\text{Ti}_{0.82}\text{W}_{0.18}\text{N}$ ($2.0\text{ mTorr}$, w/ $1.5\text{ nm}$ $\text{TiAlC}$) | $x_{\text{W}} = 0.18$ | $250$ | `vb = 0` cap | Same | Heavy-element $R_E$ self-peening test |
| **A2-7** | **Pure PVD $\text{TiN}$ ($2.0\text{ mTorr}$)** | $x_{\text{Al}}=x_{\text{W}}=0$ | **$250$** | `vb = 0` cap | Same | **PVD platform baseline** (separates PVD vs. alloy effect!) |

- **Confirmation Criteria:**
  1. **$\text{TiSiN}$ (`A2-1` $\rightarrow$ `A2-3`):** **Scherrer XRD FWHM broadens** (grain size drops from columnar to $< 5\text{ nm}$), **XPS $\text{Si } 2p$ shows $\text{Si–N}$ bonding near $101.8\text{ eV}$** (at $4\text{–}9\text{ at.}\%\text{ Si}$), tensile stress drops sharply ($\Delta\sigma \le -0.4\text{ GPa}$ vs. `A2-1`), and EWF lands in **$4.35\text{–}4.60\text{ eV}$** `[R20]`. At `A2-4` ($14\text{ at.}\%\text{ Si}$), film becomes X-ray amorphous with $R_s$-derived resistivity surging $> 1000\ \mu\Omega\cdot\text{cm}$.
  2. **PVD alloys (`A2-5`, `A2-6` vs. `A2-7`):** `A2-5` retains cubic $B1$ rocksalt XRD reflections (no wurtzite `AlN` peaks `[R17, R18]`) and reaches $\sigma_{\text{macro}} \le -1.2\text{ GPa}$ with EWF lower than `A2-7`. `A2-6` ($\text{Ti}_{0.82}\text{W}_{0.18}\text{N}$) shows a **more compressive** shift in *both* Wafer Curvature ($\sigma_{\text{macro}}$) and $\sin^2\psi$ XRD ($\sigma_{\text{grain}}$) than pure PVD $\text{TiN}$ (`A2-7`), confirming heavy-atom $\text{Ar}^0$ $R_E$ self-peening `[R4]`.
- **Falsification Criteria:** If `A2-3` shows **no** XRD peak broadening or lacks $\text{Si–N}$ XPS signature yet shifts compressive, stress modulation originates from process/thermal artifacts rather than $\text{a-Si}_3\text{N}_4$ grain-boundary coalescence blocking. If `A2-6` shows equal or less compression than `A2-7`, heavy-element $R_E$ enhancement is not the dominant stress driver at $2.0\text{ mTorr}$.

---

### 4.4 DOE-B1: Intergranular PBR Wedging ($\text{O}_3$ / CDA Bake) vs. Thermal Relaxation

*Base substrate:* $\text{Si}(100)$ / $2.0\text{ nm}$ $\text{HfO}_2$ / **$6.0\text{ nm}$ ALD $\text{TiAlC}$** ($380\,^\circ\text{C}$, tensile as-deposited), run **in parallel with a mandatory `6.0 nm` ALD $\text{TiN}$ ($425\,^\circ\text{C}$) control arm** (direct match to `[R22]`). Every device split receives an **identical $4.0\text{ nm}$ dense ALD $\text{TiSiN}$ cap** after treatment to freeze stress and enable MOSCAP tests. *Metrology note:* Because `vb = 0` prohibits ex-situ pre-cap curvature scans, measure $\kappa_1$ (post-WFM/post-$\text{O}_3$) on **twin uncapped monitor wafers** (or an in-situ MOSS sensor), and perform $\sin^2\psi$ XRD on **`20 nm` parallel witness wafers** for reliable SNR.

| Split | Intermediate Step (Before $4\text{ nm}$ $\text{TiSiN}$ Cap) | Temp / Time / Ambient | Transition (`vb`) | Checkpoints (Tier-1 / Tier-2) | Purpose / Control Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B1-1** | None (direct in-situ cap) | — | **`vb = 0`** | Bow ($\kappa_0,\kappa_2$ + monitor $\kappa_1$), FX, XRR, $R_s$, $\sin^2\psi$ XRD *(20 nm witness)*, XPS, C–V/I–V | Unoxidized baseline control |
| **B1-2** | **Inert $\text{N}_2$ thermal hold only (no $\text{O}_3$)** | $200\,^\circ\text{C}$, $60\text{ s}$, $2\text{ Torr }\text{N}_2$ | **`vb = 0`** | Same | **Falsification control:** isolates pure thermal effect |
| **B1-3** | In-situ $\text{O}_3$ ($10\text{ wt.}\%$), short | $200\,^\circ\text{C}$, $15\text{ s}$, $2\text{ Torr}$ | **`vb = 0`** | Same | Low-dose PBR onset |
| **B1-4** | In-situ $\text{O}_3$ ($10\text{ wt.}\%$), target | $200\,^\circ\text{C}$, $60\text{ s}$, $2\text{ Torr}$ | **`vb = 0`** | Same + *SIMS* ($\text{O}$ depth) | Target compressive mid-gap leg |
| **B1-5** | In-situ $\text{O}_3$ ($10\text{ wt.}\%$), over-dose | $200\,^\circ\text{C}$, $180\text{ s}$, $2\text{ Torr}$ | **`vb = 0`** | Same + *SIMS* | Upper limit / EOT breakthrough check |
| **B1-6** | **Controlled CDA Bake** ($<1\%\text{ RH}$) | $200\,^\circ\text{C}$, $5\text{ min}$, $1\text{ atm}$ CDA | **`vb = 1`** | Same | Practical vacuum-break fab equivalent |
| **B1-7** | $\text{O}_3$ ($60\text{ s}$) + **$1:500$ DHF dip ($15\text{ s}$)** | $200\,^\circ\text{C}$ $\text{O}_3$ + RT DHF | `vb = 1` (post-$\text{O}_3$) | Same + **post-DHF FX/XRR $h$** | Nahar surface-$\text{TiO}_2$ strip test *(compare w/ `TiN` arm!)* `[R22]` |
| **B1-8** | **Unoxidized + $1:500$ DHF dip ($15\text{ s}$)** | RT DHF only (no $\text{O}_3$) | `vb = 1` | Bow, FX/XRR $h$, $R_s$ | **Etch control:** detects direct $\text{TiAlC}$/$\text{TiN}$ etching by DHF |

- **Confirmation Criteria (Intergranular PBR Wedging Proven `[R22, R23]`):**
  1. **Zero-shift thermal control:** `B1-2` ($\text{N}_2$-only) shows $|\Delta\sigma| < 80\text{ MPa}$ relative to `B1-1`.
  2. **Monotonic compressive progression:** `B1-3` $\rightarrow$ `B1-4` $\rightarrow$ `B1-5` shifts $\Delta\sigma_{\text{macro}}$ (Bow) monotonically compressive by **$-0.5\text{ to }-1.5\text{ GPa}$**, while XRR shows slight thickness swelling ($\Delta h > 0$).
  3. **Crucial Bow vs. $\sin^2\psi$ XRD Separation (`[R23]`):** On the `20 nm` witness, $|\sigma_{\text{macro}}|$ (Wafer Curvature) shifts compressive **at least $2\times$ more than** intragranular crystal lattice strain $|\sigma_{\text{grain}}|$ ($\sin^2\psi$ XRD), directly proving oxygen wedges inside **grain boundaries** rather than dissolving substitutionally into the grain core.
  4. `B1-7` (DHF strip, verified via `B1-8` and post-DHF FX/XRR to have minimal film loss) recovers $R_s$ toward `B1-1` while retaining **$> 60\%$** of `B1-4`'s compressive shift `[R22]`.
  5. `B1-4` and `B1-6` maintain $\text{EWF} \in [4.50, 4.68]\text{ eV}$ and $\Delta\text{EOT} < 0.05\text{ nm}$.
- **Falsification & Indeterminate Criteria:**
  - *Falsified (thermal):* `B1-2` accounts for **$> 50\%$** of `B1-4`'s compressive shift (`20–50%` = mixed/indeterminate).
  - *Falsified (surface-crust only):* `B1-7` loses **$> 80\%$** of `B1-4`'s compressive stress upon stripping the top oxide crust (with `B1-8` showing negligible etch), proving compression resides in a continuous top $\text{TiO}_2$ layer rather than subsurface intergranular wedges (`40–80%` loss = mixed surface + GB contribution).

---

### 4.5 DOE-B2: Hermetically Capped Reactive Scavenging vs. Uncapped Tensile RTA ($< 575\,^\circ\text{C}$)

*Base stack:* $\text{Si}(100)$ / dielectric / $1.0\text{ nm}$ $\text{TiN}$ / **$3.5\text{ nm}$ ALD $\text{TiAlC}$** ($350\,^\circ\text{C}$). **$2\times 2$ cap-confinement factorial + 3 mechanistic controls.** *Metrology notes:* Uncapped `B2-1`/`B2-2` require a **post-RTA low-$T$ contact/dot metallization** for usable MOSCAP C–V (air-oxidized $3.5\text{ nm}$ $\text{TiAlC}$ otherwise shows severe series-resistance dispersion). Confirming $t/o/m$-$\text{HfO}_2$ phases requires **synchrotron GI-XRD** or a thicker $5\text{–}10\text{ nm}$ $\text{HfO}_2$ witness wafer (standard lab GI-XRD cannot reliably resolve buried $2.0\text{ nm}$ $\text{HfO}_2$).

| Split | Dielectric | Metal & Top Cap (`vb = 0`) | RTA Step ($\text{N}_2$, $<575\,^\circ\text{C}$) | Checkpoints (Tier-1 / Tier-2) | Purpose / Control Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **B2-1** | $2.0\text{ nm}$ $\text{HfO}_2$ | $\text{TiN}/\text{TiAlC}$, **Uncapped** | As-dep (none) | Bow, FX, XRR, $R_s$, C–V/I–V *(post-dot)* | Uncapped baseline |
| **B2-2** | $2.0\text{ nm}$ $\text{HfO}_2$ | $\text{TiN}/\text{TiAlC}$, **Uncapped** | $500\,^\circ\text{C}$, $30\text{ s}$ | Same + *SIMS* | Uncapped tensile-relaxation control |
| **B2-3** | $2.0\text{ nm}$ $\text{HfO}_2$ | $\text{TiN}/\text{TiAlC}$ + **$5.0\text{ nm}$ dense $\text{TiSiN}$** ($\rho \ge 4.7$) | As-dep (none) | Same + *HAXPES* | Capped baseline |
| **B2-4** | $2.0\text{ nm}$ $\text{HfO}_2$ | $\text{TiN}/\text{TiAlC}$ + **$5.0\text{ nm}$ dense $\text{TiSiN}$** ($\rho \ge 4.7$) | $500\,^\circ\text{C}$, $30\text{ s}$ | Same + *HAXPES* + *SIMS* | **Target hermetically clamped RTA leg** |
| **B2-5** | $2.0\text{ nm}$ $\text{HfO}_2$ | $\text{TiN}/\text{TiAlC}$ + $5.0\text{ nm}$ porous th-ALD $\text{TiN}$ ($\rho < 4.2$) | $500\,^\circ\text{C}$, $30\text{ s}$ | Same + *HAXPES* | Cap-hermeticity threshold test |
| **B2-6** | **$2.0\text{ nm}$ $\text{SiO}_2$ (no $\text{HfO}_2$)** | $\text{TiN}/\text{TiAlC}$ + **$5.0\text{ nm}$ dense $\text{TiSiN}$** ($\rho \ge 4.7$) | $500\,^\circ\text{C}$, $30\text{ s}$ | Same | Removes $\text{HfO}_2$ phase/scavenging contribution |
| **B2-7** | **$2.0\text{ nm}$ $\text{SiO}_2$** | **Cap-only: $5.0\text{ nm}$ dense $\text{TiSiN}$ (no $\text{TiAlC}$)** | As-dep & $500\,^\circ\text{C}$, $30\text{ s}$ | Bow, FX, XRR, $R_s$ | **Mandatory cap-stress subtraction witness** |

- **Confirmation Criteria:**
  1. `B2-2` (uncapped RTA) shifts strongly **tensile** ($\Delta\sigma_{\text{B2-2} - \text{B2-1}} \approx +0.4\text{ to }+0.9\text{ GPa}$) with SIMS showing $\text{Cl}/\text{H}/\text{C}$ loss.
  2. After subtracting the cap's own RTA stress shift measured on **`B2-7`**, `B2-4` (hermetic $\text{TiSiN}$ cap + RTA) suppresses **$\ge 60\%$** of the tensile jump vs. `B2-2`, exhibits **$\text{EOT}$ thinning ($-0.1\text{ to }-0.2\text{ nm}$)**, and shows buried **$\text{AlO}_x/\text{HfO}_{2-x}$ oxygen scavenging** non-destructively via Tier-2 **HAXPES** (`Al 2p` oxide component grows while `Hf 4f` shifts toward reduced sub-oxide).
  3. Comparing cap-subtracted `B2-4` vs. `B2-6` (with synchrotron GI-XRD or thick witness showing any emerging $t$/$o$-$\text{HfO}_2$ diffraction `[R25, R26]`) quantifies the exact $\text{HfO}_2$ crystallization stress component.
- **Falsification Criteria:** If cap-subtracted `B2-4` exhibits **$\ge 80\%$** of `B2-2`'s tensile shift (comparable to porous cap `B2-5`), the $\text{TiSiN}$ cap failed to arrest outgassing/relaxation at $500\,^\circ\text{C}$ (inspect XRR density and pinholes). *(Suppression between $20\text{–}60\%$ indicates partial confinement.)*

---

### 4.6 DOE-C1: Gate-Fill Force Balance & Hoffman–Thornton Pressure Cutoff (Blanket + Patterned NBD)

*Base stack:* $\text{Si}(100)$ / $2.0\text{ nm}$ $\text{HfO}_2$ / $1.5\text{ nm}$ $\text{TiN}$ / $3.0\text{ nm}$ $\text{TiAlC}$ / $2.0\text{ nm}$ $\text{TiN}$. *Tool-transfer & macro notes:* ALD $\text{W}$ (`C1-1/C1-2`) vs. PVD $\text{Mo}/\text{Ru}$ (`C1-3..C1-7`) typically require **`vb = 1`** unless clustered; log transition explicitly. Patterned **TEM-NBD** comparing PVD `Mo` (`C1-3`) vs. `W` (`C1-1`) must target a **low-AR / wide RMG macro** (not a narrow GAA trench where PVD `Mo` pinches off with voids). Calibrate `C1-4`'s pressure above the specific chamber's Hoffman–Thornton $P \cdot d_{ts}$ cutoff `[R29]`.

| Split | Gate Fill Chemistry & Method | Fill $h$ ($\text{nm}$) | Key Knob ($P_{\text{Ar}}$ / Precursor) | Checkpoints (Tier-1 / Patterned) | Purpose / Control Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **C1-1** | ALD/CVD $\text{W}$ ($\text{SiH}_4$ nuc.) `[R27]` | $25\text{ nm}$ | $\text{SiH}_4 / \text{WF}_6$, $300\,^\circ\text{C}$ | Bow, FX, XRR, $R_s$, $\sin^2\psi$ XRD, C–V/I–V, **TEM-NBD** | High-tensile industrial baseline |
| **C1-2** | ALD/CVD $\text{W}$ ($\text{B}_2\text{H}_6$ nuc.) `[R27, R28]` | $25\text{ nm}$ | $\text{B}_2\text{H}_6 / \text{WF}_6$, $300\,^\circ\text{C}$ | Same + *SIMS* ($\text{B}$) + cross-section XRD/TEM of $4\text{ nm}$ nuc. | Conformal reduced-tension $\text{W}$ |
| **C1-3** | PVD $\text{Mo}$ (low pressure) `[R29]` | $25\text{ nm}$ | **$P_{\text{Ar}} = 1.5\text{ mTorr}$** ($< P_t$) | Bow, FX, XRR, $R_s$, $\sin^2\psi$ XRD, C–V/I–V *(hysteresis, $J_g$)*, **TEM-NBD** *(wide RMG)* | **Target compressive mid-gap fill** |
| **C1-4** | PVD $\text{Mo}$ (**high pressure**) `[R29]` | $25\text{ nm}$ | **$P_{\text{Ar}} = 8.0\text{ mTorr}$** ($> P_t$, verify $P\cdot d_{ts}$) | Same (no TEM-NBD needed) | **Falsification control:** flips $\text{Mo}$ tensile! |
| **C1-5** | PVD $\text{Ru}$ (low pressure) | $25\text{ nm}$ | $P_{\text{Ar}} = 1.8\text{ mTorr}$ | Same + C–V/I–V *(hysteresis, $J_g$)* | High-$R_E$ alternative (verify $\text{TiAlC}$ screen) |
| **C1-6** | PVD $\text{Mo}$ (thin) | **$10\text{ nm}$** | $P_{\text{Ar}} = 1.5\text{ mTorr}$ | Bow, FX, XRR, $R_s$ | Thickness ladder (low $h$) |
| **C1-7** | PVD $\text{Mo}$ (thick) | **$40\text{ nm}$** | $P_{\text{Ar}} = 1.5\text{ mTorr}$ | Bow, FX, XRR, $R_s$ | Thickness ladder (high $h$) |

- **Confirmation Criteria:**
  1. `C1-3` ($1.5\text{ mTorr}$ $\text{Mo}$) achieves **$\sigma_{\text{fill}} \le -0.8\text{ GPa}$** ($\Delta\Sigma \le -75\text{ GPa}\cdot\text{nm}$ vs. `C1-1`) with linear $\Sigma(h)$ slope across `C1-6`, `C1-3`, `C1-7`, **$\text{EWF} \in [4.50, 4.68]\text{ eV}$** `[R30]`, and no sputter-induced $J_g$/hysteresis degradation vs. `C1-1`.
  2. **Hoffman–Thornton pressure flip:** `C1-4` ($8.0\text{ mTorr}$ $\text{Mo}$) drops in XRR density and **flips to near-zero or tensile stress**, proving energetic atomic peening (not $\text{Mo}$ chemistry) drove compression `[R29]`.
  3. **3D channel transfer check (low-AR / wide RMG macro):** **TEM-NBD** measures more positive longitudinal tensile channel strain ($\Delta\varepsilon_{xx} > 0$) and more negative vertical strain ($\Delta\varepsilon_{zz} < 0$) in `C1-3` relative to tensile `C1-1` (`[R27, R34]`).
  4. `C1-2` ($\text{B}_2\text{H}_6$-$\text{W}$) exhibits $\ge 50\%$ lower tensile fill stress than `C1-1` (note: bulk $\sin^2\psi$ XRD probes the overlying polycrystalline $\text{W}$, so verify the amorphous $3.5\text{–}5\text{ nm}$ $\text{W(B)}$ nucleation layer on a dedicated thin nucleation witness `[R27]`).
- **Falsification Criteria:** If `C1-4` remains just as compressive as `C1-3`, verify actual chamber pressure gauge calibration and $P \cdot d_{ts}$ target-to-substrate scaling `[R29]`. If `C1-5` pushes EWF $> 4.72\text{ eV}$, thicken the underlying $\text{TiAlC}$ screen from $3.0 \rightarrow 5.0\text{ nm}$.

---

### 4.7 DOE-C2: Dipole-Decoupled Compressive Nanolaminate Superlattice

*Base stack:* $\text{Si}(100)$ / $1.8\text{ nm}$ $\text{HfO}_2$ / dipole layer / **$1.2\text{ nm}$ unbiased ALD $\text{TiN}$ wetting barrier** (consistent with Section 3; shields the dipole from `-100 V` PEALD ions!). *Fixed composition across `C2-1..C2-4` (eliminates volume-fraction confounding):* **`8.0 nm` biased-PEALD $\text{TiAlN}$ (`-100 V, 15 mTorr, 300 °C`) + `4.0 nm` amorphous ALD $\text{TiSiN}$ = `12.0 nm` superlattice** (`13.2 nm` total incl. wetting `TiN`).

| Split | Dipole Layer on $\text{HfO}_2$ | Periods $N$ (Period $\Lambda$) | Sublayer 1 ($\text{TiAlN}$) / Sublayer 2 ($\text{TiSiN}$) | Mid-Stack Transition | Checkpoints (Tier-1 / Tier-2) | Purpose / Control Role |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **C2-1** | $0.4\text{ nm}$ $\text{LaO}_x$ / $0.3\text{ nm}$ $\text{AlO}_x$ | $N = 1$ ($\Lambda = 12.0\text{ nm}$) | $8.0\text{ nm}$ / $4.0\text{ nm}$ (bilayer) | `vb = 0` | Bow, FX, XRR, $R_s$, GI/$\sin^2\psi$ XRD, C–V/I–V | Fixed-ratio bilayer baseline |
| **C2-2** | $0.4\text{ nm}$ $\text{LaO}_x$ / $0.3\text{ nm}$ $\text{AlO}_x$ | $N = 2$ ($\Lambda = 6.0\text{ nm}$) | $4.0\text{ nm}$ / $2.0\text{ nm}$ | `vb = 0` | Same | Coarse period |
| **C2-3** | $0.4\text{ nm}$ $\text{LaO}_x$ / $0.3\text{ nm}$ $\text{AlO}_x$ | **$N = 4$ ($\Lambda = 3.0\text{ nm}$)** | **$2.0\text{ nm}$ / $1.0\text{ nm}$** | `vb = 0` | Same | Target superlattice |
| **C2-4** | $0.4\text{ nm}$ $\text{LaO}_x$ / $0.3\text{ nm}$ $\text{AlO}_x$ | $N = 8$ ($\Lambda = 1.5\text{ nm}$) | $1.0\text{ nm}$ / $0.5\text{ nm}$ | `vb = 0` | Same | Ultra-fine period limit |
| **C2-5** | $0.4\text{ nm}$ $\text{LaO}_x$ / $0.3\text{ nm}$ $\text{AlO}_x$ | Monolithic ref | **$0\text{ nm}$ / $12.0\text{ nm}$ $\text{TiSiN}$** | `vb = 0` | Bow, FX, XRR, $R_s$, C–V | Bulk $\text{TiSiN}$ rule-of-mixtures ref |
| **C2-6** | **None (bare $\text{HfO}_2$)** | $N = 4$ ($\Lambda = 3.0\text{ nm}$) | $2.0\text{ nm}$ / $1.0\text{ nm}$ | `vb = 0` | Same + *Ga-$K\alpha$ HAXPES (marginal at $13\text{ nm}$)* | **Dipole-decoupling control** |
| **C2-7** | $0.4\text{ nm}$ $\text{LaO}_x$ / $0.3\text{ nm}$ $\text{AlO}_x$ | $N = 4$ ($\Lambda = 3.0\text{ nm}$) | $2.0\text{ nm}$ / $1.0\text{ nm}$ | **`vb = 1` at mid-stack** | Same + XPS | Vacuum-break sensitivity test |

- **Confirmation Criteria:**
  1. **Unconfounded interface-stress scaling:** Because total `TiAlN` (`8.0 nm`) and `TiSiN` (`4.0 nm`) are strictly invariant across `C2-1..C2-4`, plotting $\Sigma_{\text{total}}$ against period count $N$ produces a **negative linear slope** ($\Delta f_{\text{int}} < 0$ per $\text{TiAlN}/\text{TiSiN}$ interface), accompanied by XRR Bragg superlattice fringes confirming sharp $\Lambda$ periodicity `[R32]` and disappearing columnar XRD peaks.
  2. **Dipole EWF decoupling:** `C2-1` through `C2-4` hold **$\text{EWF} = 4.50 \pm 0.08\text{ eV}$** ($\Delta V_{\text{fb}} < 50\text{ mV}$) across the entire $N = 1 \rightarrow 8$ sweep, while `C2-6` (no dipole) shifts significantly, proving the $\text{LaO}_x/\text{AlO}_x$ dipole `[R31]` isolates $V_{\text{fb}}$ from overlying mechanical layering.
  3. **Mid-stack vacuum-break (`C2-7` vs. `C2-3`):** Confirms sensitivity to ambient air break via delta in $\Sigma_{\text{total}}$ (more compressive if mild mid-stack oxidation occurs, consistent with **B1**), XPS oxygen spike, and $R_s$ rise.
- **Falsification Criteria:** If $\Sigma_{\text{total}}$ is flat (within measurement noise) across `C2-1..C2-4` and matches the `TiAlN`/`TiSiN` thickness-weighted rule-of-mixtures anchored by `C2-5` and `A1-3`, periodic grain interruption provides no net interface-stress benefit over a single bilayer. If `C2-7` shows negligible $\Delta\Sigma$ and $\Delta R_s$ vs. `C2-3`, the mid-stack $\text{TiSiN}$ surface is passivated against ambient air break.

---

## 5. Practical Recommended "Champion Flows"

Combining the highest-leverage mechanisms yields two turnkey, sub-$575\,^\circ\text{C}$ integration flows ready for experimental execution:

### Champion Flow 1 — Strictly Conformal 3D GAA Nanosheet Cavity + RMG Trench
*Clearance note for an **$8\text{–}12\text{ nm}$** suspension cavity:* Inner-sheet layers must leave a **$\ge 2.5\text{–}3.0\text{ nm}$ open gas gap** before Step 3 so $\text{O}_3$ penetrates conformally without pinching off the cavity (e.g., inside a **$12\text{ nm}$** cavity: $2\times[1.8\text{ nm HfO}_2 + 0.7\text{ nm dipole} + 2.0\text{ nm TiAlC}] = 9.0\text{ nm}$, leaving a **$3.0\text{ nm}$** open gas gap; narrower $8\text{ nm}$ cavities must omit the dipole or cap WFM at $\le 1.5\text{ nm}$/side).

1. **Dielectric & Dipole:** $1.8\text{ nm}$ ALD $\text{HfO}_2$ ($250\,^\circ\text{C}$) + optional $0.4\text{ nm}$ $\text{LaO}_x / 0.3\text{ nm}$ $\text{AlO}_x$ mid-gap trim (**C2** `[R31]`).
2. **Conformal WFM (Pre-Pinch-Off):** **$2.0\text{–}2.5\text{ nm}$/side** ALD $\text{TiAlC}$ ($\text{TiCl}_4 + \text{TMA}$, $350\,^\circ\text{C}$ `[R14]`) or trace-Al $\text{TiAlN}$ ($300\,^\circ\text{C}$ `[R16]`).
3. **In-Situ Compressive Wedging (`vb = 0`):** $200\,^\circ\text{C}$, $10\text{ wt.}\%\ \text{O}_3/\text{O}_2$, $2\text{ Torr}$, $60\text{ s}$ (**B1a** `[R22]`) $\rightarrow$ targets compressive liner ($\sim -0.6\text{ GPa}$, validate on `TiAlC` via `DOE-B1`) and trims EWF into $4.50\text{–}4.65\text{ eV}$.
4. **Seam-Sealing Hermetic Barrier (`vb = 0`):** **$1.5\text{–}2.0\text{ nm}$/side** pulsed-CVD/ALD $\text{TiSiN}$ ($6\text{ at.}\%\text{ Si}$, $350\,^\circ\text{C}$ **A2a** `[R20, R21]`, seals the remaining $3.0\text{ nm}$ gap).
5. **Outer-Trench Conformal Gate Fill:** $\text{B}_2\text{H}_6$-nucleated ALD $\text{W}$ ($300\,^\circ\text{C}$, $+0.9\text{ GPa}$ vs. $+2.4\text{ GPa}$ $\text{SiH}_4$-$\text{W}$, **C1b** `[R27, R28]`), CMP-minimized in the outer trench. *(Optional peak anneal $\le 500\,^\circ\text{C}$ `B2` only if required for $\text{HfO}_2$ reliability.)*

### Champion Flow 2 — Maximum Compressive Force (Blanket Wafer / Low-AR RMG Overfill)
1. **Dielectric & Protection Barrier:** $2.0\text{ nm}$ ALD $\text{HfO}_2$ + $1.2\text{ nm}$ unbiased ALD $\text{TiN}$ wetting layer ($300\,^\circ\text{C}$, **A1**).
2. **Compressive Superlattice (`vb = 0`):** $N = 4$ periods of `[2.0 nm biased-PEALD TiAlN (-100 V, 15 mTorr, 300 °C) / 1.0 nm amorphous ALD TiSiN]` (`8.0 nm + 4.0 nm = 12.0 nm`, **A1 + C2**, target $\sim -1.5\text{ GPa}$ `[R10, R32]`).
3. **Compressive Mid-Gap Fill (`vb = 0`):** $25\text{ nm}$ low-pressure PVD $\text{Mo}$ at **$P_{\text{Ar}} = 1.5\text{ mTorr}$**, $200\,^\circ\text{C}$, $-50\text{ V}$ RF bias (**C1a**, $-1.0\text{ to }-1.8\text{ GPa}$ `[R29, R30]`).
4. **Outcome:** Peak thermal exposure **$\le 350\,^\circ\text{C}$** ($225\,^\circ\text{C}$ margin below the $575\,^\circ\text{C}$ limit!), net gate membrane force **$\Sigma_{\text{total}} \approx -42\text{ to }-61\text{ GPa}\cdot\text{nm}$** ($\bar{\sigma} \approx -1.1\text{ to }-1.6\text{ GPa}$ compressive, incl. the $1.2\text{ nm}$ unbiased $\text{TiN}$ wetting layer), and mid-gap EWF $\approx 4.50\text{–}4.65\text{ eV}$.

---

## 6. Verified Bibliography

All 34 citations below were verified live against the CrossRef metadata registry (`https://api.crossref.org/works/<DOI>`).

- **[R1]** G. Abadias, E. Chason, J. Keckes, M. Sebastiani, G. B. Thompson, E. Barthel, G. L. Doll, C. E. Murray, C. H. Stoessel, and L. Martinu, "Review Article: Stress in thin films and coatings: Current status, challenges, and prospects," *J. Vac. Sci. Technol. A*, vol. 36, no. 2, p. 020801, 2018, doi: [10.1116/1.5011790](https://doi.org/10.1116/1.5011790).
- **[R2]** E. Chason, "A kinetic analysis of residual stress evolution in polycrystalline thin films," *Thin Solid Films*, vol. 526, pp. 1–14, 2012, doi: [10.1016/j.tsf.2012.11.001](https://doi.org/10.1016/j.tsf.2012.11.001).
- **[R3]** E. Chason, B. W. Sheldon, L. B. Freund, J. A. Floro, and S. J. Hearne, "Origin of Compressive Residual Stress in Polycrystalline Thin Films," *Phys. Rev. Lett.*, vol. 88, no. 15, p. 156103, 2002, doi: [10.1103/PhysRevLett.88.156103](https://doi.org/10.1103/PhysRevLett.88.156103).
- **[R4]** H. Windischmann, "Intrinsic stress in sputter-deposited thin films," *Crit. Rev. Solid State Mater. Sci.*, vol. 17, no. 6, pp. 547–596, 1992, doi: [10.1080/10408439208244586](https://doi.org/10.1080/10408439208244586).
- **[R5]** G. C. A. M. Janssen, "Stress and strain in polycrystalline thin films," *Thin Solid Films*, vol. 515, no. 17, pp. 6654–6664, 2007, doi: [10.1016/j.tsf.2007.03.007](https://doi.org/10.1016/j.tsf.2007.03.007).
- **[R6]** G. C. A. M. Janssen, M. M. Abdalla, F. van Keulen, B. R. Pujada, and B. van Venrooy, "Celebrating the 100th anniversary of the Stoney equation for film stress: Developments from polycrystalline steel strips to single crystal silicon wafers," *Thin Solid Films*, vol. 517, no. 6, pp. 1858–1867, 2009, doi: [10.1016/j.tsf.2008.07.014](https://doi.org/10.1016/j.tsf.2008.07.014).
- **[R7]** J. Robertson and R. M. Wallace, "High-K materials and metal gates for CMOS applications," *Mater. Sci. Eng. R: Rep.*, vol. 88, pp. 1–41, 2015, doi: [10.1016/j.mser.2014.11.001](https://doi.org/10.1016/j.mser.2014.11.001).
- **[R8]** H. B. Profijt, S. E. Potts, M. C. M. van de Sanden, and W. M. M. Kessels, "Plasma-Assisted Atomic Layer Deposition: Basics, Opportunities, and Challenges," *J. Vac. Sci. Technol. A*, vol. 29, no. 5, p. 050801, 2011, doi: [10.1116/1.3609974](https://doi.org/10.1116/1.3609974).
- **[R9]** H. B. Profijt, M. C. M. van de Sanden, and W. M. M. Kessels, "Substrate-biasing during plasma-assisted atomic layer deposition to tailor metal-oxide thin film growth," *J. Vac. Sci. Technol. A*, vol. 31, no. 1, p. 01A106, 2013, doi: [10.1116/1.4756906](https://doi.org/10.1116/1.4756906).
- **[R10]** T. Faraz, H. C. M. Knoops, M. A. Verheijen, C. A. A. van Helvoirt, S. Karwal, A. Sharma, V. Beladiya, A. Szeghalmi, D. M. Hausmann, J. Henri, M. Creatore, and W. M. M. Kessels, "Tuning Material Properties of Oxides and Nitrides by Substrate Biasing during Plasma-Enhanced Atomic Layer Deposition on Planar and 3D Substrate Topographies," *ACS Appl. Mater. Interfaces*, vol. 10, no. 15, pp. 13158–13180, 2018, doi: [10.1021/acsami.8b00183](https://doi.org/10.1021/acsami.8b00183).
- **[R11]** T. Faraz, K. Arts, S. Karwal, H. C. M. Knoops, and W. M. M. Kessels, "Energetic ions during plasma-enhanced atomic layer deposition and their role in tailoring material properties," *Plasma Sources Sci. Technol.*, vol. 28, no. 2, p. 024002, 2019, doi: [10.1088/1361-6595/aaf2c7](https://doi.org/10.1088/1361-6595/aaf2c7).
- **[R12]** N. Ramanuja, R. A. Levy, S. N. Dharmadhikari, E. Ramos, C. W. Pearce, S. C. Menasian, P. C. Schamberger, and C. C. Collins, "Synthesis and characterization of low pressure chemically vapor deposited titanium nitride films using TiCl4 and NH3," *Mater. Lett.*, vol. 57, no. 2, pp. 261–269, 2002, doi: [10.1016/S0167-577X(02)00776-0](https://doi.org/10.1016/S0167-577X(02)00776-0).
- **[R13]** F. Fillot, T. Morel, S. Minoret, I. Matko, S. Maîtrejean, B. Guillaumot, B. Chenevier, and T. Billon, "Investigations of titanium nitride as metal gate material, elaborated by metal organic atomic layer deposition using TDMAT and NH3," *Microelectron. Eng.*, vol. 82, no. 3–4, pp. 248–253, 2005, doi: [10.1016/j.mee.2005.07.083](https://doi.org/10.1016/j.mee.2005.07.083).
- **[R14]** J. Xiang, T. Li, Y. Zhang, X. Wang, J. Gao, H. Cui, H. Yin, J. Li, W. Wang, Y. Ding, C. Xu, and C. Zhao, "Investigation of TiAlC by Atomic Layer Deposition as N Type Work Function Metal for FinFET," *ECS J. Solid State Sci. Technol.*, vol. 4, no. 12, pp. P441–P444, 2015, doi: [10.1149/2.0231512jss](https://doi.org/10.1149/2.0231512jss).
- **[R15]** K. Manabe, K. Uejima, H. Ota, Y. Morita, T. Irisawa, and Y. Hayashi, "Comprehensive analysis of determining factors of the effective work function of TiAlC/TiN metal gates for advanced gate-all-around CMOS integration," *Jpn. J. Appl. Phys.*, vol. 64, no. 1, p. 01SP28, 2025, doi: [10.35848/1347-4065/ada9f8](https://doi.org/10.35848/1347-4065/ada9f8).
- **[R16]** G. M. Jeong, H.-d. Kim, and J.-S. Park, "Work function tuning in TiAlN thin films by trace Al doping for CMOS-compatible metal gates," *J. Vac. Sci. Technol. A*, vol. 43, no. 6, p. 062412, 2025, doi: [10.1116/6.0004918](https://doi.org/10.1116/6.0004918).
- **[R17]** G. Greczynski, J. Lu, J. Jensen, S. Bolz, W. Kölker, Ch. Schiffers, O. Lemmer, J. E. Greene, and L. Hultman, "A review of metal-ion-flux-controlled growth of metastable TiAlN by HIPIMS/DCMS co-sputtering," *Surf. Coat. Technol.*, vol. 257, pp. 15–25, 2014, doi: [10.1016/j.surfcoat.2014.01.055](https://doi.org/10.1016/j.surfcoat.2014.01.055).
- **[R18]** B. Y. Man, L. Guzman, A. Miotello, and M. Adami, "Microstructure, oxidation and H2-permeation resistance of TiAlN films deposited by DC magnetron sputtering technique," *Surf. Coat. Technol.*, vol. 180–181, pp. 9–14, 2004, doi: [10.1016/j.surfcoat.2003.10.021](https://doi.org/10.1016/j.surfcoat.2003.10.021).
- **[R19]** S. Vepřek and S. Reiprich, "A concept for the design of novel superhard coatings," *Thin Solid Films*, vol. 268, no. 1–2, pp. 64–71, 1995, doi: [10.1016/0040-6090(95)06695-0](https://doi.org/10.1016/0040-6090(95)06695-0).
- **[R20]** F. Fillot, S. Maîtrejean, F. Pierre, and B. Chenevier, "Work Function Tuning of TixSiyNz Electrodes Using Partial Saturation of Chemisorbing Surface during Pulsing Chemical Vapor Deposition," *Electrochem. Solid-State Lett.*, vol. 12, no. 7, p. H272, 2009, doi: [10.1149/1.3126495](https://doi.org/10.1149/1.3126495).
- **[R21]** S. Y. Lee, J. Mack, H. Y. Kim, S.-H. Jung, S. J. Rathi, and N. Mukherjee, "Diffusion barrier properties of atomic layer deposited TiSiN films," *Mater. Lett.*, vol. 315, p. 131912, 2022, doi: [10.1016/j.matlet.2022.131912](https://doi.org/10.1016/j.matlet.2022.131912).
- **[R22]** M. Nahar, N. Rocklein, M. Andreas, G. Funston, and D. Goodner, "Stress modulation of titanium nitride thin films deposited using atomic layer deposition," *J. Vac. Sci. Technol. A*, vol. 35, no. 1, p. 01B144, 2017, doi: [10.1116/1.4972859](https://doi.org/10.1116/1.4972859).
- **[R23]** L. E. Koutsokeras and G. Abadias, "Intrinsic stress in ZrN thin films: Evaluation of grain boundary contribution from in situ wafer curvature and ex situ x-ray diffraction techniques," *J. Appl. Phys.*, vol. 111, no. 9, p. 093509, 2012, doi: [10.1063/1.4710530](https://doi.org/10.1063/1.4710530).
- **[R24]** S. H. Mohamed, O. Kappertz, T. Niemeier, R. Drese, M. M. Wakkad, and M. Wuttig, "Effect of heat treatment on structural, optical and mechanical properties of sputtered TiOxNy films," *Thin Solid Films*, vol. 468, no. 1–2, pp. 48–56, 2004, doi: [10.1016/j.tsf.2004.04.017](https://doi.org/10.1016/j.tsf.2004.04.017).
- **[R25]** S. S. Fields, T. Cai, S. T. Jaszewski, A. Salanova, T. Mimura, H. H. Heinrich, M. D. Henry, K. P. Kelley, B. W. Sheldon, and J. F. Ihlefeld, "Origin of Ferroelectric Phase Stabilization via the Clamping Effect in Ferroelectric Hafnium Zirconium Oxide Thin Films," *Adv. Electron. Mater.*, vol. 8, no. 12, p. 2200601, 2022, doi: [10.1002/aelm.202200601](https://doi.org/10.1002/aelm.202200601).
- **[R26]** U. Schroeder, M. H. Park, T. Mikolajick, and C. S. Hwang, "The fundamentals and applications of ferroelectric HfO2," *Nat. Rev. Mater.*, vol. 7, no. 8, pp. 653–669, 2022, doi: [10.1038/s41578-022-00431-2](https://doi.org/10.1038/s41578-022-00431-2).
- **[R27]** G. Wang, J. Luo, J. Liu, T. Yang, Y. Xu, J. Li, H. Yin, J. Yan, H. Zhu, C. Zhao, T. Ye, and H. H. Radamson, "pMOSFETs Featuring ALD W Filling Metal Using SiH4 and B2H6 Precursors in 22 nm Node CMOS Technology," *Nanoscale Res. Lett.*, vol. 12, no. 1, p. 306, 2017, doi: [10.1186/s11671-017-2080-2](https://doi.org/10.1186/s11671-017-2080-2).
- **[R28]** A. Yutani, K. Ichinose, K. Maekawa, and K. Asai, "Novel Contact-Plug Process with Low-Resistance Nucleation Layer Using Diborane-Reduction Tungsten Atomic-Layer-Deposition Method for 32 nm Complementary Metal–Oxide–Semiconductor Devices and Beyond," *Jpn. J. Appl. Phys.*, vol. 47, no. 4S, p. 2464, 2008, doi: [10.1143/jjap.47.2464](https://doi.org/10.1143/jjap.47.2464).
- **[R29]** D. W. Hoffman and J. A. Thornton, "Internal stresses in Cr, Mo, Ta, and Pt films deposited by sputtering from a planar magnetron source," *J. Vac. Sci. Technol.*, vol. 20, no. 3, pp. 355–358, 1982, doi: [10.1116/1.571463](https://doi.org/10.1116/1.571463).
- **[R30]** D. Ha, H. Takeuchi, Y.-K. Choi, T.-J. King, W. P. Bai, D.-L. Kwong, A. Agarwal, and M. Ameen, "Molybdenum-gate HfO2 CMOS FinFET technology," in *IEDM Tech. Dig. IEEE International Electron Devices Meeting*, 2004, pp. 643–646, doi: [10.1109/iedm.2004.1419248](https://doi.org/10.1109/iedm.2004.1419248).
- **[R31]** K. Kita and A. Toriumi, "Origin of electric dipoles formed at high-k/SiO2 interface," *Appl. Phys. Lett.*, vol. 94, no. 13, p. 132902, 2009, doi: [10.1063/1.3110968](https://doi.org/10.1063/1.3110968).
- **[R32]** O. M. E. Ylivaara, L. Kilpi, X. Liu, S. Sintonen, S. Ali, M. Laitinen, J. Julin, E. Haimi, T. Sajavaara, H. Lipsanen, S.-P. Hannula, H. Ronkainen, and R. L. Puurunen, "Aluminum oxide/titanium dioxide nanolaminates grown by atomic layer deposition: Growth and mechanical properties," *J. Vac. Sci. Technol. A*, vol. 35, no. 1, p. 01B105, 2017, doi: [10.1116/1.4966198](https://doi.org/10.1116/1.4966198).
- **[R33]** C. Y. Kang, J.-W. Yang, J. Oh, R. Choi, Y. J. Suh, H. C. Floresca, J. Kim, M. Kim, B. H. Lee, H.-H. Tseng, and R. Jammy, "Effects of Film Stress Modulation Using TiN Metal Gate on Stress Engineering and Its Impact on Device Characteristics in Metal Gate/High-k Dielectric SOI FinFETs," *IEEE Electron Device Lett.*, vol. 29, no. 5, pp. 487–490, 2008, doi: [10.1109/LED.2008.919782](https://doi.org/10.1109/LED.2008.919782).
- **[R34]** C. Auth et al., "45nm High-k + metal gate strain-enhanced transistors," in *2008 Symposium on VLSI Technology*, 2008, pp. 128–129, doi: [10.1109/VLSIT.2008.4588589](https://doi.org/10.1109/VLSIT.2008.4588589).
