+++
title = "Magnetic islands and Hamiltonian chaos"
description = "A visual tour of magnetic field-line experiments: how perturbation spectra reshape islands, transport barriers, and chaotic regions."
date = 2026-10-18
[taxonomies]
tags = ["math", "scientific-computing", "plasma-physics", "hamiltonian-systems", "mojo", "gpu"]
+++

I've been building a computational study of magnetic field-line dynamics in
toroidal plasmas. The questions are geometric: which magnetic surfaces survive
a perturbation, where do islands form, and when can a field line wander from
one radial region into another? The experiments combine Hamiltonian models,
symplectic numerics, and GPU ensembles in Mojo.

![Magnetic islands and chaotic layers in four tokamap experiments.](poincare_scenarios.png)

_Four choices of perturbation spectrum and background winding profile. The
red-to-yellow-to-white scale represents increasing counts of field-line
crossings in image bins. Each panel has its own logarithmic normalization._

These pictures are a visual account of the work so far, from inexpensive
section maps to continuous field-line tracing and shaped equilibria. The
[repository and working theory note](https://github.com/MarioDanielPanuco/hamiltonian-chaos)
contain the derivations, numerical checks, and experiment definitions.

<!-- more -->

## Why magnetic geometry matters

In a magnetized plasma, rapid motion and heat conduction along the magnetic
field make the connections between different regions physically important.
Nested magnetic surfaces constrain where following a field line can take you.
Perturbations can reorganize those connections into islands, chaotic layers,
and paths reaching material boundaries.

The practical objective is more subtle than eliminating every perturbation.
Applied resonant magnetic perturbations are used to control edge-localized
modes (ELMs), bursts that can impose damaging loads on plasma-facing
components. Experiments on ASDEX Upgrade have identified magnetic-island
signatures associated with ELM suppression, supported by resistive-MHD
modelling. Which resonances are excited, and how the plasma responds, matters
for that control problem.
[Willensdorfer et al., 2024](https://iris.polito.it/retrieve/aca827fe-73b9-4623-afae-d9c550146705/Willensdorfer_2024_NP20_MagneticIslands.pdf)

My project isolates the underlying field-line topology. It provides a
controlled setting for testing how geometry, perturbations, and numerical
methods affect connectivity. Quantitative confinement or heat-flux predictions
would additionally require device geometry, plasma response, and transport
physics.

## Reading a field-line portrait

A **Poincaré section** records where a field line intersects a fixed toroidal
cross-section on successive turns. Each plotted point is a crossing. The
iteration count measures distance through the field in toroidal transits;
it does not measure elapsed physical time.

![Canonical Poincaré sections as the tokamap perturbation strength increases.](poincare_gallery.png)

_Single-harmonic tokamap, increasing $K$ from left to right. Each panel follows
200 initial conditions equally spaced in $\psi_0\in[0.02,1.15]$ at
$\theta_0=\pi$, with 2,000 crossings per trajectory after 100 burn-in transits.
State evolution uses CPU float64; stored samples use float32._

Smooth curves are intersections of invariant surfaces with the section.
Chains of closed loops surround elliptic periodic points: in three dimensions,
these are sections through helical magnetic-island structures. Near hyperbolic
periodic points, stable and unstable manifolds can form tangles, producing
thin filaments and chaotic layers. A chaotic field line may explore a band
while remaining bounded by surviving invariant curves.

The circular portraits use $x=\sqrt{\psi}\cos\theta$ and
$y=\sqrt{\psi}\sin\theta$, with normalized flux coordinate $\psi$ and poloidal
angle $\theta$. This is a display of canonical coordinates. Later in the post,
the equilibrium calculations supply an actual $(R,Z)$ geometry.

![Puncture-density sections at K=3.5 and K=4.5.](poincare_vtkm.png)

_The single-harmonic map at $K=3.5$ and $K=4.5$. Each panel accumulates
20,000 trajectories × 3,000 crossings after 100 burn-in transits, seeded
uniformly in $\psi_0\in[0.75,1.15]$ at $\theta_0=\pi$, using GPU float32 state.
Only crossings inside the displayed window contribute to its image._

![Magnified quadrants of the same two puncture-density experiments.](poincare_vtkm_zoom.png)

_The same runs, magnified. Island boundaries and low-occupancy filaments become
easier to distinguish from the densely visited regions._

Brightness measures **sampled occupancy**. A bright band can contain many
regular trajectories; a dark island interior may simply lack initial
conditions that enter it. Neither color nor a black gap alone establishes
chaos, an invariant barrier, temperature, or magnetic-field strength.

## What the spectrum changes

The discrete experiments use the tokamap introduced by
[Balescu, Vlad, and Spineanu](https://journals.aps.org/pre/abstract/10.1103/PhysRevE.58.951),
extended here to a prescribed angular spectrum. Define

$$
C(\theta)=\sum_j\frac{a_j}{m_j}\cos(m_j\theta+\phi_j),
\qquad
S(\theta)=-C'(\theta)=\sum_j a_j\sin(m_j\theta+\phi_j),
\qquad \sum_j|a_j|=1.
$$

Writing $(\psi,\theta)$ for the old state and $(P,\Theta)$ for the next, the
implemented map is

$$
\psi=P+\epsilon h(P)S(\theta),
\qquad
\Theta=\theta+2\pi W(P)-\epsilon h'(P)C(\theta)\pmod{2\pi},
$$

where $h(\psi)=\psi/(1+\psi)$, $\epsilon=K/(2\pi)$, and

$$
W(\psi)=\frac{w}{4}(2-\psi)(2-2\psi+\psi^2),
\qquad q(\psi)=\frac{1}{W(\psi)}.
$$

The radial equation is solved algebraically for its nonnegative root.
Together, these updates come from a generating function and preserve canonical
area in exact arithmetic. The spectrum therefore changes the trajectory
update itself, before any rendering takes place.
[Implementation and derivation](https://github.com/MarioDanielPanuco/hamiltonian-chaos/blob/main/paper/main.tex)

| Parameter | Effect on the model and computation                                                                                                                                                                                 |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| $K$       | Scales the perturbation through $\epsilon$. Increasing it can widen resonant structures and open connections between previously separated regions.                                                                  |
| $m_j$     | Sets the angular variation of each poloidal harmonic. Changing the mode content changes the resonances being driven. More terms also require more trigonometric evaluations per update.                             |
| $a_j$     | Distributes the perturbation among harmonics. Amplitudes are normalized by their absolute sum, so adding modes redistributes a fixed amplitude budget at fixed $K$. This is not a normalization of magnetic energy. |
| $\phi_j$  | Changes where each harmonic's extrema occur. Relative phases change how the harmonics reinforce or cancel. A phase change equivalent to a common angular translation only rotates the model's portrait.             |
| $w$       | Scales the background winding $W$ and its shear $W'$. It changes the locations of rational winding surfaces as well as the response to a given kick.                                                                |

The opening gallery separates several of these effects:

- **Upper left:** the single-harmonic reference at $K=4.5$, $w=1$.
- **Upper right:** the same kick and $K$, with $w=0.5$. Across $0\leq\psi\leq1$,
  the prescribed $q$ range changes from $[1,4]$ to $[2,8]$; resonant surfaces
  move and the winding shear is halved.
- **Lower left:** equal-amplitude $m=2,3$ harmonics at $K=1.5$, $w=1$.
- **Lower right:** $m=1,\ldots,8$, normalized amplitudes proportional to $1/m$,
  and deterministic golden-ratio phases, at $K=2$, $w=1$.

Each gallery panel uses 50,000 seeds equally spaced in
$\psi_0\in[0.02,1.15]$, $\theta_0=\pi$, with 4,000 recorded crossings per
trajectory after 100 burn-in transits, using GPU float32 state. The lower
panels use different $K$ values: they illustrate different regimes, rather
than isolating spectrum changes at a common perturbation strength. The
broadband case is a static prescribed spectrum, not self-consistent plasma
turbulence.

## Taking the sections around the torus

The following animations explore a suspension of the discrete map. The
perturbing kick is concentrated at the section, with unperturbed winding
between sections. Each frame selects a different toroidal angle through the
accumulated geometry. A loop through the GIF is a circuit through that model,
not an evolving discharge.

![Toroidal-angle sweep of the two-harmonic tokamap suspension.](two-harmonic.gif)

_Two-harmonic exploration: $m=2,3$, equal amplitudes, $K=1.5$, $w=1$._

![Toroidal-angle sweep with three poloidal harmonics.](three-harmonic.gif)

_Three-harmonic exploration: $m=3,4,5$, amplitudes $(0.4,0.3,0.3)$,
zero phases, $K=0.8$, $w=1$._

![Toroidal-angle sweep of the eight-harmonic model.](eight-harmonic.gif)

_Eight-harmonic exploration: normalized $1/m$ amplitudes, deterministic
phases, $K=1.2$, $w=1$. This uses a different perturbation strength from the
opening gallery._

![Six fixed toroidal slices of the three-harmonic suspension.](toroidal-slices.png)

_Six slices of the three-harmonic run. Following the island patterns between
slices reveals the winding hidden by a single section._

![Toroidal-angle sweep of a spectrum concentrated around poloidal mode twelve.](high-mode.gif)

_A higher-mode exploration: $m=8,\ldots,16$, zero phases, with amplitudes
peaked at $m=12$, $K=0.3$, $w=1$. The amplitude ratios are
$(0.135,0.32,0.61,0.88,1,0.88,0.61,0.32,0.135)$ before normalization._

![Fine island and filament structure in the high-mode experiment.](high-mode-zoom.png)

_A magnified window of that high-mode run at the reference section. Resolving
these narrow structures requires both adequate trajectory sampling and
adequate histogram resolution._

![Volume rendering of the two-harmonic suspension embedded in a torus.](toroidal-volume.png)

_A volume rendering of the two-harmonic model. The apparent glow comes from
opacity-composited occupancy counts in an idealized torus embedding._

These are exploratory renders; their run metadata does not pin the source
revisions. I use them to illustrate geometry, while the quantitative results
below come from the recorded numerical study. More trajectories, more recorded
turns, finer bins, and a different color cutoff can all change an image without
changing the underlying model. A smooth-looking volume can hide structure
that is evident in its slices.

## From a kick map to a continuous field

The continuous tracer makes the toroidal dependence explicit:

$$
H(\psi,\theta,\zeta)=H_0(\psi)+\epsilon h(\psi)
\sum_j\frac{a_j}{m_j}\cos(m_j\theta-n_j\zeta+\chi_j),
\qquad H_0'(\psi)=W(\psi).
$$

It integrates $d\psi/d\zeta=-\partial_\theta H$ and
$d\theta/d\zeta=\partial_\psi H$ using generalized Störmer–Verlet substeps.
Here $n_j$ is the toroidal mode number. Along an unperturbed field line,
the harmonic phase changes at rate $m_jW(\psi)-n_j$. It becomes resonant
where $W=n_j/m_j$, or $q=m_j/n_j$ for $n_j\ne0$: the perturbation acts
coherently rather than rapidly averaging over its phase.
[Continuous model implementation](https://github.com/MarioDanielPanuco/Mojo-SciML/blob/fd0806bb510f2a0f9793c12c8087a8c687d43cc1/src/sciml/dyn/fieldline.mojo)

![Continuous field-line section with a nine-mode perturbation at K=2.](continuous-K2.png)

_Exploratory continuous tracer: $m=8,\ldots,16$, all $n=4$, the peaked
amplitude ratios above, zero phases, $K=2$, $w=1$._

![The same continuous field-line spectrum at K=4.](continuous-K4.png)

_The same spectrum and seeding at $K=4$. Both runs use 96 field lines,
100,000 accumulated transits per line, and 96 integration substeps per
transit. These images show the parameter exploration; they do not establish
a converged chaos threshold._

For this spectrum the unperturbed resonant $q$ values are $m/4$, from $2$
to $4$. Increasing $K$ changes the forcing; increasing the number of
substeps improves the approximation to the same continuous equations.
Higher angular mode numbers require resolving faster phase variation.

The smooth tracer and the kicked map are distinct models. A single smooth
helical harmonic is integrable after transforming into its co-rotating frame;
the single-harmonic kicked map can already be chaotic. Matching their labels
or numerical $K$ values does not make their return maps equivalent.

## Measuring what the pictures suggest

The **rotation number** measures accumulated poloidal turns per toroidal
transit, $\rho_N=(\widetilde\theta_N-\widetilde\theta_0)/(2\pi N)$, using an
unwrapped angle. Plateaus near rational values help identify resonant trapping.

![Rotation-number profiles with rational plateaus and an unperturbed validation panel.](rotation_profile.png)

_Top: $K=1.5$ and $2.5$, with 10,000 transits for each of 2,000 initial
flux values equally spaced on $[0.001,1]$ at $\theta_0=\pi$, using float64.
Bottom: absolute error $|\rho_N-W(\psi_0)|$ for the unperturbed run on the
same initial grid._

The **finite-time Lyapunov exponent** measures tangent-vector growth. Here it
is $\lambda_N=N^{-1}\log\|D\mathcal M^N v_0\|_2$, with $v_0=(1,0)$ in
$(\psi,\theta)$ coordinates, evaluated by renormalizing after every step.
An elevated finite-time value is evidence of stretching; its persistence
under increasing the observation horizon is part of the chaos diagnosis.

![Finite-time Lyapunov map and matched CPU/GPU distributions.](ftle_map.png)

_$K=2.5$, 1,000 transits, on a $1024\times1024$ cell-centered grid spanning
$\psi_0\in(0,1.2)$ and $\theta_0\in(0,2\pi)$, GPU float32. The right panel
compares CPU float64 and GPU float32 on the same $128\times128$ stride-eight
subgrid. The elevated band coexists with much quieter regions._

Stretching and escape answer different questions. For a model wall at
$\psi=1$, I record the first transit $\tau$ reaching that wall and compute
$S(N)$, the fraction of the original ensemble with $\tau>N$.

![Survival fractions for field lines launched in a core annulus.](survival.png)

_Each run uses a $1000\times1000$ cell-centered lattice on
$[0.05,0.15]\times[0,2\pi)$ and follows it for at most 100,000 transits,
using GPU float32. No trajectory escapes at $K=2.5$ or $3.5$ within that
horizon. At $K=4.5$, 729,039 of 1,000,000 trajectories remain unescaped.
Those trajectories are right-censored; their eventual escape times are unknown._

The survival experiment shows why a chaotic layer somewhere in the section
need not connect the seeded core to the wall. It also makes the finite-time
qualification concrete: survival through the observation horizon does not
prove confinement forever.

![Mean-square radial displacement at K=2.5.](msd_K2.5.png)

![Mean-square radial displacement at K=4.5, comparing absorbing and wall-free ensembles.](msd_K4.5.png)

_Mean-square flux displacement, $M_2(N)=\langle(\psi_N-\psi_0)^2\rangle$,
for 10,000 lattice seeds in $[0.3,0.4]\times[0,2\pi)$ over 10,000 transits,
using CPU float64. The wall-free average includes every trajectory; the
absorbing-wall average includes only survivors at each $N$._

At $K=2.5$, radial spreading remains bounded over the observed run. At
$K=4.5$, wall-free spreading and survivor-conditioned spreading differ.
The latter changes its population as trajectories escape, so its downturn
cannot be interpreted as the whole ensemble moving back inward. These
curves do not establish a universal diffusion coefficient.

## Giving the model an equilibrium geometry

The equilibrium experiments construct analytic Solov'ev solutions of the
Grad–Shafranov equation, which describes axisymmetric MHD force balance.
They provide shaped flux surfaces and a winding profile determined by the
equilibrium, replacing the freely prescribed profile used above.

![Shaped Solov'ev equilibrium with flux surfaces, safety factor, and coordinate checks.](equilibrium.png)

_An up-down-symmetric shaped equilibrium. The left panel is in physical
$(R,Z)$ coordinates; the upper-right panel gives $q$ versus normalized
toroidal flux. The lower panels check the straight-field-line angle against
the geometric poloidal angle._

![Single-null Solov'ev equilibrium with a lower X-point.](equilibrium_single_null.png)

_A lower-single-null equilibrium. The X-point is a null of the poloidal
field; the toroidal field need not vanish there. The coordinate table stops
at normalized poloidal flux $\psi_n=0.95$, inside the separatrix._

Elongation $\kappa$, triangularity $\delta$, and inverse aspect ratio
$a/R_0$ change the cross-sectional shape. The equilibrium's $q$ profile
then determines where a chosen $(m,n)$ harmonic can resonate. Near the
separatrix, the coordinate construction also becomes more demanding;
the single-null table deliberately stays inside it.

These figures validate the equilibrium and coordinate machinery. They are a
separate stage from the preceding tokamap and prescribed-profile tracer
experiments, rather than evidence that those earlier portraits were computed
in this geometry.

## What this work contributes

The magnetic-island mechanisms are established physics. My contribution at
this stage is a verified computational framework for exploring them: analytic
tangent maps, symplectic updates, independent references, GPU ensembles,
transport diagnostics, and equilibrium coordinate tables.

That combination makes specific research questions accessible. Which spectra
leave an interior barrier intact? Does a visible chaotic layer connect to a
wall for the chosen initial ensemble? Does the answer survive longer runs,
finer integration, and a change of arithmetic precision? GPU parallelism
makes large ensembles practical; structural checks and matched comparisons
make their output interpretable.

The next step is to connect the equilibrium geometry and perturbation models
in controlled studies, then assess applications such as spectrum selection
or structure-preserving surrogates. The standard for those extensions is the
same as for these images: preserve the relevant geometry, define the
observable, and establish which physical question the computation can answer.
