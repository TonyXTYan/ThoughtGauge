# Quadratic drag in a classroom pendulum: when the decay stops being exponential

Authors: A. Example, B. Sample

## Abstract

We measure the amplitude decay of a 1.2 m pendulum released from 40 degrees and show that the
envelope is not a single exponential. Fitting the per-cycle peak amplitude with a model that has
both a viscous (linear) and an aerodynamic (quadratic) damping term lowers the Akaike information
criterion by 14 relative to a pure exponential. The viscous rate is gamma = 0.0168(7) per second;
the quadratic coefficient corresponds to a drag coefficient of 0.47(5) for the 5 cm sphere.

## Introduction

Undergraduate laboratories usually fit pendulum data with theta(t) = A exp(-gamma t) cos(omega t + phi).
That form follows from a drag force proportional to velocity. For a sphere at the speeds reached in a
40 degree swing, the Reynolds number is about 3000 and the drag is closer to quadratic in velocity.
Quadratic drag removes a fixed fraction of the amplitude per cycle only at small amplitude; at large
amplitude the envelope falls linearly in time. We ask how large the error in gamma is when the
quadratic term is ignored.

## Method

A steel sphere of radius 2.5 cm hangs from a 1.2 m string. A rotary encoder records the angle at
500 Hz for 600 s. We locate each cycle's peak by fitting a parabola to the five samples around the
maximum. The envelope models are: (i) exponential, a(t) = a0 exp(-gamma t); (ii) quadratic drag,
a(t) = a0 / (1 + k a0 t); (iii) both, the solution of da/dt = -gamma a - k a^2.
The finite-amplitude period correction, T = T0 (1 + theta0^2/16), is applied before the fit.

## Results

The pure exponential leaves a systematic residual: the early envelope decays faster than the fit.
Model (iii) gives gamma = 0.0168(7) per second and k = 0.0091(9) per radian per second, and is
favoured over (i) by an AIC difference of 14. Fitting (i) alone gives gamma = 0.0213(4) per second,
27% higher than the viscous rate. Restricting the exponential fit to amplitudes below 15 degrees
recovers gamma = 0.0171(9) per second, consistent with model (iii).

## Conclusion

For large release angles the quadratic drag term must be included, or the damping rate should be
fitted only to the small-amplitude tail. The combined model costs one extra parameter and removes a
27% bias in the viscous damping rate.
