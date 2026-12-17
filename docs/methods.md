# Methods

How the pipeline computes what it computes. The [user guide](guide.md)
covers how to *drive* these; [outputs.md](outputs.md) covers where the
results land.

## Frame quality and detection

At ingest, each frame gets a background estimate (median + RMS), a source
detection pass, an FWHM and ellipticity from the bright unsaturated stars,
and a saturation fraction. Frames with a degenerate WCS, too few stars, or
an FWHM far outside the night's norm are hard-rejected with a recorded
reason; softer criteria (airmass, seeing) only *flag* points so the decision
to drop them stays visible and reversible. Each surviving frame also gets a
continuous `quality_weight` used when stacking and averaging downstream.

## Aperture photometry

**The ladder.** Every detection and every target is measured through a whole
ladder of apertures in one pass — by default radii in multiples of each
frame's FWHM (so the aperture breathes with the seeing), or a fixed-pixel
set, or a fixed-arcsec set for comets (converted to pixels per frame through
the WCS pixel scale, so the physical coma aperture is constant). The sky is
a masked annulus: detected sources inside the annulus are masked before the
(robust) sky estimate.

**Forced photometry.** Targets are measured at their predicted track
position (never at a detected position, so a faint target that drops below
the detection limit still gets measured). A star within a configurable
distance of the aperture flags the point `CONTAMINATED`.

**Trailed targets.** When the ephemeris motion × exposure time exceeds a
fraction of the FWHM, the circular aperture is replaced by a *capsule*
(stadium): a rectangle of the trail's length and orientation capped by two
half-circles. The geometry comes entirely from the ephemeris rates — nothing
is fitted.

**Aperture selection.** The reported lightcurve uses one rung of the ladder:
by default the one whose final curve has the lowest scatter (with a floor on
the radius), or a forced rung (`aperture_arcsec` / fixed-pixel) when the
science demands a stated aperture — mandatory for comets, where
scatter-minimisation would inconsistently crop the coma.

The scatter is measured about the curve's own local trend
(`aperture_scatter = "local"`): each point is compared with a quadratic
fitted to the *other* points within `aperture_window_min` (45 min) of it,
and the score is the biweight scale of these leave-one-out residuals
(a second pass leaves points beyond 5σ out of their neighbours' fits).
Unlike the frame-to-frame scatter (`"p2p"`, the choice before this
option), it sees the noise slower than the cadence — the seeing-driven
light lost outside a small aperture, stars drifting through a large one —
and it ignores outliers and the jumps across gaps in the night. On the 19
2P/Encke TRAPPIST nights of 2026, scored by the residual rms about a
per-night rotation fit after clipping 3σ outliers, the chosen aperture is
on average 3.1% above the best one (15% at worst), against 10.6% (57%) with
`"p2p"`. The price of ignoring outliers is that it can choose an aperture
with more of them: scored without clipping, the order reverses (15%
against 7%). And a curve that varies faster than the window, a rotation
period of the order of the window or shorter, cannot be told from noise:
when even the best aperture's local scatter exceeds 1.5 times its
frame-to-frame scatter (0.74–1.27 on the 2P nights, 1.6–2.3 with a 0.5 h
rotation added), `"p2p"` decides. The lightcurve metadata
`aperture_scatter` names the criterion that did.

## The calibration methods

All four methods consume the same persisted measurements; they differ in the
comparison model and the absolute anchor.

**`broeg` / `broeg_zp` — ensemble photometry.** Comparison stars present in
(nearly) every frame form an ensemble; each frame's comparison light is a
weighted sum of their fluxes. Weights follow Broeg's algorithm: start from
noise-model weights, iteratively down-weight stars whose lightcurve (against
the current ensemble) shows excess scatter, until stable. Stars are vetted
before entering: saturation (night-max peak < 80% of full scale), edge
proximity, blends, variability index, and proximity to any target's track.
The target magnitude is `−2.5 log10(flux_target / flux_ensemble)` plus an
arbitrary constant — or, for `broeg_zp`, one global zero point fitted
against the catalog so the level is absolute while the *shape* is still the
ensemble's.

**`zeropoint` — per-frame catalog calibration.** Each frame's detections are
cross-matched to the reference catalog; a zero point is fitted per frame:
`ZP = weighted mean of (cat_mag + 2.5 log10 flux)` with sigma-clipping, or a
robust median (`zp_robust`), optionally with a colour term (`color_term`)
fitted against the calibrators' catalog colours. `solar_colors` restricts
calibrators to solar-like colours — asteroids reflect sunlight, so this
cancels most of the colour-term systematics without fitting it. The target
is then `−2.5 log10(flux) + ZP(frame)`.

**`selfcal` — ubercal.** For fields with poor catalog coverage that also
drift: all persistent stars are chained into a network through frame-to-frame
overlaps, and per-frame magnitude offsets are solved globally (least squares
on the flux ratios of stars shared between frames). Relative, like `broeg`,
but without needing any star to be present in *all* frames. Outliers are
clipped from a robust start (per-star and per-frame medians alternated
until they settle), and the clipping never cuts the network: where a frame
shares only two or three stars with the next, those observations are kept.
When the frames themselves fall into pieces that share no star (a gap
longer than the field takes to cross the detector), nothing ties the
pieces' levels together: `selfcal` keeps the largest piece, blanks the
others, and says so in a warning (metrics `network_pieces`,
`frames_dropped`). The network is solved at the reference aperture; every
other aperture gets the frame's aperture correction, the median of
`m_ref − m_a` over the brighter half of the frame's network stars (the
light a star loses outside a smaller aperture changes with the seeing).
The reported aperture is chosen as for the other methods (see *Aperture
selection*), or pinned in comet mode, and the correction's error adds to
the point's photometric error.

**`selfcal_zp` — ubercal on a catalog level.** The `selfcal` solution
fixes each piece of the network by its mean zero point, so its star
magnitudes `M_star` are off the catalog by one constant per piece. That
constant is `C = median(cat − M_star)` over the piece's stars that have a
catalog magnitude (tracked: the comps; drifting: the chained stars,
matched within the cross-match tolerance), and its error the standard
error of that median, `1.2533 · NMAD / √N` — the catalog errors, colour
terms and flat-field pattern all show in the spread. The target is
`m_inst − ZP_frame + C` (plus the aperture correction), and `err_abs` is the
error of `C`. Pieces with fewer than 3 catalog stars are blanked with a
warning; the others are each anchored, so a gap no longer costs frames.
The per-frame catalog zero points are fitted as for `zeropoint` and kept
as a check, `zp_check = zp_catalog − zp`: the self-calibration is blind to
a flat-field gradient along the drift (it turns into a trend with the
number of field crossings), the catalog fit to nothing of the kind but
noisy with few stars, so where they part, one of them is wrong. A frame is
flagged `ZP_DISAGREE` when `zp_check` is off its night median by more than
4 sigma, sigma being the catalog fit's `zp_err/√N` (that `zp_err` is the
stars' scatter, Mommert 2017) and the aperture correction's error in
quadrature.

**Reference catalogs.** Providers (`refcat2`, `gaia`, `apass`, `ps1`,
`sdss`; `gaia4` on request) are tried in a hierarchy (or forced via
`catalog`); magnitudes are transformed to the observed band with standard
transformations (Tonry, Lupton, Gaia-synthetic) when the catalog lacks it
natively. Gaia synthetic photometry keeps only magnitudes inside the
validated standardisation range (`*Flag` = 1) and is fetched from the Gaia
archives over TAP when Vizier is down (DR4: always). All queries are cached
on disk, so re-runs are offline.

**Field regimes.** The pipeline detects from the WCS drift whether the mount
tracked the stars (*tracked*: a fixed star list is matched through every
frame) or the target (*drifting*: each frame's detections are matched to the
catalog directly, or chained for `selfcal`/`selfcal_zp`). `broeg`/`broeg_zp` need common
stars and refuse a drifting field loudly.

## Matched-filter photometry for trails

The capsule is a top-hat: every pixel in it counts equally, including
corners holding sky noise and almost no signal. The matched filter instead
weights each pixel by the signal it carries. The model is

```
K = PSF ⊛ line(L, θ)
```

— a Gaussian PSF from the frame's measured FWHM, convolved with the known
trail line (length and angle from the ephemeris rates × exposure through the
WCS; nothing about the geometry is fitted). The measurement is a weighted
linear least-squares fit of amplitude + local background on a stamp. This is
the optimal linear estimator: in the background-limited regime the
noise-equivalent area is the trail's own footprint, not the stadium around
it, so the gain grows with trail length — negligible under ~2 FWHM, ~×1.4
at 7 FWHM, ~×1.7 at 15 FWHM (half a magnitude of effective depth).

The model fluxes are tied into the aperture system through per-frame
aperture corrections: the point-source kernel is fitted to bright isolated
stars, and `median(ladder flux / fitted total flux)` per rung converts
matched-filter fluxes into a virtual ladder — so every calibration method
works unchanged, and frames where the fit fails fall back to the aperture
value (the same system by construction). The fit residual `mf_chi` flags
blends and cosmic rays; the along/cross-trail offsets of the best fit are
free ephemeris-timing and astrometry diagnostics.

## Star subtraction

The optional subtract step builds one deep, target-masked, background-free
template of the field from all good frames (flux-scaled, sigma-clipped,
quality-weighted), PSF-matches it to each frame with an Alard–Lupton kernel
fit on star stamps, and subtracts. Targets are then force-photometered on
the difference images — where the crossed star is gone — while detections,
comparisons and zero points keep coming from the original frames. The
template is reprojected onto each frame's own pixel grid, so the target's
pixels are never resampled. On drifting fields the template becomes a strip
mosaic over the union footprint, with flux scaling *chained* through
frame-to-frame overlaps (the same least-squares network as ubercal, on flux
ratios); what bounds its quality is the per-sky-pixel *dwell* — the number
of frames covering each sky position — with a guardrail that declines loudly
when dwell is too low. See the [user guide](guide.md#star-subtraction-optional)
for the practical knobs.

## The error model

Two errors, kept separate to the very end:

- **`err_pho`** — the per-point photometric error: the CCD noise model
  (source + sky + read noise + dark) plus scintillation (airmass- and
  aperture-dependent), propagated through the differential/zero-point
  combination. Rescaled by default (`rescale_errors`; every method but
  `zeropoint`, whose frame-to-frame scatter includes the per-frame
  zero-point noise that `err_abs` already carries) so that it matches the
  observed frame-to-frame noise: the factor is the biweight scale of the
  consecutive differences, each divided by its predicted sigma. Measuring
  each difference against its own prediction keeps a night whose errors
  change (airmass, thin cloud) from being set by its noisiest part, and
  the biweight ignores the few bad frames and the jumps across gaps that
  set a plain std; those frames stay outliers, for the flags and the
  downstream clipping. (The factor before, the plain std of the
  differences over the median error, is 2.0–2.2 on four of the 17
  rescaled 2P/Encke TRAPPIST nights of 2026 with the current aperture
  choice, and 3.7 on TRAPPIST-North 2026-11-13 with `selfcal_zp`; the
  robust factor is 0.77–1.79 on the 17 nights and 1.17 on the latter.)
  The factor is recorded as `noise_ratio`, also when it is not applied:
  above 1, the noise model misses part of the noise.
- **`err_abs`** — the calibration error: the zero-point fit uncertainty (or
  the single-anchor sigma for `broeg_zp`). Relative methods leave it empty
  on purpose: they have no absolute calibration.

**Red noise.** Correlated noise (seeing, transparency, flat-field residuals)
makes binned errors optimistic; the pipeline computes a Pont-style `beta` on
the binning timescale, inflates the binned errors by it, and records it in
the table metadata.

**The variability index** used to vet comparison stars compares each star's
observed scatter against its noise-model prediction; stars significantly
above the trend are dropped (`drop_reason = "variable"`). Note this cannot
catch a star saturated in *every* frame — clipped flux is flat — which is
why the saturation vet uses the night-max peak instead.
