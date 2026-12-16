---
title: 'dbof: Native-grid preprocessing of LLC4320 model output into analysis-ready fields'
tags:
  - physical oceanography
  - high resolution
  - MITgcm
  - LLC4320
  - Python
  - Dask
  - Zarr
authors:
  - name: Lauren Hoffman
    orcid: 0000-0002-9563-8925
    corresponding: true
    affiliation: 1
  - name: Jake Tallman
    orcid: 0000-0000-0000-0000
    affiliation: 2
  - name: J. Xavier Prochaska
    orcid: 0000-0002-7738-6875
    affiliation: 1
  - name: Maike Sonnewald
    orcid: 0000-0002-5136-9604
    affiliation: 2
  - name: Peter Cornillon
    orcid: 0000-0002-7296-3282
    affiliation: 3
affiliations:
  - name: University of California, Santa Cruz, United States
    index: 1
  - name: University of California, Davis, United States
    index: 2
  - name: Graduate School of Oceanography, University of Rhode Island, United States
    index: 3
date: 15 December 2026
bibliography: paper.bib
---

<!-- TODO: Jake ORCID ID. -->
<!-- Total length must be 750 to 1750 words. -->

# Summary

LLC4320 is a high-resolution global ocean and sea-ice simulation run with the
MIT General Circulation Model (MITgcm) at 1/48 degree, or roughly 2 km,
spacing. That spacing makes it useful for studying fine-scale features such as
fronts, filaments, and internal waves. It is also difficult to work with, both
because of its size, roughly 2.5 petabytes, and because many of the 
physically interesting quantities are not stored and must be derived on the
model's native curvilinear grid.

`dbof` computes a defined set of physical fields from raw LLC4320 output and
writes them as one of three products: global maps, tiles, and cutouts.
Global maps stitch all thirteen faces into full 2D arrays at a chosen depth, 
meaning the surface, a fixed level, the mixed layer depth, or a thickness-weighted 
mean over the mixed layer. Tiles instead return a single 720 by 720 block spanning 
the full water column. Cutouts are patches of fixed physical size drawn from the global maps 
and downsampled to a common pixel size, with centers sampled preferentially in dynamically
active regions, which makes them directly usable as machine learning training data. The
native grid geometry is preserved throughout, with no interpolation to a
regular latitude longitude grid. All three products are built lazily with xarray
and Dask and written to Zarr.

# Statement of need

A researcher working with LLC4320 confronts two main obstacles 
before any science begins: the native grid and the sheer amount of data.

LLC4320 is discretized on an Arakawa C-grid in lat-lon-cap (LLC) form, meaning
thirteen curvilinear faces that do not all share a common orientation. Tracers sit
at cell centers while velocity components sit on cell edges (u on the west and v on the south), 
defined within the native grid where six of the thirteen faces are rotated ninety degrees relative
to east and north. Assembling a global field therefore cannot treat rotation as a change of
components alone, because rotation also changes where each component sits on the cell. 
The same care must be taken into account for any calculus on the native fields. 
The correct ordering of differencing, squaring, 
rotating, and interpolating differs between tracer and vector quantities. At the high resolution
of the model those choices are not merely cosmetic. For example, interpolating a gradient
before squaring cancels the signal at local extrema and leaves a non-physical checkerboard pattern
that is only obvious at fine scales.

The second obstacle is size. The simulation produced roughly 2.5 petabytes of output, 
and a single global snapshot spanning all depth levels is prohibitive to hold in memory, let 
alone to use to carry out secondary calculations. 

`dbof` addresses both issues so that physical oceanographers who want frontal, kinematic, 
and mixing diagnostics and machine learning researchers who want a state-of-the-art simulation as 
training data can use LLC4320 output without reimplementing C-grid calculus or becoming grid experts.



# State of the field

The components for this work exist and are widely used, but they each provide only a piece of the puzzle. 

`xgcm` [@xgcm] provides grid-aware differencing and interpolation, including exchange across
face boundaries. It doesn't include topology for specific models, so the connectivity of the 
thirteen faces of LLC must be supplied by the user. It also doesn't perform rotation into 
geographic coordinates. Both omissions are deliberate, since xgcm aims to avoid 
assumptions about any particular model's grid. 

`xmitgcm` [@xmitgcm] reads MITgcm [@Marshall1997] output and assembles the
thirteen faces into a rectangular array, applying the rotation and shift needed
to place each velocity component correctly on the global grid, and discarding
the Arctic cap in the process. The components remain in the model's own basis
rather than geographic coordinates. Since the purpose is reading MITgcm output
into xarray, it is by design that `xmitgcm` doesn't compute any physical
fields.

`ecco_v4_py` [@eccov4py] is a Python library for loading, analyzing and plotting fields of
the ECCO Version 4 Ocean and Sea-Ice State Estimate. It supplies the face connectivity
and rotates the velocity components to geographic east and north. It is the closest of the three to this work, 
but it is built around the far coarser ECCO v4 state estimate, so its computed fields are large-scale
transport and budget quantities [@Forget2015] rather than those descriptive of
small-scale features, and adding these diagnostics for a 1/48 degree
simulation would mean a second package living inside it. The ECCO v4 Python tutorials [@ECCOtutorial] 
document the correct order of operations
for gradients, vorticity, and curl on the native grid, including when to interpolate and when to 
rotate. The examples, however, are limited to prose and notebook cells rather than callable functions.

Contributing to any of these packages would mean changing their scope.
In contrast, `dbof` implements the full chain into a pipeline with 
a defined output, producing calculated fields as 2D global maps, 3D tiles, or 2D cutouts.
`dbof` depends on `xgcm` and `xmitgcm` and adds the calculation of physical fields in geographic
components on the native grid. 

Three more published packages work with the same simulations from a different
angle. `OceanSpy` [@Almansi2019] extracts oceanographic objects such as
sections, moorings and survey lines from MITgcm output, `seaduck` [@Jiang2023]
interpolates model fields to arbitrary points and integrates Lagrangian
trajectories, and `gcm-filters` [@Loose2022] performs grid-aware spatial
filtering. The first two sample a simulation at chosen locations where `dbof`
produces complete fields, and the third is complementary rather than
overlapping.


# Software design

`dbof` is designed to make it straightforward to generate a suite of computed
fields from a very large dataset, and three design decisions follow from that.
The first is that every computed field is co-located at cell centers, with
vector components already rotated to east and north, so that fields can be
compared with one another on a consistent geographic footing, cut into patches,
or set beside satellite observations downstream. The second is that no global 
three-dimensional array is ever materialized. During computation, fields are grouped into subsets so
that shared intermediates such as density and the mixed layer depth compute
once per run, depth-resolved quantities are reduced to a single layer for
global maps, and the full water column is kept only for tiles, which are small
enough to hold. The third, easy and reproducible generation, is served by specifying
runs entirely in YAML and writing the settings used alongside the output,
so a dataset carries the means of regenerating it. That file also selects the
data source from three pipelines, a public store requiring no credentials
(`OSN`), a hybrid drawing core variables from that store and surface forcing
from a mirrored copy (`SURF`), and a full-depth mirror (`DEPTH`). The same
calculations run whichever source is chosen, and because the public store
covers the surface variables, the global surface products can be reproduced by
anyone. The grid handling assumes a lat-lon-cap configuration, with resolution set by
constants currently fixed for LLC4320, while the field calculations assume only
an Arakawa C-grid.

# Research impact statement

`dbof` is the data processing layer for an ongoing program of work on understanding how
fine-scale ocean structure plays a role in upper ocean heat content. Three existing repositories
depend on it directly. A front-detection package uses the global fields to identify fronts
that exist along buoyancy gradients via a thresholding algorithm and co-locates those fronts 
with the other calculated physical fields. A clustering package applies unsupervised 
machine learning methods to group those fronts based on their physical characteristics. A 
visualization tool renders the generated products for interactive inspection. The approach and 
generated fields were presented at the AGU26 Annual Meeting [@Tallman2026AGU].

<!--  #TODO: Jake, is the clustering repo public? -->

The package is not specific to the authors' research. Anyone wanting physically
consistent fields from LLC4320 on its native grid can use it, whether for fine-scale 
dynamics, comparison between model configurations, or as a source of machine learning training data, 
and the `OSN` pipeline makes the global surface products reachable without credentials. 

<!--  #TODO: should we claim this last bit or not.. don't want to overload users accessing Spencer's data without asking him -->

# AI usage disclosure

Generative AI tools (Anthropic Claude, accessed through Claude Code) were used
throughout development: to draft and refactor implementation code, to scaffold
tests, to generate documentation pages, and to assist in drafting this
manuscript. Numerical conventions, validation strategy, the choice of
diagnostics and all scientific claims were determined by the authors. All
AI-assisted code was reviewed by the authors and is covered by the package's test suite; all AI-assisted text was reviewed and edited by the authors,
who take responsibility for its accuracy.

# Acknowledgements

We thank Spencer Jones for archiving and publicly serving the LLC4320 surface
output used by the `OSN` pipeline, and the MITgcm and ECCO teams for the
simulation and for reference implementations of several diagnostics.

This work was supported by the National Science Foundation under award
2425905, "Collaborative Research: CAIG: Leveraging AI to Observe and Predict
the Drivers of Mixed Layer Heat Inventory Variability". Computing resources 
were provided by the National Research Platform.

# References
