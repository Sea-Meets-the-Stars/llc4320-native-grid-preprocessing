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
  - name: J. Xavier Prochaska
    orcid: 0000-0002-7738-6875
    affiliation: 1
  - name: Peter Cornillon
    orcid: 0000-0002-7296-3282
    affiliation: 2
  - name: Jake Tallman
    orcid: 0000-0000-0000-0000
    affiliation: 3
affiliations:
  - name: University of California, Santa Cruz, United States
    index: 1
  - name: Graduate School of Oceanography, University of Rhode Island, United States
    index: 2
  - name: University of California, Davis, United States
    index: 3
date: 15 December 2026
bibliography: paper.bib
---

<!-- Total length must be 750 to 1750 words. All six sections below are
     required by JOSS as of 2026. These comments are stripped when the PDF is
     built, so they can stay here while drafting.
     ORCIDs are placeholders except Prochaska's, which needs checking. -->

# Summary

<!-- ~200 words, for a non-specialist. What LLC4320 is, why it is hard to use,
     what this package produces. Two output products, global 2D maps where
     depth-resolved fields are reduced by a depth strategy, and single native
     tiles that keep the full 51-level column. -->

# Statement of need

<!-- ~300 words. An enumerated list of what is currently broken, not general
     motivation. Candidates: C-grid staggering and face topology, the
     square-before-interpolate artifact, inconsistent definitions of MLD and
     buoyancy across studies, the scale of a single global snapshot.
     Also say who the audience is. -->

# State of the field

<!-- ~250 words. Name real alternatives and say precisely how this differs.
     Candidates: xmitgcm, xgcm, ecco_v4_py, OceanSpy, seaduck, gcm-filters.
     JOSS asks for a clear "build vs contribute" justification. -->

# Software design

<!-- ~400 words. Trade-offs weighed and why they matter, not a module tour.
     Candidates: the three pipelines as a data-source abstraction with OSN as
     the open path, subsets so shared intermediates compute once, numerics
     ordered against artifacts, masking in physical km, the face chunking
     contract xgcm requires, YAML configs and run metadata, synthetic
     thirteen-face fixtures for credential-free testing. -->

# Research impact statement

<!-- ~200 words. Must be specific, not aspirational. JOSS treats this as a
     pre-review gate. Available evidence: the AGU 2026 presentation, the
     downstream front-finding and visualisation repositories as workflow
     integration, field sets already generated. Add a preprint when there is
     one, since published papers and preprints are the strongest signal. -->

# AI usage disclosure

Generative AI tools (Anthropic Claude, accessed through Claude Code) were used
throughout development: to draft and refactor implementation code, to scaffold
tests, to generate documentation pages, and to assist in drafting this
manuscript. Numerical conventions, validation strategy, the choice of
diagnostics and all scientific claims were determined by the authors. All
AI-assisted code was reviewed by the authors and is covered by the test suite
described above; all AI-assisted text was reviewed and edited by the authors,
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
