.. Most of the text is shared with the README and the installer read-me
   files, see release/sync_installer_readmes.py. The table of feature
   citations lives only here.

Citing and Credits
==================

.. include:: ../../readme.rst
   :start-after: SYNC-START: citing
   :end-before: Many features of Picasso are based on further publications

Many features of Picasso are based on further publications; please also cite the ones you use:

.. list-table::
   :widths: 40 30 30
   :header-rows: 1

   * - Feature
     - Citation
     - DOI
   * - Single-emitter Gaussian and experimental-PSF (cubic-spline) fitting. A port of Gpufit, see the `Gpufit license <https://github.com/jungmannlab/picasso/blob/master/LICENSES/Gpufit-LICENSE.txt>`__
     - Przybylski et al., Sci. Rep., 2017
     - `10.1038/s41598-017-15313-9 <https://doi.org/10.1038/s41598-017-15313-9>`__
   * - Experimental PSF (cubic-spline) fitting. The calibration follows the coefficient scheme of Gpuspline, see the `Gpuspline license <https://github.com/jungmannlab/picasso/blob/master/LICENSES/Gpuspline-LICENSE.txt>`__
     - Li et al., Nat. Methods, 2018; Babcock & Zhuang, Sci. Rep., 2017
     - `10.1038/nmeth.4661 <https://doi.org/10.1038/nmeth.4661>`__, `10.1038/s41598-017-00622-w <https://doi.org/10.1038/s41598-017-00622-w>`__
   * - Multichannel (global) experimental-PSF fitting (globLoc)
     - Li et al., Nat. Commun., 2022
     - `10.1038/s41467-022-30719-4 <https://doi.org/10.1038/s41467-022-30719-4>`__
   * - 3D fitting via astigmatism
     - Huang et al., Science, 2008
     - `10.1126/science.1153529 <https://www.science.org/doi/10.1126/science.1153529>`__
   * - Magnification factor of z (refractive-index mismatch, ``Calculate...``)
     - Loginov et al., Optica, 2024; Lyakin et al., Opt. Spectrosc., 2017
     - `10.1364/OPTICA.520595 <https://doi.org/10.1364/OPTICA.520595>`__, `10.1134/S0030400X17090235 <https://doi.org/10.1134/S0030400X17090235>`__
   * - B-spline wavelet spot identification
     - Izeddin et al., Opt. Express, 2012
     - `10.1364/OE.20.002081 <https://doi.org/10.1364/OE.20.002081>`__
   * - Multi-emitter fitting (3D-DAOSTORM). A port of storm-analysis, see the `storm-analysis license <https://github.com/jungmannlab/picasso/blob/master/LICENSES/storm-analysis-LICENSE.txt>`__; its spline PSF is implemented from the paper
     - Babcock et al., Opt. Nanoscopy, 2012; Babcock & Zhuang, Sci. Rep., 2017
     - `10.1186/2192-2853-1-6 <https://doi.org/10.1186/2192-2853-1-6>`__, `10.1038/s41598-017-00622-w <https://doi.org/10.1038/s41598-017-00622-w>`__
   * - Phasor localization (pSMLM); its localization precision is Picasso's estimate
     - Martens et al., J. Chem. Phys., 2018
     - `10.1063/1.5005899 <https://doi.org/10.1063/1.5005899>`__
   * - Vectorial PSF fitting with the VectorFit library
     - Droste et al., Optica, 2025
     - `10.1364/OPTICA.560721 <https://doi.org/10.1364/OPTICA.560721>`__
   * - sCMOS pixel-dependent noise modeling
     - Huang et al., Nat. Methods, 2013
     - `10.1038/nmeth.2488 <https://doi.org/10.1038/nmeth.2488>`__
   * - NeNA
     - Endesfelder et al., Histochem. Cell Biol., 2014
     - `10.1007/s00418-014-1192-3 <https://doi.org/10.1007/s00418-014-1192-3>`__
   * - FRC
     - Nieuwenhuizen et al., Nat. Methods, 2013
     - `10.1038/nmeth.2448 <https://doi.org/10.1038/nmeth.2448>`__
   * - Decorrelation analysis
     - Descloux et al., Nat. Methods, 2019
     - `10.1038/s41592-019-0515-7 <https://doi.org/10.1038/s41592-019-0515-7>`__
   * - Bilinear rendering and pixel size for decorrelation analysis of SMLM data
     - Descloux et al., Commun. Biol., 2021
     - `10.1038/s42003-021-02086-1 <https://doi.org/10.1038/s42003-021-02086-1>`__
   * - Theoretical lateral localization precision (``lpx`` / ``lpy``, Gaussian least-squares)
     - Mortensen et al., Nat. Methods, 2010
     - `10.1038/nmeth.1447 <https://doi.org/10.1038/nmeth.1447>`__
   * - Theoretical axial localization precision (``lpz``, Gaussian)
     - Kowalewski et al., Nat. Commun., 2026
     - `10.1038/s41467-026-70198-5 <https://doi.org/10.1038/s41467-026-70198-5>`__
   * - Theoretical lateral localization precision of overlapping emitters (``lpx`` / ``lpy``, multi-emitter fitting)
     - Huang et al., Biomed. Opt. Express, 2011
     - `10.1364/BOE.2.001377 <https://doi.org/10.1364/BOE.2.001377>`__
   * - Quad-tree adaptive histogram rendering
     - Baddeley et al., Microsc. Microanal., 2010
     - `10.1017/S143192760999122X <https://doi.org/10.1017/S143192760999122X>`__
   * - RCC undrifting
     - Wang et al., Opt. Express, 2014
     - `10.1364/OE.22.015982 <https://doi.org/10.1364/OE.22.015982>`__
   * - AIM undrifting. Adapted from the authors' code, see the `AIM license <https://github.com/jungmannlab/picasso/blob/master/LICENSES/AIM-LICENSE.txt>`__
     - Ma et al., Sci. Adv., 2024
     - `10.1126/sciadv.adm7765 <https://www.science.org/doi/10.1126/sciadv.adm7765>`__
   * - SMLM clusterer
     - Schlichthaerle et al., Nat. Commun., 2021; Reinhardt et al., Nature, 2023
     - `10.1038/s41467-021-22606-1 <https://doi.org/10.1038/s41467-021-22606-1>`__, `10.1038/s41586-023-05925-9 <https://doi.org/10.1038/s41586-023-05925-9>`__
   * - DBSCAN
     - Ester et al., KDD, 1996 (Vol. 96, No. 34, pp. 226-231)
     - -
   * - Anisotropic DBSCAN (inspired by)
     - Lörzing et al., J. Phys. Chem. B, 2024
     - `10.1021/acs.jpcb.4c02030 <https://doi.org/10.1021/acs.jpcb.4c02030>`__
   * - HDBSCAN
     - Campello et al., PAKDD, 2013
     - `10.1007/978-3-642-37456-2_14 <https://doi.org/10.1007/978-3-642-37456-2_14>`__
   * - RESI
     - Reinhardt et al., Nature, 2023
     - `10.1038/s41586-023-05925-9 <https://doi.org/10.1038/s41586-023-05925-9>`__
   * - Nanotron
     - Auer et al., Bioinformatics, 2020
     - `10.1093/bioinformatics/btaa154 <https://doi.org/10.1093/bioinformatics/btaa154>`__
   * - Picasso Server
     - Strauss, Commun. Biol., 2022
     - `10.1038/s42003-022-03909-5 <https://doi.org/10.1038/s42003-022-03909-5>`__
   * - SPINNA
     - Masullo et al., Nat. Commun., 2025
     - `10.1038/s41467-025-59500-z <https://doi.org/10.1038/s41467-025-59500-z>`__
   * - SPINNA for labeling efficiency (LE) fitting
     - Hellmeier et al., Nat. Methods, 2024
     - `10.1038/s41592-024-02242-5 <https://doi.org/10.1038/s41592-024-02242-5>`__
   * - G5M
     - Kowalewski et al., Nat. Commun., 2026
     - `10.1038/s41467-026-70198-5 <https://doi.org/10.1038/s41467-026-70198-5>`__
   * - Coordinate-based colocalization (CBC)
     - Malkusch et al., Histochem. Cell Biol., 2012
     - `10.1007/s00418-011-0880-5 <https://doi.org/10.1007/s00418-011-0880-5>`__
   * - Ripley's K and H functions
     - Ripley, J. R. Stat. Soc. B, 1977
     - `10.1111/j.2517-6161.1977.tb01615.x <https://doi.org/10.1111/j.2517-6161.1977.tb01615.x>`__
   * - Two-channel (cross) Ripley's H and radial distribution functions
     - Lotwick and Silverman, J. R. Stat. Soc. B, 1982
     - `10.1111/j.2517-6161.1982.tb01221.x <https://doi.org/10.1111/j.2517-6161.1982.tb01221.x>`__
   * - Distances to the k-th nearest neighbors for random positions
     - Thompson, Ecology, 1956
     - `10.2307/1933159 <https://doi.org/10.2307/1933159>`__
   * - Edge-corrected (Kaplan-Meier) nearest neighbor distance distributions
     - Baddeley and Gill, Ann. Stat., 1997
     - `10.1214/aos/1034276629 <https://doi.org/10.1214/aos/1034276629>`__
   * - Signal-to-background ratio, localization drop and destroyed docking sites (dye performance)
     - Steen et al., Nat. Methods, 2024
     - `10.1038/s41592-024-02374-8 <https://doi.org/10.1038/s41592-024-02374-8>`__
   * - Stitching tiles (global tile positions, inspired by)
     - Preibisch et al., Bioinformatics, 2009
     - `10.1093/bioinformatics/btp184 <https://doi.org/10.1093/bioinformatics/btp184>`__
   * - Single-particle tracking (nearest-neighbor tracking, jump distance and MSD analysis)
     - Martens et al., Front. Bioinform., 2022
     - `10.3389/fbinf.2021.817254 <https://doi.org/10.3389/fbinf.2021.817254>`__

.. include:: ../../readme.rst
   :start-after: SYNC-START: contributions
   :end-before: SYNC-END: contributions

.. include:: ../../readme.rst
   :start-after: SYNC-START: credits
   :end-before: SYNC-END: credits
