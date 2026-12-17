One-click installer for Windows
===============================

This is the one-click installer for Picasso on Windows. Please visit our Github repository (https://github.com/jungmannlab/picasso) for details.

The Picasso software is complemented by our Nature Protocols publication (https://doi.org/10.1038/nprot.2017.024).

A comprehensive documentation can be found here: https://picassosr.readthedocs.io/en/latest/

If something does not work, see the answers to common problems: https://picassosr.readthedocs.io/en/latest/faq.html

How to install
--------------

1. Download the latest release from the release page: https://github.com/jungmannlab/picasso/releases/
2. Open the downloaded exe file and follow the installation instructions.

Which edition? The standard edition runs on any PC. For GPU fitting on an NVIDIA graphics card, choose the CUDA12 edition. To find out whether your PC supports it, open a Command Prompt and run "nvidia-smi": the first lines show "CUDA Version", the highest CUDA version your NVIDIA driver supports.
- CUDA Version 12.0 or higher (including 13.x): the CUDA12 edition.
- CUDA Version below 12.0: update the NVIDIA driver (https://www.nvidia.com/drivers), or use the standard edition.
- "nvidia-smi" not found: no NVIDIA GPU or no NVIDIA driver; use the standard edition.
The CUDA12 edition brings its own CUDA runtime, so there is no need to install the CUDA toolkit. It also fits vectorial PSFs (VectorFit) on the GPU, which needs compute capability 6.0 or higher (Pascal or newer, e.g., GTX 10xx). See https://picassosr.readthedocs.io/en/latest/getting-started/installation.html#installation-check-cuda

[!] If installed in "Program Files", Render and Localize may not be available for non-administrator users. Therefore, we recommend installing Picasso outside of "Program Files". The current default location is C:\Picasso.
[!] Camera config and plugins belong in C:\Users\<your user name>\.picasso, not in the installation folder, see "Adding camera configuration and plugins" below.
[!] Windows Safety features and Windows Defender may ask multiple times for permission during the installation and download.

The installer adds the installation folder to the PATH, so Picasso's command line (e.g., "picasso localize", "picasso link"; see https://picassosr.readthedocs.io/en/latest/cmd.html) works in any Command Prompt or PowerShell window opened after installing. Uninstalling removes it from the PATH again.

How to update
-------------

When a new version is out, Picasso tells you about it (at most once a day). Click "Install Now" to download it, check it and install it; Picasso closes, the installer asks for administrator rights, installs the update into the same folder (keeping the selected modules) and Picasso opens again. Please close other Picasso programs and save your work first. Alternatively, download the new installer from the release page and run it; there is no need to uninstall the old version first. Exception: the "GPU" edition of versions before 1.0 is not replaced by the "CUDA12" edition, which installs beside it; uninstall "Picasso-GPU" (Windows Settings > Apps), or "picasso" in a terminal keeps running the old version. Settings, camera configuration and plugins in C:\Users\<your user name>\.picasso are kept either way.

Creating your own installer
---------------------------

You can create the exe file yourself by cloning our GitHub repo and running the script picasso/release/one_click_windows_gui/create_installer_windows.bat from the Command Prompt. Note that you must have conda installed on your computer.

There are two editions of the installer:
- create_installer_windows.bat builds the standard (CPU) installer (Picasso-Windows-64bit-<version>.exe, installs to C:\Picasso).
- create_installer_windows_cuda12.bat builds the CUDA12 edition (Picasso-Windows-64bit-CUDA12-<version>.exe, installs to C:\Picasso-CUDA12). It additionally bundles the CUDA 12 runtime (numba-cuda[cu12]) so GPU-accelerated (numba.cuda) code can run, and VectorFit's GPU build instead of its CPU build, so vectorial PSF fitting can run on the GPU too ("vectorfit-gpu", on GPUs of compute capability 6.0 or higher). It requires an NVIDIA (CUDA-capable) GPU with a driver of version 525 or newer and produces a noticeably larger installer.

The editions install to separate folders and can coexist. GPU rendering in Picasso: Render (via wgpu, any graphics card) is included in both editions; the CUDA12 edition is only needed for CUDA-accelerated fitting.

Both scripts write the installer, and a zip of it with this readme, to release\one_click_windows_gui\Output. They can run at the same time, e.g., in separate Command Prompts.

Adding camera configuration and plugins
---------------------------------------

Since version 0.11, both the camera configuration and plugins live in your Picasso user folder, C:\Users\<your user name>\.picasso. This is the same folder that already holds settings.yaml and the log file, and it is the same for every installation type (one-click installer, PyPI, conda, source). Because it sits outside the installation folder, it survives updating or uninstalling Picasso, it is writable without administrator rights, and it is shared by both editions (standard and CUDA12).

Camera configuration is essential for correct photon conversion and thus correct localization precision calculation. Put your config file at C:\Users\<your user name>\.picasso\config.yaml. The file is never created for you - you have to create it yourself. The quickest way to get there is to open Picasso: Localize and select File > "Open camera config file location", which opens the folder in Explorer (creating it if needed) or reveals wherever a config already in use actually lives. To start from a template, copy config_template.yaml (bundled inside the picasso package, next to __init__.py) into that folder and rename it to config.yaml. For more details, see documentation: https://picassosr.readthedocs.io/en/latest/localize/camera.html#localize-camera-config

Older versions read config.yaml from the installation folder (C:\Picasso\_internal\picasso). *That still works*: if no config.yaml exists in the user folder, Picasso falls back to the in-package file and reads it in place, so an existing setup keeps working. When both are present, the one in .picasso wins.

Plugins go in C:\Users\<your user name>\.picasso\plugins, which is created automatically the first time you run any Picasso app. Open it from any Picasso app via Plugins > "Open plugins folder...". A plugin file copied in by hand is found but not enabled: review it and tick its "Enabled" checkbox under Plugins > "Browse online plugins...", which is also where you can install hash-verified plugins from our online registry. The same can be done without a GUI using the "picasso plugins" command. For more details on how to create and manage plugins, see documentation: https://picassosr.readthedocs.io/en/latest/plugins.html

Changelog
---------
To see all changes introduced across releases, see: https://github.com/jungmannlab/picasso/blob/master/changelog.md

.. SYNC-START: contributions

Authors and license
-------------------

Picasso is developed by the Jungmann Lab (https://jungmannlab.org) at the Max Planck Institute of Biochemistry. Its main authors are Rafal Kowalewski, Maximilian Strauss, Joerg Schnitzbauer with contributions from many others (https://github.com/jungmannlab/picasso/graphs/contributors).

Picasso is free software under the MIT license (https://github.com/jungmannlab/picasso/blob/master/LICENSE.txt). Copyright (c) 2016-2026 Jungmann Lab, Max Planck Institute of Biochemistry.

.. SYNC-END: contributions

.. SYNC-START: citing

Citing Picasso
--------------

If you use Picasso in your research, please cite our Nature Protocols publication describing the software.

J. Schnitzbauer*, M.T. Strauss*, T. Schlichthaerle, F. Schueder, R. Jungmann
Super-Resolution Microscopy with DNA-PAINT
Nature Protocols (2017). 12: 1198-1228 DOI: 10.1038/nprot.2017.024 (https://doi.org/10.1038/nprot.2017.024)


Many features of Picasso are based on further publications; please also cite the ones you use. They are listed in the documentation (https://picassosr.readthedocs.io/en/latest/getting-started/citing.html).

.. SYNC-END: citing

.. SYNC-START: credits

Credits
-------

-  Design icon based on "Hexagon" by Creative Stall from the Noun Project
-  Simulate icon based on "Microchip" by Futishia from the Noun Project
-  Localize icon based on "Mountains" by MONTANA RUCOBO from the Noun Project
-  Filter icon based on "Funnel" by José Campos from the Noun Project
-  Render icon based on "Paint Palette" by Vectors Market from the Noun Project
-  Average icon based on "Layers" by Creative Stall from the Noun Project
-  Server icon based on "Database" by Nimal Raj from the Noun Project
-  SPINNA icon based on "Spinner" by Viktor Ostrovsky from the Noun Project
-  The Noun Project icons above are used under the CC BY 3.0 (https://creativecommons.org/licenses/by/3.0/) license.
-  Toolbar and menu icons from Lucide (https://lucide.dev) (ISC license). License can be found here (https://github.com/jungmannlab/picasso/blob/master/LICENSES/Lucide-LICENSE.txt).

.. SYNC-END: credits

Third-party licenses
--------------------

The installer bundles Python, Qt (PyQt6) and many other open-source libraries. Their licenses and copyright notices are collected in THIRD-PARTY-LICENSES.txt, in the installation folder (C:\Picasso, or C:\Picasso-CUDA12 for the CUDA12 edition).
