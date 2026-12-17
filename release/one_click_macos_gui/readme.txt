One-click installer for macOS
=============================

This is the one-click installer for Picasso on macOS. Please visit our Github repository (https://github.com/jungmannlab/picasso) for details.

The Picasso software is complemented by our Nature Protocols publication (https://doi.org/10.1038/nprot.2017.024).

A comprehensive documentation can be found here: https://picassosr.readthedocs.io/en/latest/

If something does not work, see the answers to common problems: https://picassosr.readthedocs.io/en/latest/faq.html

How to install
--------------

1. Download the latest release from the release page: https://github.com/jungmannlab/picasso/releases/
2. Open the downloaded dmg file and drag the "picasso" icon to your Applications folder first.
3. Repeat the same for all other icons with separate Picasso modules (Localize, Render, etc) that you wish to use.
4. Note: The main picasso app must remain in the Applications folder, the shortcuts for the other modules can be moved to the desktop or elsewhere if desired.

[!] Picasso is distributed without an Apple Developer ID. macOS may therefore refuse to open the installer, warning that it cannot check it for malicious software. If this happens, click the "?" button in the warning dialog and follow the instructions to open Picasso anyway. This needs to be repeated for both the main "picasso" app and each individual module you use (e.g., Picasso Render). For more details, see: https://support.apple.com/en-gb/guide/mac-help/mh40616/mac

Alternatively, you can create the dmg file yourself by cloning our GitHub repo and running the bash script picasso/release/one_click_macos_gui/create_macos_dmg.sh from the Terminal. Note that you must have conda installed on your computer.

Using Picasso from the Terminal
-------------------------------

The installer also includes Picasso's command line (e.g., "picasso localize", "picasso link"; see https://picassosr.readthedocs.io/en/latest/cmd.html), but it does not put the "picasso" command on the PATH. To add it, run once in the Terminal (asks for your password):

    sudo mkdir -p /usr/local/bin
    sudo ln -sf /Applications/Picasso.app/Contents/MacOS/picasso /usr/local/bin/picasso

and open a new Terminal window. The link points into Picasso.app, so it keeps working after updates; "sudo rm /usr/local/bin/picasso" removes it. Without the link, call /Applications/Picasso.app/Contents/MacOS/picasso instead of "picasso".

How to update
-------------

When a new version is out, Picasso tells you about it (at most once a day). Click "Install Now" to download it, check it and install it; Picasso closes, replaces Picasso.app and the module apps in the same folder (e.g., Picasso Render) and opens again. Please close other Picasso programs and save your work first. If the apps cannot be replaced, e.g., without the rights to change the Applications folder, the disk image opens so that you can drag the apps to Applications as on the first installation. Settings, camera configuration and plugins in ~/.picasso are kept either way.

Adding camera configuration and plugins
---------------------------------------

Since version 0.11, both the camera configuration and plugins live in your Picasso user folder, ~/.picasso (that is, /Users/<your user name>/.picasso). This is the same folder that already holds settings.yaml and the log file, and it is the same for every installation type (one-click installer, PyPI, conda, source). Because it sits outside the app bundle, it survives updating or removing Picasso, and you no longer need "Show Package Contents" to get to it.

Camera configuration is essential for correct photon conversion and thus correct localization precision calculation. Put your config file at ~/.picasso/config.yaml. The file is never created for you - you have to create it yourself. The quickest way to get there is to open Picasso: Localize and select File > "Open camera config file location", which opens the folder in Finder (creating it if needed) or reveals wherever a config already in use actually lives. To start from a template, copy config_template.yaml (bundled inside the picasso package, next to __init__.py) into ~/.picasso and rename it to config.yaml. For more details, see documentation: https://picassosr.readthedocs.io/en/latest/localize/camera.html#localize-camera-config

Older versions read config.yaml from inside the app bundle (Contents/Frameworks/picasso). *That still works*: if no ~/.picasso/config.yaml exists, Picasso falls back to the in-bundle file and reads it in place, so an existing setup keeps working. When both are present, ~/.picasso/config.yaml wins.

Plugins go in ~/.picasso/plugins, which is created automatically the first time you run any Picasso app. Open it from any Picasso app via Plugins > "Open plugins folder...". A plugin file copied in by hand is found but not enabled: review it and tick its "Enabled" checkbox under Plugins > "Browse online plugins...", which is also where you can install hash-verified plugins from our online registry. The same can be done without a GUI using the "picasso plugins" command. For more details on how to create and manage plugins, see documentation: https://picassosr.readthedocs.io/en/latest/plugins.html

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

The installer bundles Python, Qt (PyQt6) and many other open-source libraries. Their licenses and copyright notices are collected in THIRD-PARTY-LICENSES.txt, on the disk image and inside Picasso.app (Contents/Resources/THIRD-PARTY-LICENSES.txt).
