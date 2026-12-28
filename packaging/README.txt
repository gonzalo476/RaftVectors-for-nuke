RaftVectors {VERSION}  -  RAFT smart vectors on the GPU for Nuke {NUKE}
==========================================================================

Generates the smartvector_fKK_v01 layers (VectorDistort compatible) with the
RAFT optical-flow network (Teed & Deng, ECCV 2020) on the GPU. Tiles are sized
automatically from the free VRAM, so renders do not freeze.

(Spanish version: LEEME.txt)


REQUIREMENTS
------------
  * Windows 10 / 11, 64-bit.
  * Nuke {NUKE} (tested on {TESTED_ON}). Other Nuke versions do NOT work: the
    plugin is built against Nuke {NUKE}'s DDImage and LibTorch. Each Nuke
    version has its own RaftVectors download.
  * NVIDIA GPU with CUDA:
      - {GPUS}, RTX A-series: recommended (fp16).
      - GTX 10xx / 16xx: runs in fp32 (slower, chosen automatically).
{GPU_NOTE_EN}
      - AMD, Intel or Mac: NOT supported.
  * NVIDIA driver with CUDA {CUDA} or newer (driver {DRIVER} or newer).
    The node panel shows the driver's CUDA version.
  * VRAM: 4 GB minimum, 8 GB or more recommended. With little VRAM the node
    uses smaller tiles (slower, same result).

No CUDA, Python or PyTorch installation is needed: the plugin uses the
libraries that ship with Nuke.


INSTALLATION
------------
  Easiest: use RaftVectors-<version>-nuke{NUKE}-win64-setup.exe from the same
  release instead of this zip. It installs for all users into
  C:\Program Files\Common Files\Nuke\{NUKE}\plugins\RaftVectors and needs no
  .nuke configuration. This zip is for per-user / manual / studio installs:

  1. Unzip this archive anywhere.
  2. Double-click install.bat
     - Copies the RaftVectors folder to  %USERPROFILE%\.nuke\RaftVectors
     - Adds  nuke.pluginAddPath("./RaftVectors")  to your .nuke\init.py
       (creates it if missing; the rest of your init.py is not touched).
  3. Start Nuke:  Tab > RaftVectors  or  Nodes menu > Filter > RaftVectors.

  If Nuke was open, restart it to load the new version.

  Manual / studio install: copy the RaftVectors folder anywhere and add it
  to NUKE_PATH or with nuke.pluginAddPath("<folder>").

  Uninstall: double-click uninstall.bat.

  IMPORTANT - paths with accents: Nuke cannot load plugins from folders
  with accents, ñ or other non-ASCII characters (a Nuke limitation; it fails
  before loading any plugin). If your Windows user name has accents
  (C:\Users\José), the installer warns you: copy the RaftVectors folder to
  C:\NukePlugins\RaftVectors and set the environment variable
  NUKE_PATH=C:\NukePlugins\RaftVectors.


QUICK START
-----------
  Read (plate) -> RaftVectors -> Write (EXR, 16-bit half, channels "all")
  VectorDistort:  "vectors" input = pre-rendered vectors,  "src" = plate.

  * model: sintel for people/cloth, things for general use.
  * process scale 0.5 (default): fast and stable. 1.0 = more detail;
    automatic tiling keeps it inside the VRAM.
  * max frame distance: raise it (and VectorDistort's "frame distance") for
    long warps with less drift.
  * matte: to ignore an object that passes in front, connect its animated
    matte to the "Matte" input and choose "Matte Alpha" (white = ignored).
    Raise "matte dilation" if the matte does not cover the whole object.
  * Always pre-render the vectors to EXR before using them.


TROUBLESHOOTING
---------------
  "RaftVectors needs a CUDA GPU: NVIDIA driver too old" -> update the driver.
  "RaftVectors needs a CUDA GPU: no NVIDIA CUDA GPU found" -> not an NVIDIA GPU.
  "model file not found"  -> the models folder must sit next to RaftVectors.dll.
  "Out of GPU memory"     -> lower process scale, or turn off auto tile size
                             and lower max tile size; close other GPU apps.
  The node does not show  -> check that .nuke\init.py has the pluginAddPath
                             line, that this is Nuke {NUKE}, and that the path
                             has no accents.


LICENSES
--------
RaftVectors: MIT License, see LICENSE.txt.
RAFT (network design and weights): Copyright (c) 2020, princeton-vl,
BSD 3-Clause, see LICENSE_RAFT.txt. The .pt models are TorchScript exports of
the original princeton-vl checkpoints (raft-things, raft-sintel, raft-kitti,
raft-chairs).
