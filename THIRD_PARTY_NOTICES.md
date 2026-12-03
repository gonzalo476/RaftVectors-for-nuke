# Third-party notices

## RAFT

RaftVectors runs the RAFT optical-flow network. `tools/export_raft.py` imports the original
RAFT modules from a clone of the repository (downloaded into `third_party/`, not committed). The
`.pt` model files in the release zip are TorchScript exports of the original pretrained checkpoints.

- Project: https://github.com/princeton-vl/RAFT
- Paper: Zachary Teed and Jia Deng, *RAFT: Recurrent All-Pairs Field Transforms for Optical
  Flow*, ECCV 2020.
- License: BSD 3-Clause, reproduced below and shipped as `LICENSE_RAFT.txt` in every release.

```
BSD 3-Clause License

Copyright (c) 2020, princeton-vl
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Nuke, DDImage and LibTorch

The plugin links at runtime against `DDImage.dll` and the LibTorch/CUDA DLLs that ship with
Foundry's Nuke 17.1. None of them, nor any Nuke NDK header, are included in this repository or
in the release zip. Headers and import libraries for LibTorch are taken at build time from the
`torch==2.7.1+cu128` pip wheel (BSD-style license, https://github.com/pytorch/pytorch).

`cmake/FindNuke.cmake` is part of this project (MIT).
