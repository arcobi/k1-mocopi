# Source Attribution & Licenses

- **UFO-FB learner:** Upstream [Roboparty/UFO](https://github.com/Roboparty/UFO) (`0b89378`), CC BY-NC 4.0, preserved unmodified under `vendor/ufo/`.
- **Mocopi UDP protocol:** The bounded TLV decoder follows the wire format documented in [seagetch/mcp-receiver](https://github.com/seagetch/mcp-receiver) (MIT, copyright (c) 2022 seagetch).
- **Robot descriptions and meshes:** [BoosterRobotics/booster_assets](https://github.com/BoosterRobotics/booster_assets) (`BSD-3-Clause`), fetched via `scripts/setup_assets.py` at the pinned revision in `manifests/controller-assets.json`.
- **Motion corpora:** Acquisition scripts download public non-commercial datasets directly from their original sources:
  - [KIT Motion-Language](https://motion-annotation.humanoids.kit.edu/dataset/) (including EKUT and CMU subsets; see `licenses/kit_motion_language/`)
  - [Bandai Namco Research Motion Dataset 1 & 2](https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset) (CC BY-NC 4.0)
  - [Ubisoft LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (CC BY-NC-ND 4.0; keep adapted LAFAN1 motion data private per upstream terms, see `licenses/lafan1/`)

No raw or adapted human motion-capture data is redistributed in this repository.
