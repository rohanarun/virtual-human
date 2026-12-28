# 3D anatomy: sources and licenses

The files `web/data/anatomy_male.bin.gz` and `web/data/anatomy_female.bin.gz`, and the copies inside `web/dist/`,
are adapted from the datasets below. **They are not covered by this repository's MIT license**; the licenses here apply.

## Male body

BodyParts3D, © The Database Center for Life Science, licensed under CC Attribution 4.0 International.

- License: https://dbarchive.biosciencedbc.jp/en/bodyparts3d/lic.html
- Paper: Mitsuhashi et al. (2009), Nucleic Acids Res. 37:D782, https://doi.org/10.1093/nar/gkn613
- Release 4.0, all structures except lung tissue, read from https://github.com/ashemag/human-atlas at `1c38bf3`
- Release 3.0, the five lung lobes, read from https://github.com/Kevin-Mattheus-Moerman/BodyParts3D at `2c83c69`.
  That mirror carries the license the data had when it was copied, CC Attribution-Share Alike 2.1 Japan. The database's
  current page licenses it as CC BY 4.0. If you redistribute the lung lobes and want to be strict, follow the older terms.

## Female body

Kristen Browne and Heidi Schlehlein, *3D Reference Organ Set for Female v1.5* (2023), Human Reference Atlas / HuBMAP,
licensed under CC Attribution 4.0 International. https://doi.org/10.48539/HBM352.BTSQ.586

- Built from the National Library of Medicine's Visible Human Female and, for the brain, the Allen Human Reference Atlas
- Read from https://github.com/ashemag/human-atlas at `e6743fa`

## Changes made here

Structures assigned to model tissues (`vh/anatomy/mapping.py`); surfaces simplified and stored on a 0.1 mm grid; duplicate
meshes, hair, fine eye parts, peritoneal folds, pregnancy structures and enlarged lymph-node models left out; specks under
1 mm removed; male muscles and vessels that broke through the skin moved under it; release 3.0 lung lobes shifted into
the release 4.0 body. The amounts are in `docs/validation_anatomy.md`.
