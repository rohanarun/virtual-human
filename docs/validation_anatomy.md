# Validation: 3D anatomy

Measured on the files the browser loads. Regenerate with `python scripts/validate_anatomy.py`.

The meshes come from published whole-body anatomy datasets, and nothing was scaled or
adjusted to match the reference volumes below. One person's organs are not expected
to equal the population reference; the table shows how far this body is from it.

## What is drawn

| | Male | Female |
|---|---|---|
| Source | BodyParts3D 4.0 (lung lobes from 3.0) | Human Reference Atlas, 3D Reference Organ Set for Female v1.5 |
| Structures | 2,197 (2,196 closed) | 799 (393 closed) |
| Triangles | 939,629 | 562,451 |
| Height of the scan | 171.9 cm | 166.6 cm |

## Organ volumes against ICRP 89

ICRP 89 reference masses (the ones `vh.body` uses) divided by tissue density. "At reference
height" scales the scan uniformly to the ICRP height, as the viewer does.

**Male**

| Tissue | Mesh, mL | At reference height, mL | ICRP 89, mL | Ratio |
|---|---|---|---|---|
| liver | 1,440 | 1,544 | 1,714 | 0.90 |
| kidney | 208 | 223 | 295 | 0.76 |
| spleen | 112 | 121 | 142 | 0.85 |
| pancreas | 64 | 69 | 133 | 0.52 |
| brain | 1,547 | 1,659 | 1,394 | 1.19 |
| heart | 256 | 274 | 314 | 0.87 |
| muscle | 18,789 | 20,152 | 27,619 | 0.73 |
| bone | 5,595 | 6,001 | 8,077 | 0.74 |
| skin | 3,424 | 3,673 | 3,028 | 1.21 |

**Female** (only the organs this scan outlines completely; its surfaces are open, so these are
enclosed volumes. Her pancreas is too open to measure.)

| Tissue | Mesh, mL | At reference height, mL | ICRP 89, mL | Ratio |
|---|---|---|---|---|
| brain | 1,540 | 1,441 | 1,250 | 1.15 |
| liver | 2,134 | 1,998 | 1,333 | 1.50 |
| kidney | 435 | 407 | 262 | 1.55 |
| spleen | 190 | 177 | 123 | 1.45 |

Not compared: lungs (the male mesh encloses 3,245 mL including air, while ICRP gives tissue mass)
and gut (the meshes include contents, while ICRP gives wall mass).

## Are the parts in the right place?

- **Lung lobes.** BodyParts3D 4.0 has no lung tissue, so the five lobes come from release 3.0, shifted by the average
  offset of 40 rib-cage bones found in both. Predicting each bone from the others misses by 4.46 mm (RMS; worst 8.77 mm).
- **Independent check.** Each named segmental airway, artery and vein of release 4.0 belongs in a known lobe.
  **257 of 279** lie mostly in the correct one, and 95 % of their points are inside a lung.
  These structures were not used for the placement. Misses: Lateral branch of right superior segmental artery; Left posterior segmental vein; Left superior segmental artery; Left superior segmental bronchial tree; Right lateral basal segmental bronchial tree; Right medial basal segmental bronchial tree; Right superior segmental bronchial tree; Superior branch of right superior segmental artery.
- **Liver.** 93 % of the points on the liver's own veins, portal branches and bile ducts lie inside its tissue.
- **Left and right.** Centres in cm, patient's left positive. Male: {'liver': -2.9, 'spleen': 8.7, 'heart': 2.1}. Female: {'liver': -3.2, 'spleen': 8.0, 'heart': 2.8}. The liver is on the
  right and the spleen on the left in both, so neither body is mirrored.

## What processing changed

- Simplification for the browser: original points lie a median 0.041 mm from the shipped surface, 99 % within 0.507 mm, worst
  4.87 mm (130,672 points).
- In release 4.0 some muscles and veins break through the skin. 21,290 of 1,136,995 muscle and vessel points
  (1.9 %) were moved to put them at least about 2.5 mm below it, by 11.53 mm at most.

## Limits

- Two bodies stand in for all patients. They are scaled uniformly to the patient's height; weight, age and build do
  not change the shape. The 136 kg patient is drawn with the reference woman's build.
- Fat is not outlined in the male scan, and only the breasts are in the female one.
- The female scan has no arms, ribs or skull in its skeleton, no stomach, and almost no muscle.
- The drug colours are one well-mixed concentration per tissue, as the model computes. They say nothing about
  gradients inside an organ.
- Structures the model has no compartment for take the "rest of body" concentration.
- The body does not move: no breathing, heartbeat or posture.
