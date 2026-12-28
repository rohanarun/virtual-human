"""Which model tissue and which display layer each anatomical structure belongs to.

Tissues are the compartments of vh.body (vh.body.physiology.TISSUES), plus the
two blood pools. A structure the model has no compartment for is "rest".
The source viewer's own display groups are not used for muscle and bone: they
file tibialis anterior, the fibularis muscles, subscapularis and others under
"skeletal". FMA's "muscle organ" concept decides instead.

Likewise the liver's Couinaud segments ("Hepatovenous segment II" ...) are liver
tissue, although the source viewer draws them as veins.

Blood pools follow oxygenation, not vessel names: the pulmonary arteries carry
venous blood and the pulmonary veins carry arterial blood, as in the model.
"""

from __future__ import annotations

import re

LAYERS = ("skin", "muscle", "skeleton", "artery", "vein", "organ")

# Meshes that repeat another one almost exactly (over 90 % shared volume).
_DUPLICATE = {"FJ1858", "FJ2409",      # hepatovenous IX = VIII, VII = VI
              "FJ3427"}                # descending aorta = its thoracic + abdominal parts

_EYE_DETAIL = re.compile(r"choroid$|choroid |corona ciliaris|suspensory ligament of .*lens|lacrimal (canal|lake|sac)|"
                         r"nasolacrimal|tarsal plate|tendinous ring|anterior chamber|check ligament|trochlea of|optic part of", re.I)
_BRAIN_SPACE = re.compile(r"ventricle$|interventricular foramen|aqueduct|central canal|choroid plexus|tentorium|interpeduncular fossa", re.I)
_CRANIAL_NERVE = re.compile(r"nerve|ciliary ganglion", re.I)


def map_male(part, concept_sets):
    """-> (tissue, layer, kind) or None to leave the structure out. `kind` picks the anatomy colour."""
    pid, name, system = part["id"], part["name"], part["system"]
    low = name.lower()
    inset = lambda key: pid in concept_sets[key]
    if pid in _DUPLICATE or name == "Pubic hair" or _EYE_DETAIL.search(name):
        return None
    if name == "Parenchyma of pancreas":          # same volume as "Pancreas"
        return None
    if system == "integumentary":
        return {"Skin": ("skin", "skin", "skin")}.get(name, ("rest", "skin", "lip" if name == "Lip" else "hair"))
    if low.startswith("hepatovenous segment") or name == "Caudate lobe of liver":
        return "liver", "organ", "liver"
    if name == "External ear":
        return "skin", "skin", "skin"
    if "papillary muscle" in low:
        return "heart", "organ", "heart"
    if inset("heart"):
        if low.startswith("cavity of"):
            return ("venous", "organ", "blood_v") if "right" in low else ("arterial", "organ", "blood_a")
        if system == "arterial":
            return "arterial", "artery", "artery"
        if system == "venous":
            return "venous", "vein", "vein"
        return "heart", "organ", "valve" if re.search("cusp|leaflet", low) else "heart"
    if name == "Wall of ventricle":
        return "heart", "organ", "heart"
    if system == "arterial":
        return ("venous", "artery", "vein") if inset("pulmonary artery") or name == "Pulmonary trunk" else ("arterial", "artery", "artery")
    if system == "venous":
        if inset("pulmonary vein"):
            return "arterial", "vein", "artery"
        return "venous", "vein", "portal" if inset("portal vein") else "vein"
    if inset("muscle organ") or system == "muscular":
        return "muscle", "muscle", "muscle"
    if system == "skeletal":
        if "iliotibial" in low:
            return "rest", "muscle", "tendon"
        if "gingiva" in low:
            return "rest", "skeleton", "gum"
        if "tooth" in low:
            return "bone", "skeleton", "tooth"
        return "bone", "skeleton", "cartilage" if re.search("cartilage|disk", low) else "bone"
    if system == "connective":
        return "rest", "muscle", "tendon"
    if inset("brain") or system == "nervous" or _BRAIN_SPACE.search(name):
        if _BRAIN_SPACE.search(name):
            return "rest", "organ", "csf"
        if _CRANIAL_NERVE.search(name) and not re.search("tract|chiasm", low):
            return "rest", "organ", "nerve"
        return "brain", "organ", "white" if re.search("white matter|callosum|commissure|fornix|capsule|tract|peduncle", low) else "brain"
    if name == "Spleen":
        return "spleen", "organ", "spleen"
    if name in ("Left kidney", "Right kidney"):
        return "kidney", "organ", "kidney"
    if name == "Pancreas":
        return "pancreas", "organ", "pancreas"
    if re.search("stomach|colon|rectum|appendix|duodenum|ileum|jejunum|ileocecal|taenia", low) and "meso" not in low.replace("taenia mesocolica", ""):
        return "gut", "organ", "colon" if re.search("colon|rectum|appendix|taenia|ileocecal", low) else "gut"
    if system == "respiratory":
        return ("bone", "skeleton", "cartilage") if "cartilage" in low or "concha" in low else ("rest", "organ", "airway")
    if "mesentery" in low or low.startswith(("mesoappendix", "transverse mesocolon")):
        return None                                # thin fat-bearing membranes that would hide the bowel
    if system == "sensory":
        if "bone" in low:
            return "bone", "skeleton", "bone"
        if "retinaculum" in low:
            return "rest", "muscle", "tendon"
        return "rest", "organ", "iris" if "iris" in low else "eye"
    kind = {"Gallbladder": "gall"}.get(name, "gall" if re.search("biliary|hepatic duct|cystic duct|duct of caudate", low) else "other")
    return "rest", "organ", kind


def map_female(part):
    pid = part["id"].removeprefix("VH_F_")
    low, system = pid.lower(), part["system"]
    if system == "pregnancy" or low.startswith("yao_"):
        return None
    if system == "integumentary":
        if low == "skin":
            return "skin", "skin", "skin"
        if low.startswith("fat_"):
            return "adipose", "muscle", "fat"
        return ("rest", "muscle", "gum") if "lobes" in low else None
    if low.startswith("allen_"):
        if re.search("ventricle|aqueduct|central_canal", low):
            return "rest", "organ", "csf"
        return "brain", "organ", "white" if re.search("white_matter|callosum|commissure|fornix|peduncle|tract", low) else "brain"
    if system == "sensory":
        if re.search("sclera|cornea_|iris", low):
            return "rest", "organ", "iris" if "iris" in low else "eye"
        return ("rest", "organ", "nerve") if re.search("optic_nerve|chiasm", low) else None
    if system == "nervous":
        return "rest", "organ", "nerve"
    if system == "muscular":
        return "muscle", "muscle", "muscle"
    if system == "skeletal":
        return "bone", "skeleton", "tendon" if "ligament" in low else "cartilage" if re.search("meniscus|cartilage", low) else "bone"
    if system == "cardiac" or system in ("arterial", "venous"):
        if low.startswith(("pulmonary_artery", "pulmonary_trunk")):
            return "venous", "artery", "vein"
        if low.startswith("pulmonary_vein"):
            return "arterial", "vein", "artery"
        if re.search("ventricle$|atrium$|papillary|septum|valve", low) and "vein" not in low:
            return "heart", "organ", "valve" if "valve" in low else "heart"
        if system == "venous" or "vein" in low or "vena" in low or "sinus" in low:
            return "venous", "vein", "portal" if "portal" in low else "vein"
        return "arterial", "artery", "artery"
    if system == "digestive":
        if re.search("colon|caecum|rectum|appendix|ileocecal", low):
            return "gut", "organ", "colon"
        if re.search("duodenum|jejenum|jejunum|ileum", low):
            return "gut", "organ", "gut"
        if re.search("ligament|venosum", low):
            return None
        if re.search("duct$|ampulla|gallbladder", low):
            return "rest", "organ", "gall"
        if "pancreas" in low:
            return "pancreas", "organ", "pancreas"
        if "tonsil" in low:
            return "rest", "organ", "other"
        return "liver", "organ", "liver"
    if system == "urinary":
        return ("rest", "organ", "other") if re.search("ureter|bladder", low) else ("kidney", "organ", "kidney")
    if system == "respiratory":
        if re.search("bronchopulmonary_segm|^hilum", low):
            return "lung", "organ", "lung"
        if re.search("larynx|thyroid_cart|cricoid|arytenoid|epiglot|cornic", low):
            return "bone", "skeleton", "cartilage"
        return "rest", "organ", "airway"
    if system == "lymphatic":
        return ("spleen", "organ", "spleen") if "spleen" in low else ("rest", "organ", "other")
    if system == "reproductive":
        return None if re.search("ligament|pouch|mesosalpinx|mesovarium", low) else ("rest", "organ", "gum")
    return "rest", "organ", "other"
