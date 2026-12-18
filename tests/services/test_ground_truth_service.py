"""Tests du retrait d'images de la vérité terrain et des vignettes du corpus.

Label Studio n'est jamais contacté : delete_ls_tasks est remplacé par un faux, qui note les
images reçues ou simule un Label Studio fermé.
"""

import json

import pandas as pd
import pytest
from PIL import Image

import app.services.ground_truth_service as service
import app.services.label_studio_api_service as api
from app.services.image_service import get_preview_images, get_thumbnail, thumbnail_path
from app.services.project_service import create_project_structure

PREFIXE = "/data/local-files/?d=projects/manuscrits/image_inputs/ground_truth_images/"


@pytest.fixture
def projet(espace_projets):
    dossier = create_project_structure("manuscrits")
    return {
        "dossier": dossier,
        "images": dossier / "image_inputs" / "ground_truth_images",
        "gt": dossier / "annotations" / "ground_truth",
        "data": espace_projets / "data" / "manuscrits",
    }


@pytest.fixture
def ls(monkeypatch):
    """Faux Label Studio lancé : note les images dont les tâches sont supprimées."""
    appels = []

    def delete_ls_tasks(project_name, image_names):
        appels.append(sorted(image_names))
        return len(image_names)

    monkeypatch.setattr(service, "delete_ls_tasks", delete_ls_tasks)
    return appels


def image(projet, nom, taille=(40, 30), mode="RGB"):
    Image.new(mode, taille).save(projet["images"] / nom)


def annotation(projet, numero, nom_image):
    (projet["gt"] / str(numero)).write_text(json.dumps({
        "id": numero, "result": [], "task": {"id": 100 + numero, "data": {"image": PREFIXE + nom_image}}}))


def csv_metadonnees(projet, *noms):
    lignes = [{"Image_name": n.rsplit(".", 1)[0], "Folder": "ground_truth_images",
               "Absolute_path": str(projet["images"] / n), "Format": "JPEG",
               "Width": 40, "Height": 30, "Image_size": 1200} for n in noms]
    pd.DataFrame(lignes).to_csv(projet["images"] / "manuscrits_data.csv", sep=';', index=False)


def noms_dans_csv(projet):
    df = pd.read_csv(projet["images"] / "manuscrits_data.csv", sep=';')
    return sorted(df["Absolute_path"].map(lambda p: p.rsplit("/", 1)[-1]))


def fichiers(dossier):
    return sorted(f.name for f in dossier.iterdir()) if dossier.exists() else []


# --- Liste des images et vignettes ----------------------------------------------------------------

def test_toutes_les_images_triees_par_nom(projet):
    for nom in ["f10.jpg", "B.png", "a.tif", ".cache.jpg", "notes.txt"]:
        (projet["images"] / nom).write_bytes(b"x")
    (projet["images"] / "manuscrits_data.csv").write_text("")

    _, noms, total = get_preview_images(projet["images"], limit=None)

    assert noms == ["a.tif", "B.png", "f10.jpg"]
    assert total == 3


def test_apercu_limite(projet):
    for i in range(12):
        (projet["images"] / f"f{i}.jpg").write_bytes(b"x")
    chemins, noms, total = get_preview_images(projet["images"])
    assert len(noms) == len(chemins) == 8
    assert total == 12


def test_vignette_jpeg_d_un_tiff_16_bits(projet):
    # TIFF 16 bits : sans conversion adaptée, la vignette serait toute blanche
    Image.new("I;16", (2000, 1000), 30000).save(projet["images"] / "folio.tif")

    vignette = get_thumbnail(projet["dossier"], "folio.tif")

    assert vignette == thumbnail_path(projet["dossier"], "folio.tif")
    with Image.open(vignette) as img:
        assert img.format == "JPEG"
        assert img.size == (1600, 800)
        assert 110 < img.convert("L").getpixel((10, 10)) < 125  # 30000 / 256 ≈ 117


def test_vignette_recreee_si_l_image_change(projet):
    image(projet, "f1.png", taille=(40, 30))
    premiere = get_thumbnail(projet["dossier"], "f1.png").read_bytes()

    image(projet, "f1.png", taille=(60, 30))
    with Image.open(get_thumbnail(projet["dossier"], "f1.png")) as img:
        assert img.size == (60, 30)
    assert get_thumbnail(projet["dossier"], "f1.png").read_bytes() != premiere


def test_vignettes_de_f1_jpg_et_f1_png_distinctes(projet):
    image(projet, "f1.jpg")
    image(projet, "f1.png")
    assert get_thumbnail(projet["dossier"], "f1.jpg") != get_thumbnail(projet["dossier"], "f1.png")


# --- Retrait d'images -------------------------------------------------------------------------------

def test_image_retiree_partout(projet, ls):
    for nom in ["f1.jpg", "f2.jpg"]:
        image(projet, nom)
        get_thumbnail(projet["dossier"], nom)
    annotation(projet, 1, "f1.jpg")
    annotation(projet, 2, "f2.jpg")
    annotation(projet, 3, "f1.jpg")  # f1.jpg annotée deux fois
    csv_metadonnees(projet, "f1.jpg", "f2.jpg")
    for dossier, noms in [("images", ["f1.jpg", "f1_PT.jpg", "f2.jpg", "f2_PT.jpg"]),
                          ("labels", ["f1.txt", "f1_PT.txt", "f2.txt", "f2_PT.txt"])]:
        (projet["data"] / dossier).mkdir(parents=True, exist_ok=True)
        for nom in noms:
            (projet["data"] / dossier / nom).write_text("x")

    bilan = service.remove_ground_truth_images("manuscrits", ["f1.jpg"])

    assert bilan.removed == ["f1.jpg"]
    assert bilan.annotations == 2
    assert bilan.ls_tasks == 1
    assert ls == [["f1.jpg"]]
    assert fichiers(projet["images"]) == ["f2.jpg", "manuscrits_data.csv"]
    assert fichiers(projet["gt"]) == ["2"]
    assert not thumbnail_path(projet["dossier"], "f1.jpg").exists()
    assert thumbnail_path(projet["dossier"], "f2.jpg").exists()
    assert noms_dans_csv(projet) == ["f2.jpg"]
    assert fichiers(projet["data"] / "images") == ["f2.jpg", "f2_PT.jpg"]
    assert fichiers(projet["data"] / "labels") == ["f2.txt", "f2_PT.txt"]


def test_le_csv_garde_ses_autres_lignes_a_l_identique(projet, ls):
    image(projet, "f1.jpg")
    image(projet, "f2.jpg")
    csv_metadonnees(projet, "f1.jpg", "f2.jpg")
    avant = (projet["images"] / "manuscrits_data.csv").read_text().splitlines()

    service.remove_ground_truth_images("manuscrits", ["f1.jpg"])

    apres = (projet["images"] / "manuscrits_data.csv").read_text().splitlines()
    assert apres == [avant[0], avant[2]]


def test_meme_nom_autre_extension(projet, ls):
    # f1.jpg retirée, f1.png gardée : l'annotation YOLO f1.txt sert encore à f1.png
    image(projet, "f1.jpg")
    image(projet, "f1.png")
    annotation(projet, 1, "f1.jpg")
    annotation(projet, 2, "f1.png")
    csv_metadonnees(projet, "f1.jpg", "f1.png")
    (projet["data"] / "images").mkdir(parents=True)
    (projet["data"] / "labels").mkdir(parents=True)
    for nom in ["f1.jpg", "f1.png"]:
        (projet["data"] / "images" / nom).write_text("x")
    (projet["data"] / "labels" / "f1.txt").write_text("x")

    service.remove_ground_truth_images("manuscrits", ["f1.jpg"])

    assert fichiers(projet["images"]) == ["f1.png", "manuscrits_data.csv"]
    assert fichiers(projet["gt"]) == ["2"]
    assert noms_dans_csv(projet) == ["f1.png"]
    assert fichiers(projet["data"] / "images") == ["f1.png"]
    assert fichiers(projet["data"] / "labels") == ["f1.txt"]


def test_annotation_d_une_image_au_nom_encode(projet, ls):
    # Label Studio enregistre les chemins encodés (%20 pour une espace)
    image(projet, "folio 1.jpg")
    annotation(projet, 1, "folio%201.jpg")

    bilan = service.remove_ground_truth_images("manuscrits", ["folio 1.jpg"])

    assert bilan.annotations == 1
    assert fichiers(projet["gt"]) == []


def test_noms_douteux_ignores(projet, ls, espace_projets):
    image(projet, "f1.jpg")
    (espace_projets / "secret.jpg").write_text("x")
    (projet["images"] / "manuscrits_data.csv").write_text("x")

    bilan = service.remove_ground_truth_images(
        "manuscrits", ["../../../secret.jpg", "manuscrits_data.csv", "absente.jpg", ".cache.jpg"])

    assert bilan.removed == []
    assert bilan.ignored == ["../../../secret.jpg", "manuscrits_data.csv", "absente.jpg", ".cache.jpg"]
    assert ls == []  # Label Studio n'est pas contacté pour rien
    assert (espace_projets / "secret.jpg").exists()
    assert fichiers(projet["images"]) == ["f1.jpg", "manuscrits_data.csv"]


def test_label_studio_ferme_retrait_differe(projet, monkeypatch):
    def label_studio_ferme(project_name, image_names):
        raise RuntimeError("Label Studio n'est pas lancé")
    monkeypatch.setattr(service, "delete_ls_tasks", label_studio_ferme)
    image(projet, "f1.jpg")
    image(projet, "f2.jpg")

    bilan = service.remove_ground_truth_images("manuscrits", ["f2.jpg", "f1.jpg"])

    assert bilan.ls_tasks is None
    assert "pas lancé" in bilan.ls_error
    # L'image est quand même retirée, et sa tâche le sera au prochain lancement de Label Studio
    assert fichiers(projet["images"]) == []
    attente = json.loads((projet["dossier"] / api.PENDING_TASK_REMOVALS).read_text())
    assert attente == ["f1.jpg", "f2.jpg"]


def test_refus_pendant_un_entrainement(projet, ls, espace_projets):
    image(projet, "f1.jpg")
    (espace_projets / "data" / "datasets" / "manuscrits").mkdir(parents=True)

    with pytest.raises(service.TrainingInProgressError):
        service.remove_ground_truth_images("manuscrits", ["f1.jpg"])

    assert fichiers(projet["images"]) == ["f1.jpg"]
    assert ls == []


def test_projet_inconnu(espace_projets, ls):
    with pytest.raises(ValueError):
        service.remove_ground_truth_images("", ["f1.jpg"])


def test_annotations_par_image_ignore_les_fichiers_illisibles(projet):
    annotation(projet, 1, "f1.jpg")
    (projet["gt"] / "2").write_text("pas du json")
    assert service.annotations_by_image(projet["dossier"]) == {"f1.jpg": [projet["gt"] / "1"]}