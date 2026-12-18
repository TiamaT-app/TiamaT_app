"""
Retrait d'images de la vérité terrain d'un projet, sans supprimer le projet.

Une image retirée l'est partout où TiamaT l'a copiée ou mentionnée :
1. sa tâche dans le projet d'annotation Label Studio, avec son annotation. Si Label Studio
   n'est pas lancé, le retrait est noté et fait au prochain lancement (label_studio_api_service) ;
2. son ou ses fichiers d'annotation dans annotations/ground_truth/, retrouvés en lisant les
   JSON (le nom du fichier est l'identifiant de l'annotation, pas celui de l'image) ;
3. l'image elle-même et sa vignette ;
4. sa ligne dans le CSV des métadonnées (ground_truth_images/{projet}_data.csv) ;
5. ses copies dans data/{projet}/ : l'image, sa copie augmentée (f1_PT.jpg) et leurs
   annotations YOLO (f1.txt, f1_PT.txt).

Label Studio passe en premier : une tâche encore présente pourrait sinon réécrire son
annotation dans annotations/ground_truth/ après sa suppression.
La suppression est définitive.
"""

import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.services.image_service import list_images, delete_thumbnail
from app.services.label_studio_api_service import (
    add_pending_task_removals, delete_ls_tasks, normalize_image_url)
from app.services.project_service import list_existing_projects, projects_folder
from ..src.modules.folders_path import get_data_folder, get_ground_truth_folder_training
from ..src.modules.manipulate_files import open_json_file

# Suffixe des copies créées par l'augmentation de données (data_preparation_and_training)
AUGMENTED_SUFFIX = "_PT"


class TrainingInProgressError(RuntimeError):
    """Un entraînement utilise les images du projet : on ne peut pas en retirer maintenant."""


@dataclass
class RemovalReport:
    """Bilan d'un retrait d'images."""
    removed: list[str] = field(default_factory=list)   # images retirées
    ignored: list[str] = field(default_factory=list)   # noms reçus qui ne sont pas des images du projet
    annotations: int = 0                               # fichiers d'annotation supprimés
    ls_tasks: int | None = 0                           # tâches Label Studio supprimées, None si différé
    ls_error: str | None = None                        # raison du report, si Label Studio n'a pas été joint


def _nfc(name: str) -> str:
    """Forme unique d'un nom (macOS peut écrire un même « é » de deux façons)."""
    return unicodedata.normalize("NFC", name)


def annotations_by_image(project_path: Path) -> dict[str, list[Path]]:
    """
    Fichiers d'annotation de vérité terrain, regroupés par nom d'image.
    Une image peut en avoir plusieurs (annotée deux fois dans Label Studio).
    Un fichier illisible est ignoré.
    """
    folder = Path(get_ground_truth_folder_training(project_path))
    annotations: dict[str, list[Path]] = {}
    if not folder.is_dir():
        return annotations
    for annotation_file in sorted(folder.iterdir()):
        if not annotation_file.is_file() or annotation_file.name.startswith('.'):
            continue
        try:
            image_url = open_json_file(annotation_file)["task"]["data"]["image"]
        except Exception as e:
            print(f"Fichier d'annotation illisible, ignoré : {annotation_file.name} ({e})")
            continue
        image_name = normalize_image_url(image_url).rsplit("/", 1)[-1]
        annotations.setdefault(image_name, []).append(annotation_file)
    return annotations


def _remove_from_metadata_csv(csv_file: Path, removed: list[str], remaining_stems: set[str]) -> None:
    """
    Retire les lignes des images retirées du CSV des métadonnées (séparateur « ; »).
    Une ligne est reconnue par le nom de fichier de son chemin absolu (Absolute_path), qui garde
    l'extension. À défaut de chemin, par Image_name (nom sans extension), sauf si une image
    restante porte le même nom sans extension (f1.jpg retirée, f1.png gardée).
    """
    if not csv_file.is_file():
        return
    # Tout est lu comme du texte, pour réécrire les autres lignes à l'identique
    df = pd.read_csv(csv_file, sep=';', dtype=str, keep_default_na=False)
    if df.empty:
        return

    removed_names = {_nfc(name) for name in removed}
    removed_stems = {Path(name).stem for name in removed_names} - remaining_stems

    def is_removed(row) -> bool:
        absolute_path = str(row.get("Absolute_path", "") or "")
        if absolute_path:
            return _nfc(absolute_path.replace("\\", "/").rsplit("/", 1)[-1]) in removed_names
        return _nfc(str(row.get("Image_name", ""))) in removed_stems

    keep = ~df.apply(is_removed, axis=1)
    if keep.all():
        return
    df[keep].to_csv(csv_file, sep=';', index=False)


def _remove_from_training_data(data_folder: Path, removed: list[str], remaining_stems: set[str]) -> None:
    """
    Retire de data/{projet}/ les copies des images retirées et leurs annotations YOLO.
    Les annotations YOLO portent le nom de l'image sans extension (f1.txt) : elles ne sont
    supprimées que si aucune image restante ne porte ce nom (f1.jpg retirée, f1.png gardée).
    """
    images_folder, labels_folder = data_folder / "images", data_folder / "labels"
    for name in removed:
        stem, extension = Path(name).stem, Path(name).suffix
        (images_folder / name).unlink(missing_ok=True)
        (images_folder / f"{stem}{AUGMENTED_SUFFIX}{extension}").unlink(missing_ok=True)
        if stem not in remaining_stems:
            (labels_folder / f"{stem}.txt").unlink(missing_ok=True)
            (labels_folder / f"{stem}{AUGMENTED_SUFFIX}.txt").unlink(missing_ok=True)


def remove_ground_truth_images(project_name: str, image_names: list[str]) -> RemovalReport:
    """
    Retire définitivement des images de la vérité terrain du projet (voir le haut du module).

    Les noms qui ne désignent pas une image du dossier ground_truth_images (chemin, fichier
    caché, image déjà retirée...) sont ignorés et renvoyés dans report.ignored.

    :raises ValueError: si le projet n'existe pas.
    :raises TrainingInProgressError: si un entraînement est en cours sur ce projet.
    """
    if project_name not in list_existing_projects():
        raise ValueError(f"Projet introuvable : '{project_name}'")

    project_path = projects_folder / project_name
    images_folder = project_path / "image_inputs" / "ground_truth_images"
    data_folder = Path(get_data_folder(project_path))

    # Pendant un entraînement, les images sont déplacées dans data/datasets/{projet}/ et lues par YOLO
    if (data_folder.parent / "datasets" / project_name).exists():
        raise TrainingInProgressError(
            "Un entraînement est en cours sur ce projet : attendez sa fin pour retirer des images.")

    report = RemovalReport()
    on_disk = {_nfc(image.name): image for image in list_images(images_folder)}
    to_remove: dict[str, Path] = {}
    for name in image_names:
        key = _nfc(name)
        if key in on_disk:
            to_remove[key] = on_disk[key]
        elif name not in report.ignored:
            report.ignored.append(name)
    if not to_remove:
        return report

    # 1. Label Studio, en premier (voir le haut du module)
    try:
        report.ls_tasks = delete_ls_tasks(project_name, list(to_remove))
    except Exception as e:
        report.ls_tasks, report.ls_error = None, str(e)
        add_pending_task_removals(project_path, list(to_remove))

    # 2. Annotations de vérité terrain
    annotations = annotations_by_image(project_path)
    for name in to_remove:
        for annotation_file in annotations.get(name, []):
            annotation_file.unlink(missing_ok=True)
            report.annotations += 1

    # 3. Images et vignettes
    for name, image in to_remove.items():
        image.unlink(missing_ok=True)
        delete_thumbnail(project_path, image.name)
        report.removed.append(image.name)

    # 4 et 5. Métadonnées et données d'entraînement
    remaining_stems = {Path(name).stem for name in on_disk if name not in to_remove}
    _remove_from_metadata_csv(images_folder / f"{project_name}_data.csv", report.removed, remaining_stems)
    _remove_from_training_data(data_folder, report.removed, remaining_stems)

    return report