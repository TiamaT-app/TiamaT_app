"""
Service des images du corpus (vérité terrain) d'un projet :
- liste des images, en aperçu (quelques-unes au hasard) ou complète (triée par nom) ;
- vignettes JPEG, créées à la première demande puis gardées en cache.

Les vignettes servent à toutes les galeries de l'app, pour deux raisons :
- le poids : une page de 300 manuscrits en haute résolution pèserait plusieurs centaines de Mo ;
- les TIFF, acceptés par TiamaT, que Firefox et Chrome n'affichent pas.

Elles sont rangées dans projects/{projet}/.vignettes/. Le point les cache aux autres
fonctions de l'app (qui ignorent les fichiers et dossiers cachés), et le dossier disparaît
avec le projet.
"""

import os
import random
import threading
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
MAX_PREVIEW_IMAGES = 8

THUMBNAILS_FOLDER = ".vignettes"
# Hauteur maximale : la galerie de la page Corpus affiche les images jusqu'à 24rem (384 px)
# de haut, soit 768 px sur un écran haute densité. La largeur laisse passer les doubles pages.
THUMBNAIL_SIZE = (1600, 800)
THUMBNAIL_QUALITY = 82

NO_IMAGES_MESSAGE = "Pas encore d'images uploadées"


def list_images(folder: Path) -> list[Path]:
    """Images du dossier, triées par nom (sans tenir compte des majuscules), fichiers cachés exclus."""
    if not folder.is_dir():
        return []
    images = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS and not f.name.startswith('.')
    ]
    return sorted(images, key=lambda f: (f.name.casefold(), f.name))


def get_preview_images(folder: Path, limit: int | None = MAX_PREVIEW_IMAGES):
    """
    Renvoie un tuple (liste_images, liste_noms, nbre_images) pour un dossier donne.

    - limit=N (par défaut 8) : N images tirées au hasard, pour l'aperçu de la page Corpus ;
    - limit=None : toutes les images, triées par nom (page de gestion des images).

    - liste_images : chemins relatifs a la racine du repo (posix), ou le message
      "Pas encore d'images uploadees" si le dossier est vide ou absent.
    - liste_noms : noms de fichiers correspondants.
    - nbre_images : nombre total d'images trouvees (avant troncature a `limit`).
    """
    images = list_images(folder)
    nbre_images = len(images)

    if nbre_images == 0:
        return NO_IMAGES_MESSAGE, [], 0

    if limit is not None:
        random.shuffle(images)
        images = images[:limit]
    liste_noms = [img.name for img in images]
    liste_images = [img.relative_to(Path.cwd()).as_posix() for img in images]
    return liste_images, liste_noms, nbre_images


def thumbnail_path(project_path: Path, image_name: str) -> Path:
    """
    Chemin de la vignette d'une image. L'extension d'origine est gardée dans le nom
    (f1.png -> f1.png.jpg) : f1.jpg et f1.png ont chacune leur vignette.
    """
    return project_path / THUMBNAILS_FOLDER / f"{image_name}.jpg"


def _to_rgb(img: Image.Image) -> Image.Image:
    """
    Convertit une image en RVB pour l'enregistrer en JPEG.
    - TIFF 16 bits (fréquents en numérisation patrimoniale) : convertie telle quelle,
      l'image serait presque entièrement blanche. Les valeurs sont ramenées sur 8 bits.
    - Transparence : posée sur un fond blanc plutôt que noir.
    """
    if img.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I"):
        img = img.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        fond = Image.new("RGB", img.size, (255, 255, 255))
        fond.paste(img, mask=img.getchannel("A"))
        return fond
    return img.convert("RGB")


def get_thumbnail(project_path: Path, image_name: str) -> Path:
    """
    Renvoie la vignette JPEG d'une image de vérité terrain du projet, en la créant si elle
    n'existe pas encore ou si l'image est plus récente qu'elle (image remplacée sous le même nom).

    :raises FileNotFoundError: si l'image n'existe pas.
    """
    image = project_path / "image_inputs" / "ground_truth_images" / image_name
    if not image.is_file():
        raise FileNotFoundError(image)

    thumbnail = thumbnail_path(project_path, image_name)
    if thumbnail.is_file() and thumbnail.stat().st_mtime >= image.stat().st_mtime:
        return thumbnail

    thumbnail.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image) as img:
        # TIFF multipage : seule la première page est utilisée, comme dans Label Studio
        img.seek(0)
        # Photos prises au téléphone : on applique l'orientation enregistrée dans l'EXIF
        img = ImageOps.exif_transpose(img)
        img.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
        img = _to_rgb(img)
        # Écriture dans un fichier temporaire puis renommage : deux requêtes simultanées
        # (le navigateur charge plusieurs vignettes en parallèle) ne lisent jamais un fichier à moitié écrit.
        temporary = thumbnail.with_name(f".{thumbnail.name}.{os.getpid()}-{threading.get_ident()}.tmp")
        img.save(temporary, "JPEG", quality=THUMBNAIL_QUALITY, optimize=True, progressive=True)
    os.replace(temporary, thumbnail)
    return thumbnail


def delete_thumbnail(project_path: Path, image_name: str) -> None:
    """Supprime la vignette d'une image, si elle existe."""
    thumbnail_path(project_path, image_name).unlink(missing_ok=True)