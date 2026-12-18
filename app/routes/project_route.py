"""
Routes de gestion des projets TiamaT.

- accueil()            : page d'accueil, choix d'un projet existant ou creation
                         d'un nouveau projet (route "/")
- accueil_projet()     : page d'import d'images pour le projet selectionne/cree
                         (route "/accueil_projet"), qui cree aussi l'arborescence
                         de dossiers du projet si elle n'existe pas encore.
- gestion_images()     : toutes les images de verite terrain du projet courant, pour en retirer
- retirer_images()     : retrait definitif des images selectionnees (POST uniquement)
- gestion_modeles()    : liste des modeles du projet courant, avec lien de telechargement
- suppression_projet() : suppression du projet courant (POST uniquement)

Tous les projets vivent sous projects_folder (projects/{nom_du_projet}/).
"""

from pathlib import Path
import os

from flask import Blueprint, render_template, flash, redirect, request, url_for
import pandas as pd

from app.app import app
from ..src.models.formulaires import NomDuProjet, ImportImages, ImportModel, ConfirmationSuppression

from app.services.config_service import load_current_project, save_config
from app.services.project_service import list_existing_projects, create_project_structure, delete_project
from app.services.image_service import get_preview_images
from app.services.ground_truth_service import (
    TrainingInProgressError, annotations_by_image, remove_ground_truth_images)
from app.services.label_studio_api_service import delete_ls_projects


project_bp = Blueprint("project", __name__)


def _project_form() -> NomDuProjet:
    """Formulaire de choix/creation de projet, avec la liste des projets existants."""
    form = NomDuProjet()
    choices = [('', '-- Sélectionner un projet --')] + [(projet, projet) for projet in list_existing_projects()]
    form.projet_existant.choices = choices  # type: ignore[assignment]
    return form


# Route de l'accueil pour le choix du projet
@project_bp.route("/", methods=['GET', 'POST'])
def accueil():
    # pour marquer qu'on est pas en suite d'une passe, utile dans la route suivante
    app.config["SECOND_PASS"] = False
    form = _project_form()
    return render_template("/pages/accueil.html", form=form, liste_projets=list_existing_projects())


# Route qui permet le chargement des images + affichage de celles déjà chargées
@project_bp.route("/accueil_projet", methods=['GET', 'POST'])
def accueil_projet():
    form = _project_form()

    # Accès direct, par exemple par le bouton « Retour au projet » : on affiche le projet courant
    if request.method == "GET":
        project_name = load_current_project()
        if project_name not in list_existing_projects():
            flash("Merci de renseigner un nom de projet ou de choisir un projet existant.")
            return redirect(url_for('project.accueil'))
        return _render_project_page(project_name, form)

    if not form.validate_on_submit():
        for errors in form.errors.values():
            for error in errors:
                flash(error)
        if not form.errors:
            flash("Merci de renseigner un nom de projet ou de choisir un projet existant.")
        return redirect(url_for('project.accueil'))

    # Création d'un nouveau projet : on vérifie que ce nom n'est pas déjà pris
    if form.nom.data:
        project_name = form.nom.data
        if project_name in list_existing_projects():
            return render_template("/pages/erreur_nom_projet.html", project_name=project_name)
    # Sinon, sélection d'un projet existant dans la liste déroulante
    elif form.projet_existant.data:
        project_name = form.projet_existant.data
    else:
        flash("Merci de renseigner un nom de projet ou de choisir un projet existant.")
        return redirect(url_for('project.accueil'))

    save_config(project_name=project_name)
    return _render_project_page(project_name, form)


def _render_project_page(project_name: str, form: NomDuProjet):
    """Page d'accueil d'un projet : crée son arborescence si besoin et affiche un aperçu de ses images."""
    project_path = create_project_structure(project_name)
    chemin_images = project_path / "image_inputs" / "ground_truth_images"
    liste_images, liste_noms, nbre_images = get_preview_images(chemin_images)
    chemin_labels = project_path / "annotations" / "ground_truth"

    return render_template(
        "/pages/import_images.html",
        project_name=project_name,
        form2=ImportImages(),
        form=form,
        liste_images=liste_images,
        liste_noms=liste_noms,
        nbre_images=nbre_images,
        chemin_images=chemin_images,
        chemin_labels=chemin_labels)


def _current_project_or_home():
    """Nom du projet courant, ou None (avec un message) s'il n'y en a pas ou qu'il n'existe plus."""
    project_name = load_current_project()
    if project_name not in list_existing_projects():
        flash("Merci de renseigner un nom de projet ou de choisir un projet existant.")
        return None
    return project_name


@project_bp.route("/gestion_images")
def gestion_images():
    """Toutes les images de vérité terrain du projet courant, triées par nom, avec une croix pour les retirer."""
    project_name = _current_project_or_home()
    if project_name is None:
        return redirect(url_for('project.accueil'))

    project_path = create_project_structure(project_name)
    _, liste_noms, _ = get_preview_images(project_path / "image_inputs" / "ground_truth_images", limit=None)
    images = set(liste_noms)
    annotees = sorted(name for name in annotations_by_image(project_path) if name in images)

    return render_template(
        "/pages/gestion_images.html",
        project_name=project_name,
        liste_noms=liste_noms,
        annotees=annotees,
        form=ConfirmationSuppression())


def _pluriel(n: int, mot: str) -> str:
    """1 image, 2 images ; 0 image."""
    return f"{n} {mot}{'s' if n > 1 else ''}"


# POST uniquement, comme la suppression d'un projet : un retrait ne doit jamais se déclencher
# en visitant simplement l'URL.
@project_bp.route("/retirer_images", methods=["POST"])
def retirer_images():
    form = ConfirmationSuppression()
    if not form.validate_on_submit():
        flash("La demande de retrait n'a pas pu être vérifiée, merci de réessayer.")
        return redirect(url_for('project.gestion_images'))

    project_name = _current_project_or_home()
    if project_name is None:
        return redirect(url_for('project.accueil'))
    # La page a été ouverte sur un autre projet que le projet courant (changé dans un autre onglet)
    if request.form.get("projet") != project_name:
        flash("Le projet courant a changé depuis l'ouverture de cette page : aucune image n'a été retirée. "
              "Vérifiez la sélection, puis recommencez.")
        return redirect(url_for('project.gestion_images'))

    image_names = request.form.getlist("images")
    if not image_names:
        flash("Aucune image sélectionnée.")
        return redirect(url_for('project.gestion_images'))

    try:
        report = remove_ground_truth_images(project_name, image_names)
    except TrainingInProgressError as e:
        flash(str(e))
        return redirect(url_for('project.gestion_images'))

    if report.removed:
        message = f"{_pluriel(len(report.removed), 'image')} retirée{'s' if len(report.removed) > 1 else ''} du projet"
        if report.annotations:
            message += f", avec {_pluriel(report.annotations, 'annotation')}"
        flash(message + ".")
    if report.ls_tasks is None:
        print(f"Tâches Label Studio non supprimées, retrait différé : {report.ls_error}")
        flash("Label Studio n'est pas ouvert : si ces images y ont des tâches, elles seront supprimées "
              "au prochain lancement de l'annotation.")
    if report.ignored:
        flash(f"{_pluriel(len(report.ignored), 'image')} introuvable{'s' if len(report.ignored) > 1 else ''} "
              f"dans le projet, déjà retirée{'s' if len(report.ignored) > 1 else ''} : {', '.join(report.ignored)}.")

    return redirect(url_for('project.gestion_images'))


@project_bp.route("/gestion_modeles", methods=['GET', 'POST'])
def gestion_modeles():
    project_name = load_current_project()
    form = ImportModel()
    csv_file = Path("projects") / project_name / f"{project_name}.csv"

    if not csv_file.is_file():
        return render_template("pages/gestion_modele2.html", form=form)

    df = pd.read_csv(csv_file)
    liste_urls = []
    for _, row in df.iterrows():
        path_model = Path.cwd() / "output" / "train" / row["model_name"] / "weights" / "best.pt"
        if os.path.isfile(path_model):
            liste_urls.append(f'<a href="/download/{path_model}" class="btn btn-primary btn-sm">Download</a>')
        else:
            liste_urls.append(f"Erreur avec le modèle {row['model_name']}")
    df["urls"] = liste_urls
    return render_template("pages/gestion_modeles.html", tables=[df.to_html(classes='data', escape=False)],
                           titles=df.columns.values, nom_projet=project_name, form=form)


# POST uniquement : une suppression ne doit jamais pouvoir se déclencher
# en visitant simplement l'URL (lien, historique, préchargement du navigateur).
@project_bp.route("/suppression_projet", methods=["POST"])
def suppression_projet():
    form = ConfirmationSuppression()
    if not form.validate_on_submit():
        flash("La demande de suppression n'a pas pu être vérifiée, merci de réessayer.")
        return redirect(url_for('project.accueil'))

    project_name = load_current_project()
    try:
        delete_project(project_name)
    except ValueError:
        flash("Aucun projet valide à supprimer.")
        return redirect(url_for('project.accueil'))

    # Le projet supprimé ne doit plus être le projet courant
    save_config(project_name="")
    flash(f"Projet {project_name} supprimé.")

    # Ses projets dans Label Studio, sans quoi un nouveau projet du même nom les retrouverait
    try:
        delete_ls_projects(project_name)
    except Exception as e:
        print(f"Projets Label Studio de {project_name} non supprimés : {e}")
        flash(f"Les projets de « {project_name} » n'ont pas pu être supprimés dans Label Studio ({e}). "
              f"Supprimez-les dans Label Studio avant de recréer un projet de ce nom.")
    return redirect(url_for('project.accueil'))